#!/usr/bin/env python3
import os
import sys
import time
import argparse
from datetime import datetime
from collections import deque
import numpy as np

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Auto-reexec with virtual environment python if dependencies missing
try:
    import torch
    import mujoco
except ImportError:
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    candidates = [
        os.path.join(project_root, 'venv', 'bin', 'python'),
        os.path.join(project_root, 'ai_training', 'venv', 'bin', 'python'),
        '/home/nicolas/vllm-server/venv/bin/python'
    ]
    for cand in candidates:
        if os.path.exists(cand):
            os.execv(cand, [cand] + sys.argv)
    raise RuntimeError("PyTorch or MuJoCo not found, and could not find venv python.")

import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
import torch.multiprocessing as mp

from ai_training.env import VectorFighterEnv
from ai_training.model import ActorCritic, export_to_onnx

def compute_gae(rewards, dones, values, next_value, gamma=0.99, gae_lambda=0.95):
    n_steps = len(rewards)
    advantages = torch.zeros_like(rewards)
    last_gae = 0.0
    for t in reversed(range(n_steps)):
        if t == n_steps - 1:
            next_non_terminal = 1.0 - dones[t].float()
            next_val = next_value
        else:
            next_non_terminal = 1.0 - dones[t + 1].float()
            next_val = values[t + 1]
        delta = rewards[t] + gamma * next_val * next_non_terminal - values[t]
        last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
        advantages[t] = last_gae
    returns = advantages + values
    return advantages, returns

def train_worker(rank, world_size, args):
    is_multi_gpu = world_size > 1
    if is_multi_gpu:
        os.environ['MASTER_ADDR'] = '127.0.0.1'
        os.environ['MASTER_PORT'] = '29500'
        dist.init_process_group(
            backend='nccl',
            rank=rank,
            world_size=world_size
        )
        torch.cuda.set_device(rank)
        device = f'cuda:{rank}'
    else:
        device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

    if rank == 0:
        print(f"=== Starting AI Movement Model Level {args.movement} Training ===")
        print(f"GPUs active: {world_size} ({[torch.cuda.get_device_name(i) for i in range(world_size)]})")
        print(f"Envs per GPU: {args.num_envs} (Total parallel envs: {args.num_envs * world_size})")
        print(f"Target duration: {args.duration:.1f} minutes")

    env = VectorFighterEnv(
        num_envs=args.num_envs,
        xml_path='fighter.xml',
        device=device,
        max_episode_steps=500
    )

    model = ActorCritic(obs_dim=env.obs_dim, act_dim=env.act_dim).to(device)

    # Broadcast initial parameters from rank 0 to all workers
    if is_multi_gpu:
        for p in model.parameters():
            dist.broadcast(p.data, src=0)

    optimizer = optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)

    n_steps = args.n_steps
    num_envs = args.num_envs
    obs_dim = env.obs_dim
    act_dim = env.act_dim

    # Storage buffers
    obs_buf = torch.zeros((n_steps, num_envs, obs_dim), device=device)
    act_buf = torch.zeros((n_steps, num_envs, act_dim), device=device)
    logp_buf = torch.zeros((n_steps, num_envs), device=device)
    rew_buf = torch.zeros((n_steps, num_envs), device=device)
    done_buf = torch.zeros((n_steps, num_envs), device=device)
    val_buf = torch.zeros((n_steps, num_envs), device=device)

    obs = env.reset()
    ep_returns_queue = deque(maxlen=100)
    ep_lengths_queue = deque(maxlen=100)

    best_reward = -float('inf')
    best_model_state = None
    best_iteration = 0

    start_time = time.time()
    max_duration_sec = args.duration * 60.0
    iteration = 0
    total_steps = 0

    while True:
        elapsed = time.time() - start_time
        if elapsed >= max_duration_sec:
            if rank == 0:
                print(f"\nTraining duration of {args.duration:.1f} minutes reached. Finalizing...")
            break

        iteration += 1
        iter_start = time.time()

        # Collect Rollouts
        model.eval()
        for step in range(n_steps):
            obs_buf[step] = obs
            with torch.no_grad():
                action, log_prob, _, value = model.get_action_and_value(obs)

            next_obs, reward, done, info = env.step(action)
            for ep_ret, ep_len in info.get('completed', []):
                ep_returns_queue.append(ep_ret)
                ep_lengths_queue.append(ep_len)

            act_buf[step] = action
            logp_buf[step] = log_prob
            rew_buf[step] = reward
            done_buf[step] = done.float()
            val_buf[step] = value

            obs = next_obs

        with torch.no_grad():
            _, _, _, next_val = model.get_action_and_value(obs)

        # Compute GAE advantages & returns
        advantages, returns = compute_gae(
            rew_buf, done_buf, val_buf, next_val,
            gamma=args.gamma, gae_lambda=args.gae_lambda
        )

        # Flatten batch
        b_obs = obs_buf.reshape(-1, obs_dim)
        b_act = act_buf.reshape(-1, act_dim)
        b_logp = logp_buf.reshape(-1)
        b_adv = advantages.reshape(-1)
        b_ret = returns.reshape(-1)

        # Normalize advantages locally
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        # PPO Optimization Epochs
        model.train()
        batch_size = b_obs.shape[0]
        mini_batch_size = args.mini_batch_size
        indices = torch.randperm(batch_size, device=device)

        approx_kl = 0.0
        clip_fracs = []

        for epoch in range(args.ppo_epochs):
            for start_idx in range(0, batch_size, mini_batch_size):
                end_idx = start_idx + mini_batch_size
                mb_idx = indices[start_idx:end_idx]

                _, new_logp, entropy, new_val = model.get_action_and_value(
                    b_obs[mb_idx], b_act[mb_idx]
                )

                log_ratio = new_logp - b_logp[mb_idx]
                ratio = log_ratio.exp()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                    clip_fracs.append(((ratio - 1.0).abs() > args.clip_coef).float().mean().item())

                mb_adv = b_adv[mb_idx]

                # Policy loss
                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                policy_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss
                value_loss = 0.5 * ((new_val - b_ret[mb_idx]) ** 2).mean()

                # Entropy loss
                entropy_loss = entropy.mean()

                loss = policy_loss + args.vf_coef * value_loss - args.ent_coef * entropy_loss

                optimizer.zero_grad()
                loss.backward()

                # Multi-GPU gradient synchronization
                if is_multi_gpu:
                    for p in model.parameters():
                        if p.grad is not None:
                            dist.all_reduce(p.grad.data, op=dist.ReduceOp.AVG)

                nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()

        iter_steps = n_steps * num_envs * world_size
        total_steps += iter_steps
        fps = int(iter_steps / (time.time() - iter_start))
        mean_step_reward = rew_buf.mean().item()
        mean_ep_rew = np.mean(ep_returns_queue) if len(ep_returns_queue) > 0 else 0.0
        mean_ep_len = np.mean(ep_lengths_queue) if len(ep_lengths_queue) > 0 else 0.0
        elapsed_min = elapsed / 60.0
        total_min = args.duration

        # Track best reward and maintain best checkpoint
        current_metric = mean_ep_rew if len(ep_returns_queue) > 0 else mean_step_reward
        is_best = False
        if current_metric > best_reward:
            best_reward = current_metric
            best_iteration = iteration
            is_best = True
            if rank == 0:
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        star = " *" if is_best else "  "
        if rank == 0 and (iteration % args.log_interval == 0 or elapsed >= max_duration_sec):
            print(
                f"Iter {iteration:4d} | Steps: {total_steps:8d} | FPS: {fps:6d} | "
                f"EpRew: {mean_ep_rew:7.2f}{star} | EpLen: {mean_ep_len:5.1f} | "
                f"StepRew: {mean_step_reward:6.2f} | Loss: {loss.item():6.3f} | "
                f"Time: {elapsed_min:.1f}m / {total_min:.1f}m"
            )

        # Early break for short test runs
        if args.max_iterations and iteration >= args.max_iterations:
            break

    # Save only the best result from Rank 0
    if rank == 0:
        if best_model_state is not None:
            model.load_state_dict(best_model_state)
            print(f"\nRestored best checkpoint from Iteration {best_iteration} (Reward: {best_reward:.2f})")
        else:
            best_reward = mean_ep_rew if len(ep_returns_queue) > 0 else rew_buf.mean().item()

        save_root = os.path.dirname(os.path.abspath(__file__))
        dur_val = int(args.duration) if float(args.duration).is_integer() else args.duration
        rew_val = int(round(best_reward))

        folder_name = f"movement_lvl1_{dur_val}_{rew_val}"
        target_dir = os.path.join(save_root, "models", folder_name)
        os.makedirs(target_dir, exist_ok=True)

        onnx_filename = f"{folder_name}.onnx"
        onnx_filepath = os.path.join(target_dir, onnx_filename)
        pt_filename = f"{folder_name}.pt"
        pt_filepath = os.path.join(target_dir, pt_filename)

        torch.save(model.state_dict(), pt_filepath)
        print(f"Saved best PyTorch model weights to: {pt_filepath}")

        # Export ONNX model for best checkpoint only
        export_to_onnx(model, onnx_filepath)
        print(f"Exported best ONNX model to: {onnx_filepath}")
        print(f"Output folder: {target_dir}")
        print("=== Training session finished successfully ===")

    if is_multi_gpu:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description="Glandiators AI Movement Model Level 1 Training")
    parser.add_argument("duration_pos", nargs="?", type=float, default=None, help="Training duration in minutes (positional)")
    parser.add_argument("--movement", type=int, default=1, help="Movement model level (default: 1)")
    parser.add_argument("--duration", type=float, default=10.0, help="Training duration in minutes (default: 10)")
    parser.add_argument("--num_envs", type=int, default=64, help="Number of parallel environments per GPU (default: 64)")
    parser.add_argument("--n_steps", type=int, default=128, help="Rollout steps per iteration (default: 128)")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate (default: 3e-4)")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor (default: 0.99)")
    parser.add_argument("--gae_lambda", type=float, default=0.95, help="GAE lambda (default: 0.95)")
    parser.add_argument("--ppo_epochs", type=int, default=4, help="PPO update epochs (default: 4)")
    parser.add_argument("--mini_batch_size", type=int, default=1024, help="Mini-batch size (default: 1024)")
    parser.add_argument("--clip_coef", type=float, default=0.2, help="PPO clipping coefficient (default: 0.2)")
    parser.add_argument("--vf_coef", type=float, default=0.5, help="Value function loss coefficient (default: 0.5)")
    parser.add_argument("--ent_coef", type=float, default=0.01, help="Entropy bonus coefficient (default: 0.01)")
    parser.add_argument("--max_grad_norm", type=float, default=0.5, help="Max gradient norm (default: 0.5)")
    parser.add_argument("--log_interval", "--log-interval", type=int, default=1, help="Log interval in iterations (default: 1)")
    parser.add_argument("--max_iterations", "--max-iterations", type=int, default=None, help="Optional max iterations cutoff")
    parser.add_argument("--single_gpu", "--single-gpu", action="store_true", help="Force single-GPU mode even if 2 GPUs detected")
    args = parser.parse_args()

    if args.duration_pos is not None:
        args.duration = args.duration_pos

    gpu_count = torch.cuda.device_count()
    if gpu_count >= 2 and not args.single_gpu:
        world_size = 2
        print(f"Dual-GPU setup detected ({gpu_count} GPUs). Spawning {world_size} distributed training workers...")
        mp.spawn(
            train_worker,
            args=(world_size, args),
            nprocs=world_size,
            join=True
        )
    else:
        print(f"Running single-worker mode (GPUs detected: {gpu_count})...")
        train_worker(rank=0, world_size=1, args=args)

if __name__ == "__main__":
    main()
