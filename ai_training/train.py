#!/usr/bin/env python3
import os
import sys
import time
import argparse
import glob
import re
import math
import copy
import socket
import shutil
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

def find_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('', 0))
        return s.getsockname()[1]

def find_latest_checkpoint(models_dir=None, level=1):
    if models_dir is None:
        save_root = os.path.dirname(os.path.abspath(__file__))
        models_dir = os.path.join(save_root, "models")
    if not os.path.isdir(models_dir):
        return None

    pattern = os.path.join(models_dir, f"movement_lvl{level}_*")
    candidates = []
    for d in glob.glob(pattern):
        if os.path.isdir(d):
            pt_files = glob.glob(os.path.join(d, "*.pt"))
            for pt in pt_files:
                try:
                    mtime = os.path.getmtime(pt)
                    folder_name = os.path.basename(d)
                    m = re.match(rf"movement_lvl{level}_(\d+)_(-?\d+)", folder_name)
                    dur = int(m.group(1)) if m else None
                    rew = int(m.group(2)) if m else None
                    candidates.append({
                        "mtime": mtime,
                        "pt_path": pt,
                        "dir": d,
                        "name": folder_name,
                        "duration": dur,
                        "reward": rew,
                        "level": level
                    })
                except OSError:
                    pass
    if not candidates:
        return None
    # Sort candidates by duration (cumulative curriculum progress), tie-breaker newest modification time (mtime)
    candidates.sort(key=lambda x: (
        x["duration"] if x["duration"] is not None else 0,
        x["mtime"]
    ), reverse=True)
    return candidates[0]

def train_worker(rank, world_size, args, port=None):
    is_multi_gpu = world_size > 1
    if is_multi_gpu:
        os.environ['MASTER_ADDR'] = '127.0.0.1'
        os.environ['MASTER_PORT'] = str(port or '29500')
        dist.init_process_group(
            backend='nccl',
            rank=rank,
            world_size=world_size
        )
        torch.cuda.set_device(rank)
        device = f'cuda:{rank}'
    else:
        device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

    stage = getattr(args, 'stage', 1)
    torque_mult = getattr(args, 'torque_mult', None)

    # In chunked mode: calculate Strong-to-Weak curriculum torque multiplier if stage 1 and not manually overridden
    if stage == 1 and torque_mult is None and getattr(args, 'chunk_info', None) is not None:
        c = args.chunk_info
        start_torque = 2.0
        min_torque = 1.0
        chunk_ratio = (c['chunk_idx'] - 1) / max(1, c['total_chunks'] - 1)
        torque_mult = start_torque - (start_torque - min_torque) * chunk_ratio

    env = VectorFighterEnv(
        num_envs=args.num_envs,
        xml_path='fighter.xml',
        device=device,
        max_episode_steps=360,
        movement_level=args.movement,
        stage=stage,
        torque_multiplier=torque_mult
    )

    model = ActorCritic(obs_dim=env.obs_dim, act_dim=env.act_dim).to(device)

    # Resume from latest level checkpoint if available
    resumed_info = None
    if not getattr(args, 'no_resume', False):
        latest = find_latest_checkpoint(level=args.movement)
        if latest is not None:
            try:
                state_dict = torch.load(latest['pt_path'], map_location=device)
                model.load_state_dict(state_dict)
                resumed_info = latest
            except Exception as e:
                if rank == 0:
                    print(f"[Warning] Failed to load checkpoint {latest['pt_path']}: {e}")

    # Broadcast initial parameters from rank 0 to all workers
    if is_multi_gpu:
        for p in model.parameters():
            dist.broadcast(p.data, src=0)

    if rank == 0:
        print("\n" + "=" * 70)
        print(f"=== Starting AI Movement Model Level {args.movement} Training ===")
        print(f"GPUs active: {world_size} ({[torch.cuda.get_device_name(i) for i in range(world_size)]})")
        print(f"Envs per GPU: {args.num_envs} (Total parallel envs: {args.num_envs * world_size})")
        print(f"Target duration: {args.duration:.1f} minutes")
        stage_name = "Stage 1 (Discovery)" if stage == 1 else "Stage 2 (Regularization)"
        print(f"Curriculum Stage: {stage} [{stage_name}]")
        print(f"Torque Multiplier: {env.torque_multiplier:.2f}x (Actuator limits scaled)")
        if resumed_info is not None:
            m_name = resumed_info['name']
            m_rew = resumed_info.get('reward', 'N/A')
            m_dur = resumed_info.get('duration', 'N/A')
            print(f"[Level {args.movement}] Resuming from latest model: {m_name}")
            print(f"          Checkpoint: {resumed_info['pt_path']}")
            print(f"          Previous Reward: {m_rew} | Previous Duration: {m_dur}m")
        else:
            print(f"[Level {args.movement}] No previous model found. Initializing new model.")

        if getattr(args, 'chunk_info', None) is not None:
            c = args.chunk_info
            print(f"[Chunk]   Executing Chunk {c['chunk_idx']}/{c['total_chunks']} ({c['chunk_duration']:.1f}m) -> Cumulative: {c['cumulative_min']:.1f}m / {c['total_duration']:.1f}m")
        print("=" * 70 + "\n")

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

    # Reward tracking and preservation baseline
    chunk_info = getattr(args, 'chunk_info', None)
    if chunk_info is not None:
        # Reset baseline on every chunk_idx change / torque_mult decrease
        # so comparison only happens within the current torque level
        baseline_reward = None
        best_reward = -float('inf')
    else:
        baseline_reward = float(resumed_info['reward']) if (resumed_info and resumed_info.get('reward') is not None) else None
        best_reward = baseline_reward if baseline_reward is not None else -float('inf')

    chunk_peak_reward = -float('inf')
    best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()} if rank == 0 else None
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
        if current_metric > chunk_peak_reward:
            chunk_peak_reward = current_metric

        is_best = False
        can_evaluate_best = True
        if baseline_reward is not None and len(ep_returns_queue) < min(5, args.num_envs):
            can_evaluate_best = False

        if can_evaluate_best and current_metric > best_reward:
            best_reward = current_metric
            best_iteration = iteration
            is_best = True
            if rank == 0:
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        star = " *" if is_best else "  "
        if rank == 0 and (iteration % args.log_interval == 0 or elapsed >= max_duration_sec):
            log_line = f"\rIter {iteration:4d} | EpRew: {mean_ep_rew:7.2f}{star} | Time: {elapsed_min:.1f}m / {total_min:.1f}m   "
            if is_best:
                sys.stdout.write(f"{log_line}\n")
            else:
                sys.stdout.write(log_line)
            sys.stdout.flush()

        # Early break for short test runs
        if args.max_iterations and iteration >= args.max_iterations:
            break

    if rank == 0:
        sys.stdout.write("\n")
        sys.stdout.flush()

    # Save checkpoint (from Rank 0)
    if rank == 0:
        save_root = os.path.dirname(os.path.abspath(__file__))
        chunk_info = getattr(args, 'chunk_info', None)
        if chunk_info is not None:
            dur_val = int(round(chunk_info['cumulative_min']))
        else:
            dur_val = int(round(args.duration))

        # Check if this run/chunk improved upon the previous best
        if chunk_info is not None:
            # During torque curriculum: the best model from the current chunk is ALWAYS saved
            # and passed as the starting point to the next chunk
            improved = (best_model_state is not None)
        else:
            improved = (best_model_state is not None)
            if baseline_reward is not None:
                prev_rew_int = int(round(baseline_reward))
                new_rew_int = int(round(best_reward))
                if new_rew_int <= prev_rew_int:
                    improved = False

        if improved:
            if best_model_state is not None:
                model.load_state_dict(best_model_state)
            rew_val = int(round(best_reward)) if best_reward != -float('inf') else 0

            folder_name = f"movement_lvl{args.movement}_{dur_val}_{rew_val}"
            target_dir = os.path.join(save_root, "models", folder_name)
            os.makedirs(target_dir, exist_ok=True)

            onnx_filename = f"{folder_name}.onnx"
            onnx_filepath = os.path.join(target_dir, onnx_filename)
            pt_filename = f"{folder_name}.pt"
            pt_filepath = os.path.join(target_dir, pt_filename)

            torch.save(model.state_dict(), pt_filepath)
            print("\n" + "=" * 70)
            if chunk_info is not None:
                print(f"[Saved Chunk Checkpoint] Chunk {chunk_info['chunk_idx']}/{chunk_info['total_chunks']} (Torque: {torque_mult:.2f}x) peak reward: {best_reward:.2f}")
            else:
                print(f"[New Best Checkpoint] Iteration {best_iteration} achieved reward {best_reward:.2f}")
                if baseline_reward is not None:
                    print(f"[New Best Checkpoint] Improved over baseline: {baseline_reward:.2f} -> {best_reward:.2f} (+{best_reward - baseline_reward:.2f})")
            print(f"[Saved Checkpoint] Saved PyTorch weights: {pt_filepath}")

            # Export ONNX model
            export_to_onnx(model, onnx_filepath)
            print(f"[Saved Checkpoint] Exported ONNX model: {onnx_filepath}")
            print(f"[Saved Checkpoint] Saved to directory: {target_dir}")
            print("=" * 70)
        else:
            print("\n" + "=" * 70)
            if resumed_info is not None:
                print(f"[Preserve Best Checkpoint] Chunk peak reward ({chunk_peak_reward:.2f}) did not exceed previous best ({baseline_reward:.2f}).")
                print(f"[Preserve Best Checkpoint] Preserving existing best model: {resumed_info['name']}")
                print(f"[Preserve Best Checkpoint] No inferior model written to disk. Regression prevented.")
            else:
                # Fresh run without previous model, but no improvement over -inf
                if best_model_state is not None:
                    model.load_state_dict(best_model_state)
                rew_val = int(round(best_reward if best_reward != -float('inf') else 0))
                folder_name = f"movement_lvl{args.movement}_{dur_val}_{rew_val}"
                target_dir = os.path.join(save_root, "models", folder_name)
                os.makedirs(target_dir, exist_ok=True)
                onnx_filepath = os.path.join(target_dir, f"{folder_name}.onnx")
                pt_filepath = os.path.join(target_dir, f"{folder_name}.pt")
                torch.save(model.state_dict(), pt_filepath)
                export_to_onnx(model, onnx_filepath)
                print(f"[Initial Model] Saved initial baseline model to: {target_dir}")
            print("=" * 70)

    if is_multi_gpu:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description="Glandiators AI Movement Model Level 1 Training")
    parser.add_argument("duration_pos", nargs="?", type=float, default=None, help="Training duration in minutes (positional)")
    parser.add_argument("chunk_pos", nargs="?", type=float, default=None, help="Chunk duration in minutes (positional)")
    parser.add_argument("--movement", type=int, default=1, help="Movement model level (default: 1)")
    parser.add_argument("--duration", type=float, default=10.0, help="Training duration in minutes (default: 10)")
    parser.add_argument("--chunk", type=float, default=None, help="Chunk duration in minutes (default: None)")
    parser.add_argument("--no_resume", "--no-resume", action="store_true", help="Start fresh without loading latest model")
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
    parser.add_argument("--stage", type=int, choices=[1, 2], default=1, help="Curriculum stage: 1 (Discovery with elevated torque) or 2 (Regularization & tracking)")
    parser.add_argument("--torque_mult", "--torque-mult", type=float, default=None, help="Actuator torque multiplier (default: 2.0 for stage 1, 1.0 for stage 2)")
    args = parser.parse_args()

    if args.duration_pos is not None:
        args.duration = args.duration_pos
    if args.chunk_pos is not None:
        args.chunk = args.chunk_pos

    total_duration = args.duration
    chunk_size = args.chunk
    gpu_count = torch.cuda.device_count()
    world_size = 2 if (gpu_count >= 2 and not args.single_gpu) else 1

    # Stage 1 fresh start: delete existing models before re-running Stage 1 so it starts fresh without hacked baseline
    if args.stage == 1:
        models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
        if os.path.exists(models_dir):
            for entry in os.scandir(models_dir):
                if entry.name.startswith(f"movement_lvl{args.movement}_") or entry.name.startswith("movement_lvl1_"):
                    print(f"[Stage 1 Fresh Start] Deleting existing model: {entry.path}")
                    if entry.is_dir():
                        shutil.rmtree(entry.path, ignore_errors=True)
                    else:
                        try:
                            os.remove(entry.path)
                        except OSError:
                            pass

    # Chunked training mode: split total duration into chunks
    if chunk_size is not None and chunk_size > 0 and chunk_size < total_duration:
        num_chunks = int(math.ceil(total_duration / chunk_size))
        print("\n" + "=" * 70)
        print(f" [Chunked Training Mode]")
        print(f" Total Duration : {total_duration:.1f} minutes")
        print(f" Chunk Duration : {chunk_size:.1f} minutes")
        print(f" Planned Chunks : {num_chunks}")
        print("=" * 70 + "\n")

        for c_idx in range(1, num_chunks + 1):
            c_dur = min(chunk_size, total_duration - (c_idx - 1) * chunk_size)
            c_cum = min(total_duration, c_idx * chunk_size)

            chunk_args = copy.deepcopy(args)
            chunk_args.duration = c_dur
            chunk_args.chunk_info = {
                "chunk_idx": c_idx,
                "total_chunks": num_chunks,
                "chunk_duration": c_dur,
                "cumulative_min": c_cum,
                "total_duration": total_duration
            }

            port = find_free_port() if world_size > 1 else None

            if world_size > 1:
                mp.spawn(
                    train_worker,
                    args=(world_size, chunk_args, port),
                    nprocs=world_size,
                    join=True
                )
            else:
                train_worker(rank=0, world_size=1, args=chunk_args, port=port)

            print(f"\n>>> Chunk {c_idx}/{num_chunks} completed. Ready for next chunk.\n")
    else:
        # Straight single-chunk run
        port = find_free_port() if world_size > 1 else None
        if world_size > 1:
            print(f"Dual-GPU setup detected ({gpu_count} GPUs). Spawning {world_size} distributed training workers...")
            mp.spawn(
                train_worker,
                args=(world_size, args, port),
                nprocs=world_size,
                join=True
            )
        else:
            print(f"Running single-worker mode (GPUs detected: {gpu_count})...")
            train_worker(rank=0, world_size=1, args=args, port=port)

if __name__ == "__main__":
    main()
