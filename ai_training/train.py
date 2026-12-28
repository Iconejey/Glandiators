import os
import sys
import time
import argparse
from datetime import datetime
import torch
import torch.nn as nn
import torch.optim as optim
import onnxruntime as ort
import numpy as np

from ai_training.env import RagdollLevel1Env
from ai_training.model import ActorCritic, export_to_onnx

class MultiGPUParallelEnv:
    """
    Parallel environment wrapper that distributes rollout environments evenly across
    all available CUDA GPUs.
    """
    def __init__(self, num_envs=8192, devices=['cuda:0', 'cuda:1']):
        self.devices = [torch.device(d) for d in devices]
        self.num_gpus = len(self.devices)
        self.num_envs = num_envs
        self.num_envs_per_gpu = num_envs // self.num_gpus

        print(f"Initializing {num_envs} parallel environments across {self.num_gpus} GPU(s)...")
        self.envs = []
        for idx, dev in enumerate(self.devices):
            gpu_envs = self.num_envs_per_gpu + (self.num_envs % self.num_gpus if idx == 0 else 0)
            print(f" -> GPU {idx} ({dev}): {gpu_envs} environments")
            self.envs.append(RagdollLevel1Env(num_envs=gpu_envs, device=dev))

        self.obs_dim = self.envs[0].obs_dim
        self.act_dim = self.envs[0].act_dim
        self.primary_device = self.devices[0]

    def reset(self):
        obss = [env.reset() for env in self.envs]
        return torch.cat([obs.to(self.primary_device) for obs in obss], dim=0)

    def step(self, actions):
        # Split action tensor across GPUs
        chunks = []
        start_idx = 0
        for env in self.envs:
            end_idx = start_idx + env.num_envs
            chunks.append(actions[start_idx:end_idx])
            start_idx = end_idx

        obss, rews, dones = [], [], []
        for i, env in enumerate(self.envs):
            act_i = chunks[i].to(self.devices[i])
            o, r, d = env.step(act_i)
            obss.append(o.to(self.primary_device))
            rews.append(r.to(self.primary_device))
            dones.append(d.to(self.primary_device))

        return torch.cat(obss, dim=0), torch.cat(rews, dim=0), torch.cat(dones, dim=0)


def parse_args():
    parser = argparse.ArgumentParser(description="Train Level 1 Standing Model for Glandiators.")
    parser.add_argument("minutes_pos", type=float, nargs="?", default=None,
                        help="Duration of training in minutes (positional argument)")
    parser.add_argument("--minutes", "-m", type=float, default=1.0,
                        help="Duration of training in minutes (flag argument, default: 1.0)")
    parser.add_argument("--envs", type=int, default=8192,
                        help="Number of total parallel environments across GPUs")
    parser.add_argument("--gpus", type=str, default="all",
                        help="GPUs to use, e.g., 'all', '0', '1', or '0,1'")
    parser.add_argument("--lr", type=float, default=3e-4,
                        help="Learning rate")
    args = parser.parse_args()

    if args.minutes_pos is not None:
        args.minutes = args.minutes_pos

    return args

def compute_gae(rewards, dones, values, next_value, gamma=0.99, gae_lambda=0.95):
    """
    Computes Generalized Advantage Estimation (GAE) across rollout.
    """
    num_steps = len(rewards)
    advantages = torch.zeros_like(rewards)
    last_gae_lam = 0.0

    for t in reversed(range(num_steps)):
        if t == num_steps - 1:
            next_non_terminal = 1.0 - dones[t].float()
            next_values = next_value
        else:
            next_non_terminal = 1.0 - dones[t].float()
            next_values = values[t + 1]

        delta = rewards[t] + gamma * next_values * next_non_terminal - values[t]
        last_gae_lam = delta + gamma * gae_lambda * next_non_terminal * last_gae_lam
        advantages[t] = last_gae_lam

    returns = advantages + values
    return advantages, returns

def get_target_devices(gpus_arg):
    if not torch.cuda.is_available():
        return ['cpu']

    gpu_count = torch.cuda.device_count()
    if gpus_arg == 'all':
        return [f'cuda:{i}' for i in range(gpu_count)]
    else:
        ids = [int(x.strip()) for x in gpus_arg.split(',') if x.strip().isdigit()]
        valid_ids = [i for i in ids if 0 <= i < gpu_count]
        if not valid_ids:
            valid_ids = [0]
        return [f'cuda:{i}' for i in valid_ids]

def train():
    args = parse_args()
    duration_minutes = args.minutes
    duration_seconds = duration_minutes * 60.0

    devices = get_target_devices(args.gpus)
    primary_device_str = devices[0]
    primary_device = torch.device(primary_device_str)

    print("==================================================")
    print(f"Starting Level 1 Model Training")
    print(f"Target Duration : {duration_minutes} minute(s) ({duration_seconds:.1f} seconds)")
    print(f"Target GPUs     : {devices}")
    for dev_str in devices:
        if 'cuda' in dev_str:
            idx = int(dev_str.split(':')[1])
            print(f" -> GPU {idx}        : {torch.cuda.get_device_name(idx)}")
    print(f"Total Envs      : {args.envs}")
    print("==================================================")

    # Initialize environment across GPUs
    env = MultiGPUParallelEnv(num_envs=args.envs, devices=devices)

    model = ActorCritic(obs_dim=env.obs_dim, act_dim=env.act_dim, hidden_dim=256).to(primary_device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)

    num_steps = 64 # Rollout steps per update
    ppo_epochs = 4
    mini_batch_size = 32768
    clip_coef = 0.2
    ent_coef = 0.01
    vf_coef = 0.5
    max_grad_norm = 0.5

    obs = env.reset()

    start_time = time.time()
    total_timesteps = 0
    iteration = 0

    print("\nStarting PPO training loop...")

    while True:
        elapsed = time.time() - start_time
        if elapsed >= duration_seconds:
            print(f"\nTraining duration of {duration_minutes} minute(s) reached ({elapsed:.2f}s). Stopping.")
            break

        iteration += 1
        iter_start = time.time()

        # Storage buffers on primary GPU
        num_envs = env.num_envs
        obs_buffer = torch.zeros((num_steps, num_envs, env.obs_dim), device=primary_device)
        actions_buffer = torch.zeros((num_steps, num_envs, env.act_dim), device=primary_device)
        logprobs_buffer = torch.zeros((num_steps, num_envs), device=primary_device)
        rewards_buffer = torch.zeros((num_steps, num_envs), device=primary_device)
        dones_buffer = torch.zeros((num_steps, num_envs), device=primary_device, dtype=torch.bool)
        values_buffer = torch.zeros((num_steps, num_envs), device=primary_device)

        # Rollout Collection
        for step in range(num_steps):
            obs_buffer[step] = obs
            with torch.no_grad():
                action, logprob, _, value = model.get_action_and_value(obs)

            actions_buffer[step] = action
            logprobs_buffer[step] = logprob
            values_buffer[step] = value

            obs, reward, done = env.step(action)
            rewards_buffer[step] = reward
            dones_buffer[step] = done
            total_timesteps += num_envs

        # Compute next value for GAE
        with torch.no_grad():
            _, _, _, next_value = model.get_action_and_value(obs)

        # GAE Advantage Computation
        advantages, returns = compute_gae(rewards_buffer, dones_buffer, values_buffer, next_value)

        # Flatten buffers for mini-batch PPO update
        b_obs = obs_buffer.reshape(-1, env.obs_dim)
        b_actions = actions_buffer.reshape(-1, env.act_dim)
        b_logprobs = logprobs_buffer.reshape(-1)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values_buffer.reshape(-1)

        # Normalize advantages
        b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)

        # PPO Update Loop
        dataset_size = b_obs.shape[0]
        inds = np.arange(dataset_size)
        pg_losses, v_losses, entropy_losses = [], [], []

        model.train()
        for epoch in range(ppo_epochs):
            np.random.shuffle(inds)
            for start_idx in range(0, dataset_size, mini_batch_size):
                end_idx = start_idx + mini_batch_size
                m_inds = inds[start_idx:end_idx]

                mb_obs = b_obs[m_inds]
                mb_actions = b_actions[m_inds]
                mb_logprobs = b_logprobs[m_inds]
                mb_advantages = b_advantages[m_inds]
                mb_returns = b_returns[m_inds]
                mb_values = b_values[m_inds]

                _, newlogprob, entropy, newvalue = model.get_action_and_value(mb_obs, mb_actions)

                logratio = newlogprob - mb_logprobs
                ratio = torch.exp(logratio)

                # Policy Loss
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value Loss
                v_loss_unclipped = (newvalue - mb_returns) ** 2
                v_clipped = mb_values + torch.clamp(newvalue - mb_values, -clip_coef, clip_coef)
                v_loss_clipped = (v_clipped - mb_returns) ** 2
                v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()

                entropy_loss = entropy.mean()

                loss = pg_loss - ent_coef * entropy_loss + vf_coef * v_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()

                pg_losses.append(pg_loss.item())
                v_losses.append(v_loss.item())
                entropy_losses.append(entropy_loss.item())

        iter_end = time.time()
        fps = (num_steps * num_envs) / (iter_end - iter_start)
        mean_reward = rewards_buffer.mean().item()
        mean_pg_loss = np.mean(pg_losses)
        mean_v_loss = np.mean(v_losses)

        print(f"Iter {iteration:03d} | Elapsed: {elapsed:5.1f}s / {duration_seconds:5.1f}s | "
              f"FPS: {fps:,.0f} | Rew: {mean_reward:6.2f} | Policy Loss: {mean_pg_loss:7.4f} | Val Loss: {mean_v_loss:7.4f}")

    total_elapsed = time.time() - start_time
    print("==================================================")
    print(f"Training Complete! Total Time: {total_elapsed:.2f}s | Total Timesteps: {total_timesteps:,}")

    # Format output ONNX filename with level1, date, time, duration
    now = datetime.now()
    timestamp_date = now.strftime("%Y%m%d")
    timestamp_time = now.strftime("%H%M%S")
    duration_str = f"{duration_minutes:g}m"

    onnx_filename = f"level1_{timestamp_date}_{timestamp_time}_{duration_str}.onnx"
    onnx_filepath = os.path.join(os.path.dirname(__file__), onnx_filename)

    print(f"\nExporting trained model to ONNX: {onnx_filepath}")
    export_to_onnx(model, onnx_filepath)

    # Validate exported ONNX model with ONNX Runtime
    print("Validating ONNX model with ONNX Runtime...")
    ort_session = ort.InferenceSession(onnx_filepath)
    dummy_obs = np.random.randn(1, env.obs_dim).astype(np.float32)
    ort_inputs = {ort_session.get_inputs()[0].name: dummy_obs}
    ort_outputs = ort_session.run(None, ort_inputs)

    print(f"ONNX Model Output Shape: {ort_outputs[0].shape}")
    print("ONNX Model Validation Successful!")
    print(f"Final Trained Model Saved to: {onnx_filepath}")
    print("==================================================")

if __name__ == "__main__":
    train()
