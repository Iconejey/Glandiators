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

def parse_args():
    parser = argparse.ArgumentParser(description="Train Level 1 Standing Model for Glandiators.")
    parser.add_argument("minutes_pos", type=float, nargs="?", default=None,
                        help="Duration of training in minutes (positional argument)")
    parser.add_argument("--minutes", "-m", type=float, default=1.0,
                        help="Duration of training in minutes (flag argument, default: 1.0)")
    parser.add_argument("--envs", type=int, default=4096,
                        help="Number of parallel GPU environments")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device to train on (e.g. cuda, cuda:0, cuda:1)")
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

def train():
    args = parse_args()
    duration_minutes = args.minutes
    duration_seconds = duration_minutes * 60.0

    device_str = args.device if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)

    print("==================================================")
    print(f"Starting Level 1 Model Training")
    print(f"Target Duration : {duration_minutes} minute(s) ({duration_seconds:.1f} seconds)")
    print(f"Device          : {device_str}")
    if torch.cuda.is_available():
        print(f"GPU Name        : {torch.cuda.get_device_name(0)}")
    print(f"Parallel Envs   : {args.envs}")
    print("==================================================")

    # Initialize environment and model
    num_envs = args.envs
    env = RagdollLevel1Env(num_envs=num_envs, device=device_str)

    model = ActorCritic(obs_dim=env.obs_dim, act_dim=env.act_dim, hidden_dim=256).to(device)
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

        # Storage buffers
        obs_buffer = torch.zeros((num_steps, num_envs, env.obs_dim), device=device)
        actions_buffer = torch.zeros((num_steps, num_envs, env.act_dim), device=device)
        logprobs_buffer = torch.zeros((num_steps, num_envs), device=device)
        rewards_buffer = torch.zeros((num_steps, num_envs), device=device)
        dones_buffer = torch.zeros((num_steps, num_envs), device=device, dtype=torch.bool)
        values_buffer = torch.zeros((num_steps, num_envs), device=device)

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
