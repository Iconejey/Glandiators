import os
import sys
import glob
import time
import argparse
import warnings
from datetime import datetime
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import onnxruntime as ort
import numpy as np

# Suppress non-critical PyTorch warning messages
warnings.filterwarnings("ignore")

from ai_training.env import RagdollLevel1Env
from ai_training.model import ActorCritic, export_to_onnx, load_from_onnx

def find_latest_onnx(dir_path):
    """Finds the most recently modified level1_*.onnx model file."""
    pattern = os.path.join(dir_path, "level1_*.onnx")
    files = glob.glob(pattern)
    if not files:
        return None
    files.sort(key=lambda x: os.path.getmtime(x), reverse=True)
    return files[0]

class DistributedMultiGPUManager:
    """
    True Multi-GPU Manager that replicates environments and neural network models across
    all GPUs. Runs rollouts, forward passes, backward passes, and PPO mini-batches
    completely in parallel on each GPU with zero inter-GPU rollout transfer overhead.
    """
    def __init__(self, num_envs=32768, devices=['cuda:0', 'cuda:1'], lr=2e-4, resume_path=None):
        self.devices = [torch.device(d) for d in devices]
        self.num_gpus = len(self.devices)
        self.num_envs = num_envs
        self.num_envs_per_gpu = num_envs // self.num_gpus

        print(f"Initializing {num_envs:,} parallel environments across {self.num_gpus} GPU(s)...")
        self.envs = []
        self.models = []
        self.optimizers = []

        # Create master template model to initialize identical starting weights
        template_env = RagdollLevel1Env(num_envs=1, device='cpu')
        self.obs_dim = template_env.obs_dim
        self.act_dim = template_env.act_dim
        master_model = ActorCritic(obs_dim=self.obs_dim, act_dim=self.act_dim, hidden_dim=256)

        if resume_path and os.path.isfile(resume_path):
            print(f"Loading weights from prior checkpoint: {resume_path}")
            load_from_onnx(master_model, resume_path)
        else:
            print("No prior checkpoint loaded. Initializing fresh model weights.")

        for idx, dev in enumerate(self.devices):
            gpu_envs = self.num_envs_per_gpu + (self.num_envs % self.num_gpus if idx == 0 else 0)
            print(f" -> GPU {idx} ({dev}): {gpu_envs:,} environments & dedicated Neural Network Model")
            env_inst = RagdollLevel1Env(num_envs=gpu_envs, device=dev)
            self.envs.append(env_inst)

            model_inst = ActorCritic(obs_dim=self.obs_dim, act_dim=self.act_dim, hidden_dim=256).to(dev)
            model_inst.load_state_dict(master_model.state_dict())
            self.models.append(model_inst)

            opt_inst = optim.Adam(model_inst.parameters(), lr=lr, eps=1e-5)
            self.optimizers.append(opt_inst)

    def reset(self):
        return [env.reset() for env in self.envs]

    def sync_gradients_and_step(self, max_grad_norm=0.5):
        """
        Synchronizes gradients across all GPUs by averaging them, clips gradients,
        and executes optimizer steps in parallel across all GPUs.
        """
        if self.num_gpus > 1:
            # Aggregate gradients to primary device (cuda:0)
            primary_dev = self.devices[0]
            for p_idx, p_primary in enumerate(self.models[0].parameters()):
                if p_primary.grad is None:
                    continue
                grad_sum = p_primary.grad.clone()
                for g_idx in range(1, self.num_gpus):
                    p_other = list(self.models[g_idx].parameters())[p_idx]
                    if p_other.grad is not None:
                        grad_sum += p_other.grad.to(primary_dev)

                avg_grad = grad_sum / self.num_gpus
                p_primary.grad.copy_(avg_grad)

                for g_idx in range(1, self.num_gpus):
                    p_other = list(self.models[g_idx].parameters())[p_idx]
                    if p_other.grad is not None:
                        p_other.grad.copy_(avg_grad.to(self.devices[g_idx]))

        for idx in range(self.num_gpus):
            nn.utils.clip_grad_norm_(self.models[idx].parameters(), max_grad_norm)
            self.optimizers[idx].step()


def parse_args():
    parser = argparse.ArgumentParser(description="Train Level 1 Standing Model for Glandiators.")
    parser.add_argument("minutes_pos", type=float, nargs="?", default=None,
                        help="Duration of training in minutes (positional argument)")
    parser.add_argument("--minutes", "-m", type=float, default=1.0,
                        help="Duration of training in minutes (flag argument, default: 1.0)")
    parser.add_argument("--envs", type=int, default=32768,
                        help="Number of total parallel environments across GPUs (default: 32,768)")
    parser.add_argument("--gpus", type=str, default="all",
                        help="GPUs to use, e.g., 'all', '0', '1', or '0,1'")
    parser.add_argument("--lr", type=float, default=2e-4,
                        help="Learning rate (default: 2e-4)")
    parser.add_argument("--resume", type=str, default="latest",
                        help="Path to an ONNX file to resume from, or 'latest' to auto-detect newest (default: 'latest')")
    parser.add_argument("--fresh", action="store_true",
                        help="Force training from scratch without resuming from any prior checkpoint")
    args = parser.parse_args()

    if args.minutes_pos is not None:
        args.minutes = args.minutes_pos

    return args

def compute_gae(rewards, dones, values, next_value, gamma=0.99, gae_lambda=0.95):
    """
    Computes Generalized Advantage Estimation (GAE) across rollout on local GPU.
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

    # Determine checkpoint resume file
    resume_path = None
    if not args.fresh:
        if args.resume.lower() in ['latest', 'auto', 'true']:
            resume_path = find_latest_onnx(os.path.dirname(__file__))
            if resume_path:
                print(f"Auto-detected latest model checkpoint: {os.path.basename(resume_path)}")
        elif args.resume.lower() != 'none':
            if os.path.isfile(args.resume):
                resume_path = args.resume
            else:
                print(f"Warning: Specified checkpoint '{args.resume}' not found. Starting fresh.")

    print("==================================================")
    print(f"Starting Level 1 Distributed Multi-GPU Training")
    print(f"Target Duration : {duration_minutes} minute(s) ({duration_seconds:.1f} seconds)")
    print(f"Target GPUs     : {devices}")
    for dev_str in devices:
        if 'cuda' in dev_str:
            idx = int(dev_str.split(':')[1])
            print(f" -> GPU {idx}        : {torch.cuda.get_device_name(idx)}")
    print(f"Total Envs      : {args.envs:,}")
    if resume_path:
        print(f"Resume Model    : {os.path.basename(resume_path)}")
    else:
        print(f"Resume Model    : None (Fresh Start)")
    print("==================================================")

    # Initialize Distributed Multi-GPU Manager
    manager = DistributedMultiGPUManager(num_envs=args.envs, devices=devices, lr=args.lr, resume_path=resume_path)

    initial_lr = args.lr
    min_lr = initial_lr * 0.10 # Learning rate decays down to 10% of initial

    num_steps = 64 # Rollout steps per update
    ppo_epochs = 4
    mini_batch_size = 32768 # per GPU mini-batch
    clip_coef = 0.2
    ent_coef = 0.01
    vf_coef = 0.5
    max_grad_norm = 0.5

    obss = manager.reset()

    start_time = time.time()
    total_timesteps = 0
    iteration = 0

    # Best model tracking based on exponential moving average reward
    best_weights = None
    best_smoothed_reward = -float('inf')
    smoothed_reward = None
    alpha = 0.20 # Smoothing factor for rolling reward window

    print("\nStarting Parallel PPO training loop...")

    while True:
        elapsed = time.time() - start_time
        if elapsed >= duration_seconds:
            elapsed_m = elapsed / 60.0
            print(f"\nTraining duration of {duration_minutes:g} minute(s) reached ({elapsed_m:.1f}m). Stopping.")
            break

        # Linear learning rate decay over the training duration
        progress = min(1.0, elapsed / max(1.0, duration_seconds))
        current_lr = max(min_lr, initial_lr * (1.0 - 0.90 * progress))
        for opt in manager.optimizers:
            for param_group in opt.param_groups:
                param_group['lr'] = current_lr

        iteration += 1
        iter_start = time.time()

        # Storage buffers per GPU (100% in local VRAM on each device)
        obs_buffers = []
        actions_buffers = []
        logprobs_buffers = []
        rewards_buffers = []
        dones_buffers = []
        values_buffers = []

        for idx, dev in enumerate(manager.devices):
            n_env = manager.envs[idx].num_envs
            obs_buffers.append(torch.zeros((num_steps, n_env, manager.obs_dim), device=dev))
            actions_buffers.append(torch.zeros((num_steps, n_env, manager.act_dim), device=dev))
            logprobs_buffers.append(torch.zeros((num_steps, n_env), device=dev))
            rewards_buffers.append(torch.zeros((num_steps, n_env), device=dev))
            dones_buffers.append(torch.zeros((num_steps, n_env), device=dev, dtype=torch.bool))
            values_buffers.append(torch.zeros((num_steps, n_env), device=dev))

        # Rollout Collection in Parallel across all GPUs
        for step in range(num_steps):
            actions = []
            for idx, dev in enumerate(manager.devices):
                obs_buffers[idx][step] = obss[idx]
                with torch.no_grad():
                    action, logprob, _, value = manager.models[idx].get_action_and_value(obss[idx])

                actions_buffers[idx][step] = action
                logprobs_buffers[idx][step] = logprob
                values_buffers[idx][step] = value
                actions.append(action)

            # Step all environments in parallel
            for idx, dev in enumerate(manager.devices):
                o, r, d = manager.envs[idx].step(actions[idx])
                obss[idx] = o
                rewards_buffers[idx][step] = r
                dones_buffers[idx][step] = d
                total_timesteps += manager.envs[idx].num_envs

        # GAE Advantage Computation on each GPU locally
        b_obs_list, b_actions_list, b_logprobs_list, b_advantages_list, b_returns_list, b_values_list = [], [], [], [], [], []
        mean_rewards_list = []

        for idx, dev in enumerate(manager.devices):
            with torch.no_grad():
                _, _, _, next_value = manager.models[idx].get_action_and_value(obss[idx])

            advs, rets = compute_gae(rewards_buffers[idx], dones_buffers[idx], values_buffers[idx], next_value)

            b_obs = obs_buffers[idx].reshape(-1, manager.obs_dim)
            b_actions = actions_buffers[idx].reshape(-1, manager.act_dim)
            b_logprobs = logprobs_buffers[idx].reshape(-1)
            b_advantages = advs.reshape(-1)
            b_returns = rets.reshape(-1)
            b_values = values_buffers[idx].reshape(-1)

            # Normalize advantages locally
            b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)

            b_obs_list.append(b_obs)
            b_actions_list.append(b_actions)
            b_logprobs_list.append(b_logprobs)
            b_advantages_list.append(b_advantages)
            b_returns_list.append(b_returns)
            b_values_list.append(b_values)

            mean_rewards_list.append(rewards_buffers[idx].mean().item())

        # Parallel PPO Update Loop with Synchronized Gradients
        dataset_size = b_obs_list[0].shape[0]
        num_batches = (dataset_size + mini_batch_size - 1) // mini_batch_size
        pg_losses, v_losses = [], []

        for m in manager.models:
            m.train()

        for epoch in range(ppo_epochs):
            inds_list = [np.random.permutation(dataset_size) for _ in range(manager.num_gpus)]

            for b in range(num_batches):
                for idx in range(manager.num_gpus):
                    manager.optimizers[idx].zero_grad()

                # Process mini-batches on each GPU in parallel
                for idx in range(manager.num_gpus):
                    m_inds = inds_list[idx][b * mini_batch_size : (b + 1) * mini_batch_size]

                    mb_obs = b_obs_list[idx][m_inds]
                    mb_actions = b_actions_list[idx][m_inds]
                    mb_logprobs = b_logprobs_list[idx][m_inds]
                    mb_advantages = b_advantages_list[idx][m_inds]
                    mb_returns = b_returns_list[idx][m_inds]
                    mb_values = b_values_list[idx][m_inds]

                    _, newlogprob, entropy, newvalue = manager.models[idx].get_action_and_value(mb_obs, mb_actions)

                    logratio = newlogprob - mb_logprobs
                    ratio = torch.exp(logratio)

                    # Policy Loss
                    pg_loss1 = -mb_advantages * ratio
                    pg_loss2 = -mb_advantages * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                    # Smooth L1 Value Loss (Huber loss: robust against scale when undiscounted returns are large)
                    v_loss = F.smooth_l1_loss(newvalue, mb_returns)

                    entropy_loss = entropy.mean()

                    loss = pg_loss - ent_coef * entropy_loss + vf_coef * v_loss
                    loss.backward()

                    if epoch == 0 and b == 0:
                        pg_losses.append(pg_loss.item())
                        v_losses.append(v_loss.item())

                # Synchronize gradients across GPUs & step optimizers
                manager.sync_gradients_and_step(max_grad_norm=max_grad_norm)

        iter_end = time.time()
        fps = (num_steps * manager.num_envs) / (iter_end - iter_start)
        mean_reward = float(np.mean(mean_rewards_list))
        mean_pg_loss = float(np.mean(pg_losses))
        mean_v_loss = float(np.mean(v_losses))

        # Update smoothed reward and track the best weights
        if smoothed_reward is None:
            smoothed_reward = mean_reward
        else:
            smoothed_reward = (1.0 - alpha) * smoothed_reward + alpha * mean_reward

        is_new_best = False
        if smoothed_reward > best_smoothed_reward:
            best_smoothed_reward = smoothed_reward
            # Deepcopy state dict from GPU 0
            best_weights = {k: v.cpu().clone() for k, v in manager.models[0].state_dict().items()}
            is_new_best = True

        elapsed_m = elapsed / 60.0
        duration_m = duration_seconds / 60.0
        best_tag = " *" if is_new_best else ""
        print(f"Iter {iteration:03d} | Elapsed: {elapsed_m:5.1f}m / {duration_m:5.1f}m | "
              f"FPS: {fps:,.0f} | Rew: {mean_reward:6.2f} (Avg: {smoothed_reward:6.2f}) | "
              f"LR: {current_lr:.1e} | Best: {best_smoothed_reward:6.2f}{best_tag}", flush=True)

    total_elapsed = time.time() - start_time
    total_m = total_elapsed / 60.0
    print("==================================================", flush=True)
    print(f"Training Complete! Total Time: {total_m:.1f}m ({total_elapsed:.1f}s) | Total Timesteps: {total_timesteps:,}", flush=True)

    # Restore best checkpoint weights before ONNX export
    if best_weights is not None:
        print(f"Restoring best checkpoint weights (Peak Avg Rew: {best_smoothed_reward:.2f})...", flush=True)
        manager.models[0].load_state_dict({k: v.to(manager.devices[0]) for k, v in best_weights.items()})

    # Format output ONNX filename with level1, date, time, duration
    now = datetime.now()
    timestamp_date = now.strftime("%Y%m%d")
    timestamp_time = now.strftime("%H%M%S")
    duration_str = f"{duration_minutes:g}m"

    onnx_filename = f"level1_{timestamp_date}_{timestamp_time}_{duration_str}.onnx"
    onnx_filepath = os.path.join(os.path.dirname(__file__), onnx_filename)

    # Export primary GPU model
    print(f"\nExporting trained model to ONNX: {onnx_filepath}")
    export_to_onnx(manager.models[0], onnx_filepath)

    # Validate exported ONNX model with ONNX Runtime
    print("Validating ONNX model with ONNX Runtime...")
    ort_session = ort.InferenceSession(onnx_filepath)
    dummy_obs = np.random.randn(1, manager.obs_dim).astype(np.float32)
    ort_inputs = {ort_session.get_inputs()[0].name: dummy_obs}
    ort_outputs = ort_session.run(None, ort_inputs)

    print(f"ONNX Model Output Shape: {ort_outputs[0].shape}")
    print("ONNX Model Validation Successful!")
    print(f"Final Trained Model Saved to: {onnx_filepath}")
    print("==================================================")

if __name__ == "__main__":
    train()
