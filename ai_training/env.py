import os
import json
import math
import numpy as np
import torch
import mujoco

class VectorFighterEnv:
    def __init__(self, num_envs=64, xml_path='fighter.xml', device='cuda:0', max_episode_steps=500):
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.max_episode_steps = max_episode_steps

        # Load spec files
        root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        skel_path = os.path.join(root_dir, 'fighter_skeleton.json')
        limits_path = os.path.join(root_dir, 'target_pose_limits.json')
        xml_full_path = os.path.join(root_dir, xml_path) if not os.path.isabs(xml_path) else xml_path

        with open(skel_path, 'r') as f:
            self.skeleton = json.load(f)
        with open(limits_path, 'r') as f:
            self.limits = json.load(f)

        self.model = mujoco.MjModel.from_xml_path(xml_full_path)
        self.datas = [mujoco.MjData(self.model) for _ in range(num_envs)]

        self.ordered_joints = [
            'neck', 'spine', 'front_shoulder', 'front_elbow', 'back_shoulder',
            'back_elbow', 'front_hip', 'front_knee', 'back_hip', 'back_knee'
        ]

        # Cache IDs
        self.body_ids = {}
        for bname in self.skeleton['body_parts'].keys():
            self.body_ids[bname] = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, bname)

        self.joint_qposadr = {}
        self.joint_dofadr = {}
        for jname in self.ordered_joints:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            self.joint_qposadr[jname] = self.model.jnt_qposadr[jid]
            self.joint_dofadr[jname] = self.model.jnt_dofadr[jid]

        self.actuator_ids = {}
        for jname in self.ordered_joints:
            self.actuator_ids[jname] = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f'{jname}_act')

        self.waist_id = self.body_ids['waist']
        self.torso_id = self.body_ids['torso']
        self.front_lowerleg_id = self.body_ids['front_lowerleg']
        self.back_lowerleg_id = self.body_ids['back_lowerleg']

        # Precompute joint limit ranges & defaults
        self.joint_mins = np.array([self.limits['joint_limits'][j]['min'] for j in self.ordered_joints], dtype=np.float32)
        self.joint_maxs = np.array([self.limits['joint_limits'][j]['max'] for j in self.ordered_joints], dtype=np.float32)
        self.joint_defs = np.array([self.limits['joint_angles'].get(j, 0.0) for j in self.ordered_joints], dtype=np.float32)
        self.joint_qpos_adrs = np.array([self.joint_qposadr[j] for j in self.ordered_joints], dtype=np.int32)

        # Soft-barrier joint limit buffers: 6% of span with min 0.08 rad buffer (~5 deg to 15 deg)
        # Penalizes locking joints against mechanical limits (e.g. sliding locked straight legs or locked elbows)
        spans = self.joint_maxs - self.joint_mins
        self.joint_limit_buffers = np.maximum(0.08, 0.06 * spans).astype(np.float32)
        self.joint_limit_weight = 0.3

        # Environment tracking states
        self.episode_steps = np.zeros(num_envs, dtype=np.int32)
        self.episode_returns = np.zeros(num_envs, dtype=np.float32)
        self.commands = np.zeros((num_envs, 3), dtype=np.float32) # [vx, h, jump]
        self.cmd_timer = np.zeros(num_envs, dtype=np.int32)

        self.obs_dim = 31
        self.act_dim = 10

    def _sample_command(self, env_idx):
        # Level 1 commands:
        # 0: stand idle
        # 1: move right
        # 2: move left
        # 3: crouch
        # 4: jump
        cmd_type = np.random.choice([0, 1, 2, 3, 4], p=[0.35, 0.20, 0.20, 0.15, 0.10])
        if cmd_type == 0:
            self.commands[env_idx] = [0.0, 0.8656, 0.0]
        elif cmd_type == 1:
            self.commands[env_idx] = [0.8, 0.8656, 0.0]
        elif cmd_type == 2:
            self.commands[env_idx] = [-0.8, 0.8656, 0.0]
        elif cmd_type == 3:
            self.commands[env_idx] = [0.0, 0.55, 0.0]
        else:
            self.commands[env_idx] = [0.0, 1.15, 1.0]

        self.cmd_timer[env_idx] = np.random.randint(60, 150)

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = list(range(self.num_envs))

        for idx in env_ids:
            d = self.datas[idx]
            d.qpos.fill(0)
            d.qvel.fill(0)
            d.qacc.fill(0)
            d.ctrl.fill(0)
            if d.xfrc_applied is not None:
                d.xfrc_applied.fill(0)

            # Waist initial pose with small random perturbation
            d.qpos[0] = (self.limits['waist']['x'] - 600) * 0.01 + np.random.uniform(-0.02, 0.02)
            d.qpos[1] = (680 - self.limits['waist']['y']) * 0.01 - 0.8656 + np.random.uniform(-0.01, 0.01)
            d.qpos[2] = self.limits['waist']['angle'] + np.random.uniform(-0.05, 0.05)

            for i, jname in enumerate(self.ordered_joints):
                adr = self.joint_qposadr[jname]
                def_val = self.joint_defs[i]
                noise = np.random.uniform(-0.05, 0.05)
                val = np.clip(def_val + noise, self.joint_mins[i], self.joint_maxs[i])
                d.qpos[adr] = val
                act_id = self.actuator_ids[jname]
                if act_id >= 0:
                    d.ctrl[act_id] = val

            self.episode_steps[idx] = 0
            self.episode_returns[idx] = 0.0
            self._sample_command(idx)
            mujoco.mj_forward(self.model, d)

        return self.get_observations()

    def get_observations(self):
        obs_array = np.zeros((self.num_envs, self.obs_dim), dtype=np.float32)

        for i, d in enumerate(self.datas):
            # 1. waist height
            waist_z = d.xpos[self.waist_id, 2]
            obs_array[i, 0] = waist_z - 0.8656

            # 2-3. torso upright angle sin & cos
            mat = d.xmat[self.torso_id].reshape(3, 3)
            torso_ang = math.atan2(mat[0, 2], mat[2, 2])
            obs_array[i, 1] = math.sin(torso_ang)
            obs_array[i, 2] = math.cos(torso_ang)

            # 4-5. waist linear velocity
            obs_array[i, 3] = d.qvel[0] * 0.2
            obs_array[i, 4] = d.qvel[1] * 0.2

            # 6. waist angular velocity
            obs_array[i, 5] = d.qvel[2] * 0.1

            # 7-16. joint relative angles
            col = 6
            for j, jname in enumerate(self.ordered_joints):
                adr = self.joint_qposadr[jname]
                obs_array[i, col] = d.qpos[adr] - self.joint_defs[j]
                col += 1

            # 17-26. joint velocities
            for j, jname in enumerate(self.ordered_joints):
                dof = self.joint_dofadr[jname]
                obs_array[i, col] = d.qvel[dof] * 0.05
                col += 1

            # 27-28. feet contact with floor
            front_contact = 0.0
            back_contact = 0.0
            for c_idx in range(d.ncon):
                c = d.contact[c_idx]
                b1 = self.model.geom_bodyid[c.geom1]
                b2 = self.model.geom_bodyid[c.geom2]
                if b1 == self.front_lowerleg_id or b2 == self.front_lowerleg_id:
                    front_contact = 1.0
                if b1 == self.back_lowerleg_id or b2 == self.back_lowerleg_id:
                    back_contact = 1.0
            obs_array[i, 26] = front_contact
            obs_array[i, 27] = back_contact

            # 29-31. command
            obs_array[i, 28] = self.commands[i, 0]
            obs_array[i, 29] = self.commands[i, 1] - 0.8656
            obs_array[i, 30] = self.commands[i, 2]

        return torch.from_numpy(obs_array).to(self.device)

    def step(self, actions_tensor):
        actions = actions_tensor.detach().cpu().numpy()
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=bool)

        for i, d in enumerate(self.datas):
            a_env = np.clip(actions[i], -1.0, 1.0)

            # Map actions to joint control targets (with safety margin from hard stops)
            margin = 0.04
            for j, jname in enumerate(self.ordered_joints):
                act_id = self.actuator_ids[jname]
                if act_id < 0:
                    continue
                def_val = self.joint_defs[j]
                safe_min = self.joint_mins[j] + margin
                safe_max = self.joint_maxs[j] - margin
                a_val = a_env[j]
                if a_val >= 0:
                    target = def_val + a_val * (safe_max - def_val)
                else:
                    target = def_val + a_val * (def_val - safe_min)
                d.ctrl[act_id] = np.clip(target, safe_min, safe_max)

            # Physics substeps (4 * 0.004s = 0.016s)
            for _ in range(4):
                mujoco.mj_step(self.model, d)

            self.episode_steps[i] += 1
            self.cmd_timer[i] -= 1
            if self.cmd_timer[i] <= 0:
                self._sample_command(i)

            # Compute rewards
            waist_z = d.xpos[self.waist_id, 2]
            vx = d.qvel[0]
            vz = d.qvel[1]
            mat = d.xmat[self.torso_id].reshape(3, 3)
            torso_ang = math.atan2(mat[0, 2], mat[2, 2])
            upright = max(0.0, math.cos(torso_ang))

            cmd_vx = self.commands[i, 0]
            cmd_h = self.commands[i, 1]
            cmd_jump = self.commands[i, 2]

            # Upright posture reward
            r_upright = 1.5 * upright

            # Waist height tracking
            r_height = 1.5 * math.exp(-12.0 * ((waist_z - cmd_h) ** 2))

            # Velocity tracking
            r_vel = 1.5 * math.exp(-3.0 * ((vx - cmd_vx) ** 2))

            # Jump reward
            r_jump = 0.0
            if cmd_jump > 0.5:
                r_jump = 2.0 * max(0.0, vz) + 2.0 * max(0.0, waist_z - 0.8656)

            # Energy / action penalty
            r_action = -0.005 * np.sum(a_env ** 2)

            # Joint limit penalty: soft-barrier penalty preventing mechanical stop exploitation (e.g. locked straight leg sliding)
            q_joints = d.qpos[self.joint_qpos_adrs]
            lower_viol = np.maximum(0.0, (self.joint_mins + self.joint_limit_buffers) - q_joints) / self.joint_limit_buffers
            upper_viol = np.maximum(0.0, q_joints - (self.joint_maxs - self.joint_limit_buffers)) / self.joint_limit_buffers
            r_joint_limit = -self.joint_limit_weight * float(np.sum(lower_viol ** 2 + upper_viol ** 2))

            # Alive bonus
            r_alive = 2.0

            step_reward = r_upright + r_height + r_vel + r_jump + r_action + r_joint_limit + r_alive

            # Termination: falling condition
            head_z = d.xpos[self.body_ids['head'], 2]
            torso_z = d.xpos[self.torso_id, 2]

            if waist_z < 0.38 or torso_z < 0.35 or head_z < 0.35 or upright < 0.3:
                dones[i] = True
                step_reward -= 5.0
            elif self.episode_steps[i] >= self.max_episode_steps:
                dones[i] = True

            rewards[i] = step_reward
            self.episode_returns[i] += step_reward

        completed_episodes = []
        for i in range(self.num_envs):
            if dones[i]:
                completed_episodes.append((float(self.episode_returns[i]), int(self.episode_steps[i])))

        # Auto-reset finished environments
        reset_ids = np.where(dones)[0]
        if len(reset_ids) > 0:
            self.reset(reset_ids)

        next_obs = self.get_observations()
        rewards_tensor = torch.from_numpy(rewards).to(self.device)
        dones_tensor = torch.from_numpy(dones).to(self.device)

        return next_obs, rewards_tensor, dones_tensor, {'completed': completed_episodes}
