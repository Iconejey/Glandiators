import os
import json
import math
import numpy as np
import torch
import mujoco

class VectorFighterEnv:
    def __init__(self, num_envs=64, xml_path='fighter.xml', device='cuda:0', max_episode_steps=500, movement_level=1, stage=1, torque_multiplier=None):
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.max_episode_steps = max_episode_steps
        self.movement_level = movement_level
        self.stage = stage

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

        # Strong-to-Weak Torque Limits Curriculum
        self.base_actuator_forcerange = self.model.actuator_forcerange.copy()
        if torque_multiplier is None:
            self.torque_multiplier = 2.0 if self.stage == 1 else 1.0
        else:
            self.torque_multiplier = float(torque_multiplier)
        self.set_torque_multiplier(self.torque_multiplier)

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
        self.head_id = self.body_ids['head']
        self.front_lowerleg_id = self.body_ids['front_lowerleg']
        self.back_lowerleg_id = self.body_ids['back_lowerleg']

        # Cache geom IDs for contact detection (floor, feet, knees/shins, torso)
        self.floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, 'floor')
        self.front_foot_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, 'front_lowerleg_geom_1')
        self.back_foot_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, 'back_lowerleg_geom_1')
        self.front_shin_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, 'front_lowerleg_geom_0')
        self.back_shin_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, 'back_lowerleg_geom_0')
        self.front_thigh_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, 'front_upperleg_geom_0')
        self.back_thigh_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, 'back_upperleg_geom_0')
        self.waist_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, 'waist_geom_0')
        self.torso_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, 'torso_geom_0')
        self.head_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, 'head_geom_0')

        # Joint IDs for knee heights
        self.front_knee_jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, 'front_knee')
        self.back_knee_jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, 'back_knee')

        # Precompute joint limit ranges & defaults
        self.joint_mins = np.array([self.limits['joint_limits'][j]['min'] for j in self.ordered_joints], dtype=np.float32)
        self.joint_maxs = np.array([self.limits['joint_limits'][j]['max'] for j in self.ordered_joints], dtype=np.float32)
        self.joint_defs = np.array([self.limits['joint_angles'].get(j, 0.0) for j in self.ordered_joints], dtype=np.float32)
        self.joint_qpos_adrs = np.array([self.joint_qposadr[j] for j in self.ordered_joints], dtype=np.int32)

        # Upper body joints (neck, spine, front/back shoulders & elbows)
        self.upper_joint_adrs = self.joint_qpos_adrs[:6]
        self.upper_joint_defs = self.joint_defs[:6]

        # Safe margins from mechanical joint stops (prevent commanding into singularity)
        # Matches fighter.xml ctrlrange and simulation.js exactly
        self.joint_safe_margins = np.array([0.10, 0.12, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15], dtype=np.float32)
        self.safe_mins = self.joint_mins + self.joint_safe_margins
        self.safe_maxs = self.joint_maxs - self.joint_safe_margins

        # Soft-barrier joint limit buffers: 10% of span with min 0.18 rad buffer (~10 deg to 25 deg)
        # Strong penalty prevents locking joints against mechanical limits (exploiting hard stops as stilts)
        spans = self.joint_maxs - self.joint_mins
        self.joint_limit_buffers = np.maximum(0.18, 0.10 * spans).astype(np.float32)
        self.joint_limit_weight = 3.5

        # Environment tracking states
        self.episode_steps = np.zeros(num_envs, dtype=np.int32)
        self.episode_returns = np.zeros(num_envs, dtype=np.float32)
        self.commands = np.zeros((num_envs, 3), dtype=np.float32) # [vx, h, jump]
        self.cmd_timer = np.zeros(num_envs, dtype=np.int32)
        self.prev_actions = np.zeros((num_envs, 10), dtype=np.float32)
        self.prev_waist_z = np.zeros(num_envs, dtype=np.float32)

        # Perturbation state for dynamic balance recovery training
        self.perturb_timer = np.random.randint(30, 80, size=num_envs).astype(np.int32)
        self.perturb_steps = np.zeros(num_envs, dtype=np.int32)
        self.perturb_force = np.zeros(num_envs, dtype=np.float32)

        self.obs_dim = 31
        self.act_dim = 10

    def set_torque_multiplier(self, mult):
        """Set the actuator torque limit multiplier (Strong-to-Weak curriculum)."""
        self.torque_multiplier = float(mult)
        clamped = max(0.5, min(3.0, self.torque_multiplier))
        self.model.actuator_forcerange[:] = self.base_actuator_forcerange * clamped

    def sample_torque_variation(self):
        """Curriculum variation: samples torque multiplier via N(beta, 0.04) for smooth transitions."""
        noisy_mult = float(np.random.normal(self.torque_multiplier, 0.04))
        clamped = max(0.5, min(3.0, noisy_mult))
        self.model.actuator_forcerange[:] = self.base_actuator_forcerange * clamped

    def _sample_command(self, env_idx):
        if self.movement_level == 1:
            # Level 1 is fall recovery & maintaining standing guard position still
            self.commands[env_idx] = [0.0, 0.8656, 0.0]
            self.cmd_timer[env_idx] = 999999
            return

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

        if len(env_ids) == self.num_envs:
            self.sample_torque_variation()

        for idx in env_ids:
            d = self.datas[idx]
            d.qpos.fill(0)
            d.qvel.fill(0)
            d.qacc.fill(0)
            d.ctrl.fill(0)
            if d.xfrc_applied is not None:
                d.xfrc_applied.fill(0)

            # Sample reset mode
            if self.movement_level == 1:
                # Fall recovery distribution: 40% supine, 30% prone, 15% inverted, 10% crouch, 5% guard RSI
                mode = np.random.choice([0, 1, 2, 3, 4], p=[0.40, 0.30, 0.15, 0.10, 0.05])
            else:
                mode = np.random.choice([0, 1, 2, 3, 4], p=[0.25, 0.25, 0.15, 0.15, 0.20])

            # Horizontal position slight random jitter
            d.qpos[0] = np.random.uniform(-0.3, 0.3)

            if mode == 0:  # Supine (laying flat on back on floor)
                d.qpos[1] = -0.65 + np.random.uniform(-0.02, 0.02)
                d.qpos[2] = -1.57 + np.random.uniform(-0.25, 0.25)
                for i, jname in enumerate(self.ordered_joints):
                    adr = self.joint_qposadr[jname]
                    d.qpos[adr] = np.random.uniform(self.joint_mins[i] * 0.6, self.joint_maxs[i] * 0.6)
                d.qvel[2] = np.random.uniform(-0.5, 0.5)
                self.commands[idx] = [0.0, 0.8656, 0.0]
                self.cmd_timer[idx] = 999999 if self.movement_level == 1 else np.random.randint(90, 200)

            elif mode == 1:  # Prone (laying flat on stomach/chest on floor)
                d.qpos[1] = -0.65 + np.random.uniform(-0.02, 0.02)
                d.qpos[2] = 1.57 + np.random.uniform(-0.25, 0.25)
                for i, jname in enumerate(self.ordered_joints):
                    adr = self.joint_qposadr[jname]
                    d.qpos[adr] = np.random.uniform(self.joint_mins[i] * 0.6, self.joint_maxs[i] * 0.6)
                d.qvel[2] = np.random.uniform(-0.5, 0.5)
                self.commands[idx] = [0.0, 0.8656, 0.0]
                self.cmd_timer[idx] = 999999 if self.movement_level == 1 else np.random.randint(90, 200)

            elif mode == 2:  # Inverted (upside down / aerial tumble)
                d.qpos[1] = 0.05 + np.random.uniform(-0.03, 0.03)
                d.qpos[2] = (np.pi if np.random.rand() > 0.5 else -np.pi) + np.random.uniform(-0.3, 0.3)
                for i, jname in enumerate(self.ordered_joints):
                    adr = self.joint_qposadr[jname]
                    d.qpos[adr] = np.random.uniform(self.joint_mins[i] * 0.5, self.joint_maxs[i] * 0.5)
                d.qvel[2] = np.random.uniform(-0.5, 0.5)
                self.commands[idx] = [0.0, 0.8656, 0.0]
                self.cmd_timer[idx] = 999999 if self.movement_level == 1 else np.random.randint(90, 200)

            elif mode == 3:  # Crouched / low stance
                d.qpos[1] = -0.25 + np.random.uniform(-0.03, 0.03)
                d.qpos[2] = np.random.uniform(-0.2, 0.2)
                for i, jname in enumerate(self.ordered_joints):
                    adr = self.joint_qposadr[jname]
                    if 'hip' in jname:
                        val = -0.8 + np.random.uniform(-0.1, 0.1)
                    elif 'knee' in jname:
                        val = 1.4 + np.random.uniform(-0.1, 0.1)
                    else:
                        val = self.joint_defs[i] + np.random.uniform(-0.1, 0.1)
                    d.qpos[adr] = np.clip(val, self.joint_mins[i], self.joint_maxs[i])
                self.commands[idx] = [0.0, 0.8656, 0.0]
                self.cmd_timer[idx] = 999999 if self.movement_level == 1 else np.random.randint(90, 200)

            else:  # Standing guard
                d.qpos[1] = 0.0134 + np.random.uniform(-0.008, 0.008)
                d.qpos[2] = np.random.uniform(-0.04, 0.04)
                for i, jname in enumerate(self.ordered_joints):
                    adr = self.joint_qposadr[jname]
                    def_val = self.joint_defs[i]
                    noise = np.random.uniform(-0.04, 0.04)
                    d.qpos[adr] = np.clip(def_val + noise, self.joint_mins[i], self.joint_maxs[i])
                if self.movement_level == 1:
                    self.commands[idx] = [0.0, 0.8656, 0.0]
                    self.cmd_timer[idx] = 999999
                else:
                    self._sample_command(idx)

            # Match initial actuator ctrl to qpos
            for i, jname in enumerate(self.ordered_joints):
                act_id = self.actuator_ids[jname]
                if act_id >= 0:
                    d.ctrl[act_id] = d.qpos[self.joint_qposadr[jname]]

            self.episode_steps[idx] = 0
            self.episode_returns[idx] = 0.0
            self.prev_actions[idx] = 0.0
            self.perturb_timer[idx] = np.random.randint(40, 90)
            self.perturb_steps[idx] = 0
            self.perturb_force[idx] = 0.0
            mujoco.mj_forward(self.model, d)
            self.prev_waist_z[idx] = float(d.xpos[self.waist_id, 2])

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
                if c.geom1 == self.floor_geom_id:
                    other_g = c.geom2
                elif c.geom2 == self.floor_geom_id:
                    other_g = c.geom1
                else:
                    continue
                if other_g == self.front_foot_geom_id:
                    front_contact = 1.0
                elif other_g == self.back_foot_geom_id:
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
            # Action smoothing filter: action = 0.7 * new + 0.3 * prev (Fighters, Physics & AI spec)
            a_smoothed = 0.7 * a_env + 0.3 * self.prev_actions[i]
            act_diff = a_env - self.prev_actions[i]
            self.prev_actions[i] = a_smoothed

            # Map smoothed actions to joint control targets (with safety margin from hard stops)
            for j, jname in enumerate(self.ordered_joints):
                act_id = self.actuator_ids[jname]
                if act_id < 0:
                    continue
                def_val = self.joint_defs[j]
                safe_min = self.safe_mins[j]
                safe_max = self.safe_maxs[j]
                a_val = a_smoothed[j]
                if a_val >= 0:
                    target = def_val + a_val * (safe_max - def_val)
                else:
                    target = def_val + a_val * (def_val - safe_min)
                d.ctrl[act_id] = np.clip(target, safe_min, safe_max)

            # Physics substeps (4 * 0.004s = 0.016s)
            d.xfrc_applied.fill(0)

            # For Level 1: no artificial lift forces and no push perturbations (Strong-to-Weak torque curriculum handles exploration)
            if self.movement_level > 1:
                waist_z_curr = d.xpos[self.waist_id, 2]
                if waist_z_curr >= 0.70:
                    if self.perturb_steps[i] > 0:
                        d.xfrc_applied[self.torso_id, 0] = self.perturb_force[i]
                        self.perturb_steps[i] -= 1
                    else:
                        self.perturb_timer[i] -= 1
                        if self.perturb_timer[i] <= 0:
                            if np.random.rand() < 0.5:
                                direction = np.random.choice([-1.0, 1.0])
                                self.perturb_force[i] = direction * np.random.uniform(350.0, 650.0)
                                self.perturb_steps[i] = np.random.randint(2, 6)
                            self.perturb_timer[i] = np.random.randint(40, 90)

            for _ in range(4):
                mujoco.mj_step(self.model, d)

            self.episode_steps[i] += 1
            self.cmd_timer[i] -= 1
            if self.cmd_timer[i] <= 0:
                self._sample_command(i)

            step_reward = self._compute_reward(i, d, a_smoothed, act_diff)

            # Termination:
            # DO NOT terminate on ground contact! Allow agent to roll, push, and get up.
            # Terminate only on physics blowup/NaN, extreme out-of-bounds, or max episode steps.
            waist_z = d.xpos[self.waist_id, 2]
            is_unstable = not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all()
            is_oob = waist_z > 2.5 or abs(d.qpos[0]) > 8.0

            if is_unstable or is_oob:
                dones[i] = True
                step_reward -= 10.0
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

    def _compute_reward(self, i, d, a_smoothed, act_diff):
        waist_z = float(d.xpos[self.waist_id, 2])
        head_z = float(d.xpos[self.head_id, 2])
        vx = float(d.qvel[0])
        vz = float(d.qvel[1])

        mat = d.xmat[self.torso_id].reshape(3, 3)
        torso_up_z = float(mat[2, 2])       # +1.0 = upright, 0.0 = horizontal, -1.0 = inverted
        torso_facing_z = float(mat[2, 0])   # +1.0 = chest facing up (supine), -1.0 = chest facing down (prone)

        # Foot contacts with floor
        front_foot_contact = False
        back_foot_contact = False
        for c_idx in range(d.ncon):
            c = d.contact[c_idx]
            if c.geom1 == self.floor_geom_id:
                og = c.geom2
            elif c.geom2 == self.floor_geom_id:
                og = c.geom1
            else:
                continue
            if og == self.front_foot_geom_id:
                front_foot_contact = True
            elif og == self.back_foot_geom_id:
                back_foot_contact = True

        feet_contact = front_foot_contact or back_foot_contact
        ff_z = float(d.geom_xpos[self.front_foot_geom_id, 2])
        bf_z = float(d.geom_xpos[self.back_foot_geom_id, 2])
        min_foot_z = min(ff_z, bf_z)

        # Sub-task 1: Rolling Over (Prone -> Supine)
        # When lying chest-down on the floor, reward rotating toward supine (facing +Z)
        if torso_facing_z < 0.1 and waist_z < 0.65:
            r_roll = 1.5 * max(0.0, (torso_facing_z + 1.0) * 0.5)
        else:
            r_roll = 1.5

        # Sub-task 2: Getting Up (Supine -> Standing Guard)
        # 1. Exponential base and head height rewards
        target_waist = 0.8656
        target_head = 1.45
        norm_waist = float(np.clip(waist_z / target_waist, 0.0, 1.0))
        norm_head = float(np.clip(head_z / target_head, 0.0, 1.0))
        r_h_base = 2.5 * (math.exp(norm_waist) - 1.0) / (math.e - 1.0)
        r_h_head = 1.5 * (math.exp(norm_head) - 1.0) / (math.e - 1.0)
        r_height = r_h_base + r_h_head

        # 2. Binary vertical progress bonus (Delta h_base > 0)
        delta_h = waist_z - self.prev_waist_z[i]
        r_vert_prog = 0.6 if delta_h > 0.001 else 0.0
        self.prev_waist_z[i] = waist_z

        # 3. Foot support and torso verticality
        r_support = 1.2 * max(0.0, torso_up_z) if (feet_contact and min_foot_z < 0.20) else 0.0

        # 4. Torso verticality
        r_upright = 1.5 * max(0.0, torso_up_z)

        # 5. Upward velocity bonus when on floor
        r_upward_vel = 0.8 * float(np.clip(vz, 0.0, 1.5)) if waist_z < 0.80 else 0.0

        # 6. Soft bilateral symmetry penalty (neck, spine, f_sh, f_el, b_sh, b_el, f_hip, f_knee, b_hip, b_knee)
        diff_sym = ((a_smoothed[2] - a_smoothed[4]) ** 2 +
                    (a_smoothed[3] - a_smoothed[5]) ** 2 +
                    (a_smoothed[6] - a_smoothed[8]) ** 2 +
                    (a_smoothed[7] - a_smoothed[9]) ** 2 +
                    0.5 * (a_smoothed[1] ** 2))
        r_soft_sym = -0.05 * float(diff_sym)

        # 7. Transition to Standing Guard & Balance
        if waist_z >= 0.70 and torso_up_z > 0.5:
            q_joints = d.qpos[self.joint_qpos_adrs]
            err_sq = float(np.mean((q_joints - self.joint_defs) ** 2))
            r_pose = 3.0 * math.exp(-4.0 * err_sq)
            # Horizontal COM velocity penalty to eliminate hopping/shuffling
            r_com_vel = -0.6 * (vx ** 2)
            # Deadzone stillness stability bonus
            r_stability = 1.0 * math.exp(-4.0 * (vx ** 2 + vz ** 2))
        else:
            r_pose = 0.0
            r_com_vel = 0.0
            r_stability = 0.0

        # 8. Alive bonus
        r_alive = 2.0 * float(np.clip((waist_z - 0.20) / (target_waist - 0.20), 0.0, 1.0))

        # 9. Curriculum Stage Regularization (Stage 1: Discovery vs Stage 2: Regularization)
        if self.stage == 1:
            r_rate = 0.0
            r_action = 0.0
            r_joint_vel = 0.0
            r_joint_lim = 0.0
        else:
            r_rate = -0.05 * float(np.sum(act_diff ** 2))
            r_action = -0.01 * float(np.sum(a_smoothed ** 2))
            r_joint_vel = -0.005 * float(np.mean(d.qvel[6:] ** 2))
            q_joints = d.qpos[self.joint_qpos_adrs]
            lower_viol = np.maximum(0.0, (self.joint_mins + self.joint_limit_buffers) - q_joints) / self.joint_limit_buffers
            upper_viol = np.maximum(0.0, q_joints - (self.joint_maxs - self.joint_limit_buffers)) / self.joint_limit_buffers
            r_joint_lim = -0.05 * float(np.sum(lower_viol ** 2 + upper_viol ** 2))

        step_reward = (
            r_alive + r_height + r_vert_prog + r_support + r_roll +
            r_upright + r_upward_vel + r_pose + r_com_vel + r_stability +
            r_soft_sym + r_rate + r_action + r_joint_vel + r_joint_lim
        )
        return step_reward
