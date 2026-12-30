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

        # Perturbation state for dynamic balance recovery training
        self.perturb_timer = np.random.randint(30, 80, size=num_envs).astype(np.int32)
        self.perturb_steps = np.zeros(num_envs, dtype=np.int32)
        self.perturb_force = np.zeros(num_envs, dtype=np.float32)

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

            # Sample reset mode:
            # 0: Supine (laying on back) 25%
            # 1: Prone (laying on stomach/chest) 25%
            # 2: Inverted (upside down drop) 15%
            # 3: Crouching / kneeling 15%
            # 4: Standing guard 20%
            mode = np.random.choice([0, 1, 2, 3, 4], p=[0.25, 0.25, 0.15, 0.15, 0.20])

            # Horizontal position slight random jitter
            d.qpos[0] = np.random.uniform(-0.3, 0.3)

            if mode == 0:  # Supine (laying flat on back on floor)
                d.qpos[1] = -0.65 + np.random.uniform(-0.02, 0.02)
                d.qpos[2] = -1.57 + np.random.uniform(-0.25, 0.25)
                for i, jname in enumerate(self.ordered_joints):
                    adr = self.joint_qposadr[jname]
                    d.qpos[adr] = np.random.uniform(self.joint_mins[i] * 0.3, self.joint_maxs[i] * 0.3)
                self.commands[idx] = [0.0, 0.8656, 0.0]
                self.cmd_timer[idx] = np.random.randint(90, 200)

            elif mode == 1:  # Prone (laying flat on stomach/chest on floor)
                d.qpos[1] = -0.65 + np.random.uniform(-0.02, 0.02)
                d.qpos[2] = 1.57 + np.random.uniform(-0.25, 0.25)
                for i, jname in enumerate(self.ordered_joints):
                    adr = self.joint_qposadr[jname]
                    d.qpos[adr] = np.random.uniform(self.joint_mins[i] * 0.3, self.joint_maxs[i] * 0.3)
                self.commands[idx] = [0.0, 0.8656, 0.0]
                self.cmd_timer[idx] = np.random.randint(90, 200)

            elif mode == 2:  # Inverted (upside down / aerial tumble)
                d.qpos[1] = 0.05 + np.random.uniform(-0.03, 0.03)
                d.qpos[2] = (np.pi if np.random.rand() > 0.5 else -np.pi) + np.random.uniform(-0.3, 0.3)
                for i, jname in enumerate(self.ordered_joints):
                    adr = self.joint_qposadr[jname]
                    d.qpos[adr] = np.random.uniform(self.joint_mins[i] * 0.4, self.joint_maxs[i] * 0.4)
                self.commands[idx] = [0.0, 0.8656, 0.0]
                self.cmd_timer[idx] = np.random.randint(90, 200)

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
                self.cmd_timer[idx] = np.random.randint(90, 200)

            else:  # Standing guard
                d.qpos[1] = 0.0134 + np.random.uniform(-0.008, 0.008)
                d.qpos[2] = np.random.uniform(-0.04, 0.04)
                for i, jname in enumerate(self.ordered_joints):
                    adr = self.joint_qposadr[jname]
                    def_val = self.joint_defs[i]
                    noise = np.random.uniform(-0.04, 0.04)
                    d.qpos[adr] = np.clip(def_val + noise, self.joint_mins[i], self.joint_maxs[i])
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

            # 1. Virtual Assist upward force on waist during ground recovery (spec: doc/Fighters, Physics & AI.md)
            waist_z_curr = d.xpos[self.waist_id, 2]
            if waist_z_curr < 0.75:
                assist_fz = 260.0 * max(0.0, 1.0 - (waist_z_curr / 0.75))
                d.xfrc_applied[self.waist_id, 2] = assist_fz

            # 2. Push Perturbation force on torso to train dynamic balance & stepping recovery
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

            # Compute rewards
            waist_z = d.xpos[self.waist_id, 2]
            vx = d.qvel[0]
            vz = d.qvel[1]
            mat = d.xmat[self.torso_id].reshape(3, 3)
            torso_up_z = mat[2, 2]

            cmd_vx = self.commands[i, 0]
            cmd_h = self.commands[i, 1]
            cmd_jump = self.commands[i, 2]

            is_grounded = waist_z < 0.60

            # 1. Torso Uprightness Reward:
            # Full 1.5 when upright (torso_up_z = 1.0), 0.25 when lying flat (0.0), 0 when inverted (-1.0)
            r_upright = 1.0 * max(0.0, torso_up_z) + 0.5 * max(0.0, (torso_up_z + 1.0) * 0.5)

            # 2. Stand-Up Upward Height Progression (continuous gradient from ground to standing)
            h_ratio = np.clip((waist_z - 0.22) / (0.8656 - 0.22), 0.0, 1.0)
            r_height_prog = 2.0 * h_ratio
            r_height_fine = 1.5 * math.exp(-20.0 * ((waist_z - cmd_h) ** 2))
            r_height = r_height_prog + r_height_fine

            # 3. Upward velocity bonus (encourages explosive push-off from ground)
            r_upward_vel = 1.2 * np.clip(vz, 0.0, 2.0) if waist_z < 0.80 else 0.0

            # 4. Scrambling / active push activity on floor (breaks the floor freeze trap!)
            # When lying flat, actively moving limbs is rewarded
            joint_speed = float(np.mean(np.abs(d.qvel[6:])))
            r_activity = 0.4 * float(np.clip(joint_speed, 0.0, 3.0)) if is_grounded else 0.0

            # 4b. Anti-Freeze Stagnation Penalty on floor: actively punish freezing/playing dead
            r_stagnation = 0.0
            if is_grounded:
                body_speed = float(math.hypot(vx, vz))
                if body_speed < 0.06 and joint_speed < 0.4:
                    r_stagnation = -1.5

            # 5. Floor contact checks
            front_foot_contact = False
            back_foot_contact = False
            knee_contact = False
            torso_contact = False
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
                elif og in (self.front_shin_geom_id, self.back_shin_geom_id, self.front_thigh_geom_id, self.back_thigh_geom_id):
                    knee_contact = True
                elif og in (self.waist_geom_id, self.torso_geom_id, self.head_geom_id):
                    torso_contact = True

            # 6. Stance shaping: two-foot standing bonus vs anti-kneeling penalties
            # Only active when agent is elevated off the floor (waist_z > 0.45m)
            r_stance = 0.0
            if waist_z > 0.45:
                # Two-foot standing bonus (+0.5 per foot planted)
                if front_foot_contact:
                    r_stance += 0.5
                if back_foot_contact:
                    r_stance += 0.5
                # Anti-kneeling penalty: breaks resting back knee on floor!
                if knee_contact:
                    r_stance -= 1.5
                # Low knee penalty: knee anchor near floor
                front_knee_z = d.xanchor[self.front_knee_jnt_id, 2]
                back_knee_z = d.xanchor[self.back_knee_jnt_id, 2]
                if front_knee_z < 0.14 or back_knee_z < 0.14:
                    r_stance -= 1.0
                # Body contact penalty when elevated
                if torso_contact:
                    r_stance -= 1.0

            # 7. Foot Base Support Polygon (Stepping & Balance Recovery Reflex):
            # When standing, reward keeping feet positioned so that waist (center of mass) is between the feet
            r_balance_support = 0.0
            if waist_z >= 0.65:
                ff_x = d.geom_xpos[self.front_foot_geom_id, 0]
                bf_x = d.geom_xpos[self.back_foot_geom_id, 0]
                min_fx = min(ff_x, bf_x) - 0.04
                max_fx = max(ff_x, bf_x) + 0.04
                waist_x = d.xpos[self.waist_id, 0]
                if min_fx <= waist_x <= max_fx:
                    r_balance_support = 1.0
                else:
                    dist = min(abs(waist_x - min_fx), abs(waist_x - max_fx))
                    r_balance_support = 1.0 * math.exp(-25.0 * (dist ** 2))

            # 8. Guard posture reward: maintain guard arms when upright and standing
            r_guard = 0.0
            if waist_z > 0.70 and torso_up_z > 0.6:
                upper_q = d.qpos[self.upper_joint_adrs]
                err_sq = float(np.mean((upper_q - self.upper_joint_defs) ** 2))
                r_guard = 1.0 * math.exp(-4.0 * err_sq)

            # 9. Velocity tracking (horizontal command tracking when standing)
            r_vel = 0.0
            if waist_z > 0.65:
                r_vel = 1.0 * math.exp(-3.0 * ((vx - cmd_vx) ** 2))

            # 10. Jump reward
            r_jump = 0.0
            if cmd_jump > 0.5 and waist_z > 0.70:
                r_jump = 2.0 * max(0.0, vz) + 2.0 * max(0.0, waist_z - 0.8656)

            # 11. Energy / effort and action rate penalties
            # Only penalize effort when standing! On the ground, exploration & max torque are free
            if not is_grounded:
                r_action = -0.01 * float(np.sum(a_smoothed ** 2))
                r_rate = -0.01 * float(np.sum(act_diff ** 2))
            else:
                r_action = 0.0
                r_rate = 0.0

            # 12. Low-velocity stability bonus (deadzone) once guard pose is reached
            r_stability = 0.0
            if waist_z > 0.80 and torso_up_z > 0.7:
                r_stability = 0.5 * math.exp(-4.0 * (vx ** 2 + vz ** 2))

            # 13. Joint limit soft-barrier penalty: prevents mechanical stop exploitation
            q_joints = d.qpos[self.joint_qpos_adrs]
            lower_viol = np.maximum(0.0, (self.joint_mins + self.joint_limit_buffers) - q_joints) / self.joint_limit_buffers
            upper_viol = np.maximum(0.0, q_joints - (self.joint_maxs - self.joint_limit_buffers)) / self.joint_limit_buffers
            r_joint_limit = -self.joint_limit_weight * float(np.sum(lower_viol ** 2 + upper_viol ** 2))

            # 13b. Action Anti-Saturation Penalty: prevent Tanh saturation (|a| > 0.85) and vanishing gradients
            sat_excess = np.maximum(0.0, np.abs(a_env) - 0.85)
            r_saturation = -2.0 * float(np.sum(sat_excess ** 2))

            # 14. Alive bonus: strictly conditioned on waist height (0 on floor, 2.0 when standing)
            # This completely eliminates paying the agent to lie still on the ground!
            r_alive = 2.0 * float(np.clip((waist_z - 0.20) / (0.8656 - 0.20), 0.0, 1.0))

            step_reward = (
                r_alive + r_upright + r_height + r_upward_vel + r_activity + r_stagnation +
                r_stance + r_balance_support + r_guard + r_stability + r_vel + r_jump +
                r_action + r_rate + r_joint_limit + r_saturation
            )

            # Termination:
            # DO NOT terminate on ground contact! Allow agent to roll, push, and get up.
            # Terminate only on physics blowup/NaN, extreme out-of-bounds, or max episode steps.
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
