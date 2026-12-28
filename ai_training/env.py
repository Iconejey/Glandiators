import torch

class RagdollLevel1Env:
    """
    High-Performance GPU-Vectorized 2D Physics Environment for Level 1 (Standing).
    Accurately mirrors Matter.js dynamics, joint constraints, anchor kinematics,
    and observation scaling matching the Glandiators backend.
    """
    def __init__(self, num_envs=4096, device='cuda'):
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.num_bodies = 11
        self.num_joints = 10

        self.body_names = [
            'waist', 'torso', 'head',
            'front_upperarm', 'front_forearm',
            'back_upperarm', 'back_forearm',
            'front_upperleg', 'front_lowerleg',
            'back_upperleg', 'back_lowerleg'
        ]

        # Exact Matter.js polygon masses and inertias (density = 0.001)
        masses = torch.tensor([
            0.985, 1.685, 0.493,
            0.462, 0.262,
            0.462, 0.262,
            0.689, 0.501,
            0.689, 0.501
        ], device=self.device, dtype=torch.float32)

        inertia = torch.tensor([
            624.6, 1897.4, 159.0,
            155.6, 101.0,
            155.6, 101.0,
            323.4, 213.5,
            323.4, 213.5
        ], device=self.device, dtype=torch.float32)

        self.mass = masses.unsqueeze(0) # (1, 11)
        self.inv_mass = (1.0 / masses).unsqueeze(0) # (1, 11)
        self.inertia = inertia.unsqueeze(0) # (1, 11)
        self.inv_inertia = (1.0 / inertia).unsqueeze(0) # (1, 11)

        # Distance from body centroid to lowest vertex
        self.body_bottom_offsets = torch.tensor([
            18.5, 26.0, 14.8,
            23.8, 19.6,
            23.8, 19.6,
            26.8, 23.0,
            26.8, 22.9
        ], device=self.device, dtype=torch.float32).unsqueeze(0)

        # Rest offsets relative to waist center (x: 600, y: 588.5)
        self.rest_offsets = torch.tensor([
            [0.0, 0.0],
            [-0.353, -32.615],
            [-0.302, -70.491],
            [19.189, -30.978],
            [18.648, -0.751],
            [-20.12, -31.435],
            [-20.48, -1.206],
            [10.29, 27.18],
            [9.66, 68.465],
            [-11.92, 27.166],
            [-13.15, 68.435]
        ], device=self.device, dtype=torch.float32)

        # Joint connectivity: [parent_idx, child_idx]
        self.joints = torch.tensor([
            [0, 1], [1, 2], [1, 3], [3, 4], [1, 5],
            [5, 6], [0, 7], [7, 8], [0, 9], [9, 10]
        ], device=self.device, dtype=torch.long)

        self.parent_indices = self.joints[:, 0]
        self.child_indices = self.joints[:, 1]

        # Exact joint limits from server.js
        self.joint_limits = torch.tensor([
            [-0.5, 0.5],   # 0: spine
            [-0.6, 0.6],   # 1: neck
            [-2.8, 2.8],   # 2: front_shoulder
            [-2.6, 0.0],   # 3: front_elbow
            [-2.8, 2.8],   # 4: back_shoulder
            [-2.6, 0.0],   # 5: back_elbow
            [-1.8, 1.8],   # 6: front_hip
            [0.0, 2.6],    # 7: front_knee
            [-1.8, 1.8],   # 8: back_hip
            [0.0, 2.6]     # 9: back_knee
        ], device=self.device, dtype=torch.float32)

        # Local joint anchors on parent and child bodies
        self.joint_anchors_parent = torch.tensor([
            [-0.302, -10.526], [0.051, -32.067], [19.772, -13.258], [-0.197, 18.419], [-19.567, -13.716],
            [-0.159, 18.419], [11.42, 10.67], [-0.482, 21.214], [-10.58, 10.67], [-0.749, 21.206]
        ], device=self.device, dtype=torch.float32)

        self.joint_anchors_child = torch.tensor([
            [0.051, 22.089], [0.0, 5.809], [0.23, -14.895], [0.344, -11.808], [0.2, -14.896],
            [0.2, -11.81], [1.133, -16.511], [0.142, -20.07], [1.341, -16.496], [0.479, -20.063]
        ], device=self.device, dtype=torch.float32)

        # Exact max torques from server.js
        self.max_torques = torch.tensor([
            1500.0, 800.0, 1000.0, 800.0, 1000.0,
            800.0, 1800.0, 1500.0, 1800.0, 1500.0
        ], device=self.device, dtype=torch.float32)

        # Physics simulation constants
        self.gravity = 1000.0 # px/s^2 (Matter.js 0.001 * (1000/60)^2 * 60^2)
        self.dt = 1.0 / 60.0
        self.sub_steps = 6
        self.dt_sub = self.dt / self.sub_steps
        self.ground_y = 680.0
        self.ground_stiffness = 30000.0
        self.ground_damping = 300.0
        self.ground_friction = 0.9
        self.air_damping = 0.6 # 1 - (1-0.01)^60

        # State tensors
        self.pos = torch.zeros((num_envs, self.num_bodies, 2), device=self.device, dtype=torch.float32)
        self.vel = torch.zeros((num_envs, self.num_bodies, 2), device=self.device, dtype=torch.float32)
        self.angle = torch.zeros((num_envs, self.num_bodies), device=self.device, dtype=torch.float32)
        self.ang_vel = torch.zeros((num_envs, self.num_bodies), device=self.device, dtype=torch.float32)
        
        # Tracking per 60Hz frame displacement for observations
        self.step_vel = torch.zeros((num_envs, self.num_bodies, 2), device=self.device, dtype=torch.float32)
        self.step_ang_vel = torch.zeros((num_envs, self.num_bodies), device=self.device, dtype=torch.float32)
        self.prev_actions = torch.zeros((num_envs, 10), device=self.device, dtype=torch.float32)
        self.step_count = torch.zeros(num_envs, device=self.device, dtype=torch.long)
        self.has_landed = torch.ones(num_envs, device=self.device, dtype=torch.bool)
        self.max_steps = 500

        self.obs_dim = 41
        self.act_dim = 10

        self.reset()

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        
        n = len(env_ids)
        if n == 0:
            return self._get_obs(env_ids)

        # 95% spawn standing directly on ground to master balance and stillness
        # 5% spawn dropped from air (waist_y = 350..500) to maintain landing robustness
        is_air_drop = torch.rand(n, device=self.device) < 0.05

        waist_x = 600.0 + torch.randn(n, device=self.device) * 10.0
        waist_y = torch.zeros(n, device=self.device, dtype=torch.float32)

        ground_mask = ~is_air_drop
        if ground_mask.any():
            waist_y[ground_mask] = 588.5 + torch.randn(ground_mask.sum(), device=self.device) * 2.0
        if is_air_drop.any():
            waist_y[is_air_drop] = torch.empty(is_air_drop.sum(), device=self.device).uniform_(250.0, 500.0)

        self.pos[env_ids, 0, 0] = waist_x
        self.pos[env_ids, 0, 1] = waist_y

        # Pelvis upright with tiny perturbation
        waist_angle = torch.randn(n, device=self.device) * 0.03
        self.angle[env_ids, 0] = waist_angle

        # Target standing pose with arms in fight stance
        rel_angles = torch.zeros((n, 10), device=self.device, dtype=torch.float32)
        rel_angles[:, 0] = 0.08  # spine: torso slightly forward
        rel_angles[:, 1] = -0.05 # neck: head upright
        rel_angles[:, 2] = 0.45  # front_shoulder: forward
        rel_angles[:, 3] = -1.25 # front_elbow: bent
        rel_angles[:, 4] = 0.45  # back_shoulder: forward
        rel_angles[:, 5] = -1.25 # back_elbow: bent
        rel_angles[:, 6] = 0.00  # front_hip
        rel_angles[:, 7] = 0.00  # front_knee
        rel_angles[:, 8] = 0.00  # back_hip
        rel_angles[:, 9] = 0.00  # back_knee
        rel_angles += torch.randn((n, 10), device=self.device) * 0.02

        # Analytical Forward Kinematics placement: 0.000 anchor error on spawn
        p_ids = self.parent_indices
        c_ids = self.child_indices
        for k in range(10):
            p = p_ids[k]
            c = c_ids[k]
            self.angle[env_ids, c] = self.angle[env_ids, p] + rel_angles[:, k]
            cos_p = torch.cos(self.angle[env_ids, p])
            sin_p = torch.sin(self.angle[env_ids, p])
            cos_c = torch.cos(self.angle[env_ids, c])
            sin_c = torch.sin(self.angle[env_ids, c])

            wap_x = self.pos[env_ids, p, 0] + cos_p * self.joint_anchors_parent[k, 0] - sin_p * self.joint_anchors_parent[k, 1]
            wap_y = self.pos[env_ids, p, 1] + sin_p * self.joint_anchors_parent[k, 0] + cos_p * self.joint_anchors_parent[k, 1]

            self.pos[env_ids, c, 0] = wap_x - (cos_c * self.joint_anchors_child[k, 0] - sin_c * self.joint_anchors_child[k, 1])
            self.pos[env_ids, c, 1] = wap_y - (sin_c * self.joint_anchors_child[k, 0] + cos_c * self.joint_anchors_child[k, 1])

        self.vel[env_ids] = torch.randn((n, self.num_bodies, 2), device=self.device) * 0.5
        self.ang_vel[env_ids] = torch.randn((n, self.num_bodies), device=self.device) * 0.02
        self.step_vel[env_ids] = 0.0
        self.step_ang_vel[env_ids] = 0.0
        self.prev_actions[env_ids] = 0.0
        self.step_count[env_ids] = 0
        self.has_landed[env_ids] = ~is_air_drop

        return self._get_obs(env_ids)

    def step(self, actions):
        actions = torch.clamp(actions, -1.0, 1.0)
        dt_s = self.dt_sub
        p_ids = self.parent_indices
        c_ids = self.child_indices
        p_expand = p_ids.unsqueeze(0).expand(self.num_envs, -1)
        c_expand = c_ids.unsqueeze(0).expand(self.num_envs, -1)

        # 1. Action smoothing with low-pass EMA filter (0.7 prev + 0.3 new) matching server.js
        action_diff = actions - self.prev_actions
        smoothness_penalty = torch.mean(action_diff ** 2, dim=1) * 1.5
        smoothed_actions = self.prev_actions * 0.7 + actions * 0.3
        self.prev_actions = smoothed_actions.clone()

        # 2. Exact Matter.js joint torque delta:
        # In Matter.js: angularVelocity = (angularVelocity * 0.99) + (torque / inertia) * 277.7778
        # where torque = (action * max_torque) / 20000.0
        torques = (smoothed_actions * self.max_torques.unsqueeze(0)) / 20000.0
        delta_ang_vel = torques * 277.7778

        # Matter.js frictionAir = 0.01 per frame applied to angular velocity
        self.ang_vel = self.ang_vel * 0.99
        self.ang_vel.scatter_add_(1, p_expand, delta_ang_vel * self.inv_inertia[:, p_ids])
        self.ang_vel.scatter_add_(1, c_expand, -delta_ang_vel * self.inv_inertia[:, c_ids])

        pos_start = self.pos.clone()
        angle_start = self.angle.clone()

        for _ in range(self.sub_steps):
            # 1. Gravity & Air Damping on linear velocity
            self.vel[:, :, 1] += self.gravity * dt_s
            self.vel *= (1.0 - self.air_damping * dt_s)

            # 2. Vectorized Joint Constraint Solve
            p_pos = self.pos[:, p_ids]
            c_pos = self.pos[:, c_ids]
            p_ang = self.angle[:, p_ids]
            c_ang = self.angle[:, c_ids]

            cos_p, sin_p = torch.cos(p_ang), torch.sin(p_ang)
            cos_c, sin_c = torch.cos(c_ang), torch.sin(c_ang)

            r_p = self.joint_anchors_parent
            r_c = self.joint_anchors_child

            wap_x = p_pos[:, :, 0] + cos_p * r_p[:, 0] - sin_p * r_p[:, 1]
            wap_y = p_pos[:, :, 1] + sin_p * r_p[:, 0] + cos_p * r_p[:, 1]

            wac_x = c_pos[:, :, 0] + cos_c * r_c[:, 0] - sin_c * r_c[:, 1]
            wac_y = c_pos[:, :, 1] + sin_c * r_c[:, 0] + cos_c * r_c[:, 1]

            err_x = wac_x - wap_x
            err_y = wac_y - wap_y

            p_v = self.vel[:, p_ids]
            c_v = self.vel[:, c_ids]
            p_w = self.ang_vel[:, p_ids]
            c_w = self.ang_vel[:, c_ids]

            vp_x = p_v[:, :, 0] - p_w * (wap_y - p_pos[:, :, 1])
            vp_y = p_v[:, :, 1] + p_w * (wap_x - p_pos[:, :, 0])
            vc_x = c_v[:, :, 0] - c_w * (wac_y - c_pos[:, :, 1])
            vc_y = c_v[:, :, 1] + c_w * (wac_x - c_pos[:, :, 0])

            rel_vx = vc_x - vp_x
            rel_vy = vc_y - vp_y

            k_p, k_d = 450.0, 25.0
            imp_x = torch.clamp((k_p * err_x + k_d * rel_vx) * dt_s, -150.0, 150.0)
            imp_y = torch.clamp((k_p * err_y + k_d * rel_vy) * dt_s, -150.0, 150.0)

            vx = self.vel[:, :, 0]
            vy = self.vel[:, :, 1]
            vx.scatter_add_(1, p_expand, imp_x * self.inv_mass[:, p_ids])
            vy.scatter_add_(1, p_expand, imp_y * self.inv_mass[:, p_ids])
            vx.scatter_add_(1, c_expand, -imp_x * self.inv_mass[:, c_ids])
            vy.scatter_add_(1, c_expand, -imp_y * self.inv_mass[:, c_ids])

            # Direct position relaxation to eliminate constraint drift
            self.pos[:, c_ids, 0] -= err_x * 0.35
            self.pos[:, c_ids, 1] -= err_y * 0.35
            self.pos[:, p_ids, 0] += err_x * 0.35
            self.pos[:, p_ids, 1] += err_y * 0.35

            # 3. Exact Matter.js Joint Limits Projection
            rel_angles = torch.atan2(torch.sin(c_ang - p_ang), torch.cos(c_ang - p_ang))
            min_a = self.joint_limits[:, 0].unsqueeze(0)
            max_a = self.joint_limits[:, 1].unsqueeze(0)
            low_viol = rel_angles < min_a
            high_viol = rel_angles > max_a

            for k in range(10):
                c = c_ids[k]
                p = p_ids[k]
                self.angle[:, c] = torch.where(low_viol[:, k], self.angle[:, p] + min_a[0, k], self.angle[:, c])
                self.angle[:, c] = torch.where(high_viol[:, k], self.angle[:, p] + max_a[0, k], self.angle[:, c])
                self.ang_vel[:, c] = torch.where(low_viol[:, k] & (self.ang_vel[:, c] < self.ang_vel[:, p]), self.ang_vel[:, p], self.ang_vel[:, c])
                self.ang_vel[:, c] = torch.where(high_viol[:, k] & (self.ang_vel[:, c] > self.ang_vel[:, p]), self.ang_vel[:, p], self.ang_vel[:, c])

            # 4. Exact Ground Contact with Body Bottom Offsets (Matter.js restitution = 0)
            body_bottom_y = self.pos[:, :, 1] + self.body_bottom_offsets
            penetration = body_bottom_y - self.ground_y
            in_ground = penetration > 0.0
            depth = torch.clamp(penetration, min=0.0)
            in_g = in_ground.float()

            # Completely resolve penetration (zero restitution, solid floor)
            self.pos[:, :, 1] -= depth * in_g
            downward = (self.vel[:, :, 1] > 0.0).float()
            self.vel[:, :, 1] = self.vel[:, :, 1] * (1.0 - in_g * downward)
            friction_factor = min(self.ground_friction * 30.0 * dt_s, 0.9)
            self.vel[:, :, 0] *= (1.0 - friction_factor * in_g)

            # Numerical velocity clamping
            self.vel = torch.clamp(self.vel, -1500.0, 1500.0)
            self.ang_vel = torch.clamp(self.ang_vel, -40.0, 40.0)

            # 5. Integration: linear uses dt_s, angular distributes per-frame delta across sub_steps
            self.pos += self.vel * dt_s
            self.angle += self.ang_vel / self.sub_steps

        # Per-frame displacements matching Matter.js velocity scale
        self.step_vel = self.pos - pos_start
        self.step_ang_vel = self.angle - angle_start
        self.step_count += 1

        # Track landing for airborne envs
        f_foot_y = self.pos[:, 8, 1]
        b_foot_y = self.pos[:, 10, 1]
        grounded_now = (f_foot_y >= 650.0) | (b_foot_y >= 650.0)
        self.has_landed = self.has_landed | grounded_now

        reward = self._compute_reward(smoothed_actions, smoothness_penalty)
        dones = self._compute_dones()

        if dones.any():
            done_ids = torch.nonzero(dones, as_tuple=False).squeeze(-1)
            self.reset(done_ids)

        # Fresh observation computed AFTER reset so next policy step receives valid state
        obs = self._get_obs(torch.arange(self.num_envs, device=self.device))
        return obs, reward, dones

    def _compute_reward(self, actions, smoothness_penalty):
        waist_y = self.pos[:, 0, 1]
        torso_y = self.pos[:, 1, 1]
        head_y = self.pos[:, 2, 1]

        waist_angle = torch.atan2(torch.sin(self.angle[:, 0]), torch.cos(self.angle[:, 0]))
        torso_angle = torch.atan2(torch.sin(self.angle[:, 1]), torch.cos(self.angle[:, 1]))
        head_angle = torch.atan2(torch.sin(self.angle[:, 2]), torch.cos(self.angle[:, 2]))

        f_foot_y = self.pos[:, 8, 1]
        b_foot_y = self.pos[:, 10, 1]

        # 1. Foot ground contact: feet resting at y ≈ 657
        f_foot_dist = torch.abs(f_foot_y - 657.0)
        b_foot_dist = torch.abs(b_foot_y - 657.0)
        foot_contact_reward = torch.exp(- ((f_foot_dist + b_foot_dist) / 20.0) ** 2) * 3.0

        # 2. Standing height: waist at y ≈ 588.5
        height_reward = torch.exp(- ((waist_y - 588.5) / 20.0) ** 2) * 3.0

        # 3. Posture: pelvis upright (0.0), torso slightly forward (+0.10), head upright (0.0)
        pelvis_upright_reward = torch.exp(- (waist_angle / 0.20) ** 2) * 2.0
        torso_upright_reward = torch.exp(- ((torso_angle - 0.10) / 0.20) ** 2) * 2.0
        head_upright_reward = torch.exp(- (head_angle / 0.25) ** 2) * 1.0

        # 4. Fight position arms: shoulders forward (~0.45), elbows bent (~ -1.25)
        p_ang = self.angle[:, self.parent_indices]
        c_ang = self.angle[:, self.child_indices]
        rel_angles = torch.atan2(torch.sin(c_ang - p_ang), torch.cos(c_ang - p_ang))

        f_shoulder_rel = rel_angles[:, 2] # front_shoulder
        f_elbow_rel    = rel_angles[:, 3] # front_elbow
        b_shoulder_rel = rel_angles[:, 4] # back_shoulder
        b_elbow_rel    = rel_angles[:, 5] # back_elbow

        arm_fight_posture = (
            torch.exp(- ((f_shoulder_rel - 0.45) / 0.35) ** 2) +
            torch.exp(- ((b_shoulder_rel - 0.45) / 0.35) ** 2) +
            torch.exp(- ((f_elbow_rel + 1.25) / 0.35) ** 2) +
            torch.exp(- ((b_elbow_rel + 1.25) / 0.35) ** 2)
        ) * 0.75

        # 5. Stillness reward: reward near-zero linear speed
        waist_speed = torch.norm(self.step_vel[:, 0], dim=1)
        stillness_reward = torch.exp(- (waist_speed / 1.5) ** 2) * 2.5

        # 6. Strict anti-spinning penalty (penalize ALL rotation across all 11 bodies)
        spin_penalty = torch.clamp(torch.sum(self.step_ang_vel ** 2, dim=1) * 10.0, max=8.0)

        # 7. Strict anti-jumping penalty (penalize upward waist displacement ONLY when airborne)
        is_airborne = (f_foot_y < 650.0) & (b_foot_y < 650.0)
        upward_waist_vel = torch.clamp(-self.step_vel[:, 0, 1], min=0.0)
        jump_penalty = torch.clamp((upward_waist_vel ** 2) * 1.0, max=5.0) * is_airborne.float()

        # 8. Torque / energy penalty
        torque_penalty = torch.mean(actions ** 2, dim=1) * 0.20

        # 9. Alive reward
        alive_reward = 2.0

        total_reward = (
            alive_reward +
            height_reward +
            foot_contact_reward +
            pelvis_upright_reward +
            torso_upright_reward +
            head_upright_reward +
            arm_fight_posture +
            stillness_reward -
            spin_penalty -
            jump_penalty -
            smoothness_penalty -
            torque_penalty
        )

        return total_reward

    def _compute_dones(self):
        waist_y = self.pos[:, 0, 1]
        torso_y = self.pos[:, 1, 1]
        head_y = self.pos[:, 2, 1]

        waist_ang = torch.atan2(torch.sin(self.angle[:, 0]), torch.cos(self.angle[:, 0]))
        torso_ang = torch.atan2(torch.sin(self.angle[:, 1]), torch.cos(self.angle[:, 1]))

        f_foot_y = self.pos[:, 8, 1]
        b_foot_y = self.pos[:, 10, 1]

        # 1. Fall or collapse onto ground (standing waist is 588.5, ground is 680)
        collapse = (waist_y > 635.0) | (torso_y > 645.0) | (head_y > 630.0)

        # 2. Extreme tilt / tipping over (> 48 degrees)
        tilt = (torch.abs(waist_ang) > 0.85) | (torch.abs(torso_ang) > 0.85)

        # 3. Jumping off the ground (only active once landed or if spawned on floor)
        jumping = self.has_landed & (waist_y < 540.0) & (f_foot_y < 645.0) & (b_foot_y < 645.0)

        # 4. Violent spinning (> 0.3 rad/frame ≈ 18 rad/s)
        spinning = (torch.abs(self.step_ang_vel[:, 0]) > 0.30) | (torch.abs(self.step_ang_vel[:, 1]) > 0.30)

        # 5. Max episode duration reached
        max_reached = self.step_count >= self.max_steps

        return collapse | tilt | jumping | spinning | max_reached

    def _get_obs(self, env_ids):
        n = len(env_ids)
        cmds = torch.zeros((n, 5), device=self.device, dtype=torch.float32)

        waist_y = self.pos[env_ids, 0, 1]
        height_norm = ((self.ground_y - waist_y) / 430.0).unsqueeze(-1)

        waist_angle = self.angle[env_ids, 0]
        angle_sin_cos = torch.stack([torch.sin(waist_angle), torch.cos(waist_angle)], dim=1)

        waist_vel = self.step_vel[env_ids, 0] / 100.0
        waist_ang_vel = self.step_ang_vel[env_ids, 0].unsqueeze(-1) / 10.0

        p_ang = self.angle[env_ids][:, self.parent_indices]
        c_ang = self.angle[env_ids][:, self.child_indices]
        rel_angles = torch.atan2(torch.sin(c_ang - p_ang), torch.cos(c_ang - p_ang))

        p_w = self.step_ang_vel[env_ids][:, self.parent_indices]
        c_w = self.step_ang_vel[env_ids][:, self.child_indices]
        rel_ang_vels = (c_w - p_w) / 10.0

        # Exact distance to ground normalized by 430 matching server.js
        body_ground_dists = (self.ground_y - self.pos[env_ids, 1:, 1]) / 430.0

        obs = torch.cat([
            cmds,
            height_norm,
            angle_sin_cos,
            waist_vel,
            waist_ang_vel,
            rel_angles,
            rel_ang_vels,
            body_ground_dists
        ], dim=1)

        return obs
