import torch

class RagdollLevel1Env:
    """
    High-Performance GPU-Vectorized 2D Physics Environment for Level 1 (Standing).
    Enforces upright stance, foot ground contact, fight position posture for arms,
    and strict penalties to eliminate spinning and flying exploits.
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

        masses = torch.tensor([
            1.2, 1.5, 0.8,
            0.5, 0.4,
            0.5, 0.4,
            0.7, 0.5,
            0.7, 0.5
        ], device=self.device, dtype=torch.float32)
        
        inertia = torch.tensor([
            1.2 * 150, 1.5 * 250, 0.8 * 120,
            0.5 * 100, 0.4 * 80,
            0.5 * 100, 0.4 * 80,
            0.7 * 150, 0.5 * 120,
            0.7 * 150, 0.5 * 120
        ], device=self.device, dtype=torch.float32)

        self.mass = masses.unsqueeze(0) # (1, 11)
        self.inv_mass = (1.0 / masses).unsqueeze(0) # (1, 11)
        self.inertia = inertia.unsqueeze(0) # (1, 11)
        self.inv_inertia = (1.0 / inertia).unsqueeze(0) # (1, 11)

        self.rest_offsets = torch.tensor([
            [0.0, 0.0],
            [-0.35, -32.615],
            [-0.30, -70.49],
            [19.19, -30.98],
            [18.65, -0.75],
            [-20.12, -31.435],
            [-20.48, -1.206],
            [10.29, 27.18],
            [9.66, 68.465],
            [-11.92, 27.166],
            [-13.15, 68.435]
        ], device=self.device, dtype=torch.float32)

        self.joints = torch.tensor([
            [0, 1], [1, 2], [1, 3], [3, 4], [1, 5],
            [5, 6], [0, 7], [7, 8], [0, 9], [9, 10]
        ], device=self.device, dtype=torch.long)

        self.parent_indices = self.joints[:, 0]
        self.child_indices = self.joints[:, 1]

        self.joint_limits = torch.tensor([
            [-0.5, 0.5], [-0.6, 0.6], [-2.8, 2.8], [-2.6, 0.0], [-2.8, 2.8],
            [-2.6, 0.0], [-1.8, 1.8], [0.0, 2.6], [-1.8, 1.8], [0.0, 2.6]
        ], device=self.device, dtype=torch.float32)

        self.joint_anchors_parent = torch.tensor([
            [-0.302, -10.526], [0.051, -32.067], [19.772, -13.258], [-0.197, 18.419], [-19.567, -13.716],
            [-0.159, 18.419], [11.42, 10.67], [-0.482, 21.214], [-10.58, 10.67], [-0.749, 21.206]
        ], device=self.device, dtype=torch.float32)

        self.joint_anchors_child = torch.tensor([
            [0.051, 22.089], [0.0, 5.809], [0.23, -14.895], [0.344, -11.808], [0.2, -14.896],
            [0.2, -11.81], [1.133, -16.511], [0.142, -20.07], [1.341, -16.496], [0.479, -20.063]
        ], device=self.device, dtype=torch.float32)

        self.max_torques = torch.tensor([
            800.0, 500.0, 500.0, 400.0, 500.0,
            400.0, 1000.0, 800.0, 1000.0, 800.0
        ], device=self.device, dtype=torch.float32)

        self.gravity = 980.0
        self.dt = 1.0 / 60.0
        self.sub_steps = 6
        self.dt_sub = self.dt / self.sub_steps
        self.ground_y = 680.0
        self.ground_stiffness = 20000.0
        self.ground_damping = 200.0
        self.ground_friction = 0.8
        self.linear_damping = 0.01
        self.angular_damping = 0.02

        self.pos = torch.zeros((num_envs, self.num_bodies, 2), device=self.device, dtype=torch.float32)
        self.vel = torch.zeros((num_envs, self.num_bodies, 2), device=self.device, dtype=torch.float32)
        self.angle = torch.zeros((num_envs, self.num_bodies), device=self.device, dtype=torch.float32)
        self.ang_vel = torch.zeros((num_envs, self.num_bodies), device=self.device, dtype=torch.float32)
        self.prev_actions = torch.zeros((num_envs, 10), device=self.device, dtype=torch.float32)
        self.step_count = torch.zeros(num_envs, device=self.device, dtype=torch.long)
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

        waist_x = 600.0 + torch.randn(n, device=self.device) * 20.0
        # Spawn near standing height (240..290) so it learns upright balance directly
        waist_y = 240.0 + torch.rand(n, device=self.device) * 50.0
        waist_pos = torch.stack([waist_x, waist_y], dim=1)

        rand_angles = (torch.rand((n, self.num_bodies), device=self.device) - 0.5) * 0.2
        
        self.angle[env_ids] = rand_angles
        self.vel[env_ids] = torch.randn((n, self.num_bodies, 2), device=self.device) * 2.0
        self.ang_vel[env_ids] = torch.randn((n, self.num_bodies), device=self.device) * 0.05
        self.prev_actions[env_ids] = 0.0
        self.step_count[env_ids] = 0

        for i in range(self.num_bodies):
            offset = self.rest_offsets[i].unsqueeze(0)
            self.pos[env_ids, i] = waist_pos + offset

        return self._get_obs(env_ids)

    def step(self, actions):
        actions = torch.clamp(actions, -1.0, 1.0)
        torques = actions * self.max_torques.unsqueeze(0) # (num_envs, 10)
        dt_s = self.dt_sub

        p_ids = self.parent_indices
        c_ids = self.child_indices

        p_expand = p_ids.unsqueeze(0).expand(self.num_envs, -1)
        c_expand = c_ids.unsqueeze(0).expand(self.num_envs, -1)

        for _ in range(self.sub_steps):
            # 1. Gravity & Damping
            self.vel[:, :, 1] += self.gravity * dt_s
            self.vel *= (1.0 - self.linear_damping * dt_s)
            self.ang_vel *= (1.0 - self.angular_damping * dt_s)

            # 2. Torques (fully vectorized over 10 joints)
            self.ang_vel.scatter_add_(1, p_expand, torques * self.inv_inertia[:, p_ids] * dt_s)
            self.ang_vel.scatter_add_(1, c_expand, -torques * self.inv_inertia[:, c_ids] * dt_s)

            # 3. Vectorized Joint Constraint Solve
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

            k_p, k_d = 400.0, 20.0
            imp_x = torch.clamp((k_p * err_x + k_d * rel_vx) * dt_s, -100.0, 100.0)
            imp_y = torch.clamp((k_p * err_y + k_d * rel_vy) * dt_s, -100.0, 100.0)

            vx = self.vel[:, :, 0]
            vy = self.vel[:, :, 1]
            vx.scatter_add_(1, p_expand, imp_x * self.inv_mass[:, p_ids])
            vy.scatter_add_(1, p_expand, imp_y * self.inv_mass[:, p_ids])
            vx.scatter_add_(1, c_expand, -imp_x * self.inv_mass[:, c_ids])
            vy.scatter_add_(1, c_expand, -imp_y * self.inv_mass[:, c_ids])

            # 4. Vectorized Joint Angle Limits
            rel_angles = c_ang - p_ang
            rel_angles = torch.atan2(torch.sin(rel_angles), torch.cos(rel_angles))

            min_a = self.joint_limits[:, 0].unsqueeze(0)
            max_a = self.joint_limits[:, 1].unsqueeze(0)

            low_diff = torch.clamp(min_a - rel_angles, min=0.0)
            high_diff = torch.clamp(rel_angles - max_a, min=0.0)

            torque_corr = torch.clamp((low_diff - high_diff) * 10.0, -20.0, 20.0)
            self.ang_vel.scatter_add_(1, c_expand, torque_corr)
            self.ang_vel.scatter_add_(1, p_expand, -torque_corr)

            # 5. Vectorized Ground Contact Resolution
            penetration = self.pos[:, :, 1] - self.ground_y
            in_ground = penetration > 0.0
            depth = torch.clamp(penetration, min=0.0)

            n_force = torch.clamp(self.ground_stiffness * depth - self.ground_damping * self.vel[:, :, 1], min=0.0, max=50000.0)
            self.vel[:, :, 1] -= (n_force * self.inv_mass) * dt_s * in_ground.float()
            self.vel[:, :, 0] *= (1.0 - (self.ground_friction * dt_s * 10.0) * in_ground.float())

            # Clamp velocities for numerical stability
            self.vel = torch.clamp(self.vel, -1500.0, 1500.0)
            self.ang_vel = torch.clamp(self.ang_vel, -50.0, 50.0)

            # 6. Integrate positions & angles
            self.pos += self.vel * dt_s
            self.angle += self.ang_vel * dt_s

        self.step_count += 1
        
        # Action rate / smoothness penalty to eliminate sudden twitching and violent flailing
        action_diff = actions - self.prev_actions
        smoothness_penalty = torch.mean(action_diff ** 2, dim=1) * 0.4
        self.prev_actions = actions.clone()

        reward = self._compute_reward(actions, smoothness_penalty)
        dones = self._compute_dones()
        obs = self._get_obs(torch.arange(self.num_envs, device=self.device))

        if dones.any():
            done_ids = torch.nonzero(dones, as_tuple=False).squeeze(-1)
            self.reset(done_ids)

        return obs, reward, dones

    def _compute_reward(self, actions, smoothness_penalty):
        waist_y = self.pos[:, 0, 1]
        torso_y = self.pos[:, 1, 1]
        head_y = self.pos[:, 2, 1]
        
        waist_angle = torch.atan2(torch.sin(self.angle[:, 0]), torch.cos(self.angle[:, 0]))
        torso_angle = torch.atan2(torch.sin(self.angle[:, 1]), torch.cos(self.angle[:, 1]))

        # Ground level & foot positions (front lower leg body 8, back lower leg body 10)
        f_foot_y = self.pos[:, 8, 1]
        b_foot_y = self.pos[:, 10, 1]

        # 1. Feet Ground Contact Factor: strictly requires feet planted at y=650..665
        f_foot_dist = torch.abs(f_foot_y - 655.0)
        b_foot_dist = torch.abs(b_foot_y - 655.0)
        foot_contact_ratio = torch.clamp(1.0 - (f_foot_dist + b_foot_dist) / 120.0, min=0.0, max=1.0)

        # 2. Height Reward: Waist at standing height ~250.
        # Height reward is strictly multiplied by foot contact: jumping in mid-air yields ZERO height reward!
        height_above_ground = self.ground_y - waist_y
        target_height = 430.0 # 680 - 250
        base_height_reward = torch.exp(-((height_above_ground - target_height) / 70.0) ** 2) * 6.0
        height_reward = base_height_reward * foot_contact_ratio

        # 3. Anti-Jumping Penalties: penalize upward waist velocity and airborne feet
        is_airborne = (f_foot_y < 645.0) & (b_foot_y < 645.0)
        airborne_penalty = is_airborne.float() * 4.0
        upward_waist_vel = torch.clamp(-self.vel[:, 0, 1], min=0.0) / 100.0
        upward_penalty = (upward_waist_vel ** 2) * 2.0

        # 4. Pelvis & Torso Upright Alignment: Pelvis upright (waist angle ~ 0.0), Torso slightly forward (~ 0.1 rad)
        pelvis_upright_reward = torch.exp(- (waist_angle / 0.25) ** 2) * 2.5
        torso_upright_reward = torch.exp(- ((torso_angle - 0.1) / 0.25) ** 2) * 2.5

        # 5. Fight Position Arms Posture:
        p_ang = self.angle[:, self.parent_indices]
        c_ang = self.angle[:, self.child_indices]
        rel_angles = torch.atan2(torch.sin(c_ang - p_ang), torch.cos(c_ang - p_ang))

        f_shoulder_rel = rel_angles[:, 2] # front_shoulder
        f_elbow_rel    = rel_angles[:, 3] # front_elbow
        b_shoulder_rel = rel_angles[:, 4] # back_shoulder
        b_elbow_rel    = rel_angles[:, 5] # back_elbow

        arm_fight_posture = (
            torch.exp(- ((f_shoulder_rel - 0.5) / 0.4) ** 2) +
            torch.exp(- ((b_shoulder_rel - 0.5) / 0.4) ** 2) +
            torch.exp(- ((f_elbow_rel + 1.2) / 0.4) ** 2) +
            torch.exp(- ((b_elbow_rel + 1.2) / 0.4) ** 2)
        ) * 0.75

        # 6. Anti-Spinning Penalty (High penalty on angular velocity across all body parts)
        spin_penalty = torch.sum(self.ang_vel ** 2, dim=1) * 0.15

        # 7. Stillness Reward & Velocity Penalty: reward standing still without swaying or drifting
        waist_speed = torch.norm(self.vel[:, 0], dim=1)
        stillness_reward = torch.exp(- (waist_speed / 25.0) ** 2) * 2.0
        drift_penalty = (torch.abs(self.vel[:, 0, 0]) / 50.0) ** 2 * 0.5

        # 8. Upper Body Ground Contact Penalty (Torso, Head, Knees, Arms touching or near floor)
        non_foot_y = self.pos[:, [0, 1, 2, 3, 4, 5, 6, 7, 9], 1]
        non_foot_touch = torch.clamp((non_foot_y - (self.ground_y - 45.0)) / 25.0, min=0.0)
        upper_body_penalty = torch.sum(non_foot_touch, dim=1) * 4.0

        # 9. Energy / Torque Penalty (Encourage gentle, low-torque balance adjustments)
        torque_penalty = torch.mean(actions ** 2, dim=1) * 0.20

        # 10. Alive Reward
        alive_reward = 1.0

        total_reward = (
            height_reward +
            stillness_reward +
            pelvis_upright_reward +
            torso_upright_reward +
            arm_fight_posture +
            alive_reward -
            spin_penalty -
            airborne_penalty -
            upward_penalty -
            drift_penalty -
            upper_body_penalty -
            smoothness_penalty -
            torque_penalty
        )

        return total_reward

    def _compute_dones(self):
        waist_y = self.pos[:, 0, 1]
        torso_y = self.pos[:, 1, 1]
        head_y = self.pos[:, 2, 1]
        waist_ang_vel = torch.abs(self.ang_vel[:, 0])
        torso_ang_vel = torch.abs(self.ang_vel[:, 1])

        f_foot_y = self.pos[:, 8, 1]
        b_foot_y = self.pos[:, 10, 1]

        # Terminate if ragdoll:
        # 1. Collapses or sits (waist_y > 470)
        # 2. Upper body hits ground (torso_y > 610 or head_y > 620)
        # 3. Jumps into the air (waist_y < 210, or both feet high off the floor f_foot_y < 630 & b_foot_y < 630)
        # 4. Spins or rotates fast (waist_ang_vel > 2.8 rad/s or torso_ang_vel > 2.8 rad/s)
        # 5. Max steps reached
        crouch_or_collapse = waist_y > 470.0
        torso_ground = torso_y > (self.ground_y - 70.0)
        head_ground = head_y > (self.ground_y - 60.0)
        jumping = (waist_y < 210.0) | ((f_foot_y < 630.0) & (b_foot_y < 630.0))
        spinning = (waist_ang_vel > 2.8) | (torso_ang_vel > 2.8)
        max_reached = self.step_count >= self.max_steps

        return crouch_or_collapse | torso_ground | head_ground | jumping | spinning | max_reached

    def _get_obs(self, env_ids):
        cmds = torch.zeros((len(env_ids), 5), device=self.device, dtype=torch.float32)

        waist_y = self.pos[env_ids, 0, 1]
        height_norm = ((self.ground_y - waist_y) / 430.0).unsqueeze(-1)

        waist_angle = self.angle[env_ids, 0]
        angle_sin_cos = torch.stack([torch.sin(waist_angle), torch.cos(waist_angle)], dim=1)

        waist_vel = self.vel[env_ids, 0] / 100.0
        waist_ang_vel = self.ang_vel[env_ids, 0].unsqueeze(-1) / 10.0

        p_ang = self.angle[env_ids][:, self.parent_indices]
        c_ang = self.angle[env_ids][:, self.child_indices]
        rel_angles = torch.atan2(torch.sin(c_ang - p_ang), torch.cos(c_ang - p_ang))

        p_w = self.ang_vel[env_ids][:, self.parent_indices]
        c_w = self.ang_vel[env_ids][:, self.child_indices]
        rel_ang_vels = (c_w - p_w) / 10.0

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
