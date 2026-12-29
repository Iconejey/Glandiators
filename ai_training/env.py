import os
import json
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
            274.8, 101.0,
            274.9, 101.0,
            533.8, 213.5,
            533.8, 213.5
        ], device=self.device, dtype=torch.float32)

        self.mass = masses.unsqueeze(0) # (1, 11)
        self.inv_mass = (1.0 / masses).unsqueeze(0) # (1, 11)
        self.inertia = inertia.unsqueeze(0) # (1, 11)
        self.inv_inertia = (1.0 / inertia).unsqueeze(0) # (1, 11)

        # Distance from body centroid to lowest vertex (aligned with Matter.js bounds)
        self.body_bottom_offsets = torch.tensor([
            18.5, 26.0, 14.8,
            23.8, 19.6,
            23.8, 19.6,
            26.8, 20.4,
            26.8, 20.5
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

        # Load joint limits and target pose from target_pose_limits.json
        self._load_target_pose()

        # Local joint anchors on parent and child bodies
        self.joint_anchors_parent = torch.tensor([
            [-0.302, -10.526], [0.051, -32.067], [19.772, -13.258], [-0.197, 18.419], [-19.567, -13.716],
            [-0.159, 18.419], [11.42, 10.67], [-0.482, 21.214], [-10.58, 10.67], [-0.749, 21.206]
        ], device=self.device, dtype=torch.float32)

        self.joint_anchors_child = torch.tensor([
            [0.051, 22.089], [0.0, 5.809], [0.23, -14.895], [0.344, -11.808], [0.2, -14.896],
            [0.2, -11.81], [1.133, -16.511], [0.142, -20.07], [1.341, -16.496], [0.479, -20.063]
        ], device=self.device, dtype=torch.float32)

        # Exact max torques matching server.js
        self.max_torques = torch.tensor([
            3500.0, 800.0, 1000.0, 800.0, 1000.0,
            800.0, 2500.0, 1500.0, 2500.0, 1500.0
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

    def _load_target_pose(self):
        pose_file = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "target_pose_limits.json")
        if not os.path.exists(pose_file):
            pose_file = "target_pose_limits.json"

        target_waist_x = 600.0
        target_waist_y = 589.44
        target_waist_angle = 0.0

        joint_names = [
            "spine", "neck", "front_shoulder", "front_elbow", "back_shoulder",
            "back_elbow", "front_hip", "front_knee", "back_hip", "back_knee"
        ]

        target_angles = torch.tensor([0.0, 0.0, -0.5, -1.3, -0.4, -1.4, -0.15, 0.25, 0.10, 0.25], device=self.device, dtype=torch.float32)
        joint_limits = torch.tensor([
            [-0.8, 0.8],   # 0: spine
            [-0.6, 0.6],   # 1: neck
            [-1.8, 1.8],   # 2: front_shoulder
            [-2.4, 0.0],   # 3: front_elbow
            [-1.8, 1.8],   # 4: back_shoulder
            [-2.4, 0.0],   # 5: back_elbow
            [-1.2, 1.2],   # 6: front_hip
            [0.0, 2.4],    # 7: front_knee
            [-1.2, 1.2],   # 8: back_hip
            [0.0, 2.4]     # 9: back_knee
        ], device=self.device, dtype=torch.float32)

        if os.path.exists(pose_file):
            try:
                with open(pose_file, "r") as f:
                    data = json.load(f)
                target_waist_x = float(data.get("waist", {}).get("x", 600.0))
                target_waist_y = float(data.get("waist", {}).get("y", 589.44))
                target_waist_angle = float(data.get("waist", {}).get("angle", 0.0))

                if "joint_angles" in data:
                    for i, name in enumerate(joint_names):
                        if name in data["joint_angles"]:
                            target_angles[i] = float(data["joint_angles"][name])

                if "joint_limits" in data:
                    for i, name in enumerate(joint_names):
                        if name in data["joint_limits"]:
                            jl = data["joint_limits"][name]
                            joint_limits[i, 0] = float(jl["min"])
                            joint_limits[i, 1] = float(jl["max"])
            except Exception as e:
                print(f"Warning: could not load {pose_file}: {e}")

        self.target_waist_x = target_waist_x
        self.target_waist_y = target_waist_y
        self.target_waist_angle = target_waist_angle
        self.target_rel_angles = target_angles
        self.joint_limits = joint_limits

    def reset(self, env_ids=None):
        if env_ids is None:
            self._load_target_pose()
            env_ids = torch.arange(self.num_envs, device=self.device)
        
        n = len(env_ids)
        if n == 0:
            return self._get_obs(env_ids)

        # Diverse randomized spawn poses:
        # Mode 0: Standing upright with guard posture & slight crouch (40%)
        # Mode 1: Lying on ground (face up or face down) (25%)
        # Mode 2: Squat / deep crouch on feet (15%)
        # Mode 3: Tilted / Off-balance (10%)
        # Mode 4: Airborne drop (10%)
        mode_rand = torch.rand(n, device=self.device)
        mode_standing = mode_rand < 0.40
        mode_lying = (mode_rand >= 0.40) & (mode_rand < 0.65)
        mode_crouch = (mode_rand >= 0.65) & (mode_rand < 0.80)
        mode_tilted = (mode_rand >= 0.80) & (mode_rand < 0.90)
        mode_air = mode_rand >= 0.90

        waist_x = 600.0 + torch.randn(n, device=self.device) * 10.0
        waist_y = torch.zeros(n, device=self.device, dtype=torch.float32)
        waist_angle = torch.zeros(n, device=self.device, dtype=torch.float32)
        rel_angles = torch.zeros((n, 10), device=self.device, dtype=torch.float32)

        # Mode 0: Standing upright in target pose
        if mode_standing.any():
            k_st = mode_standing.sum()
            waist_y[mode_standing] = self.target_waist_y + torch.randn(k_st, device=self.device) * 2.0
            waist_angle[mode_standing] = self.target_waist_angle + torch.randn(k_st, device=self.device) * 0.04
            rel_angles[mode_standing] = self.target_rel_angles.unsqueeze(0).expand(k_st, -1) + torch.randn((k_st, 10), device=self.device) * 0.03

        # Mode 1: Lying flat on ground (face up or face down)
        if mode_lying.any():
            k_ly = mode_lying.sum()
            waist_y[mode_lying] = 650.0
            face_up = torch.rand(k_ly, device=self.device) < 0.5
            waist_angle[mode_lying] = torch.where(face_up, 1.57 + torch.randn(k_ly, device=self.device) * 0.1, -1.57 + torch.randn(k_ly, device=self.device) * 0.1)
            rel_angles[mode_lying] = torch.randn((k_ly, 10), device=self.device) * 0.15

        # Mode 2: Squat / deep crouch on feet
        if mode_crouch.any():
            k_cr = mode_crouch.sum()
            waist_y[mode_crouch] = 620.0
            waist_angle[mode_crouch] = torch.randn(k_cr, device=self.device) * 0.05
            rel_angles[mode_crouch, 0] = 0.15
            rel_angles[mode_crouch, 1] = -0.05
            rel_angles[mode_crouch, 2] = -0.50
            rel_angles[mode_crouch, 3] = -1.30
            rel_angles[mode_crouch, 4] = -0.40
            rel_angles[mode_crouch, 5] = -1.40
            rel_angles[mode_crouch, 6] = -0.45
            rel_angles[mode_crouch, 7] = 0.70
            rel_angles[mode_crouch, 8] = -0.45
            rel_angles[mode_crouch, 9] = 0.70

        # Mode 3: Tilted / Off-balance
        if mode_tilted.any():
            k_ti = mode_tilted.sum()
            waist_y[mode_tilted] = 595.0 + torch.randn(k_ti, device=self.device) * 8.0
            waist_angle[mode_tilted] = torch.empty(k_ti, device=self.device).uniform_(-0.4, 0.4)
            rel_angles[mode_tilted, 0] = 0.08
            rel_angles[mode_tilted, 2] = -0.50
            rel_angles[mode_tilted, 3] = -1.30
            rel_angles[mode_tilted, 4] = -0.40
            rel_angles[mode_tilted, 5] = -1.40
            rel_angles[mode_tilted, 6] = -0.18
            rel_angles[mode_tilted, 7] = 0.25
            rel_angles[mode_tilted, 8] = -0.18
            rel_angles[mode_tilted, 9] = 0.25

        # Mode 4: Airborne drop
        if mode_air.any():
            k_ai = mode_air.sum()
            waist_y[mode_air] = torch.empty(k_ai, device=self.device).uniform_(320.0, 480.0)
            waist_angle[mode_air] = torch.empty(k_ai, device=self.device).uniform_(-0.3, 0.3)
            rel_angles[mode_air, 2] = -0.50
            rel_angles[mode_air, 3] = -1.30
            rel_angles[mode_air, 4] = -0.40
            rel_angles[mode_air, 5] = -1.40
            rel_angles[mode_air, 6] = -0.18
            rel_angles[mode_air, 7] = 0.25
            rel_angles[mode_air, 8] = -0.18
            rel_angles[mode_air, 9] = 0.25

        self.pos[env_ids, 0, 0] = waist_x
        self.pos[env_ids, 0, 1] = waist_y
        self.angle[env_ids, 0] = waist_angle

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

        # Ground clamping: shift bodies above floor (ground_y = 680)
        body_bottoms = self.pos[env_ids, :, 1] + self.body_bottom_offsets
        max_penetration = torch.clamp((body_bottoms - self.ground_y).max(dim=-1).values, min=0.0)
        self.pos[env_ids, :, 1] -= max_penetration.unsqueeze(-1)

        self.vel[env_ids] = torch.randn((n, self.num_bodies, 2), device=self.device) * 0.5
        self.ang_vel[env_ids] = torch.randn((n, self.num_bodies), device=self.device) * 0.02
        self.step_vel[env_ids] = 0.0
        self.step_ang_vel[env_ids] = 0.0
        self.prev_actions[env_ids] = 0.0
        self.step_count[env_ids] = 0
        self.has_landed[env_ids] = ~mode_air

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
                viol = low_viol[:, k] | high_viol[:, k]
                if viol.any():
                    target_ang = torch.where(low_viol[:, k], self.angle[:, p] + min_a[0, k], self.angle[:, c])
                    target_ang = torch.where(high_viol[:, k], self.angle[:, p] + max_a[0, k], target_ang)
                    self.angle[:, c] = target_ang
                    self.ang_vel[:, c] = torch.where(low_viol[:, k] & (self.ang_vel[:, c] < self.ang_vel[:, p]), self.ang_vel[:, p], self.ang_vel[:, c])
                    self.ang_vel[:, c] = torch.where(high_viol[:, k] & (self.ang_vel[:, c] > self.ang_vel[:, p]), self.ang_vel[:, p], self.ang_vel[:, c])

                    # Maintain exact anchor alignment around joint pivot (zero constraint stretching)
                    cos_p_k = torch.cos(self.angle[:, p])
                    sin_p_k = torch.sin(self.angle[:, p])
                    pivot_x = self.pos[:, p, 0] + cos_p_k * r_p[k, 0] - sin_p_k * r_p[k, 1]
                    pivot_y = self.pos[:, p, 1] + sin_p_k * r_p[k, 0] + cos_p_k * r_p[k, 1]

                    cos_c_k = torch.cos(target_ang)
                    sin_c_k = torch.sin(target_ang)
                    new_c_x = pivot_x - (cos_c_k * r_c[k, 0] - sin_c_k * r_c[k, 1])
                    new_c_y = pivot_y - (sin_c_k * r_c[k, 0] + cos_c_k * r_c[k, 1])

                    self.pos[:, c, 0] = torch.where(viol, new_c_x, self.pos[:, c, 0])
                    self.pos[:, c, 1] = torch.where(viol, new_c_y, self.pos[:, c, 1])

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

        # Final joint limits projection at step completion (exact Matter.js synchronization)
        p_ang = self.angle[:, self.parent_indices]
        c_ang = self.angle[:, self.child_indices]
        rel_angles = torch.atan2(torch.sin(c_ang - p_ang), torch.cos(c_ang - p_ang))
        min_a = self.joint_limits[:, 0].unsqueeze(0)
        max_a = self.joint_limits[:, 1].unsqueeze(0)
        low_viol = rel_angles < min_a
        high_viol = rel_angles > max_a
        for k in range(10):
            c = c_ids[k]
            p = p_ids[k]
            viol = low_viol[:, k] | high_viol[:, k]
            if viol.any():
                target_ang = torch.where(low_viol[:, k], self.angle[:, p] + min_a[0, k], self.angle[:, c])
                target_ang = torch.where(high_viol[:, k], self.angle[:, p] + max_a[0, k], target_ang)
                self.angle[:, c] = target_ang
                self.ang_vel[:, c] = torch.where(low_viol[:, k] & (self.ang_vel[:, c] < self.ang_vel[:, p]), self.ang_vel[:, p], self.ang_vel[:, c])
                self.ang_vel[:, c] = torch.where(high_viol[:, k] & (self.ang_vel[:, c] > self.ang_vel[:, p]), self.ang_vel[:, p], self.ang_vel[:, c])

                # Maintain exact anchor alignment around joint pivot (zero constraint stretching)
                cos_p_k = torch.cos(self.angle[:, p])
                sin_p_k = torch.sin(self.angle[:, p])
                pivot_x = self.pos[:, p, 0] + cos_p_k * r_p[k, 0] - sin_p_k * r_p[k, 1]
                pivot_y = self.pos[:, p, 1] + sin_p_k * r_p[k, 0] + cos_p_k * r_p[k, 1]

                cos_c_k = torch.cos(target_ang)
                sin_c_k = torch.sin(target_ang)
                new_c_x = pivot_x - (cos_c_k * r_c[k, 0] - sin_c_k * r_c[k, 1])
                new_c_y = pivot_y - (sin_c_k * r_c[k, 0] + cos_c_k * r_c[k, 1])

                self.pos[:, c, 0] = torch.where(viol, new_c_x, self.pos[:, c, 0])
                self.pos[:, c, 1] = torch.where(viol, new_c_y, self.pos[:, c, 1])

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
        waist_x = self.pos[:, 0, 0]
        torso_y = self.pos[:, 1, 1]
        head_y = self.pos[:, 2, 1]

        waist_angle = torch.atan2(torch.sin(self.angle[:, 0]), torch.cos(self.angle[:, 0]))
        torso_angle = torch.atan2(torch.sin(self.angle[:, 1]), torch.cos(self.angle[:, 1]))
        head_angle = torch.atan2(torch.sin(self.angle[:, 2]), torch.cos(self.angle[:, 2]))

        f_foot_y = self.pos[:, 8, 1] + 23.0
        f_foot_x = self.pos[:, 8, 0]
        b_foot_y = self.pos[:, 10, 1] + 23.0
        b_foot_x = self.pos[:, 10, 0]

        # 1. Progressive Standup Gradient (continuous upward potential from floor to standing):
        # Monotonic, unbroken gradient: rewarded for lifting head, uprighting torso, and lifting waist
        head_elevation = torch.clamp((self.ground_y - head_y - 20.0) / 145.0, min=0.0, max=1.0)
        waist_elevation = torch.clamp((self.ground_y - waist_y - 15.0) / 74.0, min=0.0, max=1.0)
        torso_upright = torch.clamp(torch.cos(torso_angle), min=0.0, max=1.0)
        waist_upright = torch.clamp(torch.cos(waist_angle), min=0.0, max=1.0)

        # 2. Dynamic Center of Mass (COM) Balance over Base of Support:
        # Calculates true physical COM across all 11 bodies
        com_x = torch.sum(self.pos[:, :, 0] * self.mass, dim=1) / torch.sum(self.mass)
        feet_center_x = 0.5 * (f_foot_x + b_foot_x)
        com_dist = torch.abs(com_x - feet_center_x)
        com_support = torch.exp(- (com_dist / 28.0) ** 2)
        com_balance = com_support

        # Standup progress reward is gated by COM support to prevent levitation or impossible leaning stances
        standup_progress_reward = (
            head_elevation * 2.5 +
            waist_elevation * 2.5 +
            torso_upright * 1.5 +
            waist_upright * 0.5
        ) * (0.2 + 0.8 * com_support)

        # Penalty if center of mass is detached from feet support base
        com_offset_penalty = torch.clamp((com_dist - 35.0) / 15.0, min=0.0, max=3.0) * 2.5

        # 3. Ground Contact & Vertical Support:
        f_contact = torch.clamp((f_foot_y - 655.0) / 20.0, min=0.0, max=1.0)
        b_contact = torch.clamp((b_foot_y - 655.0) / 20.0, min=0.0, max=1.0)
        both_feet_contact = f_contact * b_contact

        f_leg_vertical = torch.clamp(torch.cos(self.angle[:, 8]), min=0.0, max=1.0)
        b_leg_vertical = torch.clamp(torch.cos(self.angle[:, 10]), min=0.0, max=1.0)
        legs_vertical = 0.5 * (f_leg_vertical + b_leg_vertical)

        waist_above_feet = torch.clamp((0.5 * (f_foot_y + b_foot_y) - waist_y - 20.0) / 60.0, min=0.0, max=1.0)

        # Standing quality: near 1.0 when feet on ground, legs upright, waist high, COM balanced
        standing_quality = both_feet_contact * legs_vertical * waist_above_feet * com_balance

        # 4. Joint relative angles:
        p_ang = self.angle[:, self.parent_indices]
        c_ang = self.angle[:, self.child_indices]
        rel_angles = torch.atan2(torch.sin(c_ang - p_ang), torch.cos(c_ang - p_ang))

        # Target Pose Matching across ALL 10 joints:
        target_diff = torch.atan2(
            torch.sin(rel_angles - self.target_rel_angles.unsqueeze(0)),
            torch.cos(rel_angles - self.target_rel_angles.unsqueeze(0))
        )
        joint_matches = torch.exp(- (target_diff / 0.35) ** 2)
        pose_match_reward = torch.mean(joint_matches, dim=1) * 3.5

        # 5. Precision Standing, Waist Angle, & Stillness:
        height_precision = torch.exp(- ((waist_y - self.target_waist_y) / 16.0) ** 2)
        waist_angle_err = torch.atan2(
            torch.sin(self.angle[:, 0] - self.target_waist_angle),
            torch.cos(self.angle[:, 0] - self.target_waist_angle)
        )
        waist_orient = torch.exp(- (waist_angle_err / 0.35) ** 2)
        standing_bonus = standing_quality * (3.0 + height_precision * 3.0 + waist_orient * 1.5)

        waist_speed = torch.norm(self.step_vel[:, 0], dim=1)
        stillness_bonus = standing_quality * torch.exp(- (waist_speed / 2.0) ** 2) * 1.5

        # 6. Penalties for arms reaching skyward:
        f_forearm_y = self.pos[:, 4, 1]
        b_forearm_y = self.pos[:, 6, 1]
        f_arm_sky = torch.clamp((head_y - f_forearm_y) / 20.0, min=0.0, max=3.0)
        b_arm_sky = torch.clamp((head_y - b_forearm_y) / 20.0, min=0.0, max=3.0)
        sky_arm_penalty = torso_upright * (f_arm_sky + b_arm_sky) * 1.5

        # 7. Joint Limit Proximity & Action Saturation Penalties:
        # Strongly penalizes slamming servos into mechanical stops to prevent angle-locking exploits
        min_limits = self.joint_limits[:, 0].unsqueeze(0)
        max_limits = self.joint_limits[:, 1].unsqueeze(0)
        near_min = torch.relu(min_limits + 0.06 - rel_angles)
        near_max = torch.relu(rel_angles - (max_limits - 0.06))
        joint_limit_penalty = torch.sum(near_min + near_max, dim=1) * 2.5

        action_saturation_penalty = torch.mean(torch.clamp(torch.abs(actions) - 0.88, min=0.0) * 10.0, dim=1) * 2.0

        # 8. Spin & Jump Penalties:
        spin_penalty = torch.clamp(torch.sum(self.step_ang_vel ** 2, dim=1) * 6.0, max=5.0)
        is_airborne = (f_foot_y < 650.0) & (b_foot_y < 650.0)
        upward_waist_vel = torch.clamp(-self.step_vel[:, 0, 1], min=0.0)
        jump_penalty = torch.clamp((upward_waist_vel ** 2) * 1.0, max=5.0) * is_airborne.float()

        # 9. Energy & Alive:
        torque_penalty = torch.mean(actions ** 2, dim=1) * 0.10
        alive_reward = 1.0

        total_reward = (
            alive_reward +
            standup_progress_reward +
            standing_bonus +
            pose_match_reward +
            stillness_bonus -
            sky_arm_penalty -
            joint_limit_penalty -
            action_saturation_penalty -
            com_offset_penalty -
            spin_penalty -
            jump_penalty -
            smoothness_penalty -
            torque_penalty
        )

        return total_reward

    def _compute_dones(self):
        waist_x = self.pos[:, 0, 0]
        waist_y = self.pos[:, 0, 1]

        # 1. Out of bounds (horizontal bounds 250..950, extreme sky flight waist_y < 300)
        out_of_bounds = (waist_x < 250.0) | (waist_x > 950.0) | (waist_y < 300.0)

        # 2. Violent uncontrolled spinning (> 0.7 rad/frame ≈ 42 rad/s)
        violent_spinning = (torch.abs(self.step_ang_vel[:, 0]) > 0.70) | (torch.abs(self.step_ang_vel[:, 1]) > 0.70)

        # 3. Max episode duration reached
        max_reached = self.step_count >= self.max_steps

        return out_of_bounds | violent_spinning | max_reached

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
