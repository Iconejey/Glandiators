import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import mujocoModule from 'mujoco-js';
import { generateMJCF } from './generate_mjcf.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// NASA Neutral Body Posture (NBP) equilibrium angles loosely modeled after microgravity relaxed posture
export const NASA_NEUTRAL_POSTURE = {
	neck: 0.0,
	spine: 0.08,
	front_shoulder: -0.85,
	front_elbow: -1.15,
	back_shoulder: -0.85,
	back_elbow: -1.15,
	front_hip: -0.45,
	front_knee: 0.5,
	back_hip: -0.45,
	back_knee: 0.5
};

// Biomechanical passive tension (viscoelastic restoring stiffness Nm/rad)
// Arms are tuned light (0.6 and 0.25 Nm/rad) so gravity hangs them relaxed naturally
export const PASSIVE_STIFFNESS = {
	spine: 4.0,
	neck: 1.5,
	front_shoulder: 0.6,
	back_shoulder: 0.6,
	front_elbow: 0.25,
	back_elbow: 0.25,
	front_hip: 3.5,
	back_hip: 3.5,
	front_knee: 2.0,
	back_knee: 2.0
};

// Soft joint stop buffer angles (rad) over which progressive counter-force and braking apply
export const SOFT_LIMIT_MARGINS = {
	neck: 0.18,
	spine: 0.22,
	front_shoulder: 0.35,
	back_shoulder: 0.35,
	front_elbow: 0.35,
	back_elbow: 0.35,
	front_hip: 0.35,
	back_hip: 0.35,
	front_knee: 0.35,
	back_knee: 0.35
};

export class MujocoSimulation {
	constructor() {
		this.mujoco = null;
		this.model = null;
		this.data = null;
		this.skeleton = null;
		this.limits = null;

		this.bodyIds = {};
		this.jointIds = {};
		this.actuatorIds = {};

		this.grabbedBodyId = null;
		this.grabTarget = null;
		this.prevGrabPos = null;

		this.isModelEnabled = true;
		this.rawStage1Mode = false;
		this.orderedJoints = ['neck', 'spine', 'front_shoulder', 'front_elbow', 'back_shoulder', 'back_elbow', 'front_hip', 'front_knee', 'back_hip', 'back_knee'];

		// Active Ragdoll Blending: 0.0 = animated control, 1.0 = full ragdoll
		this.ragdollBlend = 0.0;
		this.ragdollRecoveryRate = 0.6; // Blends back to control over ~1.6s

		// Unified 3-state control system ('UNCONSCIOUS', 'RECOVERING', 'STANDING')
		this.fighterState = 'STANDING';
		this.unconsciousTimer = 0.0;
		this.unconsciousDuration = 1.0;
		this.verticalPullPercent = 0;
		this.waistId = null;
		this.torsoId = null;
	}

	setRawStage1Mode(enabled) {
		this.rawStage1Mode = Boolean(enabled);
		if (this.rawStage1Mode) {
			this.ragdollBlend = 0.0;
		}
	}

	async init() {
		const skelPath = path.join(__dirname, 'fighter_skeleton.json');
		const limitsPath = path.join(__dirname, 'target_pose_limits.json');
		this.skeleton = JSON.parse(fs.readFileSync(skelPath, 'utf8'));
		this.limits = JSON.parse(fs.readFileSync(limitsPath, 'utf8'));

		const xmlPath = path.join(__dirname, 'fighter.xml');
		let xml;
		if (fs.existsSync(xmlPath)) {
			xml = fs.readFileSync(xmlPath, 'utf8');
		} else {
			xml = generateMJCF();
			fs.writeFileSync(xmlPath, xml);
		}

		this.mujoco = await (mujocoModule.default ? mujocoModule.default() : mujocoModule());
		this.mujoco.FS.writeFile('/fighter.xml', xml);
		this.model = this.mujoco.MjModel.loadFromXML('/fighter.xml');
		this.data = new this.mujoco.MjData(this.model);

		// Cache IDs
		const objBody = this.mujoco.mjtObj.mjOBJ_BODY.value;
		for (const name of Object.keys(this.skeleton.body_parts)) {
			this.bodyIds[name] = this.mujoco.mj_name2id(this.model, objBody, name);
		}

		const objJoint = this.mujoco.mjtObj.mjOBJ_JOINT.value;
		for (const name of ['root_x', 'root_z', 'root_rot', ...this.orderedJoints]) {
			this.jointIds[name] = this.mujoco.mj_name2id(this.model, objJoint, name);
		}

		const objActuator = this.mujoco.mjtObj.mjOBJ_ACTUATOR.value;
		for (const name of this.orderedJoints) {
			this.actuatorIds[name] = this.mujoco.mj_name2id(this.model, objActuator, `${name}_act`);
		}

		const objGeom = this.mujoco.mjtObj.mjOBJ_GEOM.value;
		this.frontFootGeom = this.mujoco.mj_name2id(this.model, objGeom, 'front_lowerleg_geom_1');
		this.backFootGeom = this.mujoco.mj_name2id(this.model, objGeom, 'back_lowerleg_geom_1');

		// Perturbation object for native wobble-free mouse dragging
		this.pert = new this.mujoco.MjvPerturb();
		if (this.model.vis && this.model.vis.map) {
			this.model.vis.map.stiffness = 1000.0;
			this.model.vis.map.stiffnessrot = 1000.0;
		}

		this.waistId = this.bodyIds['waist'];
		this.torsoId = this.bodyIds['torso'];

		this.reset();
	}

	reset() {
		if (!this.model || !this.data) return;

		// Zero state
		this.data.qpos.fill(0);
		this.data.qvel.fill(0);
		this.data.qacc.fill(0);
		this.data.ctrl.fill(0);
		if (this.data.xfrc_applied) this.data.xfrc_applied.fill(0);

		// Waist root
		const wx = (this.limits.waist.x - 600) * 0.01;
		const wz = (680 - this.limits.waist.y) * 0.01 - 0.8656;
		const wRot = this.limits.waist.angle;

		this.data.qpos[0] = wx;
		this.data.qpos[1] = wz;
		this.data.qpos[2] = wRot;

		// Joint angles
		for (const jname of this.orderedJoints) {
			const jId = this.jointIds[jname];
			const qposAdr = this.model.jnt_qposadr[jId];
			const val = this.limits.joint_angles[jname] ?? 0.0;
			this.data.qpos[qposAdr] = val;

			const actId = this.actuatorIds[jname];
			if (actId >= 0) {
				this.data.ctrl[actId] = this.isModelEnabled ? val : 0.0;
			}
		}

		this.grabbedBodyId = null;
		this.grabOffset = null;
		if (this.pert) {
			this.pert.active = 0;
		}

		this.setModelEnabled(this.isModelEnabled);
		this.mujoco.mj_forward(this.model, this.data);

		// Reset state tracking
		this.unconsciousTimer = 0.0;
		this.verticalPullPercent = 0;
		const waistId = this.waistId ?? this.bodyIds['waist'];
		const torsoId = this.torsoId ?? this.bodyIds['torso'];
		if (waistId !== undefined && torsoId !== undefined) {
			const waistZ = this.data.xpos[waistId * 3 + 2];
			const torsoUpZ = this.data.xmat[torsoId * 9 + 8];
			this.fighterState = waistZ < 0.7 || torsoUpZ <= 0.5 ? 'RECOVERING' : 'STANDING';
		} else {
			this.fighterState = 'STANDING';
		}
	}

	setModelEnabled(enabled) {
		this.isModelEnabled = !!enabled;
		if (this.model && this.mujoco) {
			if (!this.isModelEnabled) {
				this.model.opt.disableflags |= this.mujoco.mjtDisableBit.mjDSBL_ACTUATION.value;
				if (this.data && this.data.ctrl) {
					this.data.ctrl.fill(0);
				}
			} else {
				this.model.opt.disableflags &= ~this.mujoco.mjtDisableBit.mjDSBL_ACTUATION.value;
			}
		}
	}

	grab(partName, x, y) {
		const bid = this.bodyIds[partName];
		if (bid !== undefined && bid >= 0 && this.pert) {
			this.grabbedBodyId = bid;

			// Initialize perturbation on selected body
			this.pert.select = bid;
			this.pert.active = this.mujoco.mjtPertBit.mjPERT_TRANSLATE.value;

			// Force applied through COM prevents eccentric spin torque and joint-limit whipping
			this.pert.localpos[0] = 0;
			this.pert.localpos[1] = 0;
			this.pert.localpos[2] = 0;

			// Kinematic apparent mass
			const inv0 = this.model.body_invweight0 ? this.model.body_invweight0[2 * bid] : 0;
			this.pert.localmass = inv0 > 0 ? 1.0 / inv0 : this.model.body_mass ? this.model.body_mass[bid] : 10.0;

			// Preserve mouse-to-COM grab offset in world coordinates so there is no snap
			const clickWorldX = (x - 600) * 0.01;
			const clickWorldZ = (680 - y) * 0.01;
			const comX = this.data.xpos ? this.data.xpos[bid * 3 + 0] : clickWorldX;
			const comZ = this.data.xpos ? this.data.xpos[bid * 3 + 2] : clickWorldZ;

			this.grabOffset = {
				x: clickWorldX - comX,
				z: clickWorldZ - comZ
			};

			this.pert.refselpos[0] = comX;
			this.pert.refselpos[1] = 0;
			this.pert.refselpos[2] = comZ;
		}
	}

	drag(x, y) {
		if (this.grabbedBodyId !== null && this.pert && this.pert.active) {
			const targetWorldX = (x - 600) * 0.01;
			const targetWorldZ = (680 - y) * 0.01;
			const ox = this.grabOffset ? this.grabOffset.x : 0;
			const oz = this.grabOffset ? this.grabOffset.z : 0;

			this.pert.refselpos[0] = targetWorldX - ox;
			this.pert.refselpos[1] = 0;
			this.pert.refselpos[2] = targetWorldZ - oz;
		}
	}

	release(releaseVx = 0, releaseVy = 0) {
		const speed = Math.hypot(releaseVx, releaseVy);
		// If released with significant velocity, convert to dynamic impact fling
		if (speed > 100 && this.grabbedBodyId !== null) {
			const fx = releaseVx * 0.04;
			const fz = -releaseVy * 0.04;
			const bodyName = Object.keys(this.bodyIds).find(k => this.bodyIds[k] === this.grabbedBodyId) || 'torso';
			this.applyImpact(bodyName, fx, fz);
		}

		if (this.pert) {
			this.pert.active = 0;
		}
		if (this.data && this.data.xfrc_applied) {
			this.data.xfrc_applied.fill(0);
		}
		this.grabbedBodyId = null;
		this.grabOffset = null;
	}

	addJointVelocity(jointName, deltaV) {
		const jid = this.jointIds[jointName];
		if (jid === undefined) return;
		const dofAdr = this.model.jnt_dofadr[jid];
		if (dofAdr !== undefined && this.data && this.data.qvel) {
			this.data.qvel[dofAdr] += deltaV;
		}
	}

	applyImpact(bodyName, forceX, forceZ, options = {}) {
		if (!this.model || !this.data) return;
		const bid = this.bodyIds[bodyName] !== undefined ? this.bodyIds[bodyName] : this.bodyIds['torso'];
		if (bid === undefined) return;

		// 1. Linear impulse applied to body/root
		const mass = (this.model.body_mass && this.model.body_mass[bid]) || 5.0;
		const dvx = forceX / mass;
		const dvz = forceZ / mass;

		this.data.qvel[0] += dvx;
		this.data.qvel[1] += dvz;

		// 2. Rotational Impact Impulses
		// Coupled linear body impacts with randomized rotational impulses on shoulders and legs
		// (e.g. throwing arms back while feet resist on ground so legs swing forward)
		const dir = Math.sign(forceX) || 1;
		const intensity = Math.min(3.0, Math.hypot(forceX, forceZ) / 25.0);

		// Throw arms back
		const shoulderDir = -dir;
		this.addJointVelocity('front_shoulder', shoulderDir * (4.0 + 3.0 * Math.random()) * intensity);
		this.addJointVelocity('back_shoulder', shoulderDir * (3.5 + 3.0 * Math.random()) * intensity);
		this.addJointVelocity('front_elbow', -dir * (2.0 + 2.0 * Math.random()) * intensity);
		this.addJointVelocity('back_elbow', -dir * (2.0 + 2.0 * Math.random()) * intensity);

		// Spine and neck reaction
		this.addJointVelocity('spine', -dir * (2.5 + 2.0 * Math.random()) * intensity);
		this.addJointVelocity('neck', -dir * (3.0 + 2.5 * Math.random()) * intensity);

		// Legs swing forward / kick dynamically
		const legDir = dir;
		this.addJointVelocity('front_hip', legDir * (3.0 + 2.0 * Math.random()) * intensity);
		this.addJointVelocity('back_hip', legDir * (2.5 + 2.0 * Math.random()) * intensity);
		this.addJointVelocity('front_knee', -legDir * (2.0 + 2.0 * Math.random()) * intensity);
		this.addJointVelocity('back_knee', -legDir * (2.0 + 2.0 * Math.random()) * intensity);

		// Trigger active ragdoll blend on heavy hits (bypassed in raw Stage 1 mode)
		if (this.rawStage1Mode) {
			this.ragdollBlend = 0.0;
		} else if (this.isModelEnabled) {
			this.ragdollBlend = Math.min(1.0, this.ragdollBlend + 0.35 * intensity);
		}

		// Critical hit / KO detection: triggers UNCONSCIOUS pure ragdoll state for configurable duration (default 1.0s)
		const forceMag = Math.hypot(forceX, forceZ);
		const isCritical = Boolean(options.critical || options.isCritical || options.knockout || forceMag >= 150.0);
		if (isCritical) {
			const dur = typeof options.unconsciousDuration === 'number' && options.unconsciousDuration > 0 ? options.unconsciousDuration : 1.0;
			this.setUnconscious(dur);
		}
	}

	setUnconscious(duration = Infinity) {
		this.fighterState = 'UNCONSCIOUS';
		this.unconsciousTimer = typeof duration === 'number' ? Math.max(0.0, duration) : Infinity;
		// AI model actions: OFF (disable actuation so joints go completely limp / pure ragdoll)
		if (this.model && this.mujoco) {
			this.model.opt.disableflags |= this.mujoco.mjtDisableBit.mjDSBL_ACTUATION.value;
			if (this.data && this.data.ctrl) {
				this.data.ctrl.fill(0);
			}
		}
	}

	toggleUnconscious() {
		if (this.fighterState === 'UNCONSCIOUS') {
			this.unconsciousTimer = 0.0;
			const waistId = this.waistId ?? this.bodyIds['waist'];
			const torsoId = this.torsoId ?? this.bodyIds['torso'];
			const waistZ = this.data.xpos[waistId * 3 + 2];
			const torsoUpZ = this.data.xmat[torsoId * 9 + 8];
			this.fighterState = waistZ < 0.7 || torsoUpZ <= 0.5 ? 'RECOVERING' : 'STANDING';
			if (this.isModelEnabled && this.model && this.mujoco) {
				this.model.opt.disableflags &= ~this.mujoco.mjtDisableBit.mjDSBL_ACTUATION.value;
			}
		} else {
			this.setUnconscious(Infinity);
		}
		return this.fighterState;
	}

	setFighterState(state, duration = 1.0) {
		if (state === 'UNCONSCIOUS') {
			this.setUnconscious(duration);
		} else if (state === 'RECOVERING' || state === 'STANDING') {
			this.fighterState = state;
			this.unconsciousTimer = 0.0;
			if (this.isModelEnabled && this.model && this.mujoco) {
				this.model.opt.disableflags &= ~this.mujoco.mjtDisableBit.mjDSBL_ACTUATION.value;
			}
		}
	}

	setRagdollBlend(blend) {
		if (this.rawStage1Mode) {
			this.ragdollBlend = 0.0;
			return;
		}
		this.ragdollBlend = Math.max(0.0, Math.min(1.0, blend));
	}

	applySoftJointLimitsAndPassiveTension() {
		if (!this.model || !this.data || !this.data.qfrc_applied) return;

		for (const [name, jid] of Object.entries(this.jointIds)) {
			// Skip unlimited root DOFs (root_x, root_z, root_rot) so the pelvis has no artificial tether
			if (this.model.jnt_limited && !this.model.jnt_limited[jid]) continue;

			const qposAdr = this.model.jnt_qposadr[jid];
			const dofAdr = this.model.jnt_dofadr[jid];
			if (qposAdr === undefined || dofAdr === undefined) continue;

			const q = this.data.qpos[qposAdr];
			const v = this.data.qvel[dofAdr];

			// SOFT JOINT STOP ANGLES (Progressive Deceleration & Cushioning near limits)
			// Passive tension toward NASA neutral body posture is computed natively in MuJoCo
			// via jnt_stiffness, jnt_damping, and jnt_springref in fighter.xml.
			const qMin = this.model.jnt_range[jid * 2 + 0];
			const qMax = this.model.jnt_range[jid * 2 + 1];
			const margin = SOFT_LIMIT_MARGINS[name] || 0.3;

			let tauLimit = 0.0;
			const kStop = 35.0; // Progressive counter-torque scale (Nm)
			const cStart = 8.0; // Active deceleration damping scale (Nms/rad)

			// Near Upper Stop Angle (approaching qMax)
			if (q > qMax - margin) {
				const penetration = q - (qMax - margin);
				const alpha = Math.min(2.0, penetration / margin);
				tauLimit -= kStop * (alpha * alpha);
				if (v > 0) {
					tauLimit -= cStart * alpha * v;
				}
			}
			// Near Lower Stop Angle (approaching qMin)
			else if (q < qMin + margin) {
				const penetration = qMin + margin - q;
				const alpha = Math.min(2.0, penetration / margin);
				tauLimit += kStop * (alpha * alpha);
				if (v < 0) {
					tauLimit -= cStart * alpha * v;
				}
			}

			this.data.qfrc_applied[dofAdr] = tauLimit;
		}
	}

	updatePoseJoint(jointName, angle) {
		if (this.limits.joint_angles[jointName] !== undefined) {
			this.limits.joint_angles[jointName] = angle;
			const actId = this.actuatorIds[jointName];
			if (actId >= 0) {
				this.data.ctrl[actId] = angle;
			}
		}
	}

	updateWaist(x, y, angle) {
		this.limits.waist.x = x;
		this.limits.waist.y = y;
		this.limits.waist.angle = angle;
		this.data.qpos[0] = (x - 600) * 0.01;
		this.data.qpos[1] = (680 - y) * 0.01 - 0.8656;
		this.data.qpos[2] = angle;
		this.mujoco.mj_forward(this.model, this.data);
	}

	step() {
		if (!this.model || !this.data) return;

		const dt = 0.016; // 60 FPS control step interval (4 * 0.004s)

		// 1. Handle UNCONSCIOUS state & timer (only auto-expires if duration was finite, e.g. from impacts)
		if (this.fighterState === 'UNCONSCIOUS') {
			if (Number.isFinite(this.unconsciousTimer) && this.unconsciousTimer > 0) {
				this.unconsciousTimer -= dt;
				if (this.unconsciousTimer <= 0) {
					this.unconsciousTimer = 0.0;
					this.fighterState = 'RECOVERING';
					// When conscious, re-enable model actuation if model is enabled
					if (this.isModelEnabled && this.model && this.mujoco) {
						this.model.opt.disableflags &= ~this.mujoco.mjtDisableBit.mjDSBL_ACTUATION.value;
					}
				}
			}
		}

		// 2. State transition check for conscious states
		const waistId = this.waistId ?? this.bodyIds['waist'];
		const torsoId = this.torsoId ?? this.bodyIds['torso'];
		const waistZ = this.data.xpos[waistId * 3 + 2];
		const torsoUpZ = this.data.xmat[torsoId * 9 + 8];
		const torsoUpX = this.data.xmat[torsoId * 9 + 6];

		if (this.fighterState !== 'UNCONSCIOUS') {
			if (waistZ < 0.7 || torsoUpZ <= 0.5) {
				this.fighterState = 'RECOVERING';
			} else {
				this.fighterState = 'STANDING';
			}
		}

		// 3. Progressive vertical pull assist (exact curve matching env.py)
		let assistFz = 0.0;
		let assistTy = 0.0;
		if (this.fighterState === 'RECOVERING') {
			const s = Math.max(0.0, Math.min(1.0, (0.7 - waistZ) / 0.5));
			const smoothS = s * s * (3.0 - 2.0 * s);
			assistFz = 250.0 * smoothS;
			assistTy = Math.max(-30.0, Math.min(30.0, 40.0 * torsoUpX * (1.0 - torsoUpZ)));
			this.verticalPullPercent = Math.round(smoothS * 100);
		} else {
			this.verticalPullPercent = 0;
		}

		// 4 substeps of 0.004s = 0.016s per frame (~60 FPS)
		for (let s = 0; s < 4; s++) {
			// Apply soft joint limits & passive tension to generalized forces
			this.applySoftJointLimitsAndPassiveTension();

			if (this.data && this.data.xfrc_applied) {
				this.data.xfrc_applied.fill(0);
			}

			if (this.grabbedBodyId !== null && this.pert && this.pert.active) {
				this.mujoco.mjv_applyPerturbForce(this.model, this.data, this.pert);

				// Safety clamp force magnitude to avoid numerical divergence under extreme mouse movement
				const offset = this.grabbedBodyId * 6;
				const fx = this.data.xfrc_applied[offset + 0];
				const fz = this.data.xfrc_applied[offset + 2];
				const fn = Math.hypot(fx, fz);
				const maxForce = 5000.0;
				if (fn > maxForce) {
					this.data.xfrc_applied[offset + 0] = (fx / fn) * maxForce;
					this.data.xfrc_applied[offset + 2] = (fz / fn) * maxForce;
				}
			}

			// Apply recovery assist on torso
			if (assistFz > 0 || assistTy !== 0) {
				const offset = torsoId * 6;
				this.data.xfrc_applied[offset + 2] += assistFz;
				this.data.xfrc_applied[offset + 4] += assistTy;
			}

			this.mujoco.mj_step(this.model, this.data);
		}

		if (this.data && this.data.xfrc_applied) {
			this.data.xfrc_applied.fill(0);
		}

		// Active ragdoll recovery
		if (this.rawStage1Mode) {
			this.ragdollBlend = 0.0;
		} else if (this.isModelEnabled && this.ragdollBlend > 0) {
			this.ragdollBlend = Math.max(0.0, this.ragdollBlend - this.ragdollRecoveryRate * 0.016);
		}

		// Safeguard: sanitize velocities to prevent runaway feedback (allows fast mouse flicks up to 100 rad/s)
		const nv = this.model.nv;
		for (let d = 0; d < nv; d++) {
			const v = this.data.qvel[d];
			if (!Number.isFinite(v)) {
				this.data.qvel[d] = 0.0;
			} else if (Math.abs(v) > 100.0) {
				this.data.qvel[d] = Math.sign(v) * 100.0;
			}
		}

		// Check for runaway position (e.g. shot to space) or NaN coordinates
		const currWaistZ = this.data.xpos ? this.data.xpos[waistId * 3 + 2] : 0.8656;
		const currWaistX = this.data.xpos ? this.data.xpos[waistId * 3 + 0] : 0.0;
		const isPosInvalid = !Number.isFinite(this.data.qpos[0]) || !Number.isFinite(this.data.qpos[1]) || !Number.isFinite(currWaistZ);

		// If user is not holding the ragdoll and it flies to space or is NaN, recover to arena
		if (isPosInvalid || (this.grabbedBodyId === null && (currWaistZ > 25.0 || currWaistZ < -2.0 || Math.abs(currWaistX) > 30.0))) {
			console.warn(`[Simulation Warning] Ragdoll instability detected (waistZ: ${currWaistZ.toFixed(2)}, waistX: ${currWaistX.toFixed(2)}). Recovering pose.`);
			this.reset();
		}
	}

	getState() {
		if (!this.model || !this.data) return {};

		const parts = {};
		for (const [name, bid] of Object.entries(this.bodyIds)) {
			if (bid === undefined || bid < 0) continue;

			const px = this.data.xpos[bid * 3 + 0];
			const pz = this.data.xpos[bid * 3 + 2];

			// Screen coordinates
			const sx = 600 + px * 100;
			const sy = 680 - pz * 100;

			const m = this.data.xmat.subarray(bid * 9, bid * 9 + 9);
			const angle = Math.atan2(m[2], m[8]); // R02, R22 for rotation around +Y

			parts[name] = {
				x: Number(sx.toFixed(2)),
				y: Number(sy.toFixed(2)),
				angle: Number(angle.toFixed(4))
			};
		}
		return parts;
	}

	getObservation(cmd = { vx: 0.0, h: 0.8656, jump: 0.0 }) {
		if (!this.model || !this.data) return new Float32Array(31);

		const obs = new Float32Array(31);
		const waistId = this.bodyIds['waist'];
		const torsoId = this.bodyIds['torso'];

		// 1. waist height above floor
		const waistZ = this.data.xpos[waistId * 3 + 2];
		obs[0] = waistZ - 0.8656;

		// 2-3. torso angle sin & cos
		const tmat = this.data.xmat.subarray(torsoId * 9, torsoId * 9 + 9);
		const torsoAng = Math.atan2(tmat[2], tmat[8]);
		obs[1] = Math.sin(torsoAng);
		obs[2] = Math.cos(torsoAng);

		// 4-5. waist linear velocity (vx, vz)
		obs[3] = this.data.qvel[0] * 0.2;
		obs[4] = this.data.qvel[1] * 0.2;

		// 6. waist angular velocity
		obs[5] = this.data.qvel[2] * 0.1;

		// 7-16. joint relative angles
		let idx = 6;
		for (const jname of this.orderedJoints) {
			const jId = this.jointIds[jname];
			const qposAdr = this.model.jnt_qposadr[jId];
			const defVal = this.limits.joint_angles[jname] ?? 0.0;
			obs[idx++] = this.data.qpos[qposAdr] - defVal;
		}

		// 17-26. joint velocities
		for (const jname of this.orderedJoints) {
			const jId = this.jointIds[jname];
			const qvelAdr = this.model.jnt_dofadr[jId];
			obs[idx++] = this.data.qvel[qvelAdr] * 0.05;
		}

		// 27-28. feet contact with floor
		let frontContact = 0.0;
		let backContact = 0.0;
		const ncon = this.data.ncon;
		for (let i = 0; i < ncon; i++) {
			const c = this.data.contact.get(i);
			const g1 = c.geom1;
			const g2 = c.geom2;
			const b1 = this.model.geom_bodyid[g1];
			const b2 = this.model.geom_bodyid[g2];
			const flegId = this.bodyIds['front_lowerleg'];
			const blegId = this.bodyIds['back_lowerleg'];
			if (this.frontFootGeom >= 0 ? g1 === this.frontFootGeom || g2 === this.frontFootGeom : b1 === flegId || b2 === flegId) {
				frontContact = 1.0;
			}
			if (this.backFootGeom >= 0 ? g1 === this.backFootGeom || g2 === this.backFootGeom : b1 === blegId || b2 === blegId) {
				backContact = 1.0;
			}
		}
		obs[26] = frontContact;
		obs[27] = backContact;

		// 29-31. command
		obs[28] = cmd.vx ?? 0.0;
		obs[29] = (cmd.h ?? 0.8656) - 0.8656;
		obs[30] = cmd.jump ?? 0.0;

		// Sanitize observation array against NaNs
		for (let i = 0; i < obs.length; i++) {
			if (!Number.isFinite(obs[i])) obs[i] = 0.0;
		}

		return obs;
	}

	applyActions(actions, bypassSmoothing = false) {
		if (!this.model || !this.data || !actions || !this.isModelEnabled || this.fighterState === 'UNCONSCIOUS') return;
		if (!this.prevActions) this.prevActions = new Float32Array(this.orderedJoints.length);

		const isRaw = Boolean(bypassSmoothing || this.rawStage1Mode);

		for (let i = 0; i < this.orderedJoints.length; i++) {
			const jname = this.orderedJoints[i];
			const actId = this.actuatorIds[jname];
			if (actId < 0) continue;

			const jlim = this.limits.joint_limits[jname];
			const defVal = this.limits.joint_angles[jname] ?? 0.0;
			const raw = actions[i];
			const aRaw = Number.isFinite(raw) ? Math.max(-1.0, Math.min(1.0, raw)) : 0.0;
			// Exponential moving average filter: action = 0.7 * new + 0.3 * prev (Fighters, Physics & AI spec)
			// Bypassed in raw Stage 1 evaluation mode to observe unsmoothed policy
			const a = isRaw ? aRaw : 0.7 * aRaw + 0.3 * this.prevActions[i];
			this.prevActions[i] = a;

			// Safe margins from physical joint limits (0.10 to 0.15 rad / ~6 to 9 deg)
			// This prevents PD controller from commanding into the hard stop singularity
			let margin = 0.15;
			if (jname === 'neck') margin = 0.1;
			else if (jname === 'spine') margin = 0.12;

			const safeMin = jlim.min + margin;
			const safeMax = jlim.max - margin;

			// Scale action to safe joint limits around default pose
			let target;
			if (a >= 0) {
				target = defVal + a * (safeMax - defVal);
			} else {
				target = defVal + a * (defVal - safeMin);
			}
			target = Math.max(safeMin, Math.min(safeMax, target));

			// Active Ragdoll Blending:
			// In raw Stage 1 mode, bypass ragdoll blending entirely so we observe the raw policy without blending back to NASA_NEUTRAL_POSTURE
			if (isRaw || this.ragdollBlend <= 0.0) {
				this.data.ctrl[actId] = target;
			} else {
				// Upper body blends to ragdoll first, legs maintain footing longer
				const isUpper = jname === 'neck' || jname === 'spine' || jname.includes('shoulder') || jname.includes('elbow');
				const blendWeight = isUpper ? Math.min(1.0, this.ragdollBlend * 1.4) : Math.max(0.0, (this.ragdollBlend - 0.25) / 0.75);

				const neutralAngle = NASA_NEUTRAL_POSTURE[jname] ?? defVal;
				const blendedTarget = (1.0 - blendWeight) * target + blendWeight * neutralAngle;
				this.data.ctrl[actId] = blendedTarget;
			}
		}
	}
}
