import path from 'path';
import fs from 'fs';
import { fileURLToPath } from 'url';
import Server from 'nolib/backend/server';
import dotenv from 'dotenv';
import * as ort from 'onnxruntime-node';
import { MujocoSimulation } from './simulation.js';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = process.env.PORT ? parseInt(process.env.PORT, 10) : 8001;

// Physics simulation instance
const sim = new MujocoSimulation();
await sim.init();

let is_paused = false;
let is_model_enabled = true;
let onnx_session = null;
let current_model_path = null;
let current_model_mtime = 0;
let current_model_meta = null;
let io_instance = null;

const active_command = {
	vx: 0.0,
	h: 0.8656,
	jump: 0.0
};

function parseModelMeta(filePath) {
	if (!filePath) return { name: null, reward: null, duration: null, level: null };
	const base = path.basename(filePath, '.onnx');
	const folder = path.basename(path.dirname(filePath));
	const match = base.match(/movement_lvl(\d+)_(\d+)_(-?\d+)/) || folder.match(/movement_lvl(\d+)_(\d+)_(-?\d+)/);
	if (match) {
		return {
			name: base,
			level: parseInt(match[1]),
			duration: parseInt(match[2]),
			reward: parseInt(match[3])
		};
	}
	return {
		name: base,
		level: 1,
		duration: null,
		reward: null
	};
}

// Scan for best ONNX model (highest reward score, newest mtime tie-breaker)
async function findAndLoadLatestModel() {
	const searchDirs = [path.join(__dirname, 'ai_training', 'models'), path.join(__dirname, 'ai_training'), __dirname];

	const candidates = [];

	function scanDir(dir, depth = 0) {
		if (depth > 3 || !fs.existsSync(dir)) return;
		try {
			const entries = fs.readdirSync(dir, { withFileTypes: true });
			for (const entry of entries) {
				const fullPath = path.join(dir, entry.name);
				if (entry.isDirectory()) {
					if (entry.name !== 'node_modules' && entry.name !== '.git' && entry.name !== 'venv') {
						scanDir(fullPath, depth + 1);
					}
				} else if (entry.isFile() && entry.name.endsWith('.onnx') && !entry.name.endsWith('.onnx.data')) {
					try {
						const stats = fs.statSync(fullPath);
						if (stats.size > 0) {
							const meta = parseModelMeta(fullPath);
							candidates.push({
								path: fullPath,
								mtimeMs: stats.mtimeMs,
								meta
							});
						}
					} catch (e) {}
				}
			}
		} catch (e) {}
	}

	for (const dir of searchDirs) {
		scanDir(dir);
	}

	if (candidates.length === 0) {
		return onnx_session !== null;
	}

	// Sort candidates: highest reward first, tiebreaker newest mtime
	candidates.sort((a, b) => {
		const rewA = a.meta.reward !== null ? a.meta.reward : -Infinity;
		const rewB = b.meta.reward !== null ? b.meta.reward : -Infinity;
		if (rewB !== rewA) {
			return rewB - rewA;
		}
		return b.mtimeMs - a.mtimeMs;
	});

	const bestCandidate = candidates[0];

	if (bestCandidate.path !== current_model_path || bestCandidate.mtimeMs > current_model_mtime) {
		try {
			const relPath = path.relative(__dirname, bestCandidate.path);
			const meta = bestCandidate.meta;
			console.log(`Loading best ONNX model (modified: ${new Date(bestCandidate.mtimeMs).toLocaleTimeString()}): ${relPath} [Reward: ${meta.reward ?? 'N/A'}]`);
			const newSession = await ort.InferenceSession.create(bestCandidate.path);
			onnx_session = newSession;
			current_model_path = bestCandidate.path;
			current_model_mtime = bestCandidate.mtimeMs;
			current_model_meta = meta;
			console.log(`ONNX model loaded successfully: ${relPath}`);
			is_model_enabled = true;
			sim.setModelEnabled(true);

			if (io_instance) {
				io_instance.emit('model_update', {
					model_name: current_model_meta.name,
					model_reward: current_model_meta.reward,
					model_duration: current_model_meta.duration,
					mtime: current_model_mtime
				});
			}
			return true;
		} catch (err) {
			console.error(`Failed to load ONNX model ${bestCandidate.path}:`, err.message);
			return false;
		}
	}
	return onnx_session !== null;
}

await findAndLoadLatestModel();
setInterval(findAndLoadLatestModel, 1500);

// File watcher on models directory for instant hot-reload
try {
	const modelsDir = path.join(__dirname, 'ai_training', 'models');
	if (fs.existsSync(modelsDir)) {
		let watchDebounce = null;
		fs.watch(modelsDir, { recursive: true }, (eventType, filename) => {
			if (filename && filename.endsWith('.onnx')) {
				clearTimeout(watchDebounce);
				watchDebounce = setTimeout(() => {
					findAndLoadLatestModel();
				}, 300);
			}
		});
	}
} catch (e) {}

sim.setModelEnabled(is_model_enabled);

const server = new Server(PORT, __dirname, srv => {
	srv.useLogs();
	srv.useHTML();

	srv.useSockets((socket, io) => {
		io_instance = io;

		socket.emit('init', {
			skeleton: sim.skeleton,
			is_paused,
			is_model_enabled,
			raw_stage1_mode: sim.rawStage1Mode,
			model_name: current_model_meta?.name || null,
			model_reward: current_model_meta?.reward ?? null,
			model_duration: current_model_meta?.duration ?? null,
			target_pose: sim.limits,
			fighterState: sim.fighterState,
			verticalPullPercent: sim.verticalPullPercent,
			floor: {
				x: 600,
				y: 780,
				width: 2000,
				height: 200
			}
		});

		socket.on('get_model_info', () => {
			socket.emit('model_update', {
				model_name: current_model_meta?.name || null,
				model_reward: current_model_meta?.reward ?? null,
				model_duration: current_model_meta?.duration ?? null,
				mtime: current_model_mtime
			});
		});

		socket.on('grab', data => {
			if (data) sim.grab(data.part, data.x, data.y);
		});

		socket.on('drag', data => {
			if (data) sim.drag(data.x, data.y);
		});

		const releaseMouse = data => {
			sim.release(data?.vx || 0, data?.vy || 0);
		};

		socket.on('release', releaseMouse);
		socket.on('disconnect', releaseMouse);

		socket.on('apply_impact', data => {
			if (data) {
				sim.applyImpact(data.part || data.bodyName || 'torso', data.forceX || data.fx || 0, data.forceZ || data.fz || 0, data);
				srv.io.emit('fighter_state', { state: sim.fighterState, timer: sim.unconsciousTimer, verticalPullPercent: sim.verticalPullPercent });
			}
		});

		socket.on('set_unconscious', data => {
			const dur = data && typeof data.duration === 'number' ? data.duration : Infinity;
			sim.setUnconscious(dur);
			srv.io.emit('fighter_state', { state: sim.fighterState, timer: sim.unconsciousTimer, verticalPullPercent: sim.verticalPullPercent });
		});

		socket.on('toggle_unconscious', () => {
			sim.toggleUnconscious();
			srv.io.emit('fighter_state', { state: sim.fighterState, timer: sim.unconsciousTimer, verticalPullPercent: sim.verticalPullPercent });
		});

		socket.on('set_fighter_state', data => {
			if (data && typeof data.state === 'string') {
				sim.setFighterState(data.state, data.duration || 1.0);
				srv.io.emit('fighter_state', { state: sim.fighterState, timer: sim.unconsciousTimer, verticalPullPercent: sim.verticalPullPercent });
			}
		});

		socket.on('get_fighter_state', () => {
			socket.emit('fighter_state', { state: sim.fighterState, timer: sim.unconsciousTimer, verticalPullPercent: sim.verticalPullPercent });
		});

		socket.on('set_ragdoll_blend', data => {
			if (data && data.blend !== undefined) {
				sim.setRagdollBlend(Number(data.blend));
			}
		});

		socket.on('reset', () => {
			sim.release();
			sim.reset();
			is_paused = false;
			srv.io.emit('pause_state', { is_paused: false });
			srv.io.emit('state', {
				t: Date.now(),
				parts: sim.getState(),
				fighterState: sim.fighterState,
				unconsciousTimer: sim.unconsciousTimer,
				verticalPullPercent: sim.verticalPullPercent
			});
			srv.io.emit('fighter_state', { state: sim.fighterState, timer: sim.unconsciousTimer, verticalPullPercent: sim.verticalPullPercent });
			srv.io.emit('target_pose_reset', { target_pose: sim.limits });
		});

		socket.on('toggle_pause', () => {
			is_paused = !is_paused;
			srv.io.emit('pause_state', { is_paused });
		});

		socket.on('toggle_model', async () => {
			if (!is_model_enabled) {
				await findAndLoadLatestModel();
				if (!onnx_session) {
					console.log('No ONNX model available to activate.');
					is_model_enabled = false;
				} else {
					is_model_enabled = true;
				}
			} else {
				is_model_enabled = false;
			}
			sim.setModelEnabled(is_model_enabled);
			srv.io.emit('model_state', { is_model_enabled });
		});

		socket.on('toggle_raw_stage1_mode', () => {
			sim.setRawStage1Mode(!sim.rawStage1Mode);
			srv.io.emit('raw_stage1_state', { raw_stage1_mode: sim.rawStage1Mode });
		});

		socket.on('set_raw_stage1_mode', data => {
			if (data && data.enabled !== undefined) {
				sim.setRawStage1Mode(Boolean(data.enabled));
				srv.io.emit('raw_stage1_state', { raw_stage1_mode: sim.rawStage1Mode });
			}
		});

		socket.on('command', cmd => {
			if (cmd) {
				if (cmd.vx !== undefined) active_command.vx = Number(cmd.vx);
				if (cmd.h !== undefined) active_command.h = Number(cmd.h);
				if (cmd.jump !== undefined) active_command.jump = Number(cmd.jump);
			}
		});

		socket.on('update_pose_joint', data => {
			if (data && data.joint && typeof data.angle === 'number') {
				sim.updatePoseJoint(data.joint, data.angle);
			}
		});

		socket.on('update_waist', data => {
			if (data) {
				sim.updateWaist(data.x, data.y, data.angle);
			}
		});

		socket.on('update_joint_limit', data => {
			if (!data?.joint || !sim.limits.joint_limits[data.joint]) return;
			if (typeof data.min === 'number') sim.limits.joint_limits[data.joint].min = data.min;
			if (typeof data.max === 'number') sim.limits.joint_limits[data.joint].max = data.max;
			srv.io.emit('limits_updated', { joint_limits: sim.limits.joint_limits });
		});

		socket.on('save_target_pose', data => {
			if (data) {
				if (data.joint_angles) sim.limits.joint_angles = data.joint_angles;
				if (data.joint_limits) sim.limits.joint_limits = data.joint_limits;
				if (data.waist) sim.limits.waist = data.waist;

				const limitsPath = path.join(__dirname, 'target_pose_limits.json');
				fs.writeFileSync(limitsPath, JSON.stringify(sim.limits, null, 2));
				console.log('Saved target pose limits.');
			}
			srv.io.emit('pose_saved', { success: true, target_pose: sim.limits });
		});
	});

	// Physics Loop at 60 FPS
	let isInferencing = false;
	let inferenceCount = 0;
	const intervalMs = 1000 / 60;

	setInterval(async () => {
		const isDragging = sim.grabbedBodyId !== null;
		if (!is_paused || isDragging) {
			if (!is_paused && is_model_enabled && sim.fighterState !== 'UNCONSCIOUS' && onnx_session && !isInferencing) {
				isInferencing = true;
				try {
					const obs = sim.getObservation(active_command);
					const inputTensor = new ort.Tensor('float32', obs, [1, 31]);
					const feeds = { observation: inputTensor };
					const results = await onnx_session.run(feeds);
					const outputTensor = results.action || results[Object.keys(results)[0]];
					if (outputTensor && outputTensor.data && sim.fighterState !== 'UNCONSCIOUS') {
						const bypassSmoothing = Boolean(sim.rawStage1Mode);
						sim.applyActions(outputTensor.data, bypassSmoothing);
					}
					inferenceCount++;
					if (inferenceCount % 600 === 1) {
						console.log(`[AI Physics] Step ${inferenceCount}: Model actively controlling fighter (state: ${sim.fighterState})`);
					}
				} catch (err) {
					console.error('Inference error:', err.message);
				} finally {
					isInferencing = false;
				}
			}

			sim.step();
		}

		const parts = sim.getState();
		srv.io.emit('state', {
			t: Date.now(),
			parts,
			fighterState: sim.fighterState,
			unconsciousTimer: sim.unconsciousTimer,
			verticalPullPercent: sim.verticalPullPercent
		});
	}, intervalMs);
});
