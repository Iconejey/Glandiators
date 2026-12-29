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
let is_model_enabled = false;
let onnx_session = null;
let current_model_path = null;
let current_model_mtime = 0;

const active_command = {
	vx: 0.0,
	h: 0.8656,
	jump: 0.0
};

// Scan for latest ONNX model based on modification date
async function findAndLoadLatestModel() {
	const searchDirs = [path.join(__dirname, 'ai_training', 'models'), path.join(__dirname, 'ai_training'), __dirname];

	let latestFile = null;
	let latestMtime = 0;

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
				} else if (entry.isFile() && entry.name.endsWith('.onnx')) {
					try {
						const stats = fs.statSync(fullPath);
						if (stats.mtimeMs > latestMtime) {
							latestMtime = stats.mtimeMs;
							latestFile = fullPath;
						}
					} catch (e) {}
				}
			}
		} catch (e) {}
	}

	for (const dir of searchDirs) {
		scanDir(dir);
	}

	if (latestFile && (latestFile !== current_model_path || latestMtime > current_model_mtime)) {
		try {
			const relPath = path.relative(__dirname, latestFile);
			console.log(`Loading latest ONNX model (modified: ${new Date(latestMtime).toLocaleTimeString()}): ${relPath}`);
			const newSession = await ort.InferenceSession.create(latestFile);
			onnx_session = newSession;
			current_model_path = latestFile;
			current_model_mtime = latestMtime;
			console.log(`ONNX model loaded successfully: ${relPath}`);
			return true;
		} catch (err) {
			console.error(`Failed to load ONNX model ${latestFile}:`, err.message);
			return false;
		}
	}
	return onnx_session !== null;
}

await findAndLoadLatestModel();
setInterval(findAndLoadLatestModel, 5000);
sim.setModelEnabled(is_model_enabled);

const server = new Server(PORT, __dirname, srv => {
	srv.useLogs();
	srv.useHTML();

	srv.useSockets((socket, io) => {
		socket.emit('init', {
			skeleton: sim.skeleton,
			is_paused,
			is_model_enabled,
			target_pose: sim.limits,
			floor: {
				x: 600,
				y: 780,
				width: 2000,
				height: 200
			}
		});

		socket.on('grab', data => {
			if (data) sim.grab(data.part, data.x, data.y);
		});

		socket.on('drag', data => {
			if (data) sim.drag(data.x, data.y);
		});

		const releaseMouse = () => {
			sim.release();
		};

		socket.on('release', releaseMouse);
		socket.on('disconnect', releaseMouse);

		socket.on('reset', () => {
			sim.release();
			sim.reset();
			is_paused = true;
			srv.io.emit('pause_state', { is_paused: true });
			srv.io.emit('state', { t: Date.now(), parts: sim.getState() });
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
	const intervalMs = 1000 / 60;

	setInterval(async () => {
		const isDragging = sim.grabbedBodyId !== null;
		if (!is_paused || isDragging) {
			if (!is_paused && is_model_enabled && onnx_session && !isInferencing) {
				isInferencing = true;
				try {
					const obs = sim.getObservation(active_command);
					const inputTensor = new ort.Tensor('float32', obs, [1, 31]);
					const feeds = { observation: inputTensor };
					const results = await onnx_session.run(feeds);
					const outputTensor = results.action || results[Object.keys(results)[0]];
					if (outputTensor && outputTensor.data) {
						sim.applyActions(outputTensor.data);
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
		srv.io.emit('state', { t: Date.now(), parts });
	}, intervalMs);
});
