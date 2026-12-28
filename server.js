const Server = require('nolib/backend/server');
const Matter = require('matter-js');
const polyDecomp = require('poly-decomp');
const fs = require('fs');
const path = require('path');
const ort = require('onnxruntime-node');

Matter.Common.setDecomp(polyDecomp);

const skeleton_path = path.join(__dirname, 'fighter_skeleton.json');
const skeleton_data = JSON.parse(fs.readFileSync(skeleton_path, 'utf8'));

function normalizeAngle(angle) {
	let a = angle % (2 * Math.PI);
	if (a > Math.PI) a -= 2 * Math.PI;
	if (a < -Math.PI) a += 2 * Math.PI;
	return a;
}

const low_level_joints = [
	{ parent: 'waist', child: 'torso', max_torque: 3500.0 },
	{ parent: 'torso', child: 'head', max_torque: 800.0 },
	{ parent: 'torso', child: 'front_upperarm', max_torque: 1000.0 },
	{ parent: 'front_upperarm', child: 'front_forearm', max_torque: 800.0 },
	{ parent: 'torso', child: 'back_upperarm', max_torque: 1000.0 },
	{ parent: 'back_upperarm', child: 'back_forearm', max_torque: 800.0 },
	{ parent: 'waist', child: 'front_upperleg', max_torque: 2500.0 },
	{ parent: 'front_upperleg', child: 'front_lowerleg', max_torque: 1500.0 },
	{ parent: 'waist', child: 'back_upperleg', max_torque: 2500.0 },
	{ parent: 'back_upperleg', child: 'back_lowerleg', max_torque: 1500.0 }
];

const low_level_other_bodies = ['torso', 'head', 'front_upperarm', 'front_forearm', 'back_upperarm', 'back_forearm', 'front_upperleg', 'front_lowerleg', 'back_upperleg', 'back_lowerleg'];

function getLatestLevel1Model() {
	const dir_path = path.join(__dirname, 'ai_training');
	const files = fs
		.readdirSync(dir_path)
		.filter(name => name.startsWith('level1') && name.endsWith('.onnx'))
		.map(name => {
			const file_path = path.join(dir_path, name);
			const stats = fs.statSync(file_path);
			return { name, path: file_path, mtime: stats.mtimeMs };
		})
		.sort((a, b) => b.mtime - a.mtime);

	if (files.length === 0) return null;
	return files[0].path;
}

let nn_session = null;
let current_model_path = null;

async function loadLatestModel() {
	const latest_path = getLatestLevel1Model();
	if (!latest_path || latest_path === current_model_path) return;

	try {
		console.log('Loading new low-level ONNX model:', path.basename(latest_path));
		const session = await ort.InferenceSession.create(latest_path);
		nn_session = session;
		current_model_path = latest_path;
		console.log('Low-level NN ONNX session updated successfully to:', path.basename(latest_path));
	} catch (err) {
		console.error('Failed to load ONNX model:', err);
	}
}

loadLatestModel();
setInterval(loadLatestModel, 5000);

const latest_actions = new Float32Array(10);
let is_inferring = false;
async function updateNN(sim) {
	if (!nn_session || is_inferring) return;
	is_inferring = true;
	try {
		const obs = computeObservation(sim);
		if (obs) {
			const tensor = new ort.Tensor('float32', obs, [1, 41]);
			const results = await nn_session.run({ obs: tensor });
			const action_data = results.action.data;
			for (let i = 0; i < 10; i++) {
				// Low-pass EMA filter (0.7 prev + 0.3 new) matching training to eliminate jitter
				latest_actions[i] = latest_actions[i] * 0.7 + action_data[i] * 0.3;
			}
		}
	} catch (err) {
		console.error('NN Inference error:', err);
	} finally {
		is_inferring = false;
	}
}

function computeObservation(sim, cmds = [0, 0, 0, 0, 0]) {
	const ground_y = 680.0;
	const waist = sim.fighter_bodies.waist;
	if (!waist) return null;

	const obs = new Float32Array(41);
	let idx = 0;

	for (let i = 0; i < 5; i++) obs[idx++] = cmds[i] || 0.0;

	obs[idx++] = (ground_y - waist.position.y) / 430.0;

	obs[idx++] = Math.sin(waist.angle);
	obs[idx++] = Math.cos(waist.angle);

	obs[idx++] = waist.velocity.x / 100.0;
	obs[idx++] = waist.velocity.y / 100.0;

	obs[idx++] = waist.angularVelocity / 10.0;

	for (const j of low_level_joints) {
		const pb = sim.fighter_bodies[j.parent];
		const cb = sim.fighter_bodies[j.child];
		const diff = cb.angle - pb.angle;
		obs[idx++] = Math.atan2(Math.sin(diff), Math.cos(diff));
	}

	for (const j of low_level_joints) {
		const pb = sim.fighter_bodies[j.parent];
		const cb = sim.fighter_bodies[j.child];
		obs[idx++] = (cb.angularVelocity - pb.angularVelocity) / 10.0;
	}

	for (const bname of low_level_other_bodies) {
		const b = sim.fighter_bodies[bname];
		obs[idx++] = (ground_y - b.position.y) / 430.0;
	}

	return obs;
}

const joint_limits = [
	{ name: 'spine', parent: 'waist', child: 'torso', min: -0.4, max: 0.4 },
	{ name: 'neck', parent: 'torso', child: 'head', min: -0.5, max: 0.5 },
	{ name: 'front_shoulder', parent: 'torso', child: 'front_upperarm', min: -1.6, max: 0.6 },
	{ name: 'front_elbow', parent: 'front_upperarm', child: 'front_forearm', min: -2.4, max: 0.0 },
	{ name: 'back_shoulder', parent: 'torso', child: 'back_upperarm', min: -1.6, max: 0.6 },
	{ name: 'back_elbow', parent: 'back_upperarm', child: 'back_forearm', min: -2.4, max: 0.0 },
	{ name: 'front_hip', parent: 'waist', child: 'front_upperleg', min: -1.6, max: 0.9 },
	{ name: 'front_knee', parent: 'front_upperleg', child: 'front_lowerleg', min: 0.0, max: 2.4 },
	{ name: 'back_hip', parent: 'waist', child: 'back_upperleg', min: -1.6, max: 0.9 },
	{ name: 'back_knee', parent: 'back_upperleg', child: 'back_lowerleg', min: 0.0, max: 2.4 }
];

const guard_pose = {
	waist: { x: 600.0, y: 589.44, angle: 0.0 },
	torso: { x: 599.65, y: 556.83, angle: 0.0 },
	head: { x: 599.7, y: 518.95, angle: 0.0 },
	front_upperarm: { x: 626.36, y: 556.75, angle: -0.5 },
	front_forearm: { x: 646.59, y: 570.66, angle: -1.8 },
	back_upperarm: { x: 585.7, y: 556.91, angle: -0.4 },
	back_forearm: { x: 604.27, y: 571.45, angle: -1.8 },
	front_upperleg: { x: 612.77, y: 616.61, angle: -0.15 },
	front_lowerleg: { x: 613.32, y: 657.61, angle: 0.1 },
	back_upperleg: { x: 586.44, y: 616.39, angle: 0.1 },
	back_lowerleg: { x: 576.25, y: 656.1, angle: 0.35 }
};

function applyGuardPose(fighter_bodies) {
	for (const part_name in guard_pose) {
		const b = fighter_bodies[part_name];
		if (!b) continue;
		const pose = guard_pose[part_name];
		Matter.Body.setAngle(b, pose.angle);
		Matter.Body.setPosition(b, { x: pose.x, y: pose.y });
		Matter.Body.setVelocity(b, { x: 0, y: 0 });
		Matter.Body.setAngularVelocity(b, 0);
	}
}

let is_paused = true;

function createSimulation() {
	const engine = Matter.Engine.create();

	const floor_body = Matter.Bodies.rectangle(600, 780, 2000, 200, {
		isStatic: true,
		label: 'floor',
		friction: 0.9,
		frictionStatic: 1.0
	});
	Matter.Composite.add(engine.world, floor_body);

	const root_pos = { x: 600, y: 250 };
	const part_positions = { waist: root_pos };

	const connections = [
		{ parent: 'waist', child: 'torso', joint: 'spine' },
		{ parent: 'torso', child: 'head', joint: 'neck' },
		{ parent: 'torso', child: 'front_upperarm', joint: 'front_shoulder' },
		{ parent: 'front_upperarm', child: 'front_forearm', joint: 'front_elbow' },
		{ parent: 'torso', child: 'back_upperarm', joint: 'back_shoulder' },
		{ parent: 'back_upperarm', child: 'back_forearm', joint: 'back_elbow' },
		{ parent: 'waist', child: 'front_upperleg', joint: 'front_hip' },
		{ parent: 'front_upperleg', child: 'front_lowerleg', joint: 'front_knee' },
		{ parent: 'waist', child: 'back_upperleg', joint: 'back_hip' },
		{ parent: 'back_upperleg', child: 'back_lowerleg', joint: 'back_knee' }
	];

	for (const conn of connections) {
		const j_data = skeleton_data.joints[conn.joint];
		const is_parent_a = j_data.part_a === conn.parent;
		const parent_pos = part_positions[conn.parent];
		const local_parent = is_parent_a ? j_data.local_position_a : j_data.local_position_b;
		const local_child = is_parent_a ? j_data.local_position_b : j_data.local_position_a;

		const world_joint_x = parent_pos.x + local_parent.x;
		const world_joint_y = parent_pos.y + local_parent.y;

		const child_x = world_joint_x - local_child.x;
		const child_y = world_joint_y - local_child.y;
		part_positions[conn.child] = { x: child_x, y: child_y };
	}

	const fighter_group = Matter.Body.nextGroup(true);
	const fighter_bodies = {};

	for (const part_name in skeleton_data.body_parts) {
		const p_data = skeleton_data.body_parts[part_name];
		const pos = part_positions[part_name];

		const hb_bodies = [];
		for (const hb of p_data.hitboxes) {
			const body = Matter.Bodies.fromVertices(pos.x, pos.y, [hb.local_vertices]);
			for (const sub of body.parts) sub.collisionFilter.group = fighter_group;
			hb_bodies.push(body);
		}

		let main_body = hb_bodies.length === 1 ? hb_bodies[0] : Matter.Body.create({ parts: hb_bodies });
		main_body.collisionFilter.group = fighter_group;
		for (const sub of main_body.parts) sub.collisionFilter.group = fighter_group;
		main_body.label = part_name;
		main_body.friction = 0.8;
		main_body.frictionStatic = 1.0;
		fighter_bodies[part_name] = main_body;
		Matter.Composite.add(engine.world, main_body);
	}

	for (const j_name in skeleton_data.joints) {
		const j_data = skeleton_data.joints[j_name];
		const body_a = fighter_bodies[j_data.part_a];
		const body_b = fighter_bodies[j_data.part_b];

		const constraint = Matter.Constraint.create({
			bodyA: body_a,
			bodyB: body_b,
			pointA: j_data.local_position_a,
			pointB: j_data.local_position_b,
			stiffness: 0.9,
			length: 0,
			label: `joint_${j_name}`
		});
		Matter.Composite.add(engine.world, constraint);
	}

	function enforceJointLimits() {
		for (const limit of joint_limits) {
			const parent_b = fighter_bodies[limit.parent];
			const child_b = fighter_bodies[limit.child];
			if (!parent_b || !child_b) continue;

			const rel = normalizeAngle(child_b.angle - parent_b.angle);
			let target = null;
			if (rel < limit.min) target = parent_b.angle + limit.min;
			else if (rel > limit.max) target = parent_b.angle + limit.max;

			if (target !== null) {
				const j_data = skeleton_data.joints[limit.name];
				const is_parent_a = j_data.part_a === limit.parent;
				const r_p = is_parent_a ? j_data.local_position_a : j_data.local_position_b;
				const r_c = is_parent_a ? j_data.local_position_b : j_data.local_position_a;

				const cos_p = Math.cos(parent_b.angle),
					sin_p = Math.sin(parent_b.angle);
				const pivot_x = parent_b.position.x + r_p.x * cos_p - r_p.y * sin_p;
				const pivot_y = parent_b.position.y + r_p.x * sin_p + r_p.y * cos_p;

				Matter.Body.setAngle(child_b, target);
				const cos_c = Math.cos(target),
					sin_c = Math.sin(target);
				const new_c_x = pivot_x - (r_c.x * cos_c - r_c.y * sin_c);
				const new_c_y = pivot_y - (r_c.x * sin_c + r_c.y * cos_c);
				Matter.Body.setPosition(child_b, { x: new_c_x, y: new_c_y });

				if (rel < limit.min && child_b.angularVelocity < parent_b.angularVelocity) {
					Matter.Body.setAngularVelocity(child_b, parent_b.angularVelocity);
				} else if (rel > limit.max && child_b.angularVelocity > parent_b.angularVelocity) {
					Matter.Body.setAngularVelocity(child_b, parent_b.angularVelocity);
				}
			}
		}
	}

	Matter.Events.on(engine, 'beforeUpdate', () => {
		updateNN({ fighter_bodies: fighter_bodies });

		for (let i = 0; i < low_level_joints.length; i++) {
			const j = low_level_joints[i];
			const torque = (latest_actions[i] * j.max_torque) / 20000.0;
			const parent_b = fighter_bodies[j.parent];
			const child_b = fighter_bodies[j.child];
			if (parent_b) parent_b.torque += torque;
			if (child_b) child_b.torque -= torque;
		}

		enforceJointLimits();
	});

	Matter.Events.on(engine, 'afterUpdate', () => {
		enforceJointLimits();
	});

	return {
		engine: engine,
		floor_body: floor_body,
		fighter_bodies: fighter_bodies,
		part_positions: part_positions
	};
}

const sim = createSimulation();
applyGuardPose(sim.fighter_bodies);

const server = new Server(8012, __dirname, srv => {
	srv.useLogs();
	srv.useHTML();

	srv.useSockets(socket => {
		socket.mouse_constraint = null;

		socket.emit('init', {
			skeleton: skeleton_data,
			floor: {
				x: sim.floor_body.position.x,
				y: sim.floor_body.position.y,
				width: 2000,
				height: 200
			}
		});

		socket.on('grab', data => {
			if (!data?.part || !sim.fighter_bodies[data.part]) return;
			const body = sim.fighter_bodies[data.part];

			if (socket.mouse_constraint) {
				Matter.Composite.remove(sim.engine.world, socket.mouse_constraint);
				socket.mouse_constraint = null;
			}

			const dx = data.x - body.position.x;
			const dy = data.y - body.position.y;
			const cos_t = Math.cos(-body.angle);
			const sin_t = Math.sin(-body.angle);

			const local_x = dx * cos_t - dy * sin_t;
			const local_y = dx * sin_t + dy * cos_t;

			socket.mouse_constraint = Matter.Constraint.create({
				bodyA: body,
				pointA: { x: local_x, y: local_y },
				pointB: { x: data.x, y: data.y },
				stiffness: 0.25,
				damping: 0.05,
				length: 0
			});

			Matter.Composite.add(sim.engine.world, socket.mouse_constraint);
		});

		socket.on('drag', data => {
			if (socket.mouse_constraint && data) {
				socket.mouse_constraint.pointB = { x: data.x, y: data.y };
			}
		});

		const releaseMouse = () => {
			if (socket.mouse_constraint) {
				Matter.Composite.remove(sim.engine.world, socket.mouse_constraint);
				socket.mouse_constraint = null;
			}
		};

		socket.on('release', releaseMouse);
		socket.on('disconnect', releaseMouse);

		socket.on('reset', () => {
			releaseMouse();
			applyGuardPose(sim.fighter_bodies);
		});

		socket.on('toggle_pause', () => {
			is_paused = !is_paused;
			console.log('Simulation paused:', is_paused);
		});
	});

	let last_time = performance.now();
	let accumulator = 0;
	const time_step = 1000 / 60;

	setInterval(() => {
		const now = performance.now();
		let delta = now - last_time;
		last_time = now;
		if (delta > 100) delta = 100;

		accumulator += delta;
		while (accumulator >= time_step) {
			if (!is_paused) {
				Matter.Engine.update(sim.engine, time_step);
			}
			accumulator -= time_step;
		}
	}, 1000 / 60);

	setInterval(() => {
		const state_parts = {};
		for (const part_name in sim.fighter_bodies) {
			const b = sim.fighter_bodies[part_name];
			state_parts[part_name] = {
				x: Number(b.position.x.toFixed(2)),
				y: Number(b.position.y.toFixed(2)),
				angle: Number(b.angle.toFixed(4))
			};
		}

		srv.io.emit('state', { t: Date.now(), parts: state_parts });
	}, 1000 / 30);
});
