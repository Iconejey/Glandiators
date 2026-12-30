import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

export function generateMJCF() {
	const skelPath = path.join(__dirname, 'fighter_skeleton.json');
	const limitsPath = path.join(__dirname, 'target_pose_limits.json');

	const skel = JSON.parse(fs.readFileSync(skelPath, 'utf8'));
	const limits = JSON.parse(fs.readFileSync(limitsPath, 'utf8'));

	// Build parent -> children map from joint_limits
	const tree = {};
	for (const [jName, jDef] of Object.entries(limits.joint_limits)) {
		if (!tree[jDef.parent]) tree[jDef.parent] = [];
		tree[jDef.parent].push({
			jointName: jName,
			childName: jDef.child,
			min: jDef.min,
			max: jDef.max
		});
	}

	function generateGeoms(partName, part) {
		let geoms = '';
		part.hitboxes.forEach((hb, idx) => {
			const xs = hb.local_vertices.map(v => v.x * 0.01);
			const ys = hb.local_vertices.map(v => v.y * 0.01);
			const min_x = Math.min(...xs),
				max_x = Math.max(...xs);
			const min_y = Math.min(...ys),
				max_y = Math.max(...ys);
			const cx = (min_x + max_x) / 2;
			const cz = -(min_y + max_y) / 2;
			const sx = (max_x - min_x) / 2;
			const sz = (max_y - min_y) / 2;

			const rad = Math.max(0.018, Math.min(sx, sz) * 0.85);
			if (sz > sx) {
				const hlen = Math.max(0.005, sz - rad);
				geoms += `      <geom name="${partName}_geom_${idx}" type="capsule" fromto="${cx.toFixed(5)} 0 ${(cz - hlen).toFixed(5)} ${cx.toFixed(5)} 0 ${(cz + hlen).toFixed(5)}" size="${rad.toFixed(5)}" density="1000"/>\n`;
			} else {
				const hlen = Math.max(0.005, sx - rad);
				geoms += `      <geom name="${partName}_geom_${idx}" type="capsule" fromto="${(cx - hlen).toFixed(5)} 0 ${cz.toFixed(5)} ${(cx + hlen).toFixed(5)} 0 ${cz.toFixed(5)}" size="${rad.toFixed(5)}" density="1000"/>\n`;
			}
		});
		return geoms;
	}

	function generateBodyXml(bodyName) {
		const children = tree[bodyName] || [];
		let xml = '';
		for (const child of children) {
			const childName = child.childName;
			const childPart = skel.body_parts[childName];
			const jointName = child.jointName;

			const j = skel.joints[jointName];
			let lp, lc;
			if (j.part_a === bodyName) {
				lp = j.local_position_a;
				lc = j.local_position_b;
			} else {
				lp = j.local_position_b;
				lc = j.local_position_a;
			}

			const dx = (lp.x - lc.x) * 0.01;
			const dz = -(lp.y - lc.y) * 0.01;

			// Biomechanical passive tension (NASA Neutral Body Posture) and soft limit parameters
			const NASA_NEUTRAL_POSTURE = {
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
			const neutralAngle = NASA_NEUTRAL_POSTURE[jointName] !== undefined ? NASA_NEUTRAL_POSTURE[jointName] : 0.0;

			// Per-joint stiffness (Nm/rad), damping (Nms/rad), and soft limit deceleration margin (rad)
			// Arm stiffness is calibrated light (0.6 and 0.25 Nm/rad) so gravity naturally hangs the arms relaxed
			const jointStiffness =
				{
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
				}[jointName] || 2.0;

			const jointDamping =
				{
					front_shoulder: 0.08,
					back_shoulder: 0.08,
					front_elbow: 0.05,
					back_elbow: 0.05,
					neck: 0.15
				}[jointName] || 0.25;

			const jointMargin =
				{
					neck: 0.15,
					spine: 0.2
				}[jointName] || 0.3;

			xml += `
    <body name="${childName}" pos="${dx.toFixed(6)} 0 ${dz.toFixed(6)}">
      <joint name="${jointName}" type="hinge" pos="${(lc.x * 0.01).toFixed(6)} 0 ${(-lc.y * 0.01).toFixed(6)}" axis="0 1 0" range="${child.min} ${child.max}" springref="${neutralAngle}" stiffness="${jointStiffness}" damping="${jointDamping}" margin="${jointMargin}" solreflimit="0.04 1" solimplimit="0.02 0.98 ${jointMargin} 0.5 2"/>
${generateGeoms(childName, childPart)}${generateBodyXml(childName)}
    </body>`;
		}
		return xml;
	}

	const waistGeom = generateGeoms('waist', skel.body_parts['waist']);
	const bodyHierarchy = generateBodyXml('waist');

	// Actuator force limits (realistic torque bounds prevent explosive impulse glitches)
	const forceranges = {
		neck: [-50, 50],
		spine: [-180, 180],
		front_shoulder: [-80, 80],
		front_elbow: [-60, 60],
		back_shoulder: [-80, 80],
		back_elbow: [-60, 60],
		front_hip: [-180, 180],
		front_knee: [-140, 140],
		back_hip: [-180, 180],
		back_knee: [-140, 140]
	};

	// Generate safe actuator definitions with 0.04 rad margin from physical joint limits
	const actuatorXml = Object.keys(limits.joint_limits)
		.map(j => {
			const lim = limits.joint_limits[j];
			const margin = 0.04;
			const safeMin = (lim.min + margin).toFixed(2);
			const safeMax = (lim.max - margin).toFixed(2);
			const fr = forceranges[j] || [-100, 100];
			return `<position name="${j}_act" joint="${j}" ctrlrange="${safeMin} ${safeMax}" forcerange="${fr[0]} ${fr[1]}"/>`;
		})
		.join('\n    ');

	// Resting waist height in meters: (680 - 593.44) * 0.01 = 0.8656 m
	const xml = `<mujoco model="fighter">
  <compiler angle="radian" coordinate="local"/>
  <option gravity="0 0 -9.81" timestep="0.004"/>
  <visual>
    <map stiffness="1000" stiffnessrot="1000"/>
  </visual>
  <default>
    <geom contype="0" conaffinity="1" friction="1.5 0.01 0.0002" solref="0.015 1" solimp="0.9 0.95 0.005 0.5 2"/>
    <joint limited="true" damping="0.08" armature="0.01" stiffness="0" margin="0.08" solreflimit="0.02 1" solimplimit="0.02 0.95 0.08 0.5 2"/>
    <position kp="150" kv="15"/>
  </default>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="15 15 0.1" contype="1" conaffinity="0" friction="1.2 0.01 0.0002" solref="0.015 1" solimp="0.9 0.95 0.005 0.5 2"/>
    <body name="waist" pos="0 0 0.8656">
      <joint name="root_x" type="slide" pos="0 0 0" axis="1 0 0" limited="false" damping="0.05" armature="0.02"/>
      <joint name="root_z" type="slide" pos="0 0 0" axis="0 0 1" limited="false" damping="0.05" armature="0.02"/>
      <joint name="root_rot" type="hinge" pos="0 0 0" axis="0 1 0" limited="false" damping="0.05" armature="0.01"/>
${waistGeom}${bodyHierarchy}
    </body>
  </worldbody>
  <actuator>
    ${actuatorXml}
  </actuator>
</mujoco>
`;
	return xml;
}

const isMain = process.argv[1] === fileURLToPath(import.meta.url);
if (isMain) {
	const xml = generateMJCF();
	fs.writeFileSync(path.join(__dirname, 'fighter.xml'), xml);
	console.log('Successfully generated fighter.xml');
}
