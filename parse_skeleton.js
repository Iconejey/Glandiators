const fs = require('fs');
const path = require('path');

function parseSvgPath(d) {
	const tokens = d.match(/([a-df-zA-DF-Z]|[-+]?(?:\d+\.\d+|\d+|\.\d+)(?:[eE][-+]?\d+)?)/gi) || [];
	let i = 0;
	let current_x = 0;
	let current_y = 0;
	let current_cmd = '';
	const points = [];

	const addPoint = (x, y) => {
		if (points.length > 0) {
			const last = points[points.length - 1];
			if (Math.hypot(last.x - x, last.y - y) < 0.001) return;
		}
		points.push({ x: Number(x.toFixed(3)), y: Number(y.toFixed(3)) });
		current_x = x;
		current_y = y;
	};

	while (i < tokens.length) {
		const token = tokens[i];
		if (/^[a-zA-Z]$/.test(token)) {
			current_cmd = token;
			i++;
		}

		if (current_cmd === 'M') {
			current_x = parseFloat(tokens[i++]);
			current_y = parseFloat(tokens[i++]);
			addPoint(current_x, current_y);
			current_cmd = 'L';
		} else if (current_cmd === 'm') {
			current_x += parseFloat(tokens[i++]);
			current_y += parseFloat(tokens[i++]);
			addPoint(current_x, current_y);
			current_cmd = 'l';
		} else if (current_cmd === 'L') {
			current_x = parseFloat(tokens[i++]);
			current_y = parseFloat(tokens[i++]);
			addPoint(current_x, current_y);
		} else if (current_cmd === 'l') {
			current_x += parseFloat(tokens[i++]);
			current_y += parseFloat(tokens[i++]);
			addPoint(current_x, current_y);
		} else if (current_cmd === 'H') {
			current_x = parseFloat(tokens[i++]);
			addPoint(current_x, current_y);
		} else if (current_cmd === 'h') {
			current_x += parseFloat(tokens[i++]);
			addPoint(current_x, current_y);
		} else if (current_cmd === 'V') {
			current_y = parseFloat(tokens[i++]);
			addPoint(current_x, current_y);
		} else if (current_cmd === 'v') {
			current_y += parseFloat(tokens[i++]);
			addPoint(current_x, current_y);
		} else if (current_cmd === 'C') {
			const x1 = parseFloat(tokens[i++]);
			const y1 = parseFloat(tokens[i++]);
			const x2 = parseFloat(tokens[i++]);
			const y2 = parseFloat(tokens[i++]);
			const x3 = parseFloat(tokens[i++]);
			const y3 = parseFloat(tokens[i++]);
			const steps = 5;
			const p0_x = current_x;
			const p0_y = current_y;
			for (let step = 1; step <= steps; step++) {
				const t = step / steps;
				const mt = 1 - t;
				const x = mt * mt * mt * p0_x + 3 * mt * mt * t * x1 + 3 * mt * t * t * x2 + t * t * t * x3;
				const y = mt * mt * mt * p0_y + 3 * mt * mt * t * y1 + 3 * mt * t * t * y2 + t * t * t * y3;
				addPoint(x, y);
			}
		} else if (current_cmd === 'Z' || current_cmd === 'z') {
			// Closed path segment
		} else {
			i++;
		}
	}

	if (points.length > 1 && Math.hypot(points[0].x - points[points.length - 1].x, points[0].y - points[points.length - 1].y) < 0.001) {
		points.pop();
	}

	return points;
}

function getPolygonCentroid(vertices) {
	let area = 0;
	let cx = 0;
	let cy = 0;
	const n = vertices.length;
	for (let i = 0; i < n; i++) {
		const j = (i + 1) % n;
		const factor = vertices[i].x * vertices[j].y - vertices[j].x * vertices[i].y;
		area += factor;
		cx += (vertices[i].x + vertices[j].x) * factor;
		cy += (vertices[i].y + vertices[j].y) * factor;
	}
	area /= 2;
	if (Math.abs(area) < 1e-5) {
		const sum_x = vertices.reduce((s, p) => s + p.x, 0);
		const sum_y = vertices.reduce((s, p) => s + p.y, 0);
		return { x: sum_x / n, y: sum_y / n, area: 0 };
	}
	cx /= 6 * area;
	cy /= 6 * area;
	return { x: cx, y: cy, area: Math.abs(area) };
}

function getBodyPartCentroid(hitboxes) {
	let total_area = 0;
	let weighted_cx = 0;
	let weighted_cy = 0;

	for (const hb of hitboxes) {
		const c = getPolygonCentroid(hb.vertices);
		if (c.area > 0) {
			total_area += c.area;
			weighted_cx += c.x * c.area;
			weighted_cy += c.y * c.area;
		}
	}

	if (total_area > 0) {
		return {
			x: Number((weighted_cx / total_area).toFixed(3)),
			y: Number((weighted_cy / total_area).toFixed(3))
		};
	}

	const all_pts = hitboxes.flatMap(h => h.vertices);
	const sum_x = all_pts.reduce((s, p) => s + p.x, 0);
	const sum_y = all_pts.reduce((s, p) => s + p.y, 0);
	return {
		x: Number((sum_x / all_pts.length).toFixed(3)),
		y: Number((sum_y / all_pts.length).toFixed(3))
	};
}

function parseSkeletonSvg(input_svg_path) {
	const svg_content = fs.readFileSync(input_svg_path, 'utf8');

	const root_match = /<g\s+id="fighter_skeleton">([\s\S]*?)<\/g>\s*<\/svg>/.exec(svg_content);
	const inner_svg = root_match ? root_match[1] : svg_content;

	const g_regex = /<g\s+id="([^"]+)">([\s\S]*?)<\/g>/g;
	const body_parts = {};
	const joint_connections = {};

	let g_match;
	while ((g_match = g_regex.exec(inner_svg)) !== null) {
		const part_name = g_match[1];
		const g_content = g_match[2];

		const part_data = {
			name: part_name,
			hitboxes: [],
			joints: {}
		};

		const path_regex = /<path\s+id="([^"]+)"[^>]*d="([^"]+)"/g;
		let p_match;
		while ((p_match = path_regex.exec(g_content)) !== null) {
			const hb_id = p_match[1];
			const d = p_match[2];
			const vertices = parseSvgPath(d);
			part_data.hitboxes.push({
				id: hb_id,
				vertices: vertices
			});
		}

		const circle_regex = /<(circle|ellipse)\s+id="([^"]+)"([^>]*?)\/?>/g;
		let c_match;
		while ((c_match = circle_regex.exec(g_content)) !== null) {
			const full_joint_id = c_match[2];
			const attrs = c_match[3];
			const cx_match = /cx="([^"]+)"/.exec(attrs);
			const cy_match = /cy="([^"]+)"/.exec(attrs);

			if (cx_match && cy_match) {
				const cx = Number(parseFloat(cx_match[1]).toFixed(3));
				const cy = Number(parseFloat(cy_match[1]).toFixed(3));
				const clean_joint_name = full_joint_id.replace(/^joint_/, '').replace(/_\d+$/, '');

				part_data.joints[clean_joint_name] = {
					id: full_joint_id,
					position: { x: cx, y: cy }
				};

				if (!joint_connections[clean_joint_name]) joint_connections[clean_joint_name] = [];
				joint_connections[clean_joint_name].push({
					part_name: part_name,
					full_id: full_joint_id,
					position: { x: cx, y: cy }
				});
			}
		}

		part_data.centroid = getBodyPartCentroid(part_data.hitboxes);

		for (const hb of part_data.hitboxes) {
			hb.local_vertices = hb.vertices.map(v => ({
				x: Number((v.x - part_data.centroid.x).toFixed(3)),
				y: Number((v.y - part_data.centroid.y).toFixed(3))
			}));
		}

		for (const j_name in part_data.joints) {
			const j = part_data.joints[j_name];
			j.local_position = {
				x: Number((j.position.x - part_data.centroid.x).toFixed(3)),
				y: Number((j.position.y - part_data.centroid.y).toFixed(3))
			};
		}

		body_parts[part_name] = part_data;
	}

	const joints = {};
	for (const j_name in joint_connections) {
		const conns = joint_connections[j_name];
		if (conns.length === 2) {
			const part_a = conns[0].part_name;
			const part_b = conns[1].part_name;
			joints[j_name] = {
				name: j_name,
				part_a: part_a,
				part_b: part_b,
				position_a: conns[0].position,
				position_b: conns[1].position,
				local_position_a: body_parts[part_a].joints[j_name].local_position,
				local_position_b: body_parts[part_b].joints[j_name].local_position
			};
		}
	}

	return {
		scale: '1px = 1cm',
		body_parts: body_parts,
		joints: joints
	};
}

const input_file = path.join(__dirname, 'fighter_skeleton.svg');
const output_file_root = path.join(__dirname, 'fighter_skeleton.json');
const output_file_public = path.join(__dirname, 'public', 'fighter_skeleton.json');

const result_data = parseSkeletonSvg(input_file);
const json_output = JSON.stringify(result_data, null, 2);

fs.writeFileSync(output_file_root, json_output, 'utf8');
console.log(`Successfully generated ${output_file_root}`);

if (fs.existsSync(path.join(__dirname, 'public'))) {
	fs.writeFileSync(output_file_public, json_output, 'utf8');
	console.log(`Successfully copied to ${output_file_public}`);
}
