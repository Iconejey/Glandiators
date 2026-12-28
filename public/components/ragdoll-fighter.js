class RagdollFighter extends CustomComponent {
	connectedCallback() {
		this.skeleton = null;
		this.dragging_part = null;
		this.snapshots = [];
		this.part_elements = {};
		this.is_animating = false;
		this.time_offset = null;
		this.render_time = null;
		this.last_frame_time = null;
		this.buffer_delay_ms = 70;

		this.socketListener('init', data => {
			this.skeleton = data.skeleton;
			this.computeBounds();

			const $floor = $('#floor');
			if ($floor && data.floor) {
				$floor.setAttribute('x', data.floor.x - data.floor.width / 2);
				$floor.setAttribute('y', data.floor.y - data.floor.height / 2);
				$floor.setAttribute('width', data.floor.width);
				$floor.setAttribute('height', data.floor.height);
			}

			if (!this.is_animating) {
				this.is_animating = true;
				requestAnimationFrame(() => this.onRenderFrame());
			}
		});

		this.socketListener('state', state => {
			if (!this.skeleton || !state?.parts) return;

			const now = performance.now();
			const server_t = state.t || Date.now();

			if (this.time_offset === null) {
				this.time_offset = now - server_t;
			}

			const local_server_t = server_t + this.time_offset;
			this.snapshots.push({
				t: local_server_t,
				parts: state.parts
			});
			if (this.snapshots.length > 30) this.snapshots.shift();

			if (this.render_time === null && this.snapshots.length >= 2) {
				this.render_time = local_server_t - this.buffer_delay_ms;
			}
		});

		this.addEventListener('pointerdown', e => this.onPointerDown(e));
		window.addEventListener('pointermove', e => this.onPointerMove(e));
		window.addEventListener('pointerup', e => this.onPointerUp(e));
		window.addEventListener('pointercancel', e => this.onPointerUp(e));
		window.addEventListener('keydown', e => {
			if (e.key?.toLowerCase() === 'r') {
				this.snapshots = [];
				this.render_time = null;
				this.time_offset = null;
				this.emit('reset');
			} else if (e.key === ' ' || e.key?.toLowerCase() === 'p') {
				this.emit('toggle_pause');
			}
		});
	}

	lerpAngle(a, b, t) {
		let diff = ((b - a + Math.PI) % (2 * Math.PI)) - Math.PI;
		if (diff < -Math.PI) diff += 2 * Math.PI;
		return a + diff * t;
	}

	onRenderFrame() {
		requestAnimationFrame(() => this.onRenderFrame());

		const now = performance.now();
		if (this.last_frame_time === null) {
			this.last_frame_time = now;
			return;
		}

		const dt = now - this.last_frame_time;
		this.last_frame_time = now;

		if (this.render_time === null || this.snapshots.length < 2) return;

		const latest_t = this.snapshots[this.snapshots.length - 1].t;
		const target_render_time = latest_t - this.buffer_delay_ms;
		const drift = target_render_time - this.render_time;

		let speed_factor = 1.0;
		if (Math.abs(drift) > 300) {
			this.render_time = target_render_time;
		} else if (Math.abs(drift) > 5) {
			speed_factor += Math.sign(drift) * Math.min(0.05, Math.abs(drift) * 0.001);
		}

		this.render_time += dt * speed_factor;

		let s0 = null;
		let s1 = null;

		for (let i = 0; i < this.snapshots.length - 1; i++) {
			if (this.snapshots[i].t <= this.render_time && this.render_time <= this.snapshots[i + 1].t) {
				s0 = this.snapshots[i];
				s1 = this.snapshots[i + 1];
				break;
			}
		}

		if (!s0 || !s1) {
			if (this.render_time > latest_t) {
				s0 = this.snapshots[this.snapshots.length - 2];
				s1 = this.snapshots[this.snapshots.length - 1];
			} else {
				s0 = this.snapshots[0];
				s1 = this.snapshots[1];
			}
		}

		const span = s1.t - s0.t;
		const alpha = span > 0 ? Math.max(0, Math.min(1, (this.render_time - s0.t) / span)) : 1;

		const interpolated_parts = {};
		for (const part_name in s0.parts) {
			const p0 = s0.parts[part_name];
			const p1 = s1.parts[part_name];
			if (!p1) {
				interpolated_parts[part_name] = p0;
				continue;
			}

			const x = p0.x + (p1.x - p0.x) * alpha;
			const y = p0.y + (p1.y - p0.y) * alpha;
			const angle = this.lerpAngle(p0.angle, p1.angle, alpha);
			interpolated_parts[part_name] = { x: x, y: y, angle: angle };
		}

		this.renderFighter(interpolated_parts);
	}

	getStageCoords(e) {
		const $stage = $('#stage');
		const rect = $stage.getBoundingClientRect();
		const world_x = (e.clientX - rect.left) * (1200 / rect.width);
		const world_y = (e.clientY - rect.top) * (800 / rect.height);
		return { x: world_x, y: world_y };
	}

	onPointerDown(e) {
		const $svg = e.target.closest('svg.body-part');
		if (!$svg) return;

		const class_list = Array.from($svg.classList);
		const part_class = class_list.find(c => c.startsWith('part-'));
		if (!part_class) return;

		const part_name = part_class.replace(/^part-/, '');
		const coords = this.getStageCoords(e);

		this.dragging_part = part_name;
		this.emit('grab', { part: part_name, x: coords.x, y: coords.y });
	}

	onPointerMove(e) {
		if (!this.dragging_part) return;
		const coords = this.getStageCoords(e);
		this.emit('drag', { x: coords.x, y: coords.y });
	}

	onPointerUp() {
		if (!this.dragging_part) return;
		this.emit('release');
		this.dragging_part = null;
	}

	computeBounds() {
		if (!this.skeleton?.body_parts) return;
		for (const part_name in this.skeleton.body_parts) {
			const p = this.skeleton.body_parts[part_name];
			let min_x = Infinity;
			let min_y = Infinity;
			let max_x = -Infinity;
			let max_y = -Infinity;

			for (const hb of p.hitboxes) {
				for (const v of hb.local_vertices) {
					if (v.x < min_x) min_x = v.x;
					if (v.x > max_x) max_x = v.x;
					if (v.y < min_y) min_y = v.y;
					if (v.y > max_y) max_y = v.y;
				}
			}

			min_x -= 2;
			min_y -= 2;
			max_x += 2;
			max_y += 2;
			const width = max_x - min_x;
			const height = max_y - min_y;

			p.bounds = {
				min_x: min_x,
				min_y: min_y,
				width: width,
				height: height
			};
		}
	}

	renderFighter(parts_state) {
		for (const part_name in parts_state) {
			const p_state = parts_state[part_name];
			const p_skeleton = this.skeleton.body_parts[part_name];
			if (!p_skeleton?.bounds) continue;

			let $svg = this.part_elements[part_name];
			if (!$svg) {
				const b = p_skeleton.bounds;
				$svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
				$svg.classList.add('body-part', `part-${part_name}`);
				$svg.setAttribute('viewBox', `${b.min_x} ${b.min_y} ${b.width} ${b.height}`);
				$svg.style.width = `${b.width}px`;
				$svg.style.height = `${b.height}px`;
				$svg.style.transformOrigin = `${-b.min_x}px ${-b.min_y}px`;

				for (const hb of p_skeleton.hitboxes) {
					const $polygon = document.createElementNS('http://www.w3.org/2000/svg', 'polygon');
					const points_str = hb.local_vertices.map(v => `${v.x},${v.y}`).join(' ');
					$polygon.setAttribute('points', points_str);
					$polygon.classList.add('hitbox');
					$svg.appendChild($polygon);
				}

				this.part_elements[part_name] = $svg;
				this.appendChild($svg);
			}

			const b = p_skeleton.bounds;
			const deg = p_state.angle * (180 / Math.PI);
			$svg.style.transform = `translate3d(${p_state.x + b.min_x}px, ${p_state.y + b.min_y}px, 0px) rotate(${deg}deg)`;
		}
	}
}

register(RagdollFighter);
