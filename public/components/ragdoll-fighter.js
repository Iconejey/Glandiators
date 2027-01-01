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

		this.is_paused = true;
		this.is_model_enabled = true;
		this.target_pose = null;
		this.selected_part = null;
		this.fighter_state = 'STANDING';
		this.vertical_pull_percent = 0;
		this.part_to_joint = {
			head: 'neck',
			torso: 'spine',
			front_upperarm: 'front_shoulder',
			front_forearm: 'front_elbow',
			back_upperarm: 'back_shoulder',
			back_forearm: 'back_elbow',
			front_upperleg: 'front_hip',
			front_lowerleg: 'front_knee',
			back_upperleg: 'back_hip',
			back_lowerleg: 'back_knee'
		};

		this.socketListener('init', data => {
			this.skeleton = data.skeleton;
			this.is_paused = data.is_paused ?? true;
			this.is_model_enabled = data.is_model_enabled ?? true;
			this.raw_stage1_mode = data.raw_stage1_mode ?? false;
			this.target_pose = data.target_pose ?? null;
			this.model_reward = data.model_reward ?? null;
			this.model_name = data.model_name ?? null;
			this.vertical_pull_percent = data.verticalPullPercent ?? 0;
			this.computeBounds();
			this.initToolbar();
			this.updateHud();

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

		this.socketListener('pause_state', data => {
			this.is_paused = data.is_paused;
			if (!this.is_paused) {
				this.deselectPart();
			}
			this.updateHud();
		});

		this.socketListener('model_state', data => {
			this.is_model_enabled = data.is_model_enabled;
			this.updateHud();
		});

		this.socketListener('raw_stage1_state', data => {
			this.raw_stage1_mode = data.raw_stage1_mode;
			this.updateHud();
		});

		this.socketListener('fighter_state', data => {
			if (data && data.state) {
				this.fighter_state = data.state;
			}
			if (data && data.verticalPullPercent !== undefined) {
				this.vertical_pull_percent = data.verticalPullPercent;
			}
			this.updateHud();
		});

		this.socketListener('model_update', data => {
			this.model_reward = data?.model_reward ?? null;
			this.model_name = data?.model_name ?? null;
			this.updateHud();

			const $rew = document.getElementById('hud-reward');
			if ($rew) {
				$rew.classList.add('reward-updated');
				setTimeout(() => $rew.classList.remove('reward-updated'), 1200);
			}
		});

		this.socketListener('limits_updated', data => {
			if (this.target_pose && data?.joint_limits) {
				this.target_pose.joint_limits = data.joint_limits;
				this.updateToolbar();
			}
		});

		this.socketListener('target_pose_reset', data => {
			if (data?.target_pose) {
				this.target_pose = data.target_pose;
				this.updateToolbar();
				if (data.target_pose.body_parts) {
					this.renderFighter(data.target_pose.body_parts);
				}
			}
		});

		this.socketListener('pose_saved', () => {
			const $st = document.getElementById('tb-status');
			if ($st) {
				$st.textContent = 'Saved to JSON!';
				$st.style.color = '#3fb950';
				setTimeout(() => {
					if ($st && this.selected_part === 'waist') {
						$st.textContent = 'Arrows: Up/Dn=Y, L/R=Angle';
						$st.style.color = '#8b949e';
					} else if ($st) {
						$st.textContent = '';
					}
				}, 3000);
			}
		});

		this.socketListener('state', state => {
			if (!this.skeleton || !state?.parts) return;

			let hudChanged = false;
			if (state.fighterState && state.fighterState !== this.fighter_state) {
				this.fighter_state = state.fighterState;
				hudChanged = true;
			}
			if (state.verticalPullPercent !== undefined && state.verticalPullPercent !== this.vertical_pull_percent) {
				this.vertical_pull_percent = state.verticalPullPercent;
				hudChanged = true;
			}
			if (hudChanged) {
				this.updateHud();
			}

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

		window.addEventListener('contextmenu', e => {
			if (!this.is_paused) {
				e.preventDefault();
				const $svg = e.target.closest('svg.body-part') || e.target.closest('.hitbox')?.closest('svg.body-part');
				const part_name = $svg?.dataset?.part || 'torso';
				const coords = this.getStageCoords(e);
				const forceX = coords.x < 600 ? 90 : -90;
				const forceZ = 50;
				this.emit('apply_impact', { part: part_name, forceX, forceZ });
				return;
			}
			const $part = e.target.closest('svg.body-part') || e.target.closest('.hitbox')?.closest('svg.body-part');
			if ($part) {
				e.preventDefault();
				const part_name = $part.dataset.part;
				if (part_name) {
					this.selectPart(part_name);
				}
			}
		});

		window.addEventListener('keydown', e => {
			if (e.key?.toLowerCase() === 'r') {
				this.snapshots = [];
				this.render_time = null;
				this.time_offset = null;
				this.emit('reset');
			} else if (e.key === ' ' || e.key?.toLowerCase() === 'p') {
				this.emit('toggle_pause');
			} else if (e.key?.toLowerCase() === 'm' || e.key?.toLowerCase() === 'k') {
				this.emit('toggle_unconscious');
			} else if (e.key?.toLowerCase() === 'b') {
				this.emit('toggle_raw_stage1_mode');
			} else if (this.is_paused && this.selected_part === 'waist' && this.target_pose) {
				let moved = false;
				if (e.key === 'ArrowUp') {
					e.preventDefault();
					this.target_pose.waist.y -= 2;
					moved = true;
				} else if (e.key === 'ArrowDown') {
					e.preventDefault();
					this.target_pose.waist.y += 2;
					moved = true;
				} else if (e.key === 'ArrowLeft') {
					e.preventDefault();
					this.target_pose.waist.angle -= 0.02;
					moved = true;
				} else if (e.key === 'ArrowRight') {
					e.preventDefault();
					this.target_pose.waist.angle += 0.02;
					moved = true;
				}
				if (moved) {
					this.emit('update_waist', {
						x: this.target_pose.waist.x,
						y: this.target_pose.waist.y,
						angle: this.target_pose.waist.angle
					});
					this.updateToolbar();
				}
			}
		});

		document.getElementById('hud-pause')?.addEventListener('click', () => this.emit('toggle_pause'));
		document.getElementById('hud-raw')?.addEventListener('click', () => this.emit('toggle_raw_stage1_mode'));
		document.getElementById('hud-state')?.addEventListener('click', () => this.emit('toggle_unconscious'));
		document.getElementById('hud-reset')?.addEventListener('click', () => {
			this.snapshots = [];
			this.render_time = null;
			this.time_offset = null;
			this.emit('reset');
		});
	}

	selectPart(part_name) {
		this.selected_part = part_name;
		for (const name in this.part_elements) {
			const el = this.part_elements[name];
			if (name === part_name) {
				el.classList.add('selected');
			} else {
				el.classList.remove('selected');
			}
		}
		const $tb = document.getElementById('pose-toolbar');
		if ($tb) $tb.classList.add('visible');
		this.updateToolbar();
	}

	deselectPart() {
		this.selected_part = null;
		for (const name in this.part_elements) {
			this.part_elements[name].classList.remove('selected');
		}
		const $tb = document.getElementById('pose-toolbar');
		if ($tb) $tb.classList.remove('visible');
	}

	initToolbar() {
		const $slider = document.getElementById('tb-slider');
		const $min_limit = document.getElementById('tb-min-limit');
		const $max_limit = document.getElementById('tb-max-limit');
		const $save_btn = document.getElementById('tb-save-btn');

		if ($slider) {
			$slider.addEventListener('input', () => {
				if (!this.target_pose || !this.selected_part) return;
				const val = parseFloat($slider.value);
				const $val = document.getElementById('tb-angle-val');
				if ($val) $val.textContent = val.toFixed(2) + ' rad';

				if (this.selected_part === 'waist') {
					this.target_pose.waist.angle = val;
					this.emit('update_waist', {
						x: this.target_pose.waist.x,
						y: this.target_pose.waist.y,
						angle: val
					});
				} else {
					const j_name = this.part_to_joint[this.selected_part];
					if (j_name) {
						this.target_pose.joint_angles[j_name] = val;
						this.emit('update_pose_joint', { joint: j_name, angle: val });
					}
				}
			});
		}

		if ($min_limit) {
			$min_limit.addEventListener('click', () => {
				if (!this.target_pose || !this.selected_part) return;
				if (this.selected_part === 'waist') {
					const cur = this.target_pose.waist_limits?.min ?? -1.57;
					const res = prompt('Enter new min angle for waist (radians):', cur);
					if (res !== null) {
						const num = parseFloat(res);
						if (!isNaN(num)) {
							if (!this.target_pose.waist_limits) this.target_pose.waist_limits = { min: -1.57, max: 1.57 };
							this.target_pose.waist_limits.min = num;
							this.updateToolbar();
						}
					}
				} else {
					const j_name = this.part_to_joint[this.selected_part];
					const jl = this.target_pose.joint_limits?.[j_name];
					if (jl) {
						const res = prompt(`Enter new min angle for ${j_name} (radians):`, jl.min);
						if (res !== null) {
							const num = parseFloat(res);
							if (!isNaN(num)) {
								jl.min = num;
								this.emit('update_joint_limit', { joint: j_name, min: num });
								this.updateToolbar();
							}
						}
					}
				}
			});
		}

		if ($max_limit) {
			$max_limit.addEventListener('click', () => {
				if (!this.target_pose || !this.selected_part) return;
				if (this.selected_part === 'waist') {
					const cur = this.target_pose.waist_limits?.max ?? 1.57;
					const res = prompt('Enter new max angle for waist (radians):', cur);
					if (res !== null) {
						const num = parseFloat(res);
						if (!isNaN(num)) {
							if (!this.target_pose.waist_limits) this.target_pose.waist_limits = { min: -1.57, max: 1.57 };
							this.target_pose.waist_limits.max = num;
							this.updateToolbar();
						}
					}
				} else {
					const j_name = this.part_to_joint[this.selected_part];
					const jl = this.target_pose.joint_limits?.[j_name];
					if (jl) {
						const res = prompt(`Enter new max angle for ${j_name} (radians):`, jl.max);
						if (res !== null) {
							const num = parseFloat(res);
							if (!isNaN(num)) {
								jl.max = num;
								this.emit('update_joint_limit', { joint: j_name, max: num });
								this.updateToolbar();
							}
						}
					}
				}
			});
		}

		if ($save_btn) {
			$save_btn.addEventListener('click', () => {
				if (!this.target_pose) return;
				this.emit('save_target_pose', {
					waist: this.target_pose.waist,
					joint_angles: this.target_pose.joint_angles,
					joint_limits: this.target_pose.joint_limits
				});
				const $st = document.getElementById('tb-status');
				if ($st) {
					$st.textContent = 'Saving...';
					$st.style.color = '#58a6ff';
				}
			});
		}
	}

	updateToolbar() {
		if (!this.selected_part || !this.target_pose) return;
		const $name = document.getElementById('tb-part-name');
		const $val = document.getElementById('tb-angle-val');
		const $min = document.getElementById('tb-min-limit');
		const $max = document.getElementById('tb-max-limit');
		const $slider = document.getElementById('tb-slider');
		const $status = document.getElementById('tb-status');

		if (this.selected_part === 'waist') {
			const min_val = this.target_pose.waist_limits?.min ?? -1.57;
			const max_val = this.target_pose.waist_limits?.max ?? 1.57;
			const angle = this.target_pose.waist.angle;

			if ($name) $name.textContent = 'waist (root)';
			if ($val) $val.textContent = angle.toFixed(2) + ' rad';
			if ($min) $min.textContent = min_val.toFixed(2);
			if ($max) $max.textContent = max_val.toFixed(2);
			if ($slider) {
				$slider.min = min_val;
				$slider.max = max_val;
				$slider.step = '0.01';
				$slider.value = angle;
			}
			if ($status) {
				$status.textContent = 'Arrows: Up/Dn=Y, L/R=Angle';
				$status.style.color = '#8b949e';
			}
		} else {
			const j_name = this.part_to_joint[this.selected_part];
			const jl = this.target_pose.joint_limits?.[j_name];
			const angle = this.target_pose.joint_angles?.[j_name] ?? 0.0;
			const min_val = jl ? jl.min : -1.57;
			const max_val = jl ? jl.max : 1.57;

			if ($name) $name.textContent = `${this.selected_part} (${j_name})`;
			if ($val) $val.textContent = angle.toFixed(2) + ' rad';
			if ($min) $min.textContent = min_val.toFixed(2);
			if ($max) $max.textContent = max_val.toFixed(2);
			if ($slider) {
				$slider.min = min_val;
				$slider.max = max_val;
				$slider.step = '0.01';
				$slider.value = angle;
			}
			if ($status) {
				$status.textContent = '';
			}
		}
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

		if (this.snapshots.length === 1) {
			this.renderFighter(this.snapshots[0].parts);
			return;
		}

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
		if (e.button !== 0) return;
		const $svg = e.target.closest('svg.body-part');
		if (!$svg) return;

		const class_list = Array.from($svg.classList);
		const part_class = class_list.find(c => c.startsWith('part-'));
		if (!part_class) return;

		const part_name = part_class.replace(/^part-/, '');
		const coords = this.getStageCoords(e);

		this.dragging_part = part_name;
		this.last_drag_x = coords.x;
		this.last_drag_y = coords.y;
		this.last_drag_t = performance.now();
		this.drag_vx = 0;
		this.drag_vy = 0;
		this.emit('grab', { part: part_name, x: coords.x, y: coords.y });
	}

	onPointerMove(e) {
		if (!this.dragging_part) return;
		const coords = this.getStageCoords(e);
		const now = performance.now();
		const dt = (now - (this.last_drag_t || now)) / 1000;
		if (dt > 0.005) {
			this.drag_vx = (coords.x - this.last_drag_x) / dt;
			this.drag_vy = (coords.y - this.last_drag_y) / dt;
			this.last_drag_x = coords.x;
			this.last_drag_y = coords.y;
			this.last_drag_t = now;
		}
		this.emit('drag', { x: coords.x, y: coords.y });
	}

	onPointerUp() {
		if (!this.dragging_part) return;
		this.emit('release', { vx: this.drag_vx || 0, vy: this.drag_vy || 0 });
		this.dragging_part = null;
		this.drag_vx = 0;
		this.drag_vy = 0;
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
				$svg.dataset.part = part_name;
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

	updateHud() {
		const $pause = document.getElementById('hud-pause');
		const $raw = document.getElementById('hud-raw');
		const $reward = document.getElementById('hud-reward');
		if ($pause) {
			if (this.is_paused) {
				$pause.textContent = 'PAUSED [P / Space]';
				$pause.className = 'hud-item hud-paused';
			} else {
				$pause.textContent = 'RUNNING [P / Space]';
				$pause.className = 'hud-item hud-running';
			}
		}
		if ($raw) {
			if (this.raw_stage1_mode) {
				$raw.textContent = 'RAW EVAL: ON [B]';
				$raw.className = 'hud-item hud-raw-on';
			} else {
				$raw.textContent = 'RAW EVAL: OFF [B]';
				$raw.className = 'hud-item hud-hint';
			}
		}
		if ($reward) {
			if (this.model_reward !== null && this.model_reward !== undefined) {
				$reward.textContent = `REWARD: ${this.model_reward}`;
				$reward.title = `Active Model: ${this.model_name || 'lvl1'}`;
			} else {
				$reward.textContent = 'REWARD: --';
				$reward.title = 'No active model';
			}
		}
		const $state = document.getElementById('hud-state');
		if ($state) {
			const s = this.fighter_state || 'STANDING';
			$state.textContent = `STATE: ${s} [M]`;
			if (s === 'UNCONSCIOUS') {
				$state.className = 'hud-item hud-paused';
			} else if (s === 'RECOVERING') {
				$state.className = 'hud-item hud-raw-on';
			} else {
				$state.className = 'hud-item hud-model-on';
			}
		}

		const $pull = document.getElementById('hud-pull');
		if ($pull) {
			const pct = Math.max(0, Math.min(100, Math.round(this.vertical_pull_percent || 0)));
			$pull.textContent = `PULL: ${pct}%`;
		}
	}
}

register(RagdollFighter);
