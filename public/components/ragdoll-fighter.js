class RagdollFighter extends CustomComponent {
	connectedCallback() {
		this.skeleton = null;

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
		});

		this.socketListener('state', state => {
			if (!this.skeleton || !state?.parts) return;
			this.renderFighter(state.parts);
		});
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

			let $svg = this.$(`svg.part-${part_name}`);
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

				this.appendChild($svg);
			}

			const b = p_skeleton.bounds;
			const deg = p_state.angle * (180 / Math.PI);
			$svg.style.transform = `translate3d(${p_state.x + b.min_x}px, ${p_state.y + b.min_y}px, 0px) rotate(${deg}deg)`;
		}
	}
}

register(RagdollFighter);
