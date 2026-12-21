class AdminSkeletonTool extends CustomComponent {
	static selectors = {
		$canvas: '#canvas',
		$sidebar: '#sidebar',
		$add_body_part_btn: '#add-body-part'
	};

	connectedCallback() {
		this.innerHTML = html`
			<div id="canvas"></div>
			<div id="sidebar">
				<div id="btns">
					<button id="hitbox-tool">H</button>
					<button id="joint-tool">J</button>
				</div>
				<div id="body-parts">
					<button id="add-body-part">+</button>
				</div>
			</div>
		`;
	}
}

register(AdminSkeletonTool);
