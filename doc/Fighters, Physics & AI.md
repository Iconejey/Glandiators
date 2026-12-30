# Fighters, Physics & AI

Fighters are **active ragdolls** with **10 articulations** :

- Neck (1)
- Shoulders (2)
- Elbows (2)
- Spine (1)
- Hips (2)
- Knees (2)

And **2** more for **weapons** on hands. There are no wrist nor ankle joints but we consider a joint between forearms and weapons / shields.

So body parts are :

- Head (1)
- Torso (1)
- Upper Arms (2)
- Forearms (2)
- **Waist** (1, root)
- Upper Legs (2)
- Lower Legs (2)

Fighters are rendered using multiple **SVG files**, one for each moving body part, positioned using **CSS transforms**.

## Positions & Animations

An admin tool will be used to define positions and animation key frames, later used for AI movement model training.
It uses the waist position and the joint angles, defined for each timestamp the admin user adds.

## Physics Engine & Fighter AIs

Glandiators uses **MuJoCo** as its single physics engine across both training and production, replacing Matter.js to support native joint motor torques (PD controllers) and massively parallel GPU training with **0% sim-to-real disparity**.

### Core Stack

- **Training (Local GPU):** **MuJoCo MJX** (Python / JAX) running thousands of parallel arena simulations directly on the 2x RTX 5060 Ti GPUs.
- **Production Server (Node.js):** **`mujoco-js`** (MuJoCo compiled to WebAssembly) running headless on the CPU-only VPS.
- **Single Source of Truth:** The fighter spec JSON (exported from Figma via the lightweight converter tool) generates a single **MJCF (`.xml`)** fighter definition consumed identically by both **MuJoCo MJX** and **`mujoco-js`**.
    - _Scale convention:_ `1 px` in Figma = `1 cm` = `0.01 m` in MuJoCo.
    - _Compound limbs:_ Lower legs and feet are modeled as a single rigid `body` containing two separate convex collision `geoms` (`shin` and `foot`), avoiding concave L-shapes and extra ankle joints.

### Simulation & Inference Frequencies

| Layer                         | Frequency                                | Role                                                                                                                   |
| :---------------------------- | :--------------------------------------- | :--------------------------------------------------------------------------------------------------------------------- |
| **Physics & PD Controller**   | **60 Hz** _(or higher with substepping)_ | Computes collisions, contacts, and joint motor torques every tick via native MuJoCo actuators to reach target angles.  |
| **AI Movement Model (ONNX)**  | **30 Hz** _(Action Repeat = 2)_          | Outputs target joint angles held across 2 physics ticks. Reduces server CPU load and eliminates high-frequency jitter. |
| **AI Decision Model (ONNX)**  | **2-10 Hz**                              | Outputs the same controller values as user's keyboard or joystick + buttons to play as AI oponent.                     |
| **Network Sync (WebSockets)** | **15 Hz**                                | Sends limb transforms (`x`, `y`, `angle`) to the frontend, which smoothly interpolates them for rendering.             |

We can make one 60 Hz loop that runs physics every tick, AI movement model every 2 ticks and socket emit every 4 ticks (async so it does not make 1/4 ticks slower).

### AI Movement Model

#### Input Vector

The input vector (**observations**) passed to the neural network is structured as follows:

##### 1. Player Commands (5 values)

This is the raw normalized intent, identical whether the player uses keyboard or the tactile 8-way joystick and buttons :

- **dir_x:** -1 (backward / left), 0 (neutral), +1 (forward / right)
- **dir_y:** -1 (down / crouch), 0 (neutral), +1 (up / jump)
- **btn_hand:** 0 or 1 (hand or weapon attack)
- **btn_foot:** 0 or 1 (foot attack)
- **btn_block:** 0 or 1 (block/guard)

##### 2. Body Proprioceptive State (IMU-like sensors)

- **Root (waist):** height relative to the ground, tilt (angle), linear velocity (vx, vy), and angular velocity
- **Joints (10 + 1–2 for weapons):** current angle and angular velocity for each joint (neck, shoulders, elbows, spine, hips, knees)
- **Ground Contacts:** binary indicators (0 or 1) specifying which feet/legs (or hands) are touching the ground

##### 3. Equipment (optional)

- Physical profile of the equipped weapon (mass, length) if we want the same network to adapt to each weapon's inertia.

#### Phase 1 Training (Get-Up & Guard Pose)

The goal of Phase 1 is to train a low-level movement model that can **recover from any fallen or prone pose on the floor**, transition up into the **guard pose** defined in the JSON spec, and maintain stable standing balance without jitter.

##### Fall Recovery Dynamics vs. Locomotion

Learning to get up is fundamentally distinct from cyclic locomotion (walking, running):

- **Non-periodic & high-contact:** Recovery is a complex acyclic sequence involving rich, full-body contacts (arms, forearms, shoulders, back, knees, and feet) pushing against the floor.
- **Reward Sparsity & Local Minima:** Agents often need to temporarily drop their torso, swing limbs downward, or roll sideways to gather momentum before pushing upwards. Naive height-maximization rewards penalize these necessary preparatory motions, trapping standard RL policies in frozen local minima on the floor.

##### 1. Task Decomposition (Prone vs. Supine)

Rather than forcing a monolithic policy to learn recovery from all orientations at once, the task is split into two distinct sub-problems:

- **Rolling Over (_Prone $\to$ Supine_):** If face-down, reorient the body from prone to supine (on the back).
- **Getting Up (_Supine $\to$ Standing Guard_):** From the back, plant feet/limbs, lever the torso upright, and stabilize into guard.

A unified policy attempting to discover both transitions simultaneously suffers from conflicting exploration gradients and low convergence rates.

##### 2. Two-Stage Curriculum (HUMANUP Approach: Discovery $\to$ Regularization)

Applying heavy smoothness, energy, or torque penalties from episode 0 prevents the agent from finding viable dynamic leverage motions. Training is structured into two stages:

- **Stage I (Discovery):**
    - Train an exploratory policy with **no heavy smoothness or torque penalties**.
    - Focus purely on primary task success (vertical height, upward momentum, gravity alignment) and soft bilateral symmetry.
    - Discover successful get-up and roll-over trajectory primitives without fighting premature regularization constraints.
- **Stage II (Tracking & Regularization):**
    - Train the production policy to track and distill successful trajectories identified in Stage I.
    - Introduce strict regularization: action rate penalties (`||a_t - a_{t-1}||²`), joint acceleration damping, torque limits, and posture randomization.
    - This two-phase pipeline yields fluid, jitter-free standing transitions without sacrificing the agent's ability to get off the floor.

##### 3. "Strong-to-Weak" Torque Limit Curriculum

- **High-Torque Exploration:** Initialize early training with inflated joint torque limits (higher actuator strengths). This allows the agent to physically overcome ground friction and awkward contact jams while exploring get-up strategies.
- **Smooth Torque Annealing:** Gradually scale down torque multipliers across training steps toward target physical limits. Sampling multipliers from a normal distribution $\mathcal{N}(\beta^i, 0.04)$ smooths curriculum phase boundaries and forces the agent to learn momentum and leverage rather than relying on brute force.

##### 4. Contacts, Collisions & Full-Body Leverage

- **Upper-Body Contacts Required:** Do **not** disable or over-simplify collisions for the upper torso, shoulders, or arms. The ragdoll requires ground contact geometry on its arms and chest to post, roll, and push itself off the arena floor.
- **Posture Randomization:** Initialize training episodes across diverse fallen postures (spread-eagled, curled, face-down, face-up, twisted). Combat knockdowns land in chaotic configurations; the policy must be robust to all orientations.
- **Light Domain Randomization:** Apply minor random variations ($\pm 5\%$) to limb masses, damping, and ground friction during training so the recovery policy transfers reliably across various fighter gear and arena surfaces.

##### 5. Action Space & Smoothness

- **Target Angles (PD Control):** The network outputs desired target joint angles relative to the base fighter pose. MuJoCo's built-in position actuators / PD controller (at 60 Hz) translate these to motor torques, providing intrinsic compliance.
- **Action Smoothing Filter:** Pass actions through an exponential moving average (e.g., `action = 0.7 * new + 0.3 * prev`) before passing to actuators.
- **Rate & Effort Regularization (Stage II):** Apply penalties for action change (`||a_t - a_{t-1}||²`), joint velocities, and torques once standing in guard to eliminate micro-jitter and lock the fighter solidly in stance.

##### 6. Reward Design (Rolling Over, Getting Up & Guard Stability)

- **Rolling Over (Face-Down to Back):**
    - _Gravity Vector Alignment:_ Penalize the cosine error between the body's up-vector and the supine target direction for the pelvis, torso, and knees.
- **Getting Up (Back to Standing):**
    - _Exponential Pelvis & Head Height:_ Reward height exponentially (e.g. $\exp(h_{\text{base}}) - 1$ and $\exp(h_{\text{head}}) - 1$) up to the target standing height.
    - _Vertical Progress Bonus:_ Discrete/binary reward bonus whenever pelvis height increases relative to the previous physics tick ($\Delta h_{\text{base}} > 0$).
    - _Foot Support & Torso Verticality:_ Reward foot contact with the ground (`||F_feet|| > 0` with `h_feet < 0.2`) combined with vertical torso orientation.
    - _Soft Symmetry Penalty:_ Apply a mild penalty on left-right joint discrepancy (`||a_{\text{left}} - a_{\text{right}}||` and `||a_{\text{waist}}||`) instead of enforcing hard symmetry constraints, allowing the fighter to perform asymmetric dynamic bracing and lunges required during recovery.
- **Transition to Guard & Balance:**
    - _Guard Pose Tracking:_ As base height nears the target standing height, blend in the exponential pose error reward `r_pose` toward the JSON guard pose.
    - _Horizontal COM Velocity Penalty:_ Penalize horizontal center-of-mass velocity ($v_{\text{com}}^{xy}$) to prevent drifting, hopping, or endless foot-shuffling once standing.
    - _Trajectory Retiming & Temporal Lookahead:_ To control recovery pacing (e.g. slower, sluggish get-up when stunned), retime reference trajectories and provide future target poses at $t+1$ and $t+5$ in the observation vector.

##### 7. Reset Strategy & Episode Flow

- **No Early Termination on Fall:** Do not abort episodes when the head or torso strikes the floor; allow fixed-duration episodes (4–6 seconds) so the policy experiences the entire trajectory from floor contact to complete recovery.
- **Reference State Initialization (RSI):** Mix starting states across training batches:
    - ~20% already in guard pose (immediate balance & posture holding).
    - ~30% kneeling or off-balance.
    - ~50% flat on the floor (prone and supine variations).
- **Virtual Assist ("Training Wheels"):** An optional light upward assist force on the pelvis can aid initial exploration, decayed by 10% whenever episode recovery rate exceeds 80% until reaching 0.

> [!NOTE]
> We will document level 2 and 3 later when we get a stable level 1 model.

### AI Desision Model

Since solo means no other player, we need the opponent fighter to fight on its own.

The opponent AI will take the current state as entry and return `[dir_x, dir_y, btn_hand, btn_foot, btn_block]` as if it had its own keyboard / joystick to play with.

No need to run on every tick, and **reaction speed** could vary depending on the enemy's **difficulty** : **2 Hz** for an easy oponent, and **10 Hz** for a boss.

#### Finite State Machine (FSM)

We will start with a finite state machine with simple rules like :

- If far away, move forward
- If near, attack
- If being attacked, guard or move back

We could add some randomization so that it does not always do the same attacks.

#### ONNX Model

A high level neural network, like the low level one responsible of animating the active ragdoll, will be trained against the FSM to learn to play.

In pure RL (reinforcement learning), a decision-making AI trained via **self-play** in a fighting game may sometimes discover "ugly" yet effective strategies (for example, repeatedly spamming the same attack, or fleeing indefinitely once it has the upper hand).

**To counter this:** Add a small reward for **engagement distance** (encouraging the AI ​​to stay close or move forward) and a slight penalty if the same button is spammed without landing a hit.
