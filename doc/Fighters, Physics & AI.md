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

The goal of Phase 1 is to train a low-level movement model that can **stand up from any random starting pose**, reach the **guard pose** defined in the JSON spec, and hold it smoothly without jitter.

##### 1. Action Space & Smoothness

- **Target Angles (not raw torques):** The network outputs desired angle offsets around the guard pose for the joints. MuJoCo's built-in position actuators / PD controller (running at 60 Hz) convert these into motor torques, naturally damping oscillations.
- **Action Smoothing Filter:** Apply an exponential moving average (e.g., `action = 0.7 * new + 0.3 * prev`) before passing target angles to the actuators.
- **Rate & Effort Penalties:** Penalize large changes between consecutive actions (`||a_t - a_{t-1}||²`), angular velocities, and applied torques to eliminate shaking and freeze the fighter calmly once in guard.

##### 2. Curriculum & Reset Strategy

- **Virtual Assist ("Training Wheels"):** Apply a light upward assisting force on the pelvis/torso at the start of training. Gradually reduce it by 10% whenever the success rate exceeds 80% until the force reaches **0**.
- **Reference State Initialization (RSI):** Randomly mix starting states:
    - ~20% directly in guard pose (to learn immediate balance).
    - ~30% slightly off-balance or kneeling.
    - ~50% lying flat or crumpled with small random initial velocities.
- **No Early Termination on Fall:** Do not end the episode when the head touches the ground; let the episode run for a fixed window (4–6 seconds) so the agent learns full recovery.

##### 3. Observations & Reward Shaping

- **Required Observations:** Relative joint angles and angular velocities, pelvis height/angle/velocity, **previous action (`a_{t-1}`)**, and optional foot ground-contact flags.
- **Smooth Exponential Rewards:** Combine exponential kernels for pelvis height, joint pose error relative to the JSON guard pose, torso verticality, and a low-velocity stability bonus (_deadzone_) once the target pose is reached.
- **Light Domain Randomization:** Add minor random noise (±5%) to limb masses and ground friction during training to keep the guard pose robust across different gear and weapons.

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
