# Fighters

Fighters are ragdolls with **10 articulations** :

- Neck (1)
- Shoulders (2)
- Elbows (2)
- Spine (1)
- Hips (2)
- Knees (2)

And **1-2** more depending on the **weapons**. There are no wrist nor ankle joints but we consider a joint between forearms and weapons / shields.

So body parts are :

- Head (1)
- Torso (1)
- Upper Arms (2)
- Forearms (2)
- **Waist** (1, root)
- Upper Legs (2)
- Lower Legs (2)

## Frontend

Fighters are rendered using multiple **SVG files**, one for each moving body part, positioned using **CSS transforms**.

An admin tool will allow adding new SVG files and defining :

- Their **purpose** (head, arm, weapon, shield...)
- Their **alignment coords** to fit the hitbox and joints

## Animations and Physics

Instead of using traditional animation with detailed keyframes and state machines, we want to run entirely on physics. A **Matter.js** physics engine will run in the **backend** alongside a **neural network** model using an **ONNX** file trained with **reinforcement learning (RL)** that applies **joint torques** every **tick (60 Hz)**. This method inspired by Angular Motors / PD Controller in **robotics** allows for natural and fun **active ragdoll** movements and **fault-tolerant locomotion**.

An admin tool will allow defining a context (start position, weapon used, user inputs...) and then define the fighter root's position and joint angles for multiple keyframes with timecodes.

### Input Vector

The input vector (**observations**) passed to the neural network is structured as follows:

#### 1. Player Commands (4 values)

This is the raw normalized intent, identical whether the player uses ZSQD or the 8-way joystick:

- **dir_x:** -1 (backward / left), 0 (neutral), +1 (forward / right)
- **dir_y:** -1 (down / crouch), 0 (neutral), +1 (up / jump)
- **btn_hand:** 0 or 1 (hand or weapon attack)
- **btn_foot:** 0 or 1 (foot attack)
- **btn_block:** 0 or 1 (block/guard)

#### 2. Body Proprioceptive State (IMU-like sensors)

- **Root (waist):** height relative to the ground, tilt (angle), linear velocity (vx, vy), and angular velocity
- **Joints (10 + 1–2 for weapons):** current angle and angular velocity for each joint (neck, shoulders, elbows, spine, hips, knees)
- **Ground Contacts:** binary indicators (0 or 1) specifying which feet/legs (or hands) are touching the ground

#### 3. Equipment (optional)

- Physical profile of the equipped weapon (mass, length) if we want the same network to adapt to each weapon's inertia.

### Training

A PC with two 5060 Ti (16 Go) GPUs will be dedicated to **training** the model using a node worker that connects to the main server through **sockets** and waits for instructions. When an admin applies changes to some animation and presses "train model", the new data is sent to the worker. When the training is done, the worker sends the new training **result file**.

Here are the different training levels :

#### Level 1 training (Standing)

This training level focuses solely on the fighter being able to stand up. **Reward engineering** will help the model learn to go from **any random starting position** to standing on two legs.

#### Level 2 training (Locomotion)

The model needs to know how to stand so that this training level can focus on being able to _walk_ using **reward engineering**.

#### Level 3 training (Complex movements)

Now that the model is capable of standing and walking, we can start from a guard position and ask the model to learn complex movements using the animation keyframes and **DeepMimic / AMP (Imitation Guidance)**.

---

Each training level's result will be saved so that when admin needs to train again for a new animation, we won't need to train for levels 1 and 2 again.

> [!WARNING]
> Level 2 and 3 cannot solely learn from a standing position as it could cause the model to forget level 1 (being able to stand). To prevent this, the starting position will be completely random 20% of the time.

> [!NOTE]
> Level 1 and 2 will be trained using dedicated scripts instead of automated socket requests to a server on the training machine.
