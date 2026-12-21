# Fighters

Fighters are ragdolls with **10 articulations** :

- Neck (1)
- Shoulders (2)
- Elbows (2)
- Spine (1)
- Hips (2)
- Knees (2)

And **1-2** more depending on the **weapons**. There are no wrist nor ankle joints but we consider a joint between forearms and weapons.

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

- Their **purpose** (head, arm, weapon...)
- Their **joint positions** (shoulder, elbow, ...)

## Animations and Physics

Instead of using traditional animation with detailed keyframes and state machines, we want to run entirely on physics. A **Matter.js** physics engine will run in the **backend** alongside a **neural network** model trained with **reinforcement learning (RL)** that applies **joint torques**. This method inspired by Angular Motors / PD Controller in **robotics** allows for natural and fun **active ragdoll** movements and **fault-tolerant locomotion**.

Some behaviors, like being able to stand or move forward will only need **reward engineering**. But advanced movements like rolls or attacks with weapons will require **DeepMimic / AMP (Imitation Guidance)** with **keyframes**.

An admin tool will allow defining a context (start position, weapon used, user inputs...) and then define the fighter root's position and joint angles for multiple keyframes with timecodes.

A PC with two 5060 Ti (16 Go) GPUs will be dedicated to **training** the model using a node worker that connects to the main server through **sockets** and waits for instructions. When an admin applies changes to some animation and presses "train model", the new data is sent to the worker. When the training is done, the worker sends the new training **result file**.

Here are the different training levels :

### Level 1 training (Standing)

This training level focuses solely on the fighter being able to stand up. **reward engineering** will help the model learn to go from **any random starting position** to standing on two legs.

### Level 2 training (Locomotion)

The model needs to know how to stand so that this training level can focus on being able to _walk_ using **reward engineering**.

### Level 3 training (Complex movements)

Now that the model is capable of standing and walking, we can start from a guard position and ask the model to learn complex movements using the animation keyframes and **DeepMimic / AMP (Imitation Guidance)**.

---

Each training level's result will be saved so that when admin needs to train again for a new animation, we won't need to train for levels 1 and 2 again.

> [!WARNING]
> Level 2 and 3 cannot solely learn from a standing position as it could cause the model to forget level 1 (being able to stand). To prevent this, the starting position will be completely random 20% of the time.
