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
