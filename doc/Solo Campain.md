# Solo Campaign

The solo campaign contains a story with some **lore** divided into chapters, represented as nodes along a path on a map. Each chapter has its own piece of **story** and **theme / ambience**. All chapters have four locations :

- The **armory**, where the player can buy **equipment**.
- The **arenas**, where the player can control a fighter on a 2D environment with a ground and a parallax background. The arenas are the **training camp**, a **duel** arena, and the **pit**.

## Armory

The armory is where the player can use his coins to buy **weapons**, **armor** and **gear**.

## Training Camp

The training camp is the arena where the player can test the physics, movements and new weapons against a **Dummy**.

## Duel Arena

The duel arena is the arena where the player can **progress in the story**. Each chapter has its own list of **opponents** with an **increasing difficulty**, forcing the player to buy new equipment and gear to progress.

A duel consists of **3 rounds** (or two if the first two rounds were lost or won) against the same opponent. Each round starts with **full health**.

This arena can also feature things like :

- Ground/wall spikes
- Giant Ball / Pendulum
- Slippery floor
- Wind
- Non-flat ground (sloping, stairs, rocks)
- Spring-loaded platforms
- Cliff edges

The last opponent in the list is the **boss**. Defeating the boss unlocks the next chapter.

## The Pit

The pit is the only arena where the player can make solo coins.

The player has to fight for **10 rounds** against different random opponents. After each round, health is only **partially restored**. Each opponent is **stronger** than the previous one.

The **prize pool** increases with **each round**, but completing all 10 rounds grants a **bonus**.

> [!NOTE]
> These coins are only available in the solo campaign mode. It cannot be used in multiplayer.

## Oponent AI

Since solo means no other player, we need the opponent fighter to fight on its own.

The opponent AI will take the current state as entry and return `[dir_x, dir_y, btn_hand, btn_foot, btn_block]` as if it had its own controller.

No need to run on every tick, and reaction speed could vary depending on the enemy's difficulty : **400 ms** for an easy oponent, and **100 ms** for a boss.

#### Current State Entry

Both functions will use the same entry parameters :

- rel_x : [-1, 1]
- rel_y : [-1, 1]
- self_hp : [0, 1]
- self_waist_y : [0, 1]
- self_waist_angle : [-1, 1]
- self_vx : [-1, 1]
- self_vy : [-1, 1]
- self_limb_head : {0, 1}
- self_limb_front_arm : {0, 1}
- self_limb_back_arm : {0, 1}
- self_limb_front_leg : {0, 1}
- self_limb_back_leg : {0, 1}
- self_front_reach : [0, 1]
- self_front_mass : [0, 1]
- self_front_is_weapon : {0, 1}
- self_front_is_shield : {0, 1}
- self_back_reach : [0, 1]
- self_back_mass : [0, 1]
- self_back_is_weapon : {0, 1}
- self_back_is_shield : {0, 1}
- self_is_two_handed : {0, 1}
- opp_hp : [0, 1]
- opp_waist_y : [0, 1]
- opp_waist_angle : [-1, 1]
- opp_vx : [-1, 1]
- opp_vy : [-1, 1]
- opp_limb_head : {0, 1}
- opp_limb_front_arm : {0, 1}
- opp_limb_back_arm : {0, 1}
- opp_limb_front_leg : {0, 1}
- opp_limb_back_leg : {0, 1}
- opp_weapon_pos_x : [-1, 1]
- opp_weapon_pos_y : [-1, 1]
- opp_weapon_vel_x : [-1, 1]
- opp_weapon_vel_y : [-1, 1]
- opp_front_reach : [0, 1]
- opp_front_mass : [0, 1]
- opp_front_is_weapon : {0, 1}
- opp_front_is_shield : {0, 1}
- opp_back_reach : [0, 1]
- opp_back_mass : [0, 1]
- opp_back_is_weapon : {0, 1}
- opp_back_is_shield : {0, 1}
- opp_is_two_handed : {0, 1}
- dist_left_hazard : [0, 1]
- dist_right_hazard : [0, 1]
- ground_slope : [-1, 1]

#### Finite State Machine (FSM)

We will start with a finite state machine with simple rules like :

- If far away, move forward
- If near, attack
- If being attacked, guard or move back

We could add some randomization so that it does not always do the same attacks.

#### ONNX Model

A high level neural network, like the low level one responsible of animating the active ragdoll, will be trained against the FSM to fight against the player.

In pure RL (reinforcement learning), a decision-making AI trained via **self-play** in a fighting game may sometimes discover "ugly" yet effective strategies (for example, repeatedly spamming the same attack, or fleeing indefinitely once it has the upper hand).

**To counter this:** Add a small reward for **engagement distance** (encouraging the AI ​​to stay close or move forward) and a slight penalty if the same button is spammed without landing a hit.
