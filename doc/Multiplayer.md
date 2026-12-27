# Multiplayer

## Game Modes

### Armory

In all multiplayer game modes, fighters start **"en slip"** (No equipment). Before each round (including the first one), players get a small amount of coins to buy weapons and armor in the **armory**.

To preserve fun when players have a skill difference, the game uses a **rubber-banding / comeback mechanic**. The loser of the round gets a little more coins for the next round, allowing them to get slightly better stuff.

Coins accumulate, allowing players to save for expensive items. When players choose to replay, coins go back to zero.

> [!NOTE]
> Multiplayer coins are ephemephemeral and can not be used in solo campaign. Solo coins can't be used in multiplayer either.

### 1v1

The 1v1 game mode concists of two players fighting against each other for 5 or more rounds.

### Tournament

The tournament game mode allows playing with more than 2 people (at least 3).

Players first play **qualification rounds**, then **semi-final** and **the final**.

#### Qualification Rounds (QRs)

QRs are quick **single-round** battles. Their role is to determine which players will be qualified in semi-finals.

Each player will play two QRs. Battles being between two players, that means there will be **as many QR battles as players** (6 players => 6 QRs).

Each player will earn points during QRs in the following cases :

- Winning
- Winning with less than 10% damage
- Winning in less than 15 seconds
- Headshots

The 4 players with the most points will be qualified.

> [!NOTE]
> If there are 4 players, no need for QRs. They go straight to semi-finals. If there are 3 players, QRs lead to finals since there are not enough players for seli-finals.

#### Semi Finals & The Final

Semi-finals and the final consist of 3 round battles. The two winners in both semi-final battles will fight during the final.

#### Prevent Boreness

To prevent boreness, we want to avoid waiting screens :

- In **party mode**, we only see one battle at a time on the main screen, but everyone in the room is watching it.
- In **matchmaking** and **friends** modes, tournament QRs and semi-finals are happening**in parallel**.
- When a player needs to wait for another one, we allow them to watch other battles as a spectator.

## Multiplayer Modes

### Matchmaking

Matchmaking multiplayer mode allows user to find people to play with **on the internet**.

### Friends

Players can also send invitation links to friends to play with them.

### Party Mode

The party mode allows friends and families to play in the same room **on the same screen**, using their **mobile phones as controllers**.

The device on which the party mode runs shows a QR **Code** to join the lobby.

Once enough players joined and every players are ready, the game starts.

#### Google Cast

To play in party mode on the same screen with friends and family, what could be better then playing on the TV screen ?

To allow that, we allow players to start the party mode on a casting device using **Google Cast Web Sender SDK**. It loads a web page, the same as the mobile / desktop one in party mode, showing the QR Code to join the lobby.
