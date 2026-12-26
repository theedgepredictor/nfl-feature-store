# NFL Feature Store

Tables of what is known about NFL games and players, built for models to read.

## Language

**Feature store**:
One table of features, saved a season at a time.

**Event**:
A game, as the thing a **Feature store** describes.

**Season**:
The NFL season named by the year it starts in. The current one changes on May 1.

**Finished game**:
A game with both final scores.

**Betting line**:
The spread and total set for a game. A finished game without one is left out.
_Avoid_: Vegas odds

**Elo rating**:
A team's strength number going into a game.

**Team feature**:
A measure of one team going into a game, for its offense or its defense.

**Rank**:
A team's place in the league on a **Team feature**, 1 being best.

**Fantasy projection**:
The points and stats expected of one player in one week, before it is played.
_Avoid_: Prediction

**Waiting for stats**:
A recent **Finished game** whose score is out but whose play stats are not yet.
