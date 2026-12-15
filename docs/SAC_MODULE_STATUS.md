# Step 4C: SAC module refactoring

## Source basis
Refactored from original notebook cells 22, 24, 26 and 28. Cell 30 contains
notebook-specific agent initialisation; cell 32 contains a short replay/update
smoke run.

## Preserved algorithm
- 256-256 MLP actor with Gaussian policy and tanh squashing
- Twin Q critics and target critics
- Automatic entropy temperature (`log_alpha`)
- Replay buffer
- SAC critic, actor and temperature updates
- Defaults: gamma=0.99, tau=0.005, learning rate=3e-4, batch size=256
- Default action scale 2.0, matching the original notebook

## Refactoring improvements
- Device is an explicit agent property rather than a notebook global.
- State and action dimensions are checked at runtime.
- Replay buffer checks finite values and dimension consistency.
- Checkpoint save/load includes networks, target networks and optimizer states.
- Optional per-dimension action bounds are supported.

## Important compatibility issue
The supplied `MixedPlatoonEnv` action space was inspected as Box(-3.0, 2.0, (3,)).
The original notebook Actor used `tanh(raw_action) * 2.0`, which restricts
commands to [-2, 2], not the full environment interval [-3, 2]. The refactored
Actor can use explicit `action_low` and `action_high`; do not silently change
the historical experiment configuration. Record which action-bound setting
was used in each experiment.

## Observation dimension issue
The notebook's original environment has 27 observations and the delay-aware
environment has 30. An agent initialised for one must not be used with the other.
The new `select_action` raises an informative error when dimensions do not match.

## Test status
Tests cover action shape/bounds, dimension mismatch, replay/update and checkpoint
round-trip. They must be run in the target Colab environment before release.
