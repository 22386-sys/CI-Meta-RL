# Notebook execution order and extraction notes

The original notebook contains 99 cells (code and markdown). Its code cells were
executed sequentially in the saved notebook, with recorded outputs in the file.

The grouped source files are assembled from these original cell indices:

## `preprocessing/ngsim_pipeline.py`

Original cells: 1, 2, 3, 4, 5, 6

## `intention_inference/hmm_pipeline.py`

Original cells: 8, 10, 12, 14, 16, 81, 83, 85

## `simulation/platoon_environment.py`

Original cells: 19, 20

## `meta_rl_controller/sac_components.py`

Original cells: 22, 24, 26, 28, 30, 32

## `meta_rl_controller/maml_training.py`

Original cells: 34, 36, 38, 40, 42, 43, 44, 45, 47, 49, 51, 53, 55, 57, 59, 61, 63

## `delay_aware_control/delay_aware_controller.py`

Original cells: 65, 67, 68, 69, 70, 71, 73, 75, 77

## `evaluation/experiments_and_audits.py`

Original cells: 79, 86, 87, 88, 89, 90, 92, 93, 94, 95, 96, 97

## Important execution dependencies

The grouped source files are first-pass extracts, not independent modules yet.
They rely on shared notebook state. In particular:

- preprocessing creates `trajectory_df`, `cleaned_df`, `features_df` and derived
  feature columns used by the HMM.
- HMM cells create `scaler`, `hmm_model`, posterior/state variables and inference
  helpers.
- simulation cells define `MixedPlatoonEnv` and its state/action conventions.
- SAC cells define neural networks, replay buffer and agent classes.
- MAML cells rely on the SAC implementation and task-specific experience data.
- delay-aware cells rely on the original environment, SAC classes and training
  objects.
- evaluation cells expect the above variables and result dataframes to exist.

For reproducibility, execute the original notebook from the first cell in a fresh
runtime. Do not execute selected fragments in isolation unless their dependencies
have been explicitly imported or passed as function arguments.
