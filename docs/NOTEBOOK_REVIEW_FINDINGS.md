# Notebook review findings

Reviewed source: `Copy_of_CI_Meta_RL_Complete_Implementation.ipynb`
Number of cells: 99

## Recorded outputs

- NGSIM retrieval output: 1,000 records, 25 original columns.
- Cleaning output: 1,000 records, 34 vehicles; nine duplicate vehicle-time
  observations were reported before/after the cleaning operation summary.
- HMM: GaussianHMM, three hidden states, convergence reported after 13 iterations.
- Meta-learning: four traffic tasks; 20 meta-training iterations recorded.
- Online delay-aware control: ten episodes recorded.
- Delay-aware SAC training: 380 transitions were reported at training start.
- Final evaluation: ten records.
- Baseline comparison: four records (ACC, CACC, IDM, CI-Meta-RL).
- Delay robustness: 30 records.
- Unseen traffic generalisation: 15 records.
- HMM state distribution: two occupied states in the recorded evaluation (30 and
  17 observations); the third state was unoccupied in that dataset segment.
- Cross-dataset audit: NGSIM available; HighD and Waymo unavailable.

## Issues that block a complete reproducibility claim

1. No independent reference intention labels were found. Therefore the notebook
   correctly did not calculate a valid classification accuracy, precision, recall
   or F1 score.
2. The SAC baseline evaluation was skipped because the policy expected 27
   observations but the tested environment supplied 30.
3. DDPG, TD3, PPO and DRL-CACC baseline agents were unavailable in the notebook.
4. The final audit found no saved `.pt`, `.pth`, `.ckpt`, `.pkl` or `.joblib`
   checkpoint files in the searched root locations.
5. HighD and Waymo datasets were not available in the notebook's cross-dataset
   audit; cross-dataset generalisation across all three datasets is not established.
6. The energy metric is named `Energy_Proxy` in recorded evaluation tables.
   It should not be described as physical energy consumption in joules unless
   a validated physical energy calculation and units are provided.
7. The recorded disturbance-gain values are above 1 in the baseline output.
   Under the manuscript's stated interpretation, this indicates amplification,
   not string stability. A formal string-stability calculation and consistent
   definition must be checked before reporting a string stability index.
8. The recorded final evaluation mean values differ materially from the values
   previously stated in the manuscript. Manuscript numbers must be reconciled
   with the actual saved outputs.

## Recorded final evaluation means

From the notebook's claim-audit output:
- Spacing_MAE: 17.535781
- Acceleration_Variance: 3.236515
- Energy_Proxy: 33.137315
- Empirical_Disturbance_Gain: 1.395107

These are the recorded outputs from the submitted notebook, not independently
recomputed results. Verify metric definitions, units, aggregation and experimental
validity before using them in a manuscript.

## Recorded baseline comparison

- ACC spacing MAE: 2.22407
- CACC spacing MAE: 1.59326
- IDM spacing MAE: 38.98865
- CI-Meta-RL spacing MAE: 17.56609

The CI-Meta-RL controller did not outperform ACC or CACC on spacing MAE in this
recorded comparison. The results should be investigated rather than selectively
reported.
