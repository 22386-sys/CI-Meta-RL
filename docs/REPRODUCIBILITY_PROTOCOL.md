# Reproducibility protocol

1. Create a clean Python environment using the versions recorded in
   `docs/environment_snapshot.json` as a starting point. Exact compatibility
   must be verified; version numbers in the notebook may be Colab-specific.
2. Install `requirements.txt`.
3. Obtain NGSIM/HighD/Waymo data independently and follow their terms.
4. Run the preprocessing pipeline and save raw-data provenance, query date,
   source URL, row counts and hashes.
5. Split by vehicle and/or recording/session before fitting the scaler and HMM.
   Avoid random row-level splits that leak temporal information.
6. Fit HMM only on training sequences. Freeze scaler and HMM before test inference.
7. Document the latent-state-to-driving-style mapping protocol. Use independent
   human-labelled ground truth for classification metrics.
8. Train SAC and MAML with fixed seeds and documented task splits.
9. Save checkpoints, optimizer state, config, package versions and random seeds.
10. Evaluate delay levels using controlled seeds and report repetitions,
    confidence intervals and exact metric definitions.
11. Compute spacing error, acceleration variance, energy and string stability
    from explicitly defined physical signals and units.
12. Run all tests from a clean environment and archive logs and generated outputs.
13. Reconcile every manuscript number with a saved machine-readable result file.

The default notebook tasks and settings are retained in `experiments/config.py`.
The example `experiments/run_pipeline.py` is a development workflow, not a
validated reproduction of every manuscript result.
