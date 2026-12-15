# Data provenance and manuscript-claim limitations

This document records what the supplied Colab notebook supports and what remains
unverified. It is deliberately conservative.

## NGSIM

The notebook retrieves a maximum of 1,000 records from the US DOT Socrata API
endpoint `https://data.transportation.gov/resource/8ect-6jqj.json`, ordered by
`global_time`. This is a bounded sample, not the complete NGSIM dataset.
The notebook converts feet-based position, speed, acceleration, vehicle size
and headway fields to SI units using 0.3048 m/ft.

## HighD and Waymo

The supplied notebook's dataset availability audit did not confirm local
HighD or Waymo trajectory dataframes. Therefore, the notebook does not provide
evidence of an executed three-dataset evaluation. The code does not download
or redistribute these datasets. Users must obtain them under their respective
terms and implement/test dataset-specific adapters before claiming results.

## Intention labels

The HMM is unsupervised and produces latent states. The supplied notebook does
not contain independent human-labelled aggressive/normal/cautious ground truth.
Latent-state IDs cannot be equated with those semantic labels without an
independent mapping and validation protocol. Reported classification accuracy,
precision, recall and F1 require held-out reference labels.

## MAML

The notebook's meta-objective updates the SAC actor using a differentiable
actor loss evaluated against fixed SAC critics. The critics are not themselves
meta-adapted. This should be described as actor-focused MAML-style adaptation,
not full meta-learning of the complete SAC actor-critic system.

## Delay-aware control

The delay wrapper uses a fixed randomly selected observation delay per episode,
with a maximum of 0.5 s, and appends the previous action to the observation.
The online loop applies an action-change norm limit. This is a simulation
implementation; no real vehicle or network deployment is established.

## Energy and string stability

The notebook's `Energy_Proxy` must not be described as measured physical energy
in joules unless a physically defined power/energy model, units and validation
are supplied. The notebook's empirical disturbance gain must be interpreted
according to its exact input/output signals; gain greater than one indicates
amplification under the conventional ratio definition, not attenuation.

## Manuscript numerical claims

Previously stated values such as 91%, 87%, 89% intention accuracy, spacing error
0.217, acceleration variance 0.189, energy 1.77, string stability 0.91,
5.6% unseen-task degradation and delayed string stability 0.94 are not
independently verified by the supplied notebook alone. Recompute and reconcile
all manuscript values from a documented, clean-runtime experiment before
submission. Do not state that this repository reproduces those values unless
that reproduction has actually been completed.
