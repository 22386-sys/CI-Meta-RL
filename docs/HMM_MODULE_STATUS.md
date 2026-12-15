# Step 4A: HMM module refactoring

## Completed
- Extracted the original notebook's seven HMM input features in their exact order.
- Preserved the notebook's GaussianHMM settings: 3 states, diagonal covariance,
  200 iterations, random seed 42 and minimum covariance 1e-3.
- Implemented sequence-length handling by vehicle ID.
- Implemented StandardScaler fitting, posterior inference and latest-window inference.
- Added model persistence using joblib.
- Kept HMM states anonymous (0, 1, 2); no unsupported aggressive/normal/cautious
  semantic mapping has been introduced.
- Added synthetic-data tests.

## Scientific limitations
- The original notebook fits its scaler/HMM on the available observations. This can
  cause information leakage if the same data are later used for evaluation.
- Independent human-driving intention labels are not present in the notebook.
  Accuracy, precision, recall and F1 cannot be validated without such labels.
- A hidden Markov state is not automatically an interpretable driving-style class.
  Any state-to-style mapping requires a pre-specified behavioural interpretation
  protocol and independent validation.

## Test status
The module was syntax-compiled after generation. Full runtime tests require the
repository dependencies, particularly `hmmlearn`, to be installed.
