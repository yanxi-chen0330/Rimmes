"""Rimmes: strict real-time wearable activity recognition.

Every output at time t uses only sampling points recorded before t. The package
contains the data pipeline (2 s windows, causal features), the XGBoost base
model, causal post-processing (HMM forward filtering, voting, stacking), the
evaluation metrics and statistics, and the end-to-end experiments.
"""

__version__ = "1.0.0"
