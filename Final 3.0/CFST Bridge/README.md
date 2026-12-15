# Final 3.0 — Python CFST bridge evaluation

This folder contains only the new Python/scikit-learn CFST ExtraTrees workflow. Legacy JavaScript models and legacy Final 2.0 outputs are intentionally excluded.

- `Input/Original-CFST/ground_truth_labeled.txt`: the labeled CFST bridge used for training, evaluated here with the deterministic spatial holdout.
- `Input/Warren-External-Checker/Warren-labeled-xyz.txt`: an independent labeled Warren bridge checker.
- `Model/`: the Python source, requirements, and frozen Python `.joblib` artifact.
- `Output/Original-Bridge/`: original bridge predictions and holdout metrics.
- `Output/Warren-Bridge/`: external checker predictions and metrics.

The Warren result is an external evaluation of the frozen model. It is not used for retraining or tuning in this run.
