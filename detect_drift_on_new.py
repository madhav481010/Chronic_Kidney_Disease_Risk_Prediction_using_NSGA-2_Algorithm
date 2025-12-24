# detect_drift_on_new.py

import os
import pickle
import json
import numpy as np
import pandas as pd
from config import CONFIG
from phase_6_drift_detection import DriftDetector

MODELS_DIR = CONFIG["output_paths"]["models"]

# load artifacts
with open(os.path.join(MODELS_DIR, "preprocessor.pkl"), "rb") as f:
    PREPROCESSOR = pickle.load(f)
with open(os.path.join(MODELS_DIR, "best_model.pkl"), "rb") as f:
    BEST_MODEL = pickle.load(f)


def detect_drift(new_data_path: str, baseline_X_train: np.ndarray):
    print("\n" + "=" * 70)
    print("DRIFT DETECTION ON NEW CKD BATCH")
    print("=" * 70 + "\n")

    # 1) load raw new batch
    df_new = pd.read_csv(new_data_path)
    print(f"Loaded new batch: {new_data_path}  |  shape={df_new.shape}")

    # 2) apply same preprocessing as training
    X_new = PREPROCESSOR.transform(df_new)

    # 3) ensure baseline is proper 2D ndarray
    if hasattr(baseline_X_train, "toarray"):
        baseline_X_train = baseline_X_train.toarray()
    baseline_X_train = np.asarray(baseline_X_train)
    if baseline_X_train.ndim == 1:
        baseline_X_train = baseline_X_train.reshape(-1, 1)

    # 4) run drift detector
    drift_detector = DriftDetector(baseline_X_train)
    drift_result = drift_detector.detect_drift(X_new, BEST_MODEL)

    print("\nDrift metrics for new batch:")
    print(f"   PSI                : {drift_result['psi']:.4f}")
    print(f"   Kolmogorov-Smirnov : {drift_result['ks']:.4f}")
    print(f"   Entropy (uncert.)  : {drift_result['entropy']:.4f}")
    print(f"   Hybrid drift score : {drift_result['hybrid_score']:.4f}")
    print(f"   Drift detected?    : {drift_result['drift_detected']}")
    print(f"   Timestamp          : {drift_result['timestamp']}\n")

    return drift_result


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        raise SystemExit(
            "Usage: python detect_drift_on_new.py path/to/new_batch.csv"
        )

    new_data_file = sys.argv[1]

    baseline_path = os.path.join(
        CONFIG["output_paths"]["metrics"], "baseline_X_train.npy"
    )
    baseline_X_train = np.load(baseline_path, allow_pickle=True)

    # convert to dense ndarray
    if hasattr(baseline_X_train, "toarray"):
        baseline_X_train = baseline_X_train.toarray()
    baseline_X_train = np.asarray(baseline_X_train)

    # HARD guarantee: (n_samples, n_features)
    if baseline_X_train.ndim == 1:
        baseline_X_train = baseline_X_train.reshape(-1, 1)

    detect_drift(new_data_file, baseline_X_train)