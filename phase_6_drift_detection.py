# phase_6_drift_detection.py
import numpy as np
from scipy.stats import ks_2samp
from datetime import datetime
from config import CONFIG
from typing import Dict
import json
import os


class DriftDetector:
    """Hybrid drift detection using PSI, K-S, and Bayesian Uncertainty"""

    def __init__(self, X_train):
        # convert any sparse / object to dense 2D ndarray
        if hasattr(X_train, "toarray"):
            X_train = X_train.toarray()
        X_train = np.asarray(X_train)

        # handle bad shapes (0-D, 1-D)
        if X_train.ndim == 0:
            X_train = X_train.reshape(1, 1)
        elif X_train.ndim == 1:
            X_train = X_train.reshape(-1, 1)

        self.X_train = X_train
        self.config = CONFIG
        self.baseline_distributions = {}  # no longer used


    def _compute_baseline(self):
        """Compute baseline feature distributions"""
        X = self.X_train
        # X is guaranteed 2D here
        n_features = X.shape[1]
        baseline = {}
        for i in range(n_features):
            col = X[:, i]
            baseline[f"feature_{i}"] = {
                "mean": col.mean(),
                "std": col.std(),
                "min": col.min(),
                "max": col.max(),
            }
        return baseline

    def compute_psi(self, X_current, n_bins: int = 10) -> float:
        """Population Stability Index"""
        # Ensure baseline is dense 2D ndarray
        baseline_all = self.X_train
        if hasattr(baseline_all, "toarray"):
            baseline_all = baseline_all.toarray()
        baseline_all = np.asarray(baseline_all)
        if baseline_all.ndim == 0:
            baseline_all = baseline_all.reshape(1, 1)
        elif baseline_all.ndim == 1:
            baseline_all = baseline_all.reshape(-1, 1)

        # Ensure current is dense 2D ndarray
        if hasattr(X_current, "toarray"):
            X_current = X_current.toarray()
        X_current = np.asarray(X_current)
        if X_current.ndim == 0:
            X_current = X_current.reshape(1, 1)
        elif X_current.ndim == 1:
            X_current = X_current.reshape(-1, 1)

        psi_scores = []

        for i in range(X_current.shape[1]):
            # Extract 1D dense arrays for this feature
            baseline = baseline_all[:, i].astype(float).ravel()
            current = X_current[:, i].astype(float).ravel()

            if baseline.size == 0 or current.size == 0:
                continue

            # Bin edges from baseline
            breakpoints = np.percentile(baseline, np.linspace(0, 100, n_bins + 1))
            breakpoints[0] = -np.inf
            breakpoints[-1] = np.inf

            baseline_hist, _ = np.histogram(baseline, bins=breakpoints)
            current_hist, _ = np.histogram(current, bins=breakpoints)

            baseline_prop = baseline_hist / max(len(baseline), 1) + 1e-5
            current_prop = current_hist / max(len(current), 1) + 1e-5

            psi = np.sum(current_prop * np.log(current_prop / baseline_prop))
            psi_scores.append(psi)

        if not psi_scores:
            return 0.0
        return float(np.mean(psi_scores))

    def compute_ks_statistic(self, X_current) -> float:
        """Kolmogorov-Smirnov Test"""
        from scipy.stats import ks_2samp

        # Ensure baseline is dense 2D ndarray
        baseline_all = self.X_train
        if hasattr(baseline_all, "toarray"):
            baseline_all = baseline_all.toarray()
        baseline_all = np.asarray(baseline_all)
        if baseline_all.ndim == 0:
            baseline_all = baseline_all.reshape(1, 1)
        elif baseline_all.ndim == 1:
            baseline_all = baseline_all.reshape(-1, 1)

        # Ensure current is dense 2D ndarray
        if hasattr(X_current, "toarray"):
            X_current = X_current.toarray()
        X_current = np.asarray(X_current)
        if X_current.ndim == 0:
            X_current = X_current.reshape(1, 1)
        elif X_current.ndim == 1:
            X_current = X_current.reshape(-1, 1)

        ks_scores = []
        for i in range(X_current.shape[1]):
            baseline = baseline_all[:, i].astype(float).ravel()
            current = X_current[:, i].astype(float).ravel()

            if baseline.size == 0 or current.size == 0:
                continue

            statistic, _ = ks_2samp(baseline, current)
            ks_scores.append(statistic)

        if not ks_scores:
            return 0.0
        return float(np.mean(ks_scores))

    def compute_entropy(self, model, X_current: np.ndarray) -> float:
        """Bayesian Uncertainty via Prediction Entropy"""
        if hasattr(X_current, "toarray"):
            X_current = X_current.toarray()
        X_current = np.asarray(X_current)

        if not hasattr(model, 'predict_proba'):
            return 0.5

        y_proba = model.predict_proba(X_current)
        epsilon = 1e-10
        entropy = -np.sum(y_proba * np.log(y_proba + epsilon), axis=1)

        return entropy.mean()

    def detect_drift(self, X_current: np.ndarray, model) -> Dict:
        """Comprehensive drift detection"""
        psi = self.compute_psi(X_current)
        ks = self.compute_ks_statistic(X_current)
        entropy = self.compute_entropy(model, X_current)

        psi_drifted = psi > self.config['drift_detection']['psi_threshold']
        ks_drifted = ks > self.config['drift_detection']['ks_threshold']
        entropy_drifted = entropy > self.config['drift_detection']['entropy_threshold']

        drift_signals = [float(psi_drifted), float(ks_drifted), float(entropy_drifted)]
        hybrid_drift_score = np.mean(drift_signals)

        return {
            'psi': psi,
            'ks': ks,
            'entropy': entropy,
            'hybrid_score': hybrid_drift_score,
            'drift_detected': hybrid_drift_score > 0.5,
            'timestamp': datetime.now().isoformat()
        }


def run_drift_detection(X_train, X_test, best_model):
    """Execute drift detection phase"""
    print("\n" + "=" * 70)
    print("PHASE 6: HYBRID DRIFT DETECTION")
    print("=" * 70 + "\n")

    drift_detector = DriftDetector(X_train)

    drift_normal = drift_detector.detect_drift(X_test, best_model)
    print(f"Normal Data:")
    print(f"   Hybrid Drift Score: {drift_normal['hybrid_score']:.4f}")
    print(f"   Drift Detected: {drift_normal['drift_detected']}")
    print(f"   PSI: {drift_normal['psi']:.4f}")
    print(f"   K-S: {drift_normal['ks']:.4f}")
    print(f"   Entropy: {drift_normal['entropy']:.4f}")

    X_drifted = X_test + np.random.normal(0.2, 0.5, X_test.shape)

    # ensure dense ndarray, not np.matrix / sparse
    if hasattr(X_drifted, "toarray"):
        X_drifted = X_drifted.toarray()
    X_drifted = np.asarray(X_drifted)

    drift_drifted = drift_detector.detect_drift(X_drifted, best_model)

    print(f"\nDrifted Data:")
    print(f"   Hybrid Drift Score: {drift_drifted['hybrid_score']:.4f}")
    print(f"   Drift Detected: {drift_drifted['drift_detected']}")
    print(f"   PSI: {drift_drifted['psi']:.4f}")
    print(f"   K-S: {drift_drifted['ks']:.4f}")
    print(f"   Entropy: {drift_drifted['entropy']:.4f}")

    drift_report = {
        'normal_data': {
            'hybrid_score': float(drift_normal['hybrid_score']),
            'drift_detected': bool(drift_normal['drift_detected']),
            'psi': float(drift_normal['psi']),
            'ks': float(drift_normal['ks']),
            'entropy': float(drift_normal['entropy']),
        },
        'drifted_data': {
            'hybrid_score': float(drift_drifted['hybrid_score']),
            'drift_detected': bool(drift_drifted['drift_detected']),
            'psi': float(drift_drifted['psi']),
            'ks': float(drift_drifted['ks']),
            'entropy': float(drift_drifted['entropy']),
        }
    }

    json_path = os.path.join(CONFIG['output_paths']['metrics'], 'drift_detection_report.json')
    with open(json_path, 'w') as f:
        json.dump(drift_report, f, indent=4)
    print(f"\nDrift report saved: {json_path}")
    print(f"\nPhase 6 Complete!\n")

    return drift_detector
