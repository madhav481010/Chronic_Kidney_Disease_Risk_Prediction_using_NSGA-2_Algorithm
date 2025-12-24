
import os
from datetime import datetime

OUTPUTS_DIR = os.path.join(os.getcwd(), "outputs")
for d in ["visualizations", "mlflow_artifacts", "models", "metrics", "logs"]:
    os.makedirs(os.path.join(OUTPUTS_DIR, d), exist_ok=True)

CONFIG = {
    "project_name": "CKD_Final_Production",
    "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
    "output_paths": {
        "base": OUTPUTS_DIR,
        "visualizations": os.path.join(OUTPUTS_DIR, "visualizations"),
        "mlflow": os.path.join(OUTPUTS_DIR, "mlflow_artifacts"),
        "models": os.path.join(OUTPUTS_DIR, "models"),
        "metrics": os.path.join(OUTPUTS_DIR, "metrics"),
    },
    "data": {"test_size": 0.20, "random_seed": 42},
    "preprocessing": {
        "imputation_k": 5,
        "top_k_features": 12, # Solves overfitting by feature reduction
        "physiologically_valid_ranges": {
            "age": (1, 100), "bp": (60, 200), "bgr": (50, 500), "bu": (1, 200),
            "sc": (0.1, 15), "sod": (110, 160), "pot": (2, 8), "hemo": (3, 20),
            "pcv": (10, 70), "wc": (2000, 30000), "rc": (2, 8),
        },
    },
    "nsga2": {"population_size": 50, "generations": 30, "crossover_prob": 0.8, "mutation_prob": 0.2},
    "healthcare_weights": {
        "accuracy": 0.10, "precision": 0.15, "recall": 0.35, "f1_score": 0.30, "auc": 0.10,
    },
    "mlflow": {
        "experiment_name": "CKD_Comprehensive_Study",
        "tracking_uri": f"file:///{os.path.join(OUTPUTS_DIR, 'mlflow_artifacts').replace('\\', '/')}"
    }
}