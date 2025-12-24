import mlflow
import mlflow.sklearn
from config import CONFIG

class MLflowTracker:
    def __init__(self):
        mlflow.set_tracking_uri(CONFIG["mlflow"]["tracking_uri"])
        mlflow.set_experiment(CONFIG["mlflow"]["experiment_name"])

    def log_run(self, model_name, metrics, model):
        with mlflow.start_run(run_name=model_name, nested=True):
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
            if hasattr(model, "model"): mlflow.sklearn.log_model(model.model, "model")
            else: mlflow.sklearn.log_model(model, "model")