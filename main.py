import mlflow
import mlflow.sklearn
import os
from config import CONFIG
from phase_1_data_preprocessing import DataPipeline
from phase_2_model_training import ModelTrainer
from phase_3_nsga2_optimization import MultiObjectiveOptimizer
from phase_4_visualizations import DashboardGenerator
from phase_8_artifacts_management import save_all_artifacts


def main():
    print("\n" + "=" * 60 + "\nCKD PRODUCTION PIPELINE: FULL EXECUTION\n" + "=" * 60)

    # 1. Pipeline & Preprocessing
    pipeline = DataPipeline()
    df_raw = pipeline.load_data()
    proc = pipeline.process(df_raw)

    # 2. Training
    trainer = ModelTrainer()
    results = trainer.train_all_models(proc["X_train"], proc["y_train"], proc["X_test"], proc["y_test"])

    # 3. MLflow Tracking & Optimization
    mlflow.set_tracking_uri(CONFIG["mlflow"]["tracking_uri"])
    mlflow.set_experiment(CONFIG["mlflow"]["experiment_name"])

    with mlflow.start_run(run_name=f"Pipeline_{CONFIG['timestamp']}"):
        # LOG EACH MODEL TO MLFLOW
        for model_name, result in results.items():
            with mlflow.start_run(run_name=model_name, nested=True):
                # Log metrics
                mlflow.log_metrics(result["metrics"])
                # Log the actual model file
                mlflow.sklearn.log_model(result["model"], artifact_path="model")
                print(f"Successfully logged {model_name} to MLflow.")

        # Perform Pareto Optimization
        optimizer = MultiObjectiveOptimizer(results, proc["X_test"], proc["y_test"])
        opt = optimizer.optimize()
        mlflow.log_param("winning_model", opt["best_model_name"])

    # 4. Visualization
    viz = DashboardGenerator(
        results, proc["X_test"], proc["y_test"],
        opt["best_model_name"], results[opt["best_model_name"]]["model"],
        opt["pareto_ranks"], proc["feature_names"]
    )
    viz.generate_all()

    # 5. Save Final Artifacts for Deployment
    save_all_artifacts(
        results[opt["best_model_name"]]["model"],
        opt["best_model_name"],
        results[opt["best_model_name"]]["metrics"],
        proc["artifacts"]["preprocessor"],
        proc["artifacts"]["selector"],
        proc["feature_names"]
    )

    print(f"\nWorkflow Success. Best Model: {opt['best_model_name']}")


if __name__ == "__main__":
    main()