# retrain_if_needed.py
import pandas as pd
from config import CONFIG
from phase_1_data_preprocessing import DataPipeline
from phase_2_model_training import ModelTrainer
from phase_3_nsga2_optimization import MultiObjectiveOptimizer
from phase_8_artifacts_management import save_all_artifacts


def retrain_pipeline_if_needed(new_labeled_csv: str, label_col: str = "Outcome"):
    # 1) Check performance on new data
    new_metrics = evaluate_on_new_data(new_labeled_csv, label_col=label_col)

    if (new_metrics["f1_score"] >= CONFIG["monitoring"]["min_f1"] and
        new_metrics["recall"] >= CONFIG["monitoring"]["min_recall"]):
        print("Performance acceptable on new data. No retraining triggered.")
        return

    print("Performance drop detected. Starting retraining pipeline...")

    # 2) Build combined dataset: old + new
    pipeline = DataPipeline()
    df_old = pipeline.load_data()
    df_new = pd.read_csv(new_labeled_csv)
    df_combined = pd.concat([df_old, df_new], ignore_index=True)

    processed = pipeline.process(df_combined)

    # 3) Train all models including StackingEnsemble
    trainer = ModelTrainer()
    model_results = trainer.train_all_models(
        processed["X_train"], processed["y_train"],
        processed["X_test"], processed["y_test"]
    )

    # 4) NSGA-II optimization to select best model
    optimizer = MultiObjectiveOptimizer(model_results, processed["X_test"], processed["y_test"])
    opt_result = optimizer.optimize()

    best_name = opt_result["best_model_name"]
    best_model = model_results[best_name]["model"]
    best_metrics = model_results[best_name]["metrics"]

    # 5) Save artifacts and promote model
    save_all_artifacts(
        best_model, best_name, best_metrics,
        processed["artifacts"]["scaler"],
        processed["artifacts"]["imputer"],
        processed["feature_names"]
    )

    print(f"New best model after retraining: {best_name}")

if __name__ == "__main__":
    import sys
    csv_path = sys.argv[1]
    retrain_pipeline_if_needed(csv_path)
