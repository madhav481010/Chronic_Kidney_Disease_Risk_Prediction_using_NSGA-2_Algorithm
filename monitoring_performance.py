# monitoring_performance.py
import pandas as pd
from sklearn.metrics import accuracy_score, recall_score, f1_score, roc_auc_score
from serve_inference import preprocess_new_data, BEST_MODEL
from config import CONFIG

def evaluate_on_new_data(new_data_with_labels_csv: str, label_col: str = "Outcome"):
    df = pd.read_csv(new_data_with_labels_csv)
    y_true = df[label_col].values
    X_new = preprocess_new_data(df)

    if hasattr(BEST_MODEL, "predict_proba"):
        y_proba = BEST_MODEL.predict_proba(X_new)[:, 1]
    else:
        y_proba = BEST_MODEL.decision_function(X_new)

    y_pred = BEST_MODEL.predict(X_new)

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1_score": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_proba),
    }

    print("New data performance:")
    for k, v in metrics.items():
        print(f"   {k}: {v:.4f}")
    return metrics

if __name__ == "__main__":
    import sys
    csv_path = sys.argv[1]
    evaluate_on_new_data(csv_path)
