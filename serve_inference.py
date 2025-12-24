# serve_inference.py
import numpy as np
import pandas as pd
import pickle
import json
from config import CONFIG
import os

MODELS_DIR = CONFIG['output_paths']['models']

with open(os.path.join(MODELS_DIR, "best_model.pkl"), "rb") as f:
    BEST_MODEL = pickle.load(f)
with open(os.path.join(MODELS_DIR, "preprocessor.pkl"), "rb") as f:
    PREPROCESSOR = pickle.load(f)
with open(os.path.join(MODELS_DIR, "feature_names.json"), "r") as f:
    FEATURE_NAMES = json.load(f)["features"]


def preprocess_new_data(df_raw: pd.DataFrame) -> np.ndarray:
    # ensure all existing columns are present; extra columns are ignored by ColumnTransformer
    # reindex only known raw columns if you want strict schema; here we pass full df_raw
    X_processed = PREPROCESSOR.transform(df_raw)
    return X_processed


def predict_from_csv(input_path: str, output_path: str):
    df_new = pd.read_csv(input_path)
    X_new = preprocess_new_data(df_new)

    y_pred = BEST_MODEL.predict(X_new)
    df_new["prediction"] = y_pred

    if hasattr(BEST_MODEL, "predict_proba"):
        df_new["prediction_proba"] = BEST_MODEL.predict_proba(X_new)[:, 1]

    df_new.to_csv(output_path, index=False)
    print(f"Saved predictions to: {output_path}")


if __name__ == "__main__":
    import sys
    inp = sys.argv[1]
    out = sys.argv[2]
    predict_from_csv(inp, out)
