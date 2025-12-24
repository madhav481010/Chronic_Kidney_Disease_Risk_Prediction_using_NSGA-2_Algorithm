import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import os
from config import CONFIG


class DataPipeline:
    def __init__(self):
        self.config = CONFIG
        self.artifacts = {}

    def load_data(self) -> pd.DataFrame:
        csv_path = os.path.join("data", "chronic_kidney_disease.csv")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Data not found at {csv_path}")
        df = pd.read_csv(csv_path)
        df.columns = [c.strip().lower() for c in df.columns]
        df["classification"] = df["classification"].astype(str).str.strip().str.lower()
        df = df[df["classification"].isin(["ckd", "notckd"])].reset_index(drop=True)
        df["outcome"] = (df["classification"] == "ckd").astype(int)
        df = df.drop(columns=[c for c in ["id", "classification", "sg", "al", "su"] if c in df.columns])
        return df

    def process(self, df: pd.DataFrame) -> dict:
        ranges = self.config["preprocessing"]["physiologically_valid_ranges"]
        for f, (lo, hi) in ranges.items():
            if f in df.columns:
                df[f] = pd.to_numeric(df[f], errors="coerce").clip(lo, hi)

        # Feature Engineering
        df["egfr_proxy"] = 140.0 / (pd.to_numeric(df["sc"], errors='coerce').fillna(df["sc"].median()) + 1.0)
        df["renal_score"] = (pd.to_numeric(df["bu"], errors='coerce').fillna(df["bu"].median()) / 20.0) + \
                            (pd.to_numeric(df["sc"], errors='coerce').fillna(df["sc"].median()) / 1.2)

        y = df["outcome"].values
        X = df.drop(columns=["outcome"])

        num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

        num_pipe = Pipeline([("imp", KNNImputer(n_neighbors=5)), ("scaler", StandardScaler())])
        cat_pipe = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                             ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])

        preprocessor = ColumnTransformer([("num", num_pipe, num_cols), ("cat", cat_pipe, cat_cols)])
        X_proc = preprocessor.fit_transform(X)

        selector = SelectKBest(score_func=f_classif, k=self.config["preprocessing"]["top_k_features"])
        X_selected = selector.fit_transform(X_proc, y)

        # Get selected feature names to solve the KeyError
        all_feat_names = num_cols + list(preprocessor.named_transformers_['cat']['ohe'].get_feature_names_out(cat_cols))
        selected_names = [all_feat_names[i] for i in selector.get_support(indices=True)]

        X_train, X_test, y_train, y_test = train_test_split(X_selected, y, test_size=0.2, stratify=y, random_state=42)
        X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)

        return {
            "X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test,
            "feature_names": selected_names,
            "artifacts": {"preprocessor": preprocessor, "selector": selector}
        }