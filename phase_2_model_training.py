import numpy as np
import time
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score, roc_auc_score


class XGBoostClassifierWrapper(BaseEstimator, ClassifierMixin):
    def __init__(self, n_estimators=50, max_depth=2, learning_rate=0.05, reg_lambda=15, random_state=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.reg_lambda = reg_lambda
        self.random_state = random_state
        self.model = XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            reg_lambda=reg_lambda,
            random_state=random_state,
            eval_metric='logloss'
        )
        self._estimator_type = "classifier"

    # Strict requirement for modern Scikit-Learn ensembles
    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier = True
        return tags

    def fit(self, X, y):
        self.model.fit(X, y)
        self.classes_ = getattr(self.model, "classes_", None)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)


class ModelTrainer:
    def build_models(self):
        # High regularization to prevent overfitting
        lr = LogisticRegression(C=0.01, penalty='l2', max_iter=1000, random_state=42)
        rf = RandomForestClassifier(n_estimators=100, max_depth=3, min_samples_leaf=10, random_state=42)
        xgb = XGBoostClassifierWrapper()
        gb = GradientBoostingClassifier(n_estimators=50, max_depth=2, learning_rate=0.05, random_state=42)

        # Ensemble of the best performers
        vc = VotingClassifier(estimators=[('lr', lr), ('rf', rf), ('gb', gb)], voting='soft')

        return {
            "LogisticRegression": lr,
            "RandomForest": rf,
            "XGBoost": xgb,
            "GradientBoosting": gb,
            "VotingEnsemble": vc
        }

    def train_all_models(self, X_train, y_train, X_test, y_test):
        models = self.build_models()
        results = {}
        for name, model in models.items():
            start = time.time()
            model.fit(X_train, y_train)

            y_train_pred = model.predict(X_train)
            y_test_pred = model.predict(X_test)
            y_test_proba = model.predict_proba(X_test)[:, 1]

            results[name] = {
                "model": model,
                "metrics": {
                    "accuracy": float(accuracy_score(y_test, y_test_pred)),
                    "recall": float(recall_score(y_test, y_test_pred)),
                    "f1_score": float(f1_score(y_test, y_test_pred)),
                    "roc_auc": float(roc_auc_score(y_test, y_test_proba)),
                    "overfit_gap": float(
                        abs(accuracy_score(y_train, y_train_pred) - accuracy_score(y_test, y_test_pred))),
                    "inference_latency": float(time.time() - start)
                }
            }
        return results