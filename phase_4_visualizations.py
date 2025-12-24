import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import confusion_matrix, roc_curve, auc
from config import CONFIG


class DashboardGenerator:
    def __init__(self, model_results, X_test, y_test, best_model_name, best_model, pareto_ranks, feature_names):
        self.model_results = model_results
        self.X_test = X_test
        self.y_test = y_test
        self.best_model_name = best_model_name
        self.best_model = best_model
        self.pareto_ranks = pareto_ranks
        self.feature_names = feature_names
        self.output_path = CONFIG['output_paths']['visualizations']

        self.colors = {
            'bg': '#0f172a', 'accent': '#6366f1', 'success': '#10b981',
            'danger': '#f43f5e', 'warning': '#f59e0b', 'grid': '#1e293b'
        }

    def _apply_premium_style(self, fig, title, subtitle=""):
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor=self.colors['bg'],
            plot_bgcolor=self.colors['bg'],
            title={
                'text': f"<span style='font-size:22px; font-weight:800; letter-spacing:1px;'>{title}</span><br><span style='font-size:14px; color:#94a3b8; font-weight:300;'>{subtitle}</span>",
                'y': 0.95, 'x': 0.5, 'xanchor': 'center'
            },
            font=dict(family="Inter, -apple-system, BlinkMacSystemFont, sans-serif", color="#f8fafc", size=12),
            margin=dict(l=70, r=70, t=130, b=70)
        )

    def generate_all(self):
        models = list(self.model_results.keys())
        print(f"Deploying Analytics Command Center to {self.output_path}...")

        # 01: Benchmarking
        fig1 = make_subplots(rows=1, cols=3, subplot_titles=("Recall", "F1-Score", "Accuracy"))
        for i, m in enumerate(['recall', 'f1_score', 'accuracy']):
            vals = [self.model_results[mod]['metrics'][m] for mod in models]
            fig1.add_trace(go.Bar(x=models, y=vals, marker_color=self.colors['accent']), row=1, col=i + 1)
        self._apply_premium_style(fig1, "01: Algorithm Benchmarking", "Comparing Safety and Accuracy")
        fig1.write_html(os.path.join(self.output_path, '01_model_comparison.html'))

        # 02: Confusion Matrix
        y_pred = self.best_model.predict(self.X_test)
        cm = confusion_matrix(self.y_test, y_pred)
        fig2 = go.Figure(
            data=go.Heatmap(z=cm, x=['Predicted: NotCKD', 'Predicted: CKD'], y=['Actual: NotCKD', 'Actual: CKD'],
                            colorscale=[[0, '#1e293b'], [1, self.colors['accent']]], text=cm, texttemplate="%{text}",
                            textfont={"size": 22, "family": "Inter"}, showscale=False))
        self._apply_premium_style(fig2, f"02: Diagnostic Matrix: {self.best_model_name}",
                                  "True Positives vs False Negatives")
        fig2.write_html(os.path.join(self.output_path, '02_confusion_matrix.html'))

        # 03: ROC curves
        fig3 = go.Figure()
        fig3.add_shape(type='line', line=dict(dash='dash', color='gray'), x0=0, x1=1, y0=0, y1=1)
        for n, r in self.model_results.items():
            fpr, tpr, _ = roc_curve(self.y_test, r['model'].predict_proba(self.X_test)[:, 1])
            fig3.add_trace(go.Scatter(x=fpr, y=tpr, name=f"{n} (AUC: {auc(fpr, tpr):.3f})"))
        self._apply_premium_style(fig3, "03: ROC Curves", "Probability threshold analysis")
        fig3.write_html(os.path.join(self.output_path, '03_roc_curves.html'))

        # 04: Pareto 3D
        rec = [self.model_results[m]['metrics']['recall'] for m in models]
        f1 = [self.model_results[m]['metrics']['f1_score'] for m in models]
        gap = [self.model_results[m]['metrics']['overfit_gap'] for m in models]
        fig4 = go.Figure(data=[go.Scatter3d(x=rec, y=f1, z=gap, mode='markers+text', text=models,
                                            marker=dict(size=14, color=gap, colorscale='Magma', reversescale=True,
                                                        opacity=0.9, colorbar=dict(title="Overfit Gap")))])
        fig4.update_layout(scene=dict(xaxis_title='Recall', yaxis_title='F1', zaxis_title='Overfit Gap'),
                           template="plotly_dark")
        self._apply_premium_style(fig4, "04: NSGA-II Pareto Optimization", "Safety vs Generalization")
        fig4.write_html(os.path.join(self.output_path, '04_pareto_ranks.html'))

        # 05: Latency
        lat = [self.model_results[m]['metrics']['inference_latency'] for m in models]
        fig5 = go.Figure(data=[go.Bar(x=models, y=lat, marker_color=self.colors['success'])])
        self._apply_premium_style(fig5, "05: Inference Latency", "System response speed in seconds")
        fig5.write_html(os.path.join(self.output_path, '05_monitoring_dashboard.html'))

        # 06: Quadrant Analysis
        acc = [self.model_results[m]['metrics']['accuracy'] for m in models]
        fig6 = go.Figure()
        fig6.add_vline(x=np.mean(lat), line_dash="dash", line_color="gray")
        fig6.add_hline(y=np.mean(acc), line_dash="dash", line_color="gray")
        fig6.add_trace(go.Scatter(x=lat, y=acc, mode='markers+text', text=models,
                                  marker=dict(size=20, color=acc, colorscale='Viridis')))
        self._apply_premium_style(fig6, "06: Speed vs Precision", "Clinical Efficiency Quadrants")
        fig6.write_html(os.path.join(self.output_path, '06_accuracy_latency_tradeoff.html'))

        # 07: Feature Importance (Exact Names)
        actual = self.best_model.model if hasattr(self.best_model, 'model') else self.best_model
        if hasattr(actual, 'feature_importances_'):
            imp = actual.feature_importances_
            idx = np.argsort(imp)
            fig7 = go.Figure(go.Bar(x=imp[idx], y=[self.feature_names[j] for j in idx], orientation='h',
                                    marker_color=self.colors['accent']))
            self._apply_premium_style(fig7, f"07: Clinical Drivers: {self.best_model_name}",
                                      "Top physiological features influencing prediction")
            fig7.write_html(os.path.join(self.output_path, '07_feature_importance.html'))