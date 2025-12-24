# phase_7_monitoring.py
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
from config import CONFIG
from phase_6_drift_detection import DriftDetector


def run_monitoring_simulation(X_train, X_test, best_model):
    """Simulate 7-day monitoring period"""
    print("\n" + "=" * 70)
    print("PHASE 7: 7-DAY MONITORING SIMULATION")
    print("=" * 70 + "\n")

    drift_detector = DriftDetector(X_train)
    drift_history = []

    print("Simulating 7-day production monitoring:")
    for day in range(0, 8):
        drift_magnitude = 0.1 * day
        X_day = X_test + np.random.normal(drift_magnitude, 0.3, X_test.shape)
        drift_result = drift_detector.detect_drift(X_day, best_model)

        drift_history.append({
            'day': day,
            'drift_score': drift_result['hybrid_score'],
            'psi': drift_result['psi'],
            'ks': drift_result['ks'],
            'entropy': drift_result['entropy'],
        })

        status = "ALERT" if drift_result['drift_detected'] else "OK"
        print(f"Day {day}: Score={drift_result['hybrid_score']:.3f} {status}")

    drift_df = pd.DataFrame(drift_history)

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Drift Score Over Time', 'PSI Over Time',
                        'K-S Over Time', 'Entropy Over Time'),
        specs=[[{'type': 'scatter'}, {'type': 'scatter'}],
               [{'type': 'scatter'}, {'type': 'scatter'}]])

    fig.add_trace(
        go.Scatter(x=drift_df['day'], y=drift_df['drift_score'],
                   mode='lines+markers', name='Hybrid Score',
                   line=dict(color='red')), row=1, col=1)

    fig.add_trace(
        go.Scatter(x=drift_df['day'], y=drift_df['psi'],
                   mode='lines+markers', name='PSI',
                   line=dict(color='blue')), row=1, col=2)

    fig.add_trace(
        go.Scatter(x=drift_df['day'], y=drift_df['ks'],
                   mode='lines+markers', name='K-S',
                   line=dict(color='green')), row=2, col=1)

    fig.add_trace(
        go.Scatter(x=drift_df['day'], y=drift_df['entropy'],
                   mode='lines+markers', name='Entropy',
                   line=dict(color='purple')), row=2, col=2)

    fig.update_layout(
        title_text="7-Day Monitoring Dashboard",
        height=900, showlegend=True, hovermode='x unified')

    file_path = os.path.join(CONFIG['output_paths']['visualizations'],
                             '05_monitoring_dashboard.html')
    fig.write_html(file_path)
    print(f"\nMonitoring dashboard saved: {file_path}")

    csv_path = os.path.join(CONFIG['output_paths']['metrics'],
                            'monitoring_history.csv')
    drift_df.to_csv(csv_path, index=False)
    print(f"Monitoring history saved: {csv_path}")

    print(f"\nPhase 7 Complete!\n")

    return drift_df
