# -*- coding: utf-8 -*-
"""pages/3_Model_Comparison.py — Sri Lankan Airlines Theme"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import numpy as np
import pandas as pd
import json

from dashboard.utils.loader import load_models, get_test_set, load_training_results
from dashboard.utils.styles import AIRLINE_CSS
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, log_loss,
    confusion_matrix, roc_curve, precision_recall_curve
)

st.set_page_config(page_title="Model Comparison | Airline", page_icon="⚔️", layout="wide")
st.markdown(AIRLINE_CSS, unsafe_allow_html=True)

st.markdown('<div class="page-title">⚔️ Model Comparison</div>', unsafe_allow_html=True)
st.markdown('<div class="page-sub">Logistic Regression vs Random Forest — head-to-head on the test set (25,976 samples).</div>', unsafe_allow_html=True)

# ── Load everything ───────────────────────────────────────────────────────────
rf, lr, le, col_order = load_models()
X_test, y_test = get_test_set()
tr = load_training_results()

y_pred_rf = rf.predict(X_test)
y_prob_rf = rf.predict_proba(X_test)[:, 1]
y_pred_lr = lr.predict(X_test)
y_prob_lr = lr.predict_proba(X_test)[:, 1]

CLR_LR = '#4A90D9'
CLR_RF = '#003580'

metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC', 'Log-Loss']
lr_m = {
    'Accuracy'  : accuracy_score(y_test, y_pred_lr),
    'Precision' : precision_score(y_test, y_pred_lr, zero_division=0),
    'Recall'    : recall_score(y_test, y_pred_lr),
    'F1-Score'  : f1_score(y_test, y_pred_lr),
    'ROC-AUC'   : roc_auc_score(y_test, y_prob_lr),
    'Log-Loss'  : log_loss(y_test, y_prob_lr),
}
rf_m = {
    'Accuracy'  : accuracy_score(y_test, y_pred_rf),
    'Precision' : precision_score(y_test, y_pred_rf, zero_division=0),
    'Recall'    : recall_score(y_test, y_pred_rf),
    'F1-Score'  : f1_score(y_test, y_pred_rf),
    'ROC-AUC'   : roc_auc_score(y_test, y_prob_rf),
    'Log-Loss'  : log_loss(y_test, y_prob_rf),
}

st.markdown("""<div class="winner-badge">
🏆 Winner: Random Forest — wins on ALL 6 metrics  |  Accuracy: 96.28% vs 87.14%  |  F1: 0.957 vs 0.854
</div>""", unsafe_allow_html=True)

# ── 1. Metrics Table ──────────────────────────────────────────────────────────
st.markdown("### 📊 Performance Metrics Table")

table_data = []
for m in metrics:
    delta = rf_m[m] - lr_m[m]
    # Lower is better for Log-Loss
    winner = 'RF ✅' if (delta > 0 and m != 'Log-Loss') or (delta < 0 and m == 'Log-Loss') else 'LR'
    table_data.append({
        'Metric': m,
        'Logistic Regression': round(lr_m[m], 6),
        'Random Forest': round(rf_m[m], 6),
        'Δ (RF − LR)': round(delta, 6),
        'Winner': winner
    })
table_df = pd.DataFrame(table_data).set_index('Metric')

st.dataframe(
    table_df.style
        .format({'Logistic Regression': '{:.4f}', 'Random Forest': '{:.4f}', 'Δ (RF − LR)': '{:+.4f}'})
        .background_gradient(cmap='Blues', subset=['Logistic Regression'])
        .background_gradient(cmap='Greens', subset=['Random Forest']),
    use_container_width=True
)

# ── 2. Grouped Bar Chart ─────────────────────────────────────────────────────
st.markdown("### 📊 Metrics Comparison — Bar Chart")

show_metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
fig_bar = go.Figure()
fig_bar.add_trace(go.Bar(
    name='Logistic Regression', x=show_metrics,
    y=[lr_m[m] for m in show_metrics],
    marker_color=CLR_LR, text=[f"{lr_m[m]:.3f}" for m in show_metrics],
    textposition='outside'
))
fig_bar.add_trace(go.Bar(
    name='Random Forest', x=show_metrics,
    y=[rf_m[m] for m in show_metrics],
    marker_color=CLR_RF, text=[f"{rf_m[m]:.3f}" for m in show_metrics],
    textposition='outside'
))
fig_bar.update_layout(
    barmode='group', height=420,
    plot_bgcolor='white', paper_bgcolor='white',
    yaxis=dict(range=[0.5, 1.08], title='Score', gridcolor='#F0F0F0'),
    legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
    font=dict(family='Inter', size=12),
    margin=dict(t=40, b=40)
)
fig_bar.add_hline(y=0.90, line_dash='dot', line_color='#F39C12', annotation_text='0.90 baseline')
fig_bar.add_hline(y=0.95, line_dash='dot', line_color='#E74C3C', annotation_text='0.95 target')
st.plotly_chart(fig_bar, use_container_width=True)

# ── 3. ROC Curves ────────────────────────────────────────────────────────────
st.markdown("### 📈 ROC Curves")
col_roc1, col_roc2 = st.columns(2)

fpr_lr, tpr_lr, _ = roc_curve(y_test, y_prob_lr)
fpr_rf, tpr_rf, _ = roc_curve(y_test, y_prob_rf)

# Combined
fig_roc = go.Figure()
fig_roc.add_trace(go.Scatter(x=fpr_lr, y=tpr_lr, mode='lines', name=f'LR (AUC={lr_m["ROC-AUC"]:.4f})',
                              line=dict(color=CLR_LR, width=2.5), fill='tozeroy', fillcolor='rgba(52,152,219,0.08)'))
fig_roc.add_trace(go.Scatter(x=fpr_rf, y=tpr_rf, mode='lines', name=f'RF (AUC={rf_m["ROC-AUC"]:.4f})',
                              line=dict(color=CLR_RF, width=2.5), fill='tozeroy', fillcolor='rgba(39,174,96,0.08)'))
fig_roc.add_trace(go.Scatter(x=[0,1], y=[0,1], mode='lines', name='Random (0.50)',
                              line=dict(color='grey', dash='dash', width=1)))
fig_roc.update_layout(
    title='ROC Curve Comparison', height=420,
    xaxis_title='False Positive Rate', yaxis_title='True Positive Rate',
    plot_bgcolor='white', paper_bgcolor='white',
    xaxis=dict(gridcolor='#F0F0F0'), yaxis=dict(gridcolor='#F0F0F0'),
    font=dict(family='Inter', size=12), margin=dict(t=50)
)
st.plotly_chart(fig_roc, use_container_width=True)

# ── 4. Confusion Matrices ────────────────────────────────────────────────────
st.markdown("### 🔲 Confusion Matrices")
col_cm1, col_cm2 = st.columns(2)

cm_lr = confusion_matrix(y_test, y_pred_lr)
cm_rf = confusion_matrix(y_test, y_pred_rf)
class_labels = le.classes_.tolist()

with col_cm1:
    fig_cm_lr = px.imshow(
        cm_lr, text_auto=True,
        labels=dict(x='Predicted', y='Actual', color='Count'),
        x=class_labels, y=class_labels,
        color_continuous_scale='Blues',
        title='Logistic Regression'
    )
    fig_cm_lr.update_layout(height=380, font=dict(family='Inter'), margin=dict(t=50))
    st.plotly_chart(fig_cm_lr, use_container_width=True)

    tn, fp, fn, tp = cm_lr.ravel()
    st.markdown(f"""
    | | Count |
    |---|---|
    | ✅ True Positives (TP) | **{tp:,}** |
    | ✅ True Negatives (TN) | **{tn:,}** |
    | ❌ False Positives (FP) | **{fp:,}** |
    | ❌ False Negatives (FN) | **{fn:,}** |
    | Total Errors | **{fp+fn:,}** ({(fp+fn)/len(y_test)*100:.1f}%) |
    """)

with col_cm2:
    fig_cm_rf = px.imshow(
        cm_rf, text_auto=True,
        labels=dict(x='Predicted', y='Actual', color='Count'),
        x=class_labels, y=class_labels,
        color_continuous_scale='Greens',
        title='Random Forest'
    )
    fig_cm_rf.update_layout(height=380, font=dict(family='Inter'), margin=dict(t=50))
    st.plotly_chart(fig_cm_rf, use_container_width=True)

    tn2, fp2, fn2, tp2 = cm_rf.ravel()
    st.markdown(f"""
    | | Count |
    |---|---|
    | ✅ True Positives (TP) | **{tp2:,}** |
    | ✅ True Negatives (TN) | **{tn2:,}** |
    | ❌ False Positives (FP) | **{fp2:,}** |
    | ❌ False Negatives (FN) | **{fn2:,}** |
    | Total Errors | **{fp2+fn2:,}** ({(fp2+fn2)/len(y_test)*100:.1f}%) |
    """)

# ── 5. Precision-Recall Curve ────────────────────────────────────────────────
st.markdown("### 📉 Precision-Recall Curves")

prec_lr, rec_lr, _ = precision_recall_curve(y_test, y_prob_lr)
prec_rf, rec_rf, _ = precision_recall_curve(y_test, y_prob_rf)

fig_pr = go.Figure()
fig_pr.add_trace(go.Scatter(x=rec_lr, y=prec_lr, mode='lines', name=f'LR (F1={lr_m["F1-Score"]:.4f})',
                             line=dict(color=CLR_LR, width=2.5)))
fig_pr.add_trace(go.Scatter(x=rec_rf, y=prec_rf, mode='lines', name=f'RF (F1={rf_m["F1-Score"]:.4f})',
                             line=dict(color=CLR_RF, width=2.5)))
baseline = y_test.sum() / len(y_test)
fig_pr.add_hline(y=baseline, line_dash='dot', line_color='grey',
                  annotation_text=f'Baseline ({baseline:.3f})')
fig_pr.update_layout(
    title='Precision vs Recall', height=400,
    xaxis_title='Recall', yaxis_title='Precision',
    plot_bgcolor='white', paper_bgcolor='white',
    xaxis=dict(gridcolor='#F0F0F0', range=[0,1]),
    yaxis=dict(gridcolor='#F0F0F0', range=[0,1.05]),
    font=dict(family='Inter'), margin=dict(t=50)
)
st.plotly_chart(fig_pr, use_container_width=True)

# ── 6. Radar Chart ───────────────────────────────────────────────────────────
st.markdown("### 🕸️ Performance Radar")

radar_m = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
fig_radar = go.Figure()
fig_radar.add_trace(go.Scatterpolar(
    r=[lr_m[m] for m in radar_m] + [lr_m[radar_m[0]]],
    theta=radar_m + [radar_m[0]],
    fill='toself', fillcolor='rgba(52,152,219,0.15)',
    name='Logistic Regression', line=dict(color=CLR_LR, width=2.5)
))
fig_radar.add_trace(go.Scatterpolar(
    r=[rf_m[m] for m in radar_m] + [rf_m[radar_m[0]]],
    theta=radar_m + [radar_m[0]],
    fill='toself', fillcolor='rgba(39,174,96,0.15)',
    name='Random Forest', line=dict(color=CLR_RF, width=2.5)
))
fig_radar.update_layout(
    polar=dict(radialaxis=dict(visible=True, range=[0.80, 1.0], gridcolor='#E0E0E0')),
    height=440, font=dict(family='Inter', size=12),
    paper_bgcolor='white', margin=dict(t=30)
)
st.plotly_chart(fig_radar, use_container_width=True)

# ── 7. Cross-Validation Comparison ───────────────────────────────────────────
st.markdown("### 🔄 Cross-Validation F1 — Per Fold")

cv_f1_lr = cv_f1_rf = None
if tr:
    try:
        cv_f1_lr = tr['model_1_logistic_regression']['cv_f1']['per_fold']
        cv_f1_rf = tr['model_2_random_forest']['cv_f1']['per_fold']
    except Exception:
        pass

if cv_f1_lr and cv_f1_rf:
    folds = [f'Fold {i+1}' for i in range(5)]
    fig_cv = go.Figure()
    fig_cv.add_trace(go.Scatter(
        x=folds, y=cv_f1_lr, mode='lines+markers+text',
        name='Logistic Regression', line=dict(color=CLR_LR, width=2.5),
        marker=dict(size=10), text=[f'{v:.4f}' for v in cv_f1_lr],
        textposition='top center'
    ))
    fig_cv.add_trace(go.Scatter(
        x=folds, y=cv_f1_rf, mode='lines+markers+text',
        name='Random Forest', line=dict(color=CLR_RF, width=2.5),
        marker=dict(size=10, symbol='square'),
        text=[f'{v:.4f}' for v in cv_f1_rf], textposition='bottom center'
    ))
    fig_cv.add_hline(y=np.mean(cv_f1_lr), line_dash='dash', line_color=CLR_LR, opacity=0.5,
                      annotation_text=f'LR mean={np.mean(cv_f1_lr):.4f}')
    fig_cv.add_hline(y=np.mean(cv_f1_rf), line_dash='dash', line_color=CLR_RF, opacity=0.5,
                      annotation_text=f'RF mean={np.mean(cv_f1_rf):.4f}')
    fig_cv.update_layout(
        title='5-Fold CV F1 Score Comparison', height=380,
        plot_bgcolor='white', paper_bgcolor='white',
        yaxis=dict(title='F1 Score', gridcolor='#F0F0F0', range=[0.80, 1.0]),
        font=dict(family='Inter'), margin=dict(t=50)
    )
    st.plotly_chart(fig_cv, use_container_width=True)

    col_cv1, col_cv2 = st.columns(2)
    with col_cv1:
        st.metric("LR Mean F1 (5-fold)", f"{np.mean(cv_f1_lr):.4f}", f"± {np.std(cv_f1_lr):.4f}")
    with col_cv2:
        st.metric("RF Mean F1 (5-fold)", f"{np.mean(cv_f1_rf):.4f}", f"± {np.std(cv_f1_rf):.4f}")
else:
    st.info("CV scores not available in training_results.json")

# ── 8. Feature Importance vs LR Coefficients ─────────────────────────────────
st.markdown("### 🧬 Feature Analysis — RF Importance vs LR Coefficients")
col_fi, col_lrc = st.columns(2)

feature_names = [c for c in X_test.select_dtypes(include=np.number).columns] + \
                [c for c in X_test.select_dtypes(include='object').columns]

with col_fi:
    importances = rf.named_steps['classifier'].feature_importances_
    fi_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
    fi_df = fi_df.sort_values('Importance', ascending=True).tail(12)
    fi_df['Feature'] = fi_df['Feature'].str.replace('_', ' ').str.replace('-', ' ').str.title()

    fig_fi = go.Figure(go.Bar(
        x=fi_df['Importance'] * 100, y=fi_df['Feature'],
        orientation='h', marker_color=CLR_RF,
        text=[f'{v*100:.2f}%' for v in fi_df['Importance']],
        textposition='outside'
    ))
    fig_fi.update_layout(
        title='RF Feature Importances (Top 12)', height=420,
        plot_bgcolor='white', paper_bgcolor='white',
        xaxis=dict(title='Importance (%)', gridcolor='#F0F0F0'),
        yaxis=dict(showgrid=False), font=dict(family='Inter'),
        margin=dict(t=50, r=60)
    )
    st.plotly_chart(fig_fi, use_container_width=True)

with col_lrc:
    coefs = lr.named_steps['classifier'].coef_[0]
    coef_df = pd.DataFrame({'Feature': feature_names, 'Coefficient': coefs})
    coef_df['AbsCoef'] = coef_df['Coefficient'].abs()
    coef_df = coef_df.sort_values('AbsCoef', ascending=True).tail(12)
    coef_df['Feature'] = coef_df['Feature'].str.replace('_', ' ').str.replace('-', ' ').str.title()
    colors_c = ['#27AE60' if c > 0 else '#E74C3C' for c in coef_df['Coefficient']]

    fig_coef = go.Figure(go.Bar(
        x=coef_df['Coefficient'], y=coef_df['Feature'],
        orientation='h', marker_color=colors_c,
        text=[f'{v:+.3f}' for v in coef_df['Coefficient']],
        textposition='outside'
    ))
    fig_coef.update_layout(
        title='LR Feature Coefficients (Top 12)', height=420,
        plot_bgcolor='white', paper_bgcolor='white',
        xaxis=dict(title='Coefficient (log-odds)', gridcolor='#F0F0F0'),
        yaxis=dict(showgrid=False), font=dict(family='Inter'),
        margin=dict(t=50, r=60)
    )
    st.plotly_chart(fig_coef, use_container_width=True)

# ── Summary box ───────────────────────────────────────────────────────────────
st.divider()
st.markdown("""
### 🎯 Summary & Model Selection Rationale

| Factor | Logistic Regression | Random Forest |
|--------|:------------------:|:-------------:|
| **Accuracy** | 87.14% | **96.28%** ✅ |
| **F1-Score** | 0.8535 | **0.9567** ✅ |
| **ROC-AUC** | 0.9293 | **0.9944** ✅ |
| **Training Speed** | **0.65s** ✅ | 10.09s |
| **Interpretability** | **High** ✅ (coefficients) | Medium (importances) |
| **Deployment** | Recommended as baseline | **Recommended for production** ✅ |

> **Verdict**: Random Forest is the clear production choice — it reduces prediction errors by **3.5×** compared to
> Logistic Regression while maintaining excellent generalization (CV std = 0.0005).
""")
