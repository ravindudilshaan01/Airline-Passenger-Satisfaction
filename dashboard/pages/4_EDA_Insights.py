# -*- coding: utf-8 -*-
"""pages/4_EDA_Insights.py — Sri Lankan Airlines Theme"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import streamlit as st
from PIL import Image
from dashboard.utils.styles import AIRLINE_CSS

st.set_page_config(page_title="EDA & Insights | Airline", page_icon="📊", layout="wide")
st.markdown(AIRLINE_CSS, unsafe_allow_html=True)

st.markdown('<div class="page-title">📊 EDA & Insights</div>', unsafe_allow_html=True)
st.markdown('<div class="page-sub">All 15 visualisation plots from the exploratory data analysis and model evaluation stages.</div>', unsafe_allow_html=True)

ROOT     = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
PLOT_DIR = os.path.join(ROOT, 'plots')

def show_plot(filename, title, insight):
    path = os.path.join(PLOT_DIR, filename)
    if os.path.exists(path):
        st.markdown(f'<div class="plot-title">{title}</div>', unsafe_allow_html=True)
        img = Image.open(path)
        st.image(img, use_container_width=True)
        st.markdown(f'<div class="insight">{insight}</div>', unsafe_allow_html=True)
    else:
        st.warning(f"Plot not found: {filename}")

# ── Tab layout ────────────────────────────────────────────────────────────────
tabs = st.tabs([
    "🎯 Target Variable",
    "📊 Categorical Features",
    "📈 Numerical Features",
    "🌡️ Service Ratings",
    "🔗 Correlations",
    "📦 Box Plots & Age",
    "🔵 Logistic Regression",
    "🟢 Random Forest",
    "⚔️ Model Comparison"
])

# ── TAB 0: Target ────────────────────────────────────────────────────────────
with tabs[0]:
    show_plot(
        '01_target_distribution.png',
        'Plot 01 — Target Class Distribution',
        '<b>Key Finding:</b> The dataset is moderately balanced — 56.6% Dissatisfied vs 43.4% Satisfied. '
        'No aggressive resampling (SMOTE) was needed. Both models used <code>class_weight="balanced"</code> '
        'to handle the slight imbalance. This is close enough to 50/50 that standard classification metrics '
        '(accuracy, F1) are reliable.'
    )

# ── TAB 1: Categorical ───────────────────────────────────────────────────────
with tabs[1]:
    show_plot(
        '02_categorical_vs_satisfaction.png',
        'Plot 02 — Categorical Features vs Satisfaction',
        '<b>Key Findings:</b><br>'
        '• <b>Gender:</b> Nearly equal satisfaction rates — gender is NOT a strong predictor.<br>'
        '• <b>Customer Type:</b> Returning customers are significantly more satisfied than first-timers.<br>'
        '• <b>Type of Travel:</b> Business travellers are ~2× more likely to be satisfied than personal travellers.<br>'
        '• <b>Class:</b> Business class has the highest satisfaction rate (~70%). Economy is the lowest (~20%).'
    )

# ── TAB 2: Numerical ─────────────────────────────────────────────────────────
with tabs[2]:
    show_plot(
        '03_numerical_distributions.png',
        'Plot 03 — Key Numerical Feature Distributions',
        '<b>Key Findings:</b><br>'
        '• <b>Age:</b> Satisfied passengers tend to be older (median ~42) vs dissatisfied (median ~30). '
        'Younger passengers and very old passengers lean dissatisfied.<br>'
        '• <b>Flight Distance:</b> Longer flights correlate with higher satisfaction — likely because they '
        'are business flights in better cabins.<br>'
        '• <b>Delays:</b> Both departure and arrival delay distributions are heavily right-skewed. Most flights '
        'have 0 delay, but extreme outliers exist (>200 min).'
    )

# ── TAB 3: Service Ratings ───────────────────────────────────────────────────
with tabs[3]:
    show_plot(
        '04_service_rating_heatmap.png',
        'Plot 04 — Service Rating Heatmap by Satisfaction Group',
        '<b>Key Findings:</b><br>'
        '• <b>Online Boarding</b> shows the largest gap between satisfied vs dissatisfied passengers — '
        'this is the #1 controllable factor for airlines.<br>'
        '• <b>In-flight WiFi</b> is the 2nd most differentiating service.<br>'
        '• <b>Gate Location</b> has the smallest gap — it has relatively little impact on satisfaction.<br>'
        '• Investing in digital services (WiFi, online boarding, online booking) would have the highest '
        'ROI on customer satisfaction.'
    )

# ── TAB 4: Correlations ──────────────────────────────────────────────────────
with tabs[4]:
    show_plot(
        '05_correlation_matrix.png',
        'Plot 05 — Correlation Matrix',
        '<b>Key Findings:</b><br>'
        '• <b>Departure & Arrival Delay</b> are almost perfectly correlated (r ≈ 0.96) — '
        'one of these is redundant (we kept both but models handle this via regularisation).<br>'
        '• Service rating features show moderate inter-correlation (0.3–0.5) — no severe multicollinearity.<br>'
        '• <b>Age</b> has low correlation with most service features — it is an independent predictor.'
    )

# ── TAB 5: Box Plots & Age ───────────────────────────────────────────────────
with tabs[5]:
    show_plot(
        '06_boxplots.png',
        'Plot 06 — Box Plots: Age, Flight Distance, Delays',
        '<b>Key Findings:</b><br>'
        '• <b>Flight Distance:</b> Satisfied passengers fly significantly farther (median ~1,100 mi vs ~800 mi).<br>'
        '• <b>Delays:</b> Both classes have similar delay distributions — delay alone is NOT the primary '
        'separator. Service quality matters more than punctuality.<br>'
        '• <b>Age:</b> Satisfied group has a higher median age. Very young passengers (< 20) are rarely satisfied.'
    )
    show_plot(
        '07_age_by_class.png',
        'Plot 07 — Age Distribution by Travel Class and Satisfaction',
        '<b>Key Findings:</b><br>'
        '• <b>Business class:</b> Satisfaction is high across all ages — class quality dominates.<br>'
        '• <b>Economy:</b> Only older returning customers show meaningful satisfaction rates.<br>'
        '• <b>Eco Plus:</b> Middle ground — moderate satisfaction that improves with age.'
    )

# ── TAB 6: LR Evaluation ─────────────────────────────────────────────────────
with tabs[6]:
    show_plot(
        '08_lr_confusion_roc.png',
        'Plot 08 — Logistic Regression: Confusion Matrix + ROC',
        '<b>Evaluation:</b><br>'
        '• <b>Accuracy: 87.14%</b> — decent baseline.<br>'
        '• <b>ROC-AUC: 0.9293</b> — good discrimination but with room to improve.<br>'
        '• <b>3,340 total errors</b> (1,786 FP + 1,554 FN) — the model struggles with borderline cases.'
    )
    show_plot(
        '09_lr_feature_coefficients.png',
        'Plot 09 — LR Feature Coefficients (Top 15)',
        '<b>Interpretation:</b><br>'
        '• <b>Green bars</b> = increase P(Satisfied), <b>Red bars</b> = decrease P(Satisfied).<br>'
        '• Online boarding and WiFi have the largest positive coefficients — confirming their importance.<br>'
        '• LR provides direct interpretability: each coefficient is the log-odds change per unit increase.'
    )

# ── TAB 7: RF Evaluation ─────────────────────────────────────────────────────
with tabs[7]:
    show_plot(
        '10_rf_confusion_roc.png',
        'Plot 10 — Random Forest: Confusion Matrix + ROC',
        '<b>Evaluation:</b><br>'
        '• <b>Accuracy: 96.28%</b> — outstanding. Only 965 errors out of 25,976.<br>'
        '• <b>ROC-AUC: 0.9944</b> — near-perfect discrimination.<br>'
        '• <b>3.5× fewer errors</b> than Logistic Regression.'
    )
    show_plot(
        '11_rf_feature_importances.png',
        'Plot 11 — RF Feature Importances (Gini, Top 15)',
        '<b>Top drivers of satisfaction:</b><br>'
        '1. <b>Online Boarding</b> — 17.67% importance<br>'
        '2. <b>In-flight WiFi</b> — 15.30%<br>'
        '3. <b>Travel Class</b> — 11.20%<br>'
        '4. <b>Type of Travel</b> — 10.00%<br>'
        'These top 4 features alone account for 54% of the model\'s predictive power.'
    )

# ── TAB 8: Comparison ────────────────────────────────────────────────────────
with tabs[8]:
    show_plot(
        '12_precision_recall_curves.png',
        'Plot 12 — Precision-Recall Curves',
        'Random Forest maintains high precision even at high recall levels. LR drops off sharply '
        'after 0.85 recall. This means RF gives fewer false alarms at any given sensitivity level.'
    )
    show_plot(
        '13_metrics_comparison_bar.png',
        'Plot 13 — All Metrics Grouped Bar Chart',
        'RF exceeds 0.95 on every metric. LR hovers around 0.85. The "+improvement" annotations '
        'show the magnitude of RF\'s advantage on each metric.'
    )
    show_plot(
        '14_roc_comparison.png',
        'Plot 14 — Overlapping ROC Comparison',
        'RF\'s ROC curve hugs the top-left corner almost perfectly (AUC=0.9944). '
        'The AUC gap of +0.065 represents a 7% relative improvement in discriminative power.'
    )
    show_plot(
        '15_cv_f1_and_radar.png',
        'Plot 15 — Cross-Validation F1 + Performance Radar',
        '<b>Left:</b> 5-fold CV shows RF is extremely stable (std=0.0005) — no overfitting. '
        'LR has more variability (std=0.0018).<br>'
        '<b>Right:</b> The radar chart visually confirms RF dominates on every performance axis.'
    )

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.caption("All plots were generated at 160 DPI with seaborn + matplotlib. "
           "Interactive versions are available on the Model Comparison page.")
