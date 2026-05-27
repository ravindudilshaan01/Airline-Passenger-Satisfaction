# -*- coding: utf-8 -*-
"""dashboard/app.py — Home Page — Sri Lankan Airlines Theme"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import json

st.set_page_config(
    page_title="Airline Satisfaction Dashboard",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── SRI LANKAN AIRLINES INSPIRED THEME ────────────────────────────────────────
# Navy:  #0C2340  |  Royal Blue: #003580  |  Sky Blue: #4A90D9
# Gold:  #C9A84C  |  White: #FFFFFF       |  Light BG: #F4F8FC
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ── Global overrides ──────────────────────────────────────────────────── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
    color: #0C2340 !important;
}
.stApp { background-color: #F4F8FC !important; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0C2340 0%, #003580 100%) !important;
}
section[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}
section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] .stMarkdown li,
section[data-testid="stSidebar"] .stMarkdown h3 {
    color: #FFFFFF !important;
}
section[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.15) !important; }

/* ── Hero ──────────────────────────────────────────────────────────────── */
.hero-box {
    background: linear-gradient(135deg, #0C2340 0%, #003580 40%, #1A5296 80%, #4A90D9 100%);
    border-radius: 16px; padding: 38px 44px; margin-bottom: 28px;
    box-shadow: 0 6px 28px rgba(12,35,64,0.25);
    position: relative; overflow: hidden;
}
.hero-box::after {
    content: '✈'; position: absolute; right: 40px; top: 10px;
    font-size: 6rem; opacity: 0.08; color: white;
}
.hero-title {
    font-size: 2.4rem; font-weight: 800; color: #FFFFFF !important;
    margin: 0 0 6px 0; letter-spacing: -0.5px;
}
.hero-sub {
    font-size: 1.05rem; color: #A8C8F0 !important; margin: 0;
    font-weight: 400;
}

/* ── Metric Cards ──────────────────────────────────────────────────────── */
.metric-card {
    background: #FFFFFF; border-radius: 12px; padding: 20px 18px;
    box-shadow: 0 2px 12px rgba(12,35,64,0.06);
    border-top: 4px solid; text-align: center;
    transition: transform 0.2s, box-shadow 0.2s;
}
.metric-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 6px 20px rgba(12,35,64,0.12);
}
.metric-val {
    font-size: 2rem; font-weight: 800; margin: 4px 0;
    letter-spacing: -0.5px;
}
.metric-lbl {
    font-size: 0.78rem; color: #5A7394 !important; font-weight: 600;
    text-transform: uppercase; letter-spacing: 0.6px;
}
.metric-sub {
    font-size: 0.78rem; color: #8EA3BD !important; font-weight: 400;
}

/* ── Section headings ──────────────────────────────────────────────────── */
.section-title {
    font-size: 1.2rem; font-weight: 700; color: #0C2340 !important;
    margin: 28px 0 12px 0; padding-bottom: 6px;
    border-bottom: 2px solid #D6E4F0;
}

/* ── Insight cards ─────────────────────────────────────────────────────── */
.insight-good {
    background: #FFFFFF; border-left: 4px solid #27AE60;
    border-radius: 8px; padding: 10px 14px; margin: 6px 0;
    font-size: 0.88rem; color: #1A3A1A !important;
    box-shadow: 0 1px 4px rgba(0,0,0,0.04);
}
.insight-bad {
    background: #FFFFFF; border-left: 4px solid #E74C3C;
    border-radius: 8px; padding: 10px 14px; margin: 6px 0;
    font-size: 0.88rem; color: #3A1A1A !important;
    box-shadow: 0 1px 4px rgba(0,0,0,0.04);
}

/* ── Data frames ───────────────────────────────────────────────────────── */
.stDataFrame { background: #FFFFFF !important; border-radius: 8px; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ✈️ Airline Dashboard")
    st.markdown("""
    - 🏠 **Home** ← You are here
    - 🎯 **Live Prediction**
    - 📁 **Batch Prediction**
    - ⚔️ **Model Comparison**
    - 📊 **EDA & Insights**
    """)
    st.divider()
    st.markdown("**Project Details**")
    st.markdown("- 📊 Dataset: 129,880 passengers")
    st.markdown("- 🔵 Model 1: Logistic Regression")
    st.markdown("- 🟢 Model 2: Random Forest ⭐")
    st.markdown("- 🎯 Best Accuracy: **96.28%**")
    st.divider()
    st.markdown("*KDU-ML Project • v2.0*")

# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-box">
    <div class="hero-title">✈️ Airline Passenger Satisfaction</div>
    <div class="hero-sub">
        End-to-End ML Dashboard &nbsp;|&nbsp; Logistic Regression vs Random Forest &nbsp;|&nbsp; 129,880 Passengers
    </div>
</div>
""", unsafe_allow_html=True)

# ── Metric Cards ──────────────────────────────────────────────────────────────
c1, c2, c3, c4, c5 = st.columns(5)
cards = [
    (c1, "129,880", "Passengers", "Dataset Size",    "#003580"),
    (c2, "22",      "Features",   "Input Variables",  "#1A5296"),
    (c3, "96.28%",  "RF Accuracy","Random Forest",    "#27AE60"),
    (c4, "0.9944",  "RF AUC",     "ROC-AUC Score",    "#C9A84C"),
    (c5, "87.14%",  "LR Accuracy","Logistic Reg.",    "#4A90D9"),
]
for col, val, sub, lbl, clr in cards:
    with col:
        st.markdown(f"""
        <div class="metric-card" style="border-top-color:{clr}">
            <div class="metric-lbl">{lbl}</div>
            <div class="metric-val" style="color:{clr}">{val}</div>
            <div class="metric-sub">{sub}</div>
        </div>""", unsafe_allow_html=True)

st.markdown("")

# ── Feature Importance Chart ──────────────────────────────────────────────────
st.markdown('<div class="section-title">🏆 Top 10 Feature Importances (Random Forest)</div>', unsafe_allow_html=True)

try:
    ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    with open(os.path.join(ROOT, 'training_results.json')) as f:
        tr = json.load(f)
    fi_data = tr['model_2_random_forest']['top_10_feature_importances']
    fi_df = pd.DataFrame(fi_data).sort_values('importance')
    fi_df['feature_clean'] = fi_df['feature'].str.replace('_', ' ').str.replace('-', ' ').str.title()
    fi_df['pct'] = (fi_df['importance'] * 100).round(2)

    # Navy gradient colors
    n = len(fi_df)
    colors = []
    for i in range(n):
        ratio = i / (n - 1) if n > 1 else 1
        r = int(10 + ratio * 64)
        g = int(35 + ratio * 109)
        b = int(64 + ratio * 153)
        colors.append(f'rgb({r},{g},{b})')

    fig = go.Figure(go.Bar(
        x=fi_df['pct'], y=fi_df['feature_clean'],
        orientation='h',
        marker=dict(color=colors, line=dict(width=0)),
        text=[f'  {v:.2f}%' for v in fi_df['pct']],
        textposition='outside',
        textfont=dict(color='#0C2340', size=12, family='Inter'),
        hovertemplate='<b>%{y}</b><br>Importance: %{x:.2f}%<extra></extra>'
    ))
    fig.update_layout(
        height=380, margin=dict(l=10, r=80, t=10, b=10),
        plot_bgcolor='#FFFFFF', paper_bgcolor='#FFFFFF',
        xaxis=dict(showgrid=True, gridcolor='#E8EFF5', title='Importance (%)',
                   title_font=dict(color='#0C2340'), tickfont=dict(color='#0C2340')),
        yaxis=dict(showgrid=False, tickfont=dict(color='#0C2340', size=11)),
        font=dict(family='Inter', size=12, color='#0C2340')
    )
    st.plotly_chart(fig, use_container_width=True)
except Exception as e:
    st.info(f"Feature importance chart unavailable: {e}")

# ── Two-column layout ─────────────────────────────────────────────────────────
col_left, col_right = st.columns(2)

with col_left:
    st.markdown('<div class="section-title">📊 Model Performance Summary</div>', unsafe_allow_html=True)
    perf_data = {
        'Metric'              : ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC'],
        'Logistic Regression' : [0.8714, 0.8449, 0.8623, 0.8535, 0.9293],
        'Random Forest ⭐'    : [0.9628, 0.9685, 0.9452, 0.9567, 0.9944],
    }
    perf_df = pd.DataFrame(perf_data).set_index('Metric')
    st.dataframe(
        perf_df.style
        .format('{:.4f}')
        .background_gradient(cmap='Blues', subset=['Logistic Regression'])
        .background_gradient(cmap='Greens', subset=['Random Forest ⭐'])
        .set_properties(**{'font-weight': 'bold', 'color': '#0C2340'}, subset=['Random Forest ⭐']),
        use_container_width=True
    )

with col_right:
    st.markdown('<div class="section-title">💡 Key Insights from EDA</div>', unsafe_allow_html=True)

    good_insights = [
        "Online Boarding is the #1 predictor of satisfaction (17.67% importance)",
        "In-flight WiFi is the 2nd strongest driver (15.30%)",
        "Business class passengers are far more satisfied than Economy",
        "Returning loyal customers have significantly higher satisfaction",
    ]
    bad_insights = [
        "Departure delays > 15 min strongly reduce satisfaction",
        "Economy class + Personal Travel = mostly dissatisfied",
    ]

    for text in good_insights:
        st.markdown(f'<div class="insight-good">✅ {text}</div>', unsafe_allow_html=True)
    for text in bad_insights:
        st.markdown(f'<div class="insight-bad">⚠️ {text}</div>', unsafe_allow_html=True)

# ── Class distribution ────────────────────────────────────────────────────────
st.markdown('<div class="section-title">🎯 Dataset Class Balance</div>', unsafe_allow_html=True)
col_pie, col_txt = st.columns([1, 2])

with col_pie:
    fig2 = go.Figure(go.Pie(
        labels=['Neutral or Dissatisfied', 'Satisfied'],
        values=[73452, 56428],
        hole=0.55,
        marker=dict(colors=['#4A90D9', '#C9A84C'], line=dict(color='white', width=3)),
        textinfo='percent+label',
        textfont=dict(color='#0C2340', size=12),
        hovertemplate='%{label}<br>Count: %{value:,}<br>%{percent}<extra></extra>'
    ))
    fig2.update_layout(
        height=260, margin=dict(l=0, r=0, t=10, b=0),
        showlegend=False, paper_bgcolor='#FFFFFF',
        annotations=[dict(text='129,880', x=0.5, y=0.5, font_size=14,
                          font_color='#0C2340', font_family='Inter', showarrow=False)]
    )
    st.plotly_chart(fig2, use_container_width=True)

with col_txt:
    st.markdown("")
    st.markdown("#### Dataset is **moderately balanced**")
    st.markdown("""
    | Class | Count | Share |
    |-------|-------|-------|
    | 🔵 Neutral or Dissatisfied | 73,452 | 56.6% |
    | 🟡 Satisfied | 56,428 | 43.4% |
    | **Total** | **129,880** | **100%** |
    """)
    st.info("✅ No SMOTE or resampling needed. Both models used `class_weight='balanced'` to handle the slight imbalance.")

st.divider()
st.caption("Navigate using the sidebar → to explore predictions, model comparison, and EDA insights.")
