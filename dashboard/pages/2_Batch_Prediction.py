# -*- coding: utf-8 -*-
"""pages/2_Batch_Prediction.py — Sri Lankan Airlines Theme"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from dashboard.utils.loader import load_models, predict_batch
from dashboard.utils.styles import AIRLINE_CSS

st.set_page_config(page_title="Batch Prediction | Airline", page_icon="📁", layout="wide")
st.markdown(AIRLINE_CSS, unsafe_allow_html=True)

st.markdown('<div class="page-title">📁 Batch Prediction</div>', unsafe_allow_html=True)
st.markdown('<div class="page-sub">Upload a CSV file with passenger data to get predictions for all rows at once.</div>', unsafe_allow_html=True)

rf, lr, le, col_order = load_models()

# ── Template ──────────────────────────────────────────────────────────────────
st.markdown("#### 📥 Download Sample Template")
sample_data = {
    'gender': ['Male', 'Female', 'Male'],
    'customer_type': ['Returning', 'First-time', 'Returning'],
    'age': [45, 28, 35],
    'type_of_travel': ['Business travel', 'Personal Travel', 'Business travel'],
    'class': ['Business', 'Eco', 'Eco Plus'],
    'flight_distance': [1800, 350, 900],
    'departure_delay': [0, 45, 10], 'arrival_delay': [0, 60, 8],
    'departure_and_arrival_time_convenience': [5, 1, 3],
    'ease_of_online_booking': [5, 2, 3], 'check-in_service': [5, 2, 3],
    'online_boarding': [5, 1, 3], 'gate_location': [4, 2, 3],
    'on-board_service': [5, 2, 4], 'seat_comfort': [5, 1, 3],
    'leg_room_service': [5, 1, 3], 'cleanliness': [5, 2, 4],
    'food_and_drink': [5, 1, 3], 'in-flight_service': [5, 2, 4],
    'in-flight_wifi_service': [5, 1, 2], 'in-flight_entertainment': [5, 1, 3],
    'baggage_handling': [5, 2, 4],
}
sample_df = pd.DataFrame(sample_data)
st.download_button("⬇️ Download Sample CSV Template", data=sample_df.to_csv(index=False).encode('utf-8'),
                    file_name="passenger_template.csv", mime="text/csv")

st.divider()

uploaded = st.file_uploader("Upload your CSV file here", type=['csv'],
                             help="Must have the same column names as the template above.")

if uploaded:
    try:
        df_input = pd.read_csv(uploaded)
        df_input.columns = [c.strip().lower().replace(' ', '_') for c in df_input.columns]

        st.markdown("#### 👀 Preview (first 5 rows)")
        st.dataframe(df_input.head(), use_container_width=True)
        st.caption(f"File: **{uploaded.name}** | Rows: **{len(df_input):,}** | Columns: **{len(df_input.columns)}**")

        model_choice = st.radio("Model:", ["🟢 Random Forest (Recommended)", "🔵 Logistic Regression"], horizontal=True)
        model_key = 'rf' if 'Random' in model_choice else 'lr'

        if st.button("🚀 Run Batch Predictions", type="primary", use_container_width=True):
            with st.spinner(f"Predicting {len(df_input):,} passengers..."):
                results_df = predict_batch(df_input, model=model_key)

            st.success(f"✅ Predictions complete for **{len(results_df):,}** passengers!")

            n_sat   = (results_df['Predicted'] == le.classes_[1]).sum()
            n_dis   = len(results_df) - n_sat
            avg_conf= results_df['Confidence'].mean()

            c1, c2, c3, c4 = st.columns(4)
            stats = [
                (c1, str(len(results_df)), "Total", "#003580"),
                (c2, str(n_sat), "Satisfied", "#27AE60"),
                (c3, str(n_dis), "Dissatisfied", "#E67E22"),
                (c4, f"{avg_conf*100:.1f}%", "Avg Confidence", "#C9A84C"),
            ]
            for col, val, lbl, clr in stats:
                with col:
                    st.markdown(f"""<div class="stat-box" style="border-top-color:{clr}">
                        <div class="stat-val" style="color:{clr}">{val}</div>
                        <div class="stat-lbl">{lbl}</div></div>""", unsafe_allow_html=True)

            st.markdown("")
            col_chart, col_table = st.columns([1, 2])

            with col_chart:
                fig_pie = go.Figure(go.Pie(
                    labels=['Satisfied', 'Dissatisfied'], values=[n_sat, n_dis],
                    hole=0.5, marker=dict(colors=['#003580', '#4A90D9'], line=dict(color='white', width=3)),
                    textinfo='percent+label', textfont=dict(color='#0C2340')
                ))
                fig_pie.update_layout(height=260, margin=dict(l=0,r=0,t=30,b=0),
                                       title='Distribution', paper_bgcolor='#FFFFFF',
                                       font=dict(color='#0C2340'))
                st.plotly_chart(fig_pie, use_container_width=True)

            with col_table:
                fig_hist = px.histogram(
                    results_df, x='Confidence', nbins=20, color='Predicted',
                    color_discrete_map={le.classes_[1]: '#003580', le.classes_[0]: '#4A90D9'},
                    title='Confidence Scores'
                )
                fig_hist.update_layout(height=260, margin=dict(l=0,r=0,t=40,b=0),
                                        plot_bgcolor='#FFFFFF', paper_bgcolor='#FFFFFF',
                                        bargap=0.05, font=dict(color='#0C2340'))
                st.plotly_chart(fig_hist, use_container_width=True)

            st.markdown("#### 📋 Predictions Table")
            display_cols = ['Predicted', 'P(Satisfied)', 'P(Dissatisfied)', 'Confidence'] + \
                           [c for c in df_input.columns if c in ['gender','class','type_of_travel','age','flight_distance']]
            st.dataframe(
                results_df[display_cols].style
                    .background_gradient(cmap='Blues', subset=['P(Satisfied)'])
                    .format({'P(Satisfied)':'{:.4f}','P(Dissatisfied)':'{:.4f}','Confidence':'{:.4f}'}),
                use_container_width=True, height=320
            )

            st.download_button("⬇️ Download Full Predictions CSV",
                data=results_df.to_csv(index=False).encode('utf-8'),
                file_name="predictions_output.csv", mime="text/csv", type="primary")

    except Exception as e:
        st.error(f"Error processing file: {e}")
else:
    st.info("👆 Upload a CSV file to get started, or download the sample template above.")
    with st.expander("📋 Expected column names"):
        st.code(", ".join(col_order))
