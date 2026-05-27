# -*- coding: utf-8 -*-
"""pages/1_Live_Prediction.py — Sri Lankan Airlines Theme"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import streamlit as st
import plotly.graph_objects as go
import pandas as pd
from dashboard.utils.loader import load_models, get_feature_schema, predict_single
from dashboard.utils.styles import AIRLINE_CSS

st.set_page_config(page_title="Live Prediction | Airline", page_icon="🎯", layout="wide")
st.markdown(AIRLINE_CSS, unsafe_allow_html=True)

st.markdown('<div class="page-title">🎯 Live Passenger Prediction</div>', unsafe_allow_html=True)
st.markdown('<div class="page-sub">Fill in passenger details below and click <b>Predict</b> to get an instant satisfaction prediction.</div>', unsafe_allow_html=True)

schema = get_feature_schema()
rf, lr, le, col_order = load_models()

# ── Layout: form left, result right ──────────────────────────────────────────
form_col, result_col = st.columns([1.6, 1], gap="large")

with form_col:
    with st.form("prediction_form"):
        st.markdown('<div class="section-hdr">👤 Passenger Profile</div>', unsafe_allow_html=True)
        r1c1, r1c2, r1c3 = st.columns(3)
        with r1c1: gender        = st.selectbox("Gender",        schema['gender'])
        with r1c2: customer_type = st.selectbox("Customer Type", schema['customer_type'])
        with r1c3: age           = st.slider("Age", 7, 85, 35)

        r2c1, r2c2, r2c3 = st.columns(3)
        with r2c1: travel_type = st.selectbox("Type of Travel", schema['type_of_travel'])
        with r2c2: cls         = st.selectbox("Travel Class",   schema['class'])
        with r2c3: flight_dist = st.slider("Flight Distance (mi)", 50, 5000, 1200, 50)

        st.markdown('<div class="section-hdr">⏱️ Flight Delays</div>', unsafe_allow_html=True)
        d1, d2 = st.columns(2)
        with d1: dep_delay = st.slider("Departure Delay (min)", 0, 500, 0)
        with d2: arr_delay = st.slider("Arrival Delay (min)",   0, 500, 0)

        st.markdown('<div class="section-hdr">⭐ Service Ratings (0 = N/A, 1–5 = Low to High)</div>', unsafe_allow_html=True)
        service_vals = {}
        svc_labels = {
            'departure_and_arrival_time_convenience': 'Time Convenience',
            'ease_of_online_booking': 'Online Booking',
            'check-in_service': 'Check-in Service',
            'online_boarding': 'Online Boarding ⭐',
            'gate_location': 'Gate Location',
            'on-board_service': 'On-board Service',
            'seat_comfort': 'Seat Comfort',
            'leg_room_service': 'Leg Room',
            'cleanliness': 'Cleanliness',
            'food_and_drink': 'Food & Drink',
            'in-flight_service': 'In-flight Service',
            'in-flight_wifi_service': 'In-flight WiFi ⭐',
            'in-flight_entertainment': 'Entertainment',
            'baggage_handling': 'Baggage Handling',
        }
        svc_feats = schema['service_features']
        for i in range(0, len(svc_feats), 3):
            row_feats = svc_feats[i:i+3]
            row_cols  = st.columns(len(row_feats))
            for col, feat in zip(row_cols, row_feats):
                with col:
                    default = 4 if 'boarding' in feat or 'wifi' in feat else 3
                    service_vals[feat] = st.slider(svc_labels.get(feat, feat), 0, 5, default, key=feat)

        st.markdown('<div class="section-hdr">🤖 Model Selection</div>', unsafe_allow_html=True)
        model_choice = st.radio(
            "Which model?",
            ["🟢 Random Forest (Recommended — 96.3% acc)", "🔵 Logistic Regression (87.1% acc)"],
            horizontal=True
        )
        model_key = 'rf' if 'Random' in model_choice else 'lr'
        submitted = st.form_submit_button("🚀 Predict Satisfaction", use_container_width=True, type="primary")

with result_col:
    if submitted:
        passenger = {
            'gender': gender, 'customer_type': customer_type, 'age': age,
            'type_of_travel': travel_type, 'class': cls, 'flight_distance': flight_dist,
            'departure_delay': dep_delay, 'arrival_delay': arr_delay,
            **service_vals
        }
        res = predict_single(passenger, model=model_key)
        is_sat = le.classes_[1] in res['label']
        box_cls = 'result-sat' if is_sat else 'result-dis'
        icon    = '😊' if is_sat else '😞'
        conf_cls = f"conf-badge-{res['level'].lower()}"

        st.markdown(f"""
        <div class="result-box {box_cls}">
            <div style="font-size:3rem">{icon}</div>
            <div class="result-label">{'SATISFIED' if is_sat else 'DISSATISFIED'}</div>
            <div class="result-prob">{res['label']}</div>
            <div style="margin-top:10px">
                <span class="{conf_cls}">Confidence: {res['level']} ({res['confidence']*100:.1f}%)</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("#### 📊 Probability Breakdown")
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=res['p_sat'] * 100,
            title={'text': "P(Satisfied) %", 'font': {'size': 14, 'color': '#0C2340'}},
            gauge={
                'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': '#0C2340'},
                'bar': {'color': '#003580' if is_sat else '#E67E22'},
                'steps': [
                    {'range': [0, 40], 'color': '#FFE0B2'},
                    {'range': [40, 60], 'color': '#FFF8E1'},
                    {'range': [60, 100], 'color': '#E8F0FA'}
                ],
                'threshold': {'line': {'color': '#0C2340', 'width': 2}, 'thickness': 0.75, 'value': 50}
            },
            number={'suffix': '%', 'font': {'size': 28, 'color': '#0C2340'}}
        ))
        fig_gauge.update_layout(height=230, margin=dict(l=20,r=20,t=30,b=10),
                                 paper_bgcolor='#FFFFFF', font=dict(color='#0C2340'))
        st.plotly_chart(fig_gauge, use_container_width=True)

        fig_bar = go.Figure()
        fig_bar.add_trace(go.Bar(
            x=[res['p_sat'], res['p_dis']],
            y=['Satisfied', 'Dissatisfied'], orientation='h',
            marker_color=['#003580', '#4A90D9'],
            text=[f"{res['p_sat']*100:.1f}%", f"{res['p_dis']*100:.1f}%"],
            textposition='auto', textfont=dict(color='white', size=13)
        ))
        fig_bar.update_layout(
            height=130, margin=dict(l=10,r=10,t=10,b=10),
            plot_bgcolor='#FFFFFF', paper_bgcolor='#FFFFFF',
            xaxis=dict(range=[0,1], showticklabels=False, showgrid=False),
            yaxis=dict(showgrid=False, tickfont=dict(color='#0C2340'))
        )
        st.plotly_chart(fig_bar, use_container_width=True)

        st.markdown("#### 🔑 Key Factors")
        fi_vals = {
            'Online Boarding'    : service_vals.get('online_boarding', 3),
            'In-flight WiFi'     : service_vals.get('in-flight_wifi_service', 3),
            'Travel Class'       : {'Business': 5, 'Eco Plus': 3, 'Eco': 1}.get(cls, 2),
            'Type of Travel'     : 4 if 'Business' in travel_type else 2,
            'Entertainment'      : service_vals.get('in-flight_entertainment', 3),
        }
        for feat, val in fi_vals.items():
            color = '#27AE60' if val >= 4 else '#E67E22' if val <= 2 else '#C9A84C'
            stars = '★' * val + '☆' * (5 - val) if val <= 5 else str(val)
            st.markdown(f"""<div class="factor-row">
                <span style="font-weight:600;color:#0C2340 !important">{feat}</span>
                <span style="color:{color} !important;font-weight:700">{stars}</span>
            </div>""", unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="ready-card">
            <div style="font-size:3rem">✈️</div>
            <div style="font-size:1.2rem;font-weight:700;color:#0C2340 !important;margin:12px 0">
                Ready to Predict
            </div>
            <div style="color:#5A7394 !important">Fill in the passenger form on the left<br>
            and click <b>Predict Satisfaction</b></div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("#### 💡 Tips for accurate predictions")
        tips = [
            "Online Boarding & WiFi ratings have the most impact",
            "Business class passengers are generally more satisfied",
            "Long delays (>30 min) significantly reduce satisfaction",
            "Returning customers tend to rate higher than first-timers",
        ]
        for tip in tips:
            st.markdown(f"- {tip}")
