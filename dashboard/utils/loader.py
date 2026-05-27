# -*- coding: utf-8 -*-
"""
dashboard/utils/loader.py
Cached helpers: load models, rebuild test set, feature schema.
"""
import os, json
import numpy as np
import pandas as pd
import joblib
import streamlit as st
from sklearn.model_selection import train_test_split

# ── Resolve root directory (one level up from dashboard/) ────────────────────
ROOT     = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
MDL_DIR  = os.path.join(ROOT, 'models')
PLOT_DIR = os.path.join(ROOT, 'plots')
DATA_PATH = os.path.join(ROOT, 'archive', 'airline_passenger_satisfaction.csv')


@st.cache_resource(show_spinner="Loading models...")
def load_models():
    rf  = joblib.load(os.path.join(MDL_DIR, 'rf_pipeline.pkl'))
    lr  = joblib.load(os.path.join(MDL_DIR, 'lr_pipeline.pkl'))
    le  = joblib.load(os.path.join(MDL_DIR, 'label_encoder.pkl'))
    col = json.load(open(os.path.join(MDL_DIR, 'column_order.json')))
    return rf, lr, le, col


@st.cache_data(show_spinner="Loading dataset...")
def load_raw_data():
    df = pd.read_csv(DATA_PATH)
    df.columns = [c.strip().lower().replace(' ', '_') for c in df.columns]
    return df


@st.cache_data(show_spinner="Rebuilding test set...")
def get_test_set():
    _, le, col_order = load_models()[1], load_models()[2], load_models()[3]
    df = load_raw_data()
    target_col = [c for c in df.columns if 'satisf' in c][0]
    drop_cols  = [c for c in df.columns if c in ['id', 'unnamed:_0']]
    df.drop(columns=drop_cols, inplace=True)
    y = le.transform(df[target_col])
    X = df.drop(columns=[target_col])
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    return X_test, y_test


@st.cache_data(show_spinner=False)
def load_training_results():
    path = os.path.join(ROOT, 'training_results.json')
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def get_feature_schema():
    """Returns dropdown options and slider ranges for the prediction form."""
    return {
        # Categorical
        'gender'         : ['Male', 'Female'],
        'customer_type'  : ['Returning', 'First-time'],
        'type_of_travel' : ['Business travel', 'Personal Travel'],
        'class'          : ['Business', 'Eco Plus', 'Eco'],
        # Numerical continuous
        'age'            : (7, 85, 35, 1),       # min, max, default, step
        'flight_distance': (50, 5000, 1200, 50),
        'departure_delay': (0, 500, 0, 1),
        'arrival_delay'  : (0, 500, 0, 1),
        # Service ratings (all 0-5)
        'service_features': [
            'departure_and_arrival_time_convenience',
            'ease_of_online_booking',
            'check-in_service',
            'online_boarding',
            'gate_location',
            'on-board_service',
            'seat_comfort',
            'leg_room_service',
            'cleanliness',
            'food_and_drink',
            'in-flight_service',
            'in-flight_wifi_service',
            'in-flight_entertainment',
            'baggage_handling',
        ]
    }


def predict_single(passenger_dict: dict, model='rf'):
    rf, lr, le, col_order = load_models()
    mdl = rf if model == 'rf' else lr
    row = {col: passenger_dict.get(col, passenger_dict.get(col.replace('-', '_'), 3))
           for col in col_order}
    input_df  = pd.DataFrame([row])
    pred_idx  = mdl.predict(input_df)[0]
    proba     = mdl.predict_proba(input_df)[0]
    label     = le.inverse_transform([pred_idx])[0]
    conf      = float(proba.max())
    p_sat     = float(proba[1])
    return {
        'label'    : label,
        'p_sat'    : p_sat,
        'p_dis'    : 1 - p_sat,
        'confidence': conf,
        'level'    : 'High' if conf >= 0.85 else 'Medium' if conf >= 0.65 else 'Low'
    }


def predict_batch(df_input: pd.DataFrame, model='rf'):
    rf, lr, le, col_order = load_models()
    mdl = rf if model == 'rf' else lr
    # Only keep known columns
    available = [c for c in col_order if c in df_input.columns]
    df_in = df_input.reindex(columns=col_order)
    preds = mdl.predict(df_in)
    proba = mdl.predict_proba(df_in)
    labels = le.inverse_transform(preds)
    result = df_input.copy()
    result['Predicted']      = labels
    result['P(Satisfied)']   = proba[:, 1].round(4)
    result['P(Dissatisfied)']= proba[:, 0].round(4)
    result['Confidence']     = np.maximum(proba[:, 0], proba[:, 1]).round(4)
    return result
