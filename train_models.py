# -*- coding: utf-8 -*-
"""
Airline Passenger Satisfaction -- Model Training Script
=======================================================
Trains two models:
  Model 1 : Logistic Regression (Baseline)
  Model 2 : Random Forest Classifier (Advanced)
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')

import numpy as np
import pandas as pd
import json, os, time, warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing   import LabelEncoder, StandardScaler, OrdinalEncoder
from sklearn.impute          import SimpleImputer
from sklearn.pipeline        import Pipeline
from sklearn.compose         import ColumnTransformer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.linear_model    import LogisticRegression
from sklearn.ensemble        import RandomForestClassifier
from sklearn.metrics         import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, log_loss,
    confusion_matrix, classification_report
)
import joblib, sklearn

print("=" * 65)
print("  AIRLINE PASSENGER SATISFACTION -- TRAINING SCRIPT")
print("=" * 65)
print(f"  sklearn : {sklearn.__version__} | numpy : {np.__version__} | pandas : {pd.__version__}")
print("=" * 65)

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 -- LOAD DATASET
# ─────────────────────────────────────────────────────────────────────────────
print("\n[STEP 1] Loading Dataset ...")

DATA_PATH = r".\archive\airline_passenger_satisfaction.csv"
if not os.path.exists(DATA_PATH):
    DATA_PATH = r".\airline_passenger_satisfaction.csv"

df = pd.read_csv(DATA_PATH)
print(f"  Loaded : {df.shape[0]:,} rows x {df.shape[1]} columns")

df.columns = [c.strip().lower().replace(' ', '_') for c in df.columns]
target_col = [c for c in df.columns if 'satisf' in c][0]
print(f"  Target : '{target_col}'")

vc = df[target_col].value_counts()
for label, cnt in vc.items():
    print(f"    {label:<42}: {cnt:,} ({cnt/len(df)*100:.1f}%)")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 -- PRE-PROCESSING
# ─────────────────────────────────────────────────────────────────────────────
print("\n[STEP 2] Pre-processing ...")

drop_cols = [c for c in df.columns if c in ['id', 'unnamed:_0', 'unnamed:_1']]
df.drop(columns=drop_cols, inplace=True)
print(f"  Dropped columns : {drop_cols}")

le_target = LabelEncoder()
y = le_target.fit_transform(df[target_col])
print(f"  Target encoding : {dict(zip(le_target.classes_, range(len(le_target.classes_))))}")
print(f"  Positive class (1) = '{le_target.classes_[1]}'")

X = df.drop(columns=[target_col])
categorical_features = X.select_dtypes(include=['object']).columns.tolist()
numerical_features   = X.select_dtypes(include=np.number).columns.tolist()
print(f"  Categorical ({len(categorical_features)}) : {categorical_features}")
print(f"  Numerical   ({len(numerical_features)}) : {numerical_features[:4]} ... ({len(numerical_features)} total)")

mv = X.isnull().sum(); mv = mv[mv > 0]
if len(mv):
    for col, cnt in mv.items():
        print(f"  Missing -- {col}: {cnt} ({cnt/len(X)*100:.2f}%)")
else:
    print("  Missing values : none")

# Pipelines
categorical_pipeline  = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
])
numerical_pipeline_lr = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler',  StandardScaler())
])
numerical_pipeline_rf = Pipeline([
    ('imputer', SimpleImputer(strategy='median'))
])

preprocessor_lr = ColumnTransformer([
    ('num', numerical_pipeline_lr, numerical_features),
    ('cat', categorical_pipeline,  categorical_features)
])
preprocessor_rf = ColumnTransformer([
    ('num', numerical_pipeline_rf, numerical_features),
    ('cat', categorical_pipeline,  categorical_features)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"  Train : {X_train.shape[0]:,}  |  Test : {X_test.shape[0]:,}  |  Features : {X.shape[1]}")
print("  [OK] Pre-processing complete.")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 -- MODEL 1: LOGISTIC REGRESSION
# ─────────────────────────────────────────────────────────────────────────────
print("\n[STEP 3] Training Model 1 -- Logistic Regression ...")

lr_pipeline = Pipeline([
    ('preprocessor', preprocessor_lr),
    ('classifier',   LogisticRegression(
        max_iter=1000, solver='lbfgs',
        class_weight='balanced', random_state=42
    ))
])

t0 = time.time()
lr_pipeline.fit(X_train, y_train)
lr_train_time = time.time() - t0
print(f"  [OK] LR trained in {lr_train_time:.2f}s")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
print("  Running 5-fold cross-validation ...")
lr_cv = cross_validate(lr_pipeline, X_train, y_train, cv=cv,
                        scoring=['accuracy', 'f1', 'roc_auc'], n_jobs=-1)

y_pred_lr = lr_pipeline.predict(X_test)
y_prob_lr = lr_pipeline.predict_proba(X_test)[:, 1]

lr_metrics = {
    'Accuracy' : round(accuracy_score(y_test, y_pred_lr), 6),
    'Precision': round(precision_score(y_test, y_pred_lr, zero_division=0), 6),
    'Recall'   : round(recall_score(y_test, y_pred_lr), 6),
    'F1-Score' : round(f1_score(y_test, y_pred_lr), 6),
    'ROC-AUC'  : round(roc_auc_score(y_test, y_prob_lr), 6),
    'Log-Loss' : round(log_loss(y_test, y_prob_lr), 6)
}

print("\n  Logistic Regression -- Test Set Metrics:")
print("  " + "-" * 40)
for k, v in lr_metrics.items():
    print(f"    {k:<12}: {v:.6f}")

print("\n  5-Fold Cross-Validation (mean +/- std):")
for metric in ['test_accuracy', 'test_f1', 'test_roc_auc']:
    s = lr_cv[metric]
    name = metric.replace('test_', '').replace('_', ' ').title()
    print(f"    {name:<12}: {s.mean():.4f} +/- {s.std():.4f}")

print("\n  Classification Report:")
print(classification_report(y_test, y_pred_lr, target_names=le_target.classes_))

# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 -- MODEL 2: RANDOM FOREST
# ─────────────────────────────────────────────────────────────────────────────
print("\n[STEP 4] Training Model 2 -- Random Forest Classifier ...")
print("  (300 trees, using all CPU cores -- may take 2-4 minutes)")

rf_pipeline = Pipeline([
    ('preprocessor', preprocessor_rf),
    ('classifier',   RandomForestClassifier(
        n_estimators=300, max_depth=None,
        min_samples_split=5, min_samples_leaf=2,
        max_features='sqrt', class_weight='balanced',
        random_state=42, n_jobs=-1
    ))
])

t0 = time.time()
rf_pipeline.fit(X_train, y_train)
rf_train_time = time.time() - t0
print(f"  [OK] RF trained in {rf_train_time:.2f}s")

print("  Running 5-fold cross-validation ...")
rf_cv = cross_validate(rf_pipeline, X_train, y_train, cv=cv,
                        scoring=['accuracy', 'f1', 'roc_auc'], n_jobs=-1)

y_pred_rf = rf_pipeline.predict(X_test)
y_prob_rf = rf_pipeline.predict_proba(X_test)[:, 1]

rf_metrics = {
    'Accuracy' : round(accuracy_score(y_test, y_pred_rf), 6),
    'Precision': round(precision_score(y_test, y_pred_rf, zero_division=0), 6),
    'Recall'   : round(recall_score(y_test, y_pred_rf), 6),
    'F1-Score' : round(f1_score(y_test, y_pred_rf), 6),
    'ROC-AUC'  : round(roc_auc_score(y_test, y_prob_rf), 6),
    'Log-Loss' : round(log_loss(y_test, y_prob_rf), 6)
}

print("\n  Random Forest -- Test Set Metrics:")
print("  " + "-" * 40)
for k, v in rf_metrics.items():
    print(f"    {k:<12}: {v:.6f}")

print("\n  5-Fold Cross-Validation (mean +/- std):")
for metric in ['test_accuracy', 'test_f1', 'test_roc_auc']:
    s = rf_cv[metric]
    name = metric.replace('test_', '').replace('_', ' ').title()
    print(f"    {name:<12}: {s.mean():.4f} +/- {s.std():.4f}")

print("\n  Classification Report:")
print(classification_report(y_test, y_pred_rf, target_names=le_target.classes_))

feature_names = numerical_features + categorical_features
importances   = rf_pipeline.named_steps['classifier'].feature_importances_
fi_sorted     = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)
print("  Top 10 Feature Importances (Random Forest):")
for feat, imp in fi_sorted[:10]:
    bar = '#' * int(imp * 200)
    print(f"    {imp:.4f}  {bar:<28}  {feat}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 -- COMPARISON
# ─────────────────────────────────────────────────────────────────────────────
print("\n[STEP 5] Model Comparison")
print("  " + "=" * 60)
print(f"  {'Metric':<14}  {'Log. Regression':>16}  {'Random Forest':>14}  {'Delta':>8}  {'Winner':>6}")
print("  " + "-" * 60)
for m in ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC', 'Log-Loss']:
    lr_v = lr_metrics[m]; rf_v = rf_metrics[m]
    delta = rf_v - lr_v
    # Lower is better for log-loss
    winner = 'RF' if (delta > 0 and m != 'Log-Loss') or (delta < 0 and m == 'Log-Loss') else 'LR'
    print(f"  {m:<14}  {lr_v:>16.6f}  {rf_v:>14.6f}  {delta:>+8.6f}  {winner:>6}")

best = 'Random Forest' if rf_metrics['F1-Score'] > lr_metrics['F1-Score'] else 'Logistic Regression'
print(f"\n  BEST MODEL    : {best}")
print(f"  LR train time : {lr_train_time:.2f}s")
print(f"  RF train time : {rf_train_time:.2f}s  ({rf_train_time/lr_train_time:.1f}x slower)")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 6 -- SAVE ARTIFACTS
# ─────────────────────────────────────────────────────────────────────────────
print("\n[STEP 6] Saving Artifacts ...")

MODEL_DIR = './models'
os.makedirs(MODEL_DIR, exist_ok=True)

joblib.dump(rf_pipeline, f'{MODEL_DIR}/rf_pipeline.pkl')
joblib.dump(lr_pipeline, f'{MODEL_DIR}/lr_pipeline.pkl')
joblib.dump(le_target,   f'{MODEL_DIR}/label_encoder.pkl')

column_order = X.columns.tolist()
with open(f'{MODEL_DIR}/column_order.json', 'w') as f:
    json.dump(column_order, f, indent=2)

results = {
    "training_summary": {
        "dataset_rows"  : int(df.shape[0]),
        "dataset_cols"  : int(X.shape[1]),
        "train_samples" : int(X_train.shape[0]),
        "test_samples"  : int(X_test.shape[0]),
        "target_column" : target_col,
        "positive_class": le_target.classes_[1],
        "n_categorical" : len(categorical_features),
        "n_numerical"   : len(numerical_features),
        "categorical_features": categorical_features,
        "numerical_features"  : numerical_features
    },
    "model_1_logistic_regression": {
        "hyperparameters": {"max_iter": 1000, "solver": "lbfgs",
                            "class_weight": "balanced", "random_state": 42},
        "train_time_seconds": round(lr_train_time, 3),
        "test_metrics": lr_metrics,
        "cv_accuracy" : {"mean": round(float(lr_cv['test_accuracy'].mean()), 6),
                         "std" : round(float(lr_cv['test_accuracy'].std()), 6)},
        "cv_f1"       : {"mean": round(float(lr_cv['test_f1'].mean()), 6),
                         "std" : round(float(lr_cv['test_f1'].std()), 6),
                         "per_fold": [round(float(v), 6) for v in lr_cv['test_f1']]},
        "cv_roc_auc"  : {"mean": round(float(lr_cv['test_roc_auc'].mean()), 6),
                         "std" : round(float(lr_cv['test_roc_auc'].std()), 6)}
    },
    "model_2_random_forest": {
        "hyperparameters": {"n_estimators": 300, "max_depth": None,
                            "min_samples_split": 5, "min_samples_leaf": 2,
                            "max_features": "sqrt", "class_weight": "balanced",
                            "random_state": 42, "n_jobs": -1},
        "train_time_seconds": round(rf_train_time, 3),
        "test_metrics": rf_metrics,
        "cv_accuracy" : {"mean": round(float(rf_cv['test_accuracy'].mean()), 6),
                         "std" : round(float(rf_cv['test_accuracy'].std()), 6)},
        "cv_f1"       : {"mean": round(float(rf_cv['test_f1'].mean()), 6),
                         "std" : round(float(rf_cv['test_f1'].std()), 6),
                         "per_fold": [round(float(v), 6) for v in rf_cv['test_f1']]},
        "cv_roc_auc"  : {"mean": round(float(rf_cv['test_roc_auc'].mean()), 6),
                         "std" : round(float(rf_cv['test_roc_auc'].std()), 6)},
        "top_10_feature_importances": [
            {"feature": f, "importance": round(float(i), 6)}
            for f, i in fi_sorted[:10]
        ]
    },
    "verdict": {
        "best_model"              : best,
        "f1_improvement"          : round(rf_metrics['F1-Score'] - lr_metrics['F1-Score'], 6),
        "auc_improvement"         : round(rf_metrics['ROC-AUC']  - lr_metrics['ROC-AUC'], 6),
        "accuracy_improvement"    : round(rf_metrics['Accuracy']  - lr_metrics['Accuracy'], 6)
    },
    "sklearn_version": sklearn.__version__
}

with open('training_results.json', 'w') as f:
    json.dump(results, f, indent=2)

print(f"  Saved: models/rf_pipeline.pkl     ({os.path.getsize(MODEL_DIR+'/rf_pipeline.pkl')/1024:.0f} KB)")
print(f"  Saved: models/lr_pipeline.pkl     ({os.path.getsize(MODEL_DIR+'/lr_pipeline.pkl')/1024:.0f} KB)")
print(f"  Saved: models/label_encoder.pkl   ({os.path.getsize(MODEL_DIR+'/label_encoder.pkl')/1024:.1f} KB)")
print(f"  Saved: models/column_order.json")
print(f"  Saved: training_results.json")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 7 -- INFERENCE DEMO
# ─────────────────────────────────────────────────────────────────────────────
print("\n[STEP 7] Inference Demo (first test sample) ...")
sample   = X_test.iloc[0].to_dict()
input_df = pd.DataFrame([sample])[column_order]
pred_lb  = rf_pipeline.predict(input_df)[0]
proba    = rf_pipeline.predict_proba(input_df)[0]
actual   = le_target.inverse_transform([y_test[0]])[0]
predicted = le_target.inverse_transform([pred_lb])[0]
conf     = proba.max()

print(f"  Predicted  : {predicted}")
print(f"  Actual     : {actual}")
print(f"  P(satisfied)    : {proba[1]:.4f}")
print(f"  P(dissatisfied) : {proba[0]:.4f}")
level = 'High' if conf >= 0.85 else 'Medium' if conf >= 0.65 else 'Low'
print(f"  Confidence : {level} ({conf:.4f})")
print(f"  Match?     : {'CORRECT' if predicted == actual else 'WRONG'}")

# ─────────────────────────────────────────────────────────────────────────────
# FINAL BANNER
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("  TRAINING COMPLETE -- FINAL RESULTS")
print("=" * 65)
print(f"  {'Metric':<16}  {'LR':>10}  {'RF':>10}  {'Winner':>8}")
print(f"  {'-'*48}")
for m in ['Accuracy', 'F1-Score', 'ROC-AUC']:
    lr_v = lr_metrics[m]; rf_v = rf_metrics[m]
    winner = 'RF' if rf_v > lr_v else 'LR'
    print(f"  {m:<16}  {lr_v:>10.4f}  {rf_v:>10.4f}  {winner:>8}")
print(f"\n  BEST MODEL     : {best}")
print(f"  F1 Improvement : +{rf_metrics['F1-Score'] - lr_metrics['F1-Score']:.4f}")
print(f"  AUC Improvement: +{rf_metrics['ROC-AUC'] - lr_metrics['ROC-AUC']:.4f}")
print(f"  Artifacts in   : ./models/")
print(f"  Results JSON   : ./training_results.json")
print("=" * 65)
