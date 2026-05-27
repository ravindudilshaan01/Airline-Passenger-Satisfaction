# -*- coding: utf-8 -*-
"""
Airline Passenger Satisfaction -- Full EDA + Model Visualisation
=================================================================
Generates 15 publication-quality plots:

  EDA PLOTS
  01  Target class distribution (bar + pie)
  02  Categorical features vs satisfaction
  03  Numerical feature distributions (overlapping histograms)
  04  Service rating heatmap
  05  Correlation matrix
  06  Box plots (age / flight distance / delays)
  07  Age histogram by class and satisfaction

  MODEL PLOTS
  08  LR confusion matrix + ROC curve
  09  LR feature coefficients
  10  RF confusion matrix + ROC curve
  11  RF feature importances
  12  Precision-Recall curves (both models)
  13  Grouped bar chart - all metrics
  14  Overlapping ROC comparison
  15  Cross-validation F1 per fold + radar chart
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')

import numpy as np
import pandas as pd
import json, os, math, time, warnings
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')   # non-interactive backend - works everywhere
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import matplotlib.gridspec as gridspec
import seaborn as sns

import joblib
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, log_loss,
    confusion_matrix, RocCurveDisplay, PrecisionRecallDisplay
)
from sklearn.preprocessing import LabelEncoder

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
PLOT_DIR  = './plots'
MODEL_DIR = './models'
DATA_PATH = r'.\archive\airline_passenger_satisfaction.csv'
DPI       = 160

os.makedirs(PLOT_DIR, exist_ok=True)

# Colour palette
CLR_SAT   = '#2ECC71'    # green  - Satisfied
CLR_DIS   = '#E74C3C'    # red    - Dissatisfied
CLR_LR    = '#3498DB'    # blue   - Logistic Regression
CLR_RF    = '#27AE60'    # green  - Random Forest
CLR_DARK  = '#2C3E50'    # dark   - headings / axes

# Global style
sns.set_theme(style='whitegrid', font_scale=1.05)
plt.rcParams.update({
    'figure.dpi'        : DPI,
    'figure.facecolor'  : 'white',
    'axes.facecolor'    : '#F8F9FA',
    'axes.titlesize'    : 13,
    'axes.titleweight'  : 'bold',
    'axes.titlecolor'   : CLR_DARK,
    'axes.labelsize'    : 11,
    'axes.edgecolor'    : '#DEE2E6',
    'axes.spines.top'   : False,
    'axes.spines.right' : False,
    'grid.color'        : '#E9ECEF',
    'grid.linewidth'    : 0.7,
    'font.family'       : 'DejaVu Sans',
})

def save(fig, name, tight=True):
    path = os.path.join(PLOT_DIR, name)
    if tight:
        fig.savefig(path, bbox_inches='tight', dpi=DPI, facecolor='white')
    else:
        fig.savefig(path, dpi=DPI, facecolor='white')
    plt.close(fig)
    print(f'  [saved] {name}')

print('=' * 68)
print('  GENERATING ALL EDA + MODEL VISUALISATION PLOTS')
print('=' * 68)

# ─────────────────────────────────────────────────────────────────────────────
# LOAD DATA & MODELS
# ─────────────────────────────────────────────────────────────────────────────
print('\n[SETUP] Loading data and models ...')

df_raw = pd.read_csv(DATA_PATH)
df_raw.columns = [c.strip().lower().replace(' ', '_') for c in df_raw.columns]
target_col = [c for c in df_raw.columns if 'satisf' in c][0]

rf_model  = joblib.load(f'{MODEL_DIR}/rf_pipeline.pkl')
lr_model  = joblib.load(f'{MODEL_DIR}/lr_pipeline.pkl')
le_target = joblib.load(f'{MODEL_DIR}/label_encoder.pkl')
col_order = json.load(open(f'{MODEL_DIR}/column_order.json'))

df = df_raw.copy()
drop_cols = [c for c in df.columns if c in ['id','unnamed:_0','unnamed:_1']]
df.drop(columns=drop_cols, inplace=True)

y = le_target.transform(df[target_col])
X = df.drop(columns=[target_col])

_, X_test, _, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

y_pred_rf = rf_model.predict(X_test)
y_prob_rf = rf_model.predict_proba(X_test)[:, 1]
y_pred_lr = lr_model.predict(X_test)
y_prob_lr = lr_model.predict_proba(X_test)[:, 1]

rf_m = {
    'Accuracy' : accuracy_score(y_test, y_pred_rf),
    'Precision': precision_score(y_test, y_pred_rf, zero_division=0),
    'Recall'   : recall_score(y_test, y_pred_rf),
    'F1-Score' : f1_score(y_test, y_pred_rf),
    'ROC-AUC'  : roc_auc_score(y_test, y_prob_rf),
}
lr_m = {
    'Accuracy' : accuracy_score(y_test, y_pred_lr),
    'Precision': precision_score(y_test, y_pred_lr, zero_division=0),
    'Recall'   : recall_score(y_test, y_pred_lr),
    'F1-Score' : f1_score(y_test, y_pred_lr),
    'ROC-AUC'  : roc_auc_score(y_test, y_prob_lr),
}

categorical_features = X.select_dtypes(include=['object']).columns.tolist()
numerical_features   = X.select_dtypes(include=np.number).columns.tolist()
feature_names        = numerical_features + categorical_features

print(f'  Data: {df.shape[0]:,} rows | Test set: {len(y_test):,} rows')
print(f'  Models loaded. Generating plots ...\n')

# ─────────────────────────────────────────────────────────────────────────────
# PLOT 01 — Target Class Distribution
# ─────────────────────────────────────────────────────────────────────────────
print('[PLOT 01] Target class distribution ...')

vc = df[target_col].value_counts()
labels_short = ['Neutral or\nDissatisfied', 'Satisfied']
colors = [CLR_DIS, CLR_SAT]

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
fig.suptitle('Target Variable — Passenger Satisfaction Overview', fontsize=16, fontweight='bold', color=CLR_DARK, y=1.01)

# Bar
bars = axes[0].bar(vc.index, vc.values, color=[CLR_DIS, CLR_SAT], edgecolor='white', linewidth=2, width=0.52)
for bar, val in zip(bars, vc.values):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 700,
                 f'{val:,}\n({val/len(df)*100:.1f}%)',
                 ha='center', va='bottom', fontweight='bold', fontsize=11, color=CLR_DARK)
axes[0].set_title('Class Count Distribution')
axes[0].set_ylabel('Number of Passengers')
axes[0].set_xlabel('Satisfaction Level')
axes[0].set_ylim(0, vc.max() * 1.22)
axes[0].tick_params(axis='x', rotation=10)

# Pie
wedges, texts, autotexts = axes[1].pie(
    vc.values, labels=vc.index, autopct='%1.1f%%',
    colors=[CLR_DIS, CLR_SAT], startangle=90,
    wedgeprops=dict(edgecolor='white', linewidth=3),
    pctdistance=0.75, labeldistance=1.12
)
for at in autotexts:
    at.set_fontweight('bold'); at.set_fontsize(13); at.set_color('white')
axes[1].set_title('Class Proportions')

# Centre annotation
axes[1].text(0, 0, f'n={len(df):,}', ha='center', va='center', fontsize=11, fontweight='bold', color=CLR_DARK)

plt.tight_layout()
save(fig, '01_target_distribution.png')

# ─────────────────────────────────────────────────────────────────────────────
# PLOT 02 — Categorical Features vs Satisfaction
# ─────────────────────────────────────────────────────────────────────────────
print('[PLOT 02] Categorical features vs satisfaction ...')

cat_cols = ['gender', 'customer_type', 'type_of_travel', 'class']
cat_cols = [c for c in cat_cols if c in df.columns]

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
axes = axes.flatten()
fig.suptitle('Categorical Features vs Passenger Satisfaction', fontsize=16, fontweight='bold', color=CLR_DARK)

for ax, col in zip(axes, cat_cols):
    ct = pd.crosstab(df[col], df[target_col], normalize='index') * 100
    dis_col = [c for c in ct.columns if 'neutral' in c.lower() or 'dissatisfied' in c.lower()][0]
    sat_col = [c for c in ct.columns if c != dis_col][0]
    ct = ct[[dis_col, sat_col]]

    x     = np.arange(len(ct.index))
    width = 0.38
    b1 = ax.bar(x - width/2, ct[dis_col], width, label='Neutral/Dissatisfied', color=CLR_DIS, edgecolor='white', alpha=0.92)
    b2 = ax.bar(x + width/2, ct[sat_col], width, label='Satisfied',            color=CLR_SAT, edgecolor='white', alpha=0.92)

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 1.2, f'{h:.1f}%',
                ha='center', va='bottom', fontsize=8.5, fontweight='bold', color=CLR_DARK)

    ax.set_xticks(x)
    ax.set_xticklabels(ct.index, rotation=12, fontsize=10)
    ax.set_title(col.replace('_', ' ').title() + ' vs Satisfaction')
    ax.set_ylabel('Percentage (%)')
    ax.set_ylim(0, 115)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.0f%%'))
    ax.legend(fontsize=9, loc='upper right')

plt.tight_layout()
save(fig, '02_categorical_vs_satisfaction.png')

# ─────────────────────────────────────────────────────────────────────────────
# PLOT 03 — Numerical Feature Distributions
# ─────────────────────────────────────────────────────────────────────────────
print('[PLOT 03] Numerical feature distributions ...')

num_main = ['age', 'flight_distance', 'departure_delay', 'arrival_delay']
num_main = [c for c in num_main if c in df.columns]

fig, axes = plt.subplots(2, 2, figsize=(16, 10))
axes = axes.flatten()
fig.suptitle('Key Numerical Features — Distribution by Satisfaction Class', fontsize=16, fontweight='bold', color=CLR_DARK)

sat_vals = df[target_col].unique()
pal = {}
for v in sat_vals:
    pal[v] = CLR_SAT if v == le_target.classes_[1] else CLR_DIS

for ax, col in zip(axes, num_main):
    for label, clr in pal.items():
        subset = df[df[target_col] == label][col].dropna()
        ax.hist(subset, bins=55, alpha=0.62, color=clr, label=label, edgecolor='none')
        med = subset.median()
        ax.axvline(med, color=clr, lw=2, linestyle='--', alpha=0.85)
        ax.text(med, ax.get_ylim()[1] * 0.02, f' med={med:.0f}', color=clr, fontsize=8, va='bottom')

    ax.set_title(col.replace('_', ' ').title())
    ax.set_xlabel(col)
    ax.set_ylabel('Count')
    sat_patch = mpatches.Patch(color=CLR_SAT, label='Satisfied', alpha=0.7)
    dis_patch = mpatches.Patch(color=CLR_DIS, label='Neutral/Dissatisfied', alpha=0.7)
    ax.legend(handles=[sat_patch, dis_patch], fontsize=9)

plt.tight_layout()
save(fig, '03_numerical_distributions.png')

# ─────────────────────────────────────────────────────────────────────────────
# PLOT 04 — Service Rating Heatmap
# ─────────────────────────────────────────────────────────────────────────────
print('[PLOT 04] Service rating heatmap ...')

service_cols_raw = [
    'inflight_wifi_service', 'departure/arrival_time_convenient',
    'ease_of_online_booking', 'gate_location', 'food_and_drink',
    'online_boarding', 'seat_comfort', 'inflight_entertainment',
    'on-board_service', 'leg_room_service', 'baggage_handling',
    'checkin_service', 'inflight_service', 'cleanliness'
]
service_cols = [c for c in service_cols_raw if c in df.columns]

if service_cols:
    hm_data = df.groupby(target_col)[service_cols].mean().T
    hm_data.index = [c.replace('_', ' ').replace('-', ' ').title() for c in hm_data.index]

    # Compute gap column
    sat_col_name = le_target.classes_[1]
    dis_col_name = le_target.classes_[0]
    hm_data['Gap (Sat - Dis)'] = hm_data[sat_col_name] - hm_data[dis_col_name]
    hm_data = hm_data.sort_values('Gap (Sat - Dis)', ascending=False)

    fig, ax = plt.subplots(figsize=(11, 11))
    fig.suptitle('Service Ratings by Satisfaction Group\n(Mean score 0–5; sorted by satisfaction gap)', fontsize=14, fontweight='bold', color=CLR_DARK)

    sns.heatmap(
        hm_data, annot=True, fmt='.2f', cmap='RdYlGn',
        linewidths=0.5, linecolor='white',
        cbar_kws={'label': 'Mean Rating (0–5)', 'shrink': 0.7},
        ax=ax, vmin=2.0, vmax=4.5,
        annot_kws={'size': 10, 'weight': 'bold'}
    )
    ax.set_xlabel('')
    ax.set_ylabel('')
    plt.xticks(rotation=25, ha='right')
    plt.tight_layout()
    save(fig, '04_service_rating_heatmap.png')

# ─────────────────────────────────────────────────────────────────────────────
# PLOT 05 — Correlation Matrix
# ─────────────────────────────────────────────────────────────────────────────
print('[PLOT 05] Correlation matrix ...')

num_df  = df.select_dtypes(include=np.number)
corr    = num_df.corr()
mask    = np.triu(np.ones_like(corr, dtype=bool))

fig, ax = plt.subplots(figsize=(20, 16))
fig.suptitle('Correlation Matrix — All Numerical Features', fontsize=16, fontweight='bold', color=CLR_DARK)

cmap = sns.diverging_palette(220, 10, as_cmap=True)
sns.heatmap(
    corr, mask=mask, annot=True, fmt='.2f', cmap=cmap,
    linewidths=0.3, linecolor='white',
    annot_kws={'size': 7}, ax=ax, center=0,
    cbar_kws={'shrink': 0.7, 'label': 'Pearson r'}
)

plt.tight_layout()
save(fig, '05_correlation_matrix.png')

# ─────────────────────────────────────────────────────────────────────────────
# PLOT 06 — Box Plots (Key Continuous Features)
# ─────────────────────────────────────────────────────────────────────────────
print('[PLOT 06] Box plots ...')

box_cols = ['age', 'flight_distance', 'departure_delay', 'arrival_delay']
box_cols = [c for c in box_cols if c in df.columns]

fig, axes = plt.subplots(1, len(box_cols), figsize=(5*len(box_cols), 6))
if len(box_cols) == 1: axes = [axes]
fig.suptitle('Continuous Features — Box Plots by Satisfaction Class', fontsize=15, fontweight='bold', color=CLR_DARK)

palette = {le_target.classes_[1]: CLR_SAT, le_target.classes_[0]: CLR_DIS}

for ax, col in zip(axes, box_cols):
    sns.boxplot(
        data=df, x=target_col, y=col, palette=palette, ax=ax,
        width=0.5, linewidth=1.2,
        flierprops=dict(marker='o', markerfacecolor='#95A5A6', markersize=2, alpha=0.3, linewidth=0)
    )
    medians = df.groupby(target_col)[col].median()
    for i, (cls, med) in enumerate(medians.items()):
        ax.text(i, med, f' {med:.0f}', ha='left', va='center', fontsize=9, fontweight='bold', color='white',
                bbox=dict(boxstyle='round,pad=0.2', facecolor=palette[cls], alpha=0.8))
    ax.set_title(col.replace('_', ' ').title())
    ax.set_xlabel('')
    ax.tick_params(axis='x', rotation=12)

plt.tight_layout()
save(fig, '06_boxplots.png')

# ─────────────────────────────────────────────────────────────────────────────
# PLOT 07 — Age Distribution by Travel Class + Satisfaction
# ─────────────────────────────────────────────────────────────────────────────
print('[PLOT 07] Age distribution by class ...')

if 'class' in df.columns and 'age' in df.columns:
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=False)
    fig.suptitle('Age Distribution by Travel Class and Satisfaction', fontsize=15, fontweight='bold', color=CLR_DARK)

    classes_list = df['class'].unique()
    for ax, cls in zip(axes, sorted(classes_list)):
        sub = df[df['class'] == cls]
        for label, clr in pal.items():
            s = sub[sub[target_col] == label]['age'].dropna()
            ax.hist(s, bins=30, alpha=0.65, color=clr, edgecolor='none',
                    label=f'{label} (n={len(s):,})')
        ax.set_title(f'Class: {cls}')
        ax.set_xlabel('Age')
        ax.set_ylabel('Count')
        ax.legend(fontsize=8)

    plt.tight_layout()
    save(fig, '07_age_by_class.png')

# ─────────────────────────────────────────────────────────────────────────────
# PLOT 08 — LR: Confusion Matrix + ROC Curve
# ─────────────────────────────────────────────────────────────────────────────
print('[PLOT 08] LR confusion matrix + ROC ...')

cm_lr = confusion_matrix(y_test, y_pred_lr)
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
fig.suptitle('Model 1: Logistic Regression — Evaluation', fontsize=15, fontweight='bold', color=CLR_DARK)

# Confusion matrix
sns.heatmap(
    cm_lr, annot=True, fmt='d', cmap='Blues', ax=axes[0],
    xticklabels=le_target.classes_, yticklabels=le_target.classes_,
    linewidths=2, linecolor='white', annot_kws={'size': 16, 'weight': 'bold'}
)
tn, fp, fn, tp = cm_lr.ravel()
for (i,j), lbl in [((0,0),'TN'),((0,1),'FP'),((1,0),'FN'),((1,1),'TP')]:
    axes[0].text(j+0.5, i+0.78, lbl, ha='center', color='#6C757D', fontsize=10, style='italic')
axes[0].set_title(f'Confusion Matrix\nAccuracy={lr_m["Accuracy"]:.4f}')
axes[0].set_ylabel('Actual'); axes[0].set_xlabel('Predicted')
axes[0].tick_params(axis='x', rotation=12)

# ROC
RocCurveDisplay.from_predictions(
    y_test, y_prob_lr, ax=axes[1], color=CLR_LR,
    name=f'Logistic Regression (AUC={lr_m["ROC-AUC"]:.4f})'
)
axes[1].fill_between(axes[1].lines[0].get_xdata(), axes[1].lines[0].get_ydata(), alpha=0.08, color=CLR_LR)
axes[1].plot([0,1],[0,1],'k--',lw=1,label='Random (AUC=0.50)')
axes[1].set_title('ROC Curve')
axes[1].legend(loc='lower right', fontsize=10)

plt.tight_layout()
save(fig, '08_lr_confusion_roc.png')

# ─────────────────────────────────────────────────────────────────────────────
# PLOT 09 — LR Feature Coefficients
# ─────────────────────────────────────────────────────────────────────────────
print('[PLOT 09] LR feature coefficients ...')

lr_coefs = lr_model.named_steps['classifier'].coef_[0]
coef_df  = pd.DataFrame({'Feature': feature_names, 'Coefficient': lr_coefs})
coef_df['AbsCoef'] = coef_df['Coefficient'].abs()
coef_df  = coef_df.sort_values('AbsCoef', ascending=False).head(15)

fig, ax = plt.subplots(figsize=(12, 7))
fig.suptitle('Model 1: Logistic Regression — Feature Coefficients (Top 15)', fontsize=14, fontweight='bold', color=CLR_DARK)

colors_coef = [CLR_SAT if c > 0 else CLR_DIS for c in coef_df['Coefficient']]
bars = ax.barh(coef_df['Feature'], coef_df['Coefficient'], color=colors_coef, edgecolor='white', height=0.65, alpha=0.92)
ax.axvline(0, color=CLR_DARK, linewidth=1, linestyle='--', alpha=0.6)

for bar, val in zip(bars, coef_df['Coefficient']):
    x = val + 0.025 if val >= 0 else val - 0.025
    ax.text(x, bar.get_y() + bar.get_height()/2,
            f'{val:+.3f}', va='center', ha='left' if val >= 0 else 'right', fontsize=9, fontweight='bold')

ax.set_xlabel('Coefficient Value (log-odds scale)')
ax.set_title('Green = increases P(Satisfied) | Red = decreases P(Satisfied)', fontsize=10, style='italic', color='#6C757D')
green_p = mpatches.Patch(color=CLR_SAT, label='Positive impact on Satisfaction', alpha=0.85)
red_p   = mpatches.Patch(color=CLR_DIS, label='Negative impact on Satisfaction', alpha=0.85)
ax.legend(handles=[green_p, red_p], fontsize=10, loc='lower right')
ax.invert_yaxis()

plt.tight_layout()
save(fig, '09_lr_feature_coefficients.png')

# ─────────────────────────────────────────────────────────────────────────────
# PLOT 10 — RF: Confusion Matrix + ROC Curve
# ─────────────────────────────────────────────────────────────────────────────
print('[PLOT 10] RF confusion matrix + ROC ...')

cm_rf = confusion_matrix(y_test, y_pred_rf)
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
fig.suptitle('Model 2: Random Forest — Evaluation', fontsize=15, fontweight='bold', color=CLR_DARK)

sns.heatmap(
    cm_rf, annot=True, fmt='d', cmap='Greens', ax=axes[0],
    xticklabels=le_target.classes_, yticklabels=le_target.classes_,
    linewidths=2, linecolor='white', annot_kws={'size': 16, 'weight': 'bold'}
)
tn2, fp2, fn2, tp2 = cm_rf.ravel()
for (i,j), lbl in [((0,0),'TN'),((0,1),'FP'),((1,0),'FN'),((1,1),'TP')]:
    axes[0].text(j+0.5, i+0.78, lbl, ha='center', color='#6C757D', fontsize=10, style='italic')
axes[0].set_title(f'Confusion Matrix\nAccuracy={rf_m["Accuracy"]:.4f}')
axes[0].set_ylabel('Actual'); axes[0].set_xlabel('Predicted')
axes[0].tick_params(axis='x', rotation=12)

RocCurveDisplay.from_predictions(
    y_test, y_prob_rf, ax=axes[1], color=CLR_RF,
    name=f'Random Forest (AUC={rf_m["ROC-AUC"]:.4f})'
)
axes[1].fill_between(axes[1].lines[0].get_xdata(), axes[1].lines[0].get_ydata(), alpha=0.08, color=CLR_RF)
axes[1].plot([0,1],[0,1],'k--',lw=1,label='Random (AUC=0.50)')
axes[1].set_title('ROC Curve')
axes[1].legend(loc='lower right', fontsize=10)

plt.tight_layout()
save(fig, '10_rf_confusion_roc.png')

# ─────────────────────────────────────────────────────────────────────────────
# PLOT 11 — RF Feature Importances
# ─────────────────────────────────────────────────────────────────────────────
print('[PLOT 11] RF feature importances ...')

importances = rf_model.named_steps['classifier'].feature_importances_
fi_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
fi_df = fi_df.sort_values('Importance', ascending=False).head(15)

palette_fi = sns.color_palette('YlGn_r', n_colors=len(fi_df))

fig, ax = plt.subplots(figsize=(12, 7))
fig.suptitle('Model 2: Random Forest — Top 15 Feature Importances (Gini)', fontsize=14, fontweight='bold', color=CLR_DARK)

bars = ax.barh(fi_df['Feature'], fi_df['Importance'], color=palette_fi, edgecolor='white', height=0.65)

for bar, val in zip(bars, fi_df['Importance']):
    ax.text(val + 0.002, bar.get_y() + bar.get_height()/2,
            f'{val*100:.2f}%', va='center', fontsize=9, fontweight='bold')

mean_imp = fi_df['Importance'].mean()
ax.axvline(mean_imp, color='#E74C3C', lw=1.5, linestyle='--', alpha=0.7, label=f'Mean = {mean_imp:.4f}')
ax.set_xlabel('Gini Importance Score')
ax.legend(fontsize=10)
ax.invert_yaxis()
ax.set_xlim(0, fi_df['Importance'].max() * 1.2)

plt.tight_layout()
save(fig, '11_rf_feature_importances.png')

# ─────────────────────────────────────────────────────────────────────────────
# PLOT 12 — Precision-Recall Curves (Both Models)
# ─────────────────────────────────────────────────────────────────────────────
print('[PLOT 12] Precision-Recall curves ...')

fig, ax = plt.subplots(figsize=(9, 7))
fig.suptitle('Precision-Recall Curves — LR vs Random Forest', fontsize=14, fontweight='bold', color=CLR_DARK)

PrecisionRecallDisplay.from_predictions(y_test, y_prob_rf, ax=ax, color=CLR_RF, name=f'Random Forest (F1={rf_m["F1-Score"]:.4f})')
PrecisionRecallDisplay.from_predictions(y_test, y_prob_lr, ax=ax, color=CLR_LR, name=f'Logistic Regression (F1={lr_m["F1-Score"]:.4f})')

baseline = y_test.sum() / len(y_test)
ax.axhline(baseline, color='grey', lw=1, linestyle=':', label=f'Baseline ({baseline:.3f})')
ax.set_title('Higher curve = better precision at any recall level')
ax.legend(loc='lower left', fontsize=10)
ax.set_xlim(0, 1); ax.set_ylim(0, 1.05)

plt.tight_layout()
save(fig, '12_precision_recall_curves.png')

# ─────────────────────────────────────────────────────────────────────────────
# PLOT 13 — Grouped Bar Chart (All Metrics)
# ─────────────────────────────────────────────────────────────────────────────
print('[PLOT 13] Grouped bar chart all metrics ...')

metrics_show = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
lr_vals = [lr_m[m] for m in metrics_show]
rf_vals = [rf_m[m] for m in metrics_show]

x     = np.arange(len(metrics_show))
width = 0.34

fig, ax = plt.subplots(figsize=(13, 6.5))
fig.suptitle('Logistic Regression vs Random Forest — All Metrics', fontsize=15, fontweight='bold', color=CLR_DARK)

b1 = ax.bar(x - width/2, lr_vals, width, label='Logistic Regression', color=CLR_LR, edgecolor='white', alpha=0.9)
b2 = ax.bar(x + width/2, rf_vals, width, label='Random Forest',        color=CLR_RF, edgecolor='white', alpha=0.9)

for bar in list(b1) + list(b2):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.006,
            f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

ax.set_xticks(x); ax.set_xticklabels(metrics_show, fontsize=12)
ax.set_ylim(0.50, 1.10); ax.set_ylabel('Score')
ax.axhline(0.90, color='#F39C12', lw=1.2, linestyle=':', alpha=0.8, label='0.90 reference')
ax.axhline(0.95, color='#E74C3C', lw=1.2, linestyle=':', alpha=0.8, label='0.95 reference')
ax.legend(fontsize=11)

# Improvement annotations
for i, m in enumerate(metrics_show):
    diff = rf_m[m] - lr_m[m]
    ax.annotate(f'+{diff:.3f}', xy=(i + width/2, rf_m[m] + 0.025),
                ha='center', fontsize=8, color=CLR_RF, fontweight='bold')

plt.tight_layout()
save(fig, '13_metrics_comparison_bar.png')

# ─────────────────────────────────────────────────────────────────────────────
# PLOT 14 — Overlapping ROC Comparison
# ─────────────────────────────────────────────────────────────────────────────
print('[PLOT 14] Overlapping ROC comparison ...')

fig, ax = plt.subplots(figsize=(8.5, 7.5))
fig.suptitle('ROC Curve Comparison — LR vs Random Forest', fontsize=14, fontweight='bold', color=CLR_DARK)

RocCurveDisplay.from_predictions(y_test, y_prob_lr, ax=ax, color=CLR_LR, name=f'Logistic Regression  AUC={lr_m["ROC-AUC"]:.4f}')
RocCurveDisplay.from_predictions(y_test, y_prob_rf, ax=ax, color=CLR_RF, name=f'Random Forest        AUC={rf_m["ROC-AUC"]:.4f}')
ax.plot([0,1],[0,1],'k--',lw=1.5,label='Random Classifier     AUC=0.5000')

ax.fill_between(ax.lines[0].get_xdata(), ax.lines[0].get_ydata(), alpha=0.07, color=CLR_LR)
ax.fill_between(ax.lines[1].get_xdata(), ax.lines[1].get_ydata(), alpha=0.07, color=CLR_RF)

ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.legend(loc='lower right', fontsize=10, framealpha=0.9)

# Annotate AUC gap
auc_gap = rf_m['ROC-AUC'] - lr_m['ROC-AUC']
ax.text(0.60, 0.18, f'AUC gap: +{auc_gap:.4f}\n(RF is {auc_gap/lr_m["ROC-AUC"]*100:.1f}% better)',
        fontsize=10, color=CLR_RF, fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor=CLR_RF, alpha=0.9))

plt.tight_layout()
save(fig, '14_roc_comparison.png')

# ─────────────────────────────────────────────────────────────────────────────
# PLOT 15 — CV F1 Per Fold + Performance Radar Chart
# ─────────────────────────────────────────────────────────────────────────────
print('[PLOT 15] CV F1 per fold + radar chart ...')

# Cross-validation (quick, use cached from training_results.json if available)
cv_f1_lr = cv_f1_rf = None
try:
    with open('training_results.json') as f:
        tr = json.load(f)
    cv_f1_lr = tr['model_1_logistic_regression']['cv_f1']['per_fold']
    cv_f1_rf = tr['model_2_random_forest']['cv_f1']['per_fold']
    print('  (loaded CV scores from training_results.json)')
except Exception:
    pass

if cv_f1_lr is None:
    print('  (running quick CV - may take a minute ...)')
    cv   = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    _, X_tr_tmp, _, y_tr_tmp = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    X_train_tmp = X.loc[~X.index.isin(X_test.index)]
    y_train_tmp = y[X_train_tmp.index]
    res_lr = cross_validate(lr_model, X_train_tmp, y_train_tmp, cv=cv, scoring='f1', n_jobs=-1)
    res_rf = cross_validate(rf_model, X_train_tmp, y_train_tmp, cv=cv, scoring='f1', n_jobs=-1)
    cv_f1_lr = res_lr['test_score'].tolist()
    cv_f1_rf = res_rf['test_score'].tolist()

cv_f1_lr = np.array(cv_f1_lr)
cv_f1_rf = np.array(cv_f1_rf)

fig = plt.figure(figsize=(18, 7))
fig.suptitle('Cross-Validation F1 + Performance Radar', fontsize=15, fontweight='bold', color=CLR_DARK)
gs  = gridspec.GridSpec(1, 2, figure=fig, wspace=0.35)

# ── LEFT: CV line plot ────────────────────────────────────────────────────────
ax_cv = fig.add_subplot(gs[0])
folds = [f'Fold {i+1}' for i in range(5)]

ax_cv.plot(folds, cv_f1_lr, 'o-', color=CLR_LR, lw=2.5, markersize=9, label='Logistic Regression', zorder=5)
ax_cv.plot(folds, cv_f1_rf, 's-', color=CLR_RF, lw=2.5, markersize=9, label='Random Forest', zorder=5)

ax_cv.fill_between(folds, cv_f1_lr - cv_f1_lr.std(), cv_f1_lr + cv_f1_lr.std(), alpha=0.12, color=CLR_LR)
ax_cv.fill_between(folds, cv_f1_rf - cv_f1_rf.std(), cv_f1_rf + cv_f1_rf.std(), alpha=0.12, color=CLR_RF)

ax_cv.axhline(cv_f1_lr.mean(), color=CLR_LR, lw=1.2, linestyle='--', alpha=0.7,
              label=f'LR mean = {cv_f1_lr.mean():.4f}')
ax_cv.axhline(cv_f1_rf.mean(), color=CLR_RF, lw=1.2, linestyle='--', alpha=0.7,
              label=f'RF mean = {cv_f1_rf.mean():.4f}')

for i, (v_lr, v_rf) in enumerate(zip(cv_f1_lr, cv_f1_rf)):
    ax_cv.annotate(f'{v_lr:.4f}', (folds[i], v_lr), textcoords='offset points',
                   xytext=(-22, 8), fontsize=8, color=CLR_LR, fontweight='bold')
    ax_cv.annotate(f'{v_rf:.4f}', (folds[i], v_rf), textcoords='offset points',
                   xytext=(-22, -14), fontsize=8, color=CLR_RF, fontweight='bold')

ax_cv.set_ylim(0.78, 1.01); ax_cv.set_ylabel('F1 Score')
ax_cv.set_title('5-Fold Cross-Validation F1 Score')
ax_cv.legend(fontsize=9, loc='lower right')

# ── RIGHT: Radar chart ────────────────────────────────────────────────────────
ax_rad = fig.add_subplot(gs[1], polar=True)

radar_metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
lr_r = [lr_m[m] for m in radar_metrics]
rf_r = [rf_m[m] for m in radar_metrics]
N    = len(radar_metrics)
angles = [n / float(N) * 2 * math.pi for n in range(N)]
angles += angles[:1]
lr_r   += lr_r[:1]
rf_r   += rf_r[:1]

ax_rad.plot(angles, lr_r, 'o-', lw=2, color=CLR_LR, label='Logistic Regression')
ax_rad.fill(angles, lr_r, alpha=0.12, color=CLR_LR)
ax_rad.plot(angles, rf_r, 's-', lw=2, color=CLR_RF, label='Random Forest')
ax_rad.fill(angles, rf_r, alpha=0.12, color=CLR_RF)

ax_rad.set_xticks(angles[:-1])
ax_rad.set_xticklabels(radar_metrics, fontsize=10, fontweight='bold')
ax_rad.set_ylim(0.80, 1.01)
ax_rad.set_yticks([0.82, 0.87, 0.92, 0.97])
ax_rad.set_yticklabels(['0.82', '0.87', '0.92', '0.97'], fontsize=8)
ax_rad.set_title('Performance Radar', fontweight='bold', pad=18)
ax_rad.legend(loc='upper right', bbox_to_anchor=(1.38, 1.18), fontsize=9)

save(fig, '15_cv_f1_and_radar.png')

# ─────────────────────────────────────────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
print('\n' + '=' * 68)
print('  ALL PLOTS GENERATED SUCCESSFULLY')
print('=' * 68)

plot_files = sorted(os.listdir(PLOT_DIR))
total_size = sum(os.path.getsize(os.path.join(PLOT_DIR, f)) for f in plot_files) / 1024 / 1024

print(f'\n  Output directory : {os.path.abspath(PLOT_DIR)}')
print(f'  Total plots      : {len(plot_files)}')
print(f'  Total size       : {total_size:.1f} MB')
print()
print(f'  {"File":<40}  {"Size (KB)":>10}')
print(f'  {"-"*52}')
for f in plot_files:
    sz = os.path.getsize(os.path.join(PLOT_DIR, f)) / 1024
    print(f'  {f:<40}  {sz:>10.1f}')

print('=' * 68)
