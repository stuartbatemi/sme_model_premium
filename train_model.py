"""
train_model.py  —  Lonet 2.5
===============
 EXPLANATION:
This trains your TWO-STAGE model:

  STAGE 1 (Multiple Linear Regression):
    Input  -> business features (location, capital, sector, workers, etc.)
    Output -> a number: "Expected Monthly Profit (TZS)"

  STAGE 2 (Random Forest + XGBoost classifiers):
    Input  -> the same features PLUS Stage 1's predicted profit
    Output -> a category: "High" / "Medium" / "Low" chance of success

  "Success category" is defined using ROI (Return on Investment):
    ROI = (predicted annual profit / startup capital) x 100
    - High   = top third of ROI values
    - Medium = middle third
    - Low    = bottom third

WHAT'S NEW IN 2.5:
  - Trained on the MERGED dataset (65,251 rows):
    the original 32,251-row government census PLUS 33,000 synthesized
    rows covering machinga, daladala/bajaji/bodaboda, kandoro water
    sellers, masons, driving schools, street vendors, fishermen, and
    other informal/niche activities that were missing before.
  - MainActivityDescription is now ONE canonical bilingual (Swahili +
    English) label per ISIC code, instead of 11,000+ inconsistent
    free-text spellings — so the activity_catalog is sharper and the
    keyword search in run_me.py works much better.

WHAT GETS SAVED (to ./models/):
  - stage1_linear_regression.joblib   (the MLR model)
  - stage2_random_forest.joblib       (RF classifier)
  - stage2_xgboost.joblib             (XGBoost classifier)
  - feature_columns.json              (list & order of feature columns)
  - location_lookup.csv               (per-ward/district census + saturation info)
  - activity_catalog.csv              (list of all business activities + their stats)

Run: python3 train_model.py
"""

import pandas as pd
import numpy as np
import json
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score, classification_report
from xgboost import XGBClassifier

from features import load_data, build_features, get_profit_target, SECTOR_NAMES

OUT_DIR = './models'
import os
os.makedirs(OUT_DIR, exist_ok=True)

# ------------------------------------------------------------------
# 1. Load + engineer features
# ------------------------------------------------------------------
print("Loading data...")
df = load_data()
df = build_features(df)
df['Monthly_Profit_TZS'] = get_profit_target(df)

# Fill ward-level saturation count with district-level if ward unknown
df['Ward_Sector_Count'] = df['Ward_Sector_Count'].fillna(df['District_Sector_Count'])
df['Census_WorkingAge_Pop'] = df['Census_WorkingAge_Pop'].fillna(df['Census_WorkingAge_Pop'].median())
df['Ward_Sector_Count'] = df['Ward_Sector_Count'].fillna(0)

# ------------------------------------------------------------------
# 2. Build the feature matrix (X)
# ------------------------------------------------------------------
#  One-hot encoding turns a category like ISIC_Section='G'
# into a set of 0/1 columns, e.g. "Is_Sector_G = 1, Is_Sector_C = 0, ..."
# Models can only do math with numbers, so this is required.

categorical_cols = ['ISIC_Section', 'District_Name']
numeric_cols = ['Log_Capital', 'NumberTotalWorkers', 'Census_WorkingAge_Pop',
                 'Census_Total', 'Ward_Sector_Count']

X = pd.get_dummies(df[categorical_cols + numeric_cols], columns=categorical_cols)
feature_columns = X.columns.tolist()

y_profit = np.log(df['Monthly_Profit_TZS'].clip(lower=1))  # log scale for stability

# ------------------------------------------------------------------
# 3. STAGE 1: Multiple Linear Regression -> predict log(monthly profit)
# ------------------------------------------------------------------
print("\n--- STAGE 1: Linear Regression ---")
X_train, X_test, y_train, y_test = train_test_split(X, y_profit, test_size=0.2, random_state=42)

stage1 = LinearRegression()
stage1.fit(X_train, y_train)

pred_test = stage1.predict(X_test)
print(f"R^2 score: {r2_score(y_test, pred_test):.3f}")
print(f"MAE (log scale): {mean_absolute_error(y_test, pred_test):.3f}")
print("NOTE: The target is now a SOURCED ESTIMATE (anchored to the 2010 MSME")
print("      national survey + NBS sector capital benchmarks), not pure")
print("      placeholder - but it is still a STATISTICAL ESTIMATE, not real")
print("      observed profit. Replace with TRA/survey data when available.")

# Stage 1 prediction becomes an extra feature for Stage 2
df['Stage1_Predicted_LogProfit'] = stage1.predict(X)
X_stage2 = X.copy()
X_stage2['Stage1_Predicted_LogProfit'] = df['Stage1_Predicted_LogProfit']

# skill_intensity_category is added to STAGE 2 ONLY, not Stage 1 - it
# describes what KIND of business this is (manual craft, trade/commerce,
# technical, etc), which is real, disclosed, curated metadata about the
# activity itself (see build_skills_hobbies.py) - not something that
# should change Stage 1's profit-estimate formula, which has its own
# separate, already-documented methodology.
skill_dummies = pd.get_dummies(df[['skill_intensity_category']], columns=['skill_intensity_category'])
X_stage2 = pd.concat([X_stage2, skill_dummies], axis=1)
stage2_feature_columns = X_stage2.columns.tolist()

# ------------------------------------------------------------------
# 4. Build the Success Category target (High / Medium / Low) from ROI
# ------------------------------------------------------------------
predicted_annual_profit = np.exp(df['Stage1_Predicted_LogProfit']) * 12
roi = predicted_annual_profit / df['Estimated_Startup_Capital_TZS']

# Split into 3 equal-sized groups (terciles)
df['ROI'] = roi
labels = pd.qcut(roi, q=3, labels=['Low', 'Medium', 'High'])
df['Success_Category'] = labels

print("\nSuccess_Category distribution:")
print(df['Success_Category'].value_counts())

# ------------------------------------------------------------------
# 5. STAGE 2: Random Forest + XGBoost classifiers
# ------------------------------------------------------------------
print("\n--- STAGE 2: Random Forest ---")
y_class = df['Success_Category']
X2_train, X2_test, y2_train, y2_test = train_test_split(
    X_stage2, y_class, test_size=0.2, random_state=42, stratify=y_class)

rf = RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)
rf.fit(X2_train, y2_train)
rf_pred = rf.predict(X2_test)
print(f"Accuracy: {accuracy_score(y2_test, rf_pred):.3f}")
print(classification_report(y2_test, rf_pred))

print("\n--- STAGE 2: XGBoost ---")
# XGBoost needs numeric labels, not text
label_map = {'Low': 0, 'Medium': 1, 'High': 2}
inv_label_map = {v: k for k, v in label_map.items()}
y2_train_num = y2_train.map(label_map)
y2_test_num = y2_test.map(label_map)

xgb = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                     random_state=42, eval_metric='mlogloss')
xgb.fit(X2_train, y2_train_num)
xgb_pred = xgb.predict(X2_test)
print(f"Accuracy: {accuracy_score(y2_test_num, xgb_pred):.3f}")
print(classification_report(y2_test_num, xgb_pred, target_names=['Low', 'Medium', 'High']))

# ------------------------------------------------------------------
# 6. Save everything needed for prediction later
# ------------------------------------------------------------------
joblib.dump(stage1, f'{OUT_DIR}/stage1_linear_regression.joblib')
joblib.dump(rf, f'{OUT_DIR}/stage2_random_forest.joblib')
joblib.dump(xgb, f'{OUT_DIR}/stage2_xgboost.joblib')

with open(f'{OUT_DIR}/feature_columns.json', 'w') as f:
    json.dump({'stage1_cols': feature_columns,
                'stage2_cols': X_stage2.columns.tolist(),
                'label_map': label_map}, f, indent=2)

# Location lookup: one row per Ward (or District if ward unknown), with
# census numbers + how many businesses of each sector already exist there
loc_cols = ['Region_Name', 'District_Name', 'Ward_Name', 'Census_WorkingAge_Pop', 'Census_Total']
location_lookup = df[loc_cols].drop_duplicates()
location_lookup.to_csv(f'{OUT_DIR}/location_lookup.csv', index=False)

# Saturation lookup: (District, Ward, ISIC_Section) -> count of existing businesses
saturation_lookup = df.groupby(['District_Name', 'Ward_Name', 'ISIC_Section'], dropna=False) \
                       .size().reset_index(name='Existing_Business_Count')
saturation_lookup.to_csv(f'{OUT_DIR}/saturation_lookup.csv', index=False)

# Activity catalog: every distinct business activity + its sector + typical capital
# Lonet 2.5: MainActivityDescription is now a CANONICAL bilingual label per ISIC
# code (set during the dataset merge step), so this naturally collapses to ~379
# distinct activities instead of 11,000+ inconsistent free-text spellings.
agg_cols = {
    'Typical_Capital_TZS': ('Estimated_Startup_Capital_TZS', 'median'),
    'Count': ('Estimated_Startup_Capital_TZS', 'count'),
}
groupby_cols = ['ISIC_Detailed', 'MainActivityDescription', 'ISIC_Section']
if 'Activity_Swahili' in df.columns and 'Activity_English' in df.columns:
    groupby_cols += ['Activity_Swahili', 'Activity_English']

activity_catalog = df.groupby(groupby_cols).agg(**agg_cols).reset_index()
activity_catalog['Sector_Name'] = activity_catalog['ISIC_Section'].map(SECTOR_NAMES)
activity_catalog.to_csv(f'{OUT_DIR}/activity_catalog.csv', index=False)

print(f"\nAll model artifacts saved to {OUT_DIR}/")
print("Files:", os.listdir(OUT_DIR))
print(f"\nActivity catalog: {len(activity_catalog)} distinct bilingual business activities "
      f"(collapsed from {df['Original_ActivityDescription_RAW'].nunique() if 'Original_ActivityDescription_RAW' in df.columns else 'N/A'} raw free-text variants).")
