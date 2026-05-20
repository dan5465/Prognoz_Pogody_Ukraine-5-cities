import numpy as np
import pandas as pd

from matplotlib import pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.metrics import classification_report, roc_auc_score, recall_score, precision_score, f1_score, balanced_accuracy_score
from sklearn.calibration import CalibratedClassifierCV
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
import xgboost as xgb
import lightgbm as lgb
from sklearn.ensemble import StackingClassifier
import warnings
import pickle
warnings.filterwarnings('ignore')

# --- Дані ---
df = pd.read_csv("data/weather_odessa.csv")
df = df.drop(columns=["date"]).dropna()

# --- Важливі ознаки ---
important_features = [
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "apparent_temperature_mean",
    "apparent_temperature_max",
    "apparent_temperature_min",
    "daylight_duration",
    "sunshine_duration",
    "wind_speed_10m_max",
    "wind_gusts_10m_max",
    "shortwave_radiation_sum",
    "et0_fao_evapotranspiration"
]

X = df[important_features]
y_raw = df["precipitation_sum"]

# --- Ціль: є опади (>0 мм) ---
y = (y_raw > 0).astype(int)

# --- Train/Test split ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Розподіл класів (train):\n{y_train.value_counts()}")
print(f"Розподіл класів (test):\n{y_test.value_counts()}")

# --- Балансування: undersampling + SMOTE ---
rus = RandomUnderSampler(random_state=42)
X_train_under, y_train_under = rus.fit_resample(X_train, y_train)

smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train_under, y_train_under)

# --- Baseline ---
dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(X_train_res, y_train_res)
dummy_balacc = balanced_accuracy_score(y_test, dummy.predict(X_test))
print(f"\nBaseline (most_frequent): Balanced Accuracy={dummy_balacc:.3f}")

# --- Моделі ---
pipeline_lr = Pipeline(steps=[
    ('scaler', StandardScaler()),
    ('classifier', LogisticRegression(max_iter=2000, class_weight='balanced'))
])
param_grid_lr = {
    'classifier__C': [0.1, 1, 10],
    'classifier__penalty': ['l1', 'l2'],
    'classifier__solver': ['liblinear', 'saga']
}

pipeline_xgb = Pipeline(steps=[
    ('classifier', xgb.XGBClassifier(
        random_state=42, use_label_encoder=False, eval_metric='logloss',
        subsample=0.8, colsample_bytree=0.8
    ))
])
param_grid_xgb = {
    'classifier__n_estimators': [300, 500],
    'classifier__max_depth': [3, 5],
    'classifier__learning_rate': [0.02, 0.03],
    'classifier__scale_pos_weight': [1, 2, 5]
}

pipeline_lgb = Pipeline(steps=[
    ('classifier', lgb.LGBMClassifier(random_state=42))
])
param_grid_lgb = {
    'classifier__n_estimators': [300, 500],
    'classifier__max_depth': [3, 5, -1],
    'classifier__learning_rate': [0.02, 0.03],
    'classifier__class_weight': ['balanced'],
    'classifier__subsample': [0.8],
    'classifier__colsample_bytree': [0.8]
}

models = {
    'Logistic Regression': (pipeline_lr, param_grid_lr),
    'XGBoost':             (pipeline_xgb, param_grid_xgb),
    'LightGBM':            (pipeline_lgb, param_grid_lgb),
}

# --- Навчання ---
results = {}
for name, (pipeline, param_grid) in models.items():
    print(f"Навчаємо: {name}...")
    grid_search = GridSearchCV(
        pipeline, param_grid,
        cv=5,
        scoring={'bal_acc': 'balanced_accuracy', 'roc_auc': 'roc_auc'},
        refit='bal_acc',
        n_jobs=-1
    )
    grid_search.fit(X_train_res, y_train_res)

    best_model = grid_search.best_estimator_

    calibrated = CalibratedClassifierCV(best_model, cv=5, method='sigmoid')
    calibrated.fit(X_train_res, y_train_res)

    prediction = calibrated.predict(X_test)
    y_prob     = calibrated.predict_proba(X_test)[:, 1]

    best_idx      = grid_search.best_index_
    cv_roc_auc    = grid_search.cv_results_['mean_test_roc_auc'][best_idx]

    results[name] = {
        'cv_balacc': grid_search.best_score_,
        'cv_roc_auc': cv_roc_auc,
        'test_balacc': balanced_accuracy_score(y_test, prediction),
        'roc_auc': roc_auc_score(y_test, y_prob),
        'precision': precision_score(y_test, prediction, zero_division=0),
        'recall': recall_score(y_test, prediction, zero_division=0),
        'f1': f1_score(y_test, prediction),
        'model': calibrated,
        'y_pred': prediction,
        'y_prob': y_prob,
        'params': grid_search.best_params_,
    }

# --- Стекінг Logistic Regression + XGBoost ---
stack = StackingClassifier(
    estimators=[
        ('lr', results['Logistic Regression']['model']),
        ('xgb', results['XGBoost']['model'])
    ],
    final_estimator=LogisticRegression(max_iter=1000)
)
stack.fit(X_train_res, y_train_res)
stack_pred = stack.predict(X_test)
stack_prob = stack.predict_proba(X_test)[:, 1]

results['Stacking'] = {
    'test_balacc': balanced_accuracy_score(y_test, stack_pred),
    'roc_auc': roc_auc_score(y_test, stack_prob),
    'precision': precision_score(y_test, stack_pred, zero_division=0),
    'recall': recall_score(y_test, stack_pred, zero_division=0),
    'f1': f1_score(y_test, stack_pred),
    'model': stack,
    'y_pred': stack_pred,
    'y_prob': stack_prob,
    'params': 'Stacking(LR+XGB)'
}

# --- Фінальна модель ---
best_name   = max(results, key=lambda k: results[k]['test_balacc'])
best_result = results[best_name]
best_model  = best_result['model']

print(f"\n🏆 Фінальна модель: {best_name}")
print(f"   Найкращі параметри: {best_result['params']}")
print(f"   Test Balanced Accuracy: {best_result['test_balacc']:.4f}, ROC-AUC: {best_result['roc_auc']:.4f}")

with open("models/odessa_model.pkl", "wb") as f:
    pickle.dump(best_model, f)

print(f"\nClassification Report — {best_name}:")
print(classification_report(y_test, best_result['y_pred'],
                             target_names=["немає опадів", "є опади"]))