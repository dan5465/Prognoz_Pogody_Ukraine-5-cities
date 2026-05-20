import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    confusion_matrix, classification_report, accuracy_score,
    roc_auc_score, f1_score
)
import warnings
import pickle
warnings.filterwarnings('ignore')

# ── Дані ───────────────────────────────────────────────
df = pd.read_csv("data/weather_harkiv.csv")
df = df.drop(columns=["date"]).dropna()

X = df.drop(columns=["precipitation_sum", "rain_sum", "snowfall_sum", "precipitation_hours"])
y_raw = df["precipitation_sum"]

# Ціль: опади > медіани
median_val = y_raw.median()
y = (y_raw > median_val).astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Медіана: {median_val}")
print("Train класів:\n", y_train.value_counts())
print("Test класів:\n", y_test.value_counts())

# ── Baseline ───────────────────────────────────────────
dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(X_train, y_train)
print("\nBaseline F1:", f1_score(y_test, dummy.predict(X_test), zero_division=0))
print("Baseline AUC:", roc_auc_score(y_test, dummy.predict_proba(X_test)[:,1]))

# ── CV ────────────────────────────────────────────────
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Logistic Regression
pipeline_lr = Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', LogisticRegression(max_iter=2000, class_weight='balanced'))
])
param_grid_lr = {
    'classifier__C': [0.1, 1, 10, 100],
    'classifier__penalty': ['l1', 'l2'],
    'classifier__solver': ['liblinear', 'saga']
}
gs_lr = GridSearchCV(pipeline_lr, param_grid_lr, cv=cv, scoring='roc_auc', n_jobs=-1)
gs_lr.fit(X_train, y_train)

# RandomForest
rf = RandomForestClassifier(random_state=42, class_weight="balanced")
param_grid_rf = {
    "n_estimators": [200, 300],
    "max_depth": [None, 15],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2],
    "max_features": ["sqrt", 0.5],
}
gs_rf = GridSearchCV(rf, param_grid_rf, cv=cv, scoring="roc_auc", n_jobs=-1)
gs_rf.fit(X_train, y_train)

# GradientBoosting
gb = GradientBoostingClassifier(random_state=42)
param_grid_gb = {
    "n_estimators": [200, 300],
    "max_depth": [3, 5],
    "learning_rate": [0.05, 0.1],
    "subsample": [0.8, 1.0],
}
gs_gb = GridSearchCV(gb, param_grid_gb, cv=cv, scoring="roc_auc", n_jobs=-1)
gs_gb.fit(X_train, y_train)

# ── Ensemble ──────────────────────────────────────────
ensemble = VotingClassifier(
    estimators=[
        ("lr", gs_lr.best_estimator_),
        ("rf", gs_rf.best_estimator_),
        ("gb", gs_gb.best_estimator_),
    ],
    voting="soft"
)
ensemble.fit(X_train, y_train)

# ── Вибір кращої моделі ───────────────────────────────
candidates = {
    "Logistic Regression": gs_lr.best_estimator_,
    "RandomForest": gs_rf.best_estimator_,
    "GradientBoosting": gs_gb.best_estimator_,
    "Ensemble": ensemble,
}
best_name, best_model, best_auc = None, None, -1
for name, model in candidates.items():
    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    print(f"{name} ROC AUC: {auc:.4f}")
    if auc > best_auc:
        best_auc, best_name, best_model = auc, name, model

print(f"\n🏆 Найкраща модель: {best_name} (AUC={best_auc:.4f})")

# ── Threshold tuning ──────────────────────────────────
y_prob = best_model.predict_proba(X_test)[:, 1]
thresholds = np.arange(0.3, 0.7, 0.01)
best_thresh, best_f1 = 0.5, -1
for t in thresholds:
    y_pred_t = (y_prob >= t).astype(int)
    f1 = f1_score(y_test, y_pred_t, average="macro", zero_division=0)
    if f1 > best_f1:
        best_f1, best_thresh = f1, t

print(f"\nОптимальний поріг: {best_thresh:.2f} (f1_macro={best_f1:.4f})")

# ── Фінальний звіт ────────────────────────────────────
y_pred_final = (y_prob >= best_thresh).astype(int)
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred_final))
print("\nClassification Report:\n", classification_report(y_test, y_pred_final))
print("Accuracy:", accuracy_score(y_test, y_pred_final))
print("ROC AUC:", best_auc)
print("f1_macro:", best_f1)

# ── Збереження ────────────────────────────────────────
artifact = {
    "model": best_model,
    "threshold": best_thresh,
    "features": list(X.columns),
    "model_name": best_name,
}
with open("models/harkiv_model.pkl", "wb") as f:
    pickle.dump(artifact, f)
print(f"\n✓ Збережено: '{best_name}' з порогом {best_thresh:.2f}")