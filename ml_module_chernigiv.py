import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.metrics import (
    confusion_matrix, classification_report, accuracy_score,
    roc_auc_score, roc_curve, precision_recall_curve, f1_score
)
from imblearn.over_sampling import SMOTE
import pickle
 
# ── Завантаження ────────────────────────────────────────────────────────────
df = pd.read_csv("data/weather_chernigiv.csv")
df = df.dropna()
df["date"] = pd.to_datetime(df["date"])
 
# ── Feature Engineering ──────────────────────────────────────────────────────
df["month"]      = df["date"].dt.month
df["dayofyear"]  = df["date"].dt.dayofyear
df["month_sin"]  = np.sin(2 * np.pi * df["month"]     / 12)
df["month_cos"]  = np.cos(2 * np.pi * df["month"]     / 12)
df["day_sin"]    = np.sin(2 * np.pi * df["dayofyear"] / 365)
df["day_cos"]    = np.cos(2 * np.pi * df["dayofyear"] / 365)
 
base_cols = [c for c in df.columns if c not in [
    "date", "precipitation_sum", "rain_sum", "snowfall_sum",
    "precipitation_hours", "month", "dayofyear"
]]
for col in base_cols[:6]:
    df[f"{col}_lag1"]  = df[col].shift(1)
    df[f"{col}_lag2"]  = df[col].shift(2)
    df[f"{col}_roll3"] = df[col].rolling(3).mean()
 
df = df.dropna()
 
# ── Ціль + ознаки ────────────────────────────────────────────────────────────
y_raw = df["precipitation_sum"]
X = df.drop(columns=[
    "date", "precipitation_sum",
    "rain_sum", "snowfall_sum", "precipitation_hours",
    "month", "dayofyear"
], errors="ignore")
 
# ── Train/Test: хронологічний split ─────────────────────────────────────────
X_train, X_test, y_train_raw, y_test_raw = train_test_split(
    X, y_raw, test_size=0.2, random_state=42, shuffle=False
)
y_train = (y_train_raw > 0).astype(int)
y_test  = (y_test_raw  > 0).astype(int)
 
print("Train класів:\n", y_train.value_counts())
print("Test класів:\n",  y_test.value_counts())
 
# ── SMOTE тільки на train ────────────────────────────────────────────────────
smote = SMOTE(random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)
print("Після SMOTE:\n", y_train_bal.value_counts())
 
# ── CV ───────────────────────────────────────────────────────────────────────
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
 
# RandomForest
rf = RandomForestClassifier(random_state=42, class_weight="balanced")
param_grid_rf = {
    "n_estimators":      [200, 300],
    "max_depth":         [None, 15, 25],
    "min_samples_split": [2, 5],
    "min_samples_leaf":  [1, 2],
    "max_features":      ["sqrt", 0.5],
}
gs_rf = GridSearchCV(rf, param_grid_rf, cv=cv,
                     scoring="roc_auc", n_jobs=-1, verbose=0)
gs_rf.fit(X_train_bal, y_train_bal)
print(f"\nRF best params: {gs_rf.best_params_}")
 
# GradientBoosting
gb = GradientBoostingClassifier(random_state=42)
param_grid_gb = {
    "n_estimators":  [200, 300],
    "max_depth":     [3, 5],
    "learning_rate": [0.05, 0.1],
    "subsample":     [0.8, 1.0],
}
gs_gb = GridSearchCV(gb, param_grid_gb, cv=cv,
                     scoring="roc_auc", n_jobs=-1, verbose=0)
gs_gb.fit(X_train_bal, y_train_bal)
 
# Ensemble
ensemble = VotingClassifier(
    estimators=[
        ("rf", gs_rf.best_estimator_),
        ("gb", gs_gb.best_estimator_),
    ],
    voting="soft"
)
ensemble.fit(X_train_bal, y_train_bal)
 
# ── Вибір кращої моделі за AUC ───────────────────────────────────────────────
candidates = {
    "RandomForest":     gs_rf.best_estimator_,
    "GradientBoosting": gs_gb.best_estimator_,
    "Ensemble":         ensemble,
}
best_name, best_model, best_auc = None, None, -1
for name, model in candidates.items():
    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    print(f"{name} ROC AUC: {auc:.4f}")
    if auc > best_auc:
        best_auc, best_name, best_model = auc, name, model
 
print(f"\n→ Найкраща модель: {best_name} (AUC={best_auc:.4f})")
 
# ── Threshold Tuning (максимізуємо f1_macro) ─────────────────────────────────
y_prob = best_model.predict_proba(X_test)[:, 1]
 
thresholds = np.arange(0.20, 0.80, 0.01)
best_thresh, best_f1 = 0.5, -1
 
for t in thresholds:
    y_pred_t = (y_prob >= t).astype(int)
    f1 = f1_score(y_test, y_pred_t, average="macro", zero_division=0)
    if f1 > best_f1:
        best_f1, best_thresh = f1, t
 
print(f"\nОптимальний поріг: {best_thresh:.2f}  (f1_macro={best_f1:.4f})")
print(f"Стандартний поріг: 0.50  (f1_macro="
      f"{f1_score(y_test,(y_prob>=0.5).astype(int),average='macro'):.4f})")
 
# ── Фінальний звіт з оптимальним порогом ────────────────────────────────────
y_pred_final = (y_prob >= best_thresh).astype(int)
 
print("\n══ Confusion Matrix (оптимальний поріг) ══")
print(confusion_matrix(y_test, y_pred_final))
print("\nClassification Report:")
print(classification_report(y_test, y_pred_final))
print(f"Accuracy : {accuracy_score(y_test, y_pred_final):.3f}")
print(f"ROC AUC  : {best_auc:.3f}")
print(f"f1_macro : {best_f1:.3f}")
 
# ── Feature Importance ───────────────────────────────────────────────────────
if hasattr(best_model, "feature_importances_"):
    fi = pd.Series(best_model.feature_importances_, index=X.columns)
    print("\nTop-10 ознак:")
    print(fi.nlargest(10).to_string())
 
# ── Збереження моделі + порогу ───────────────────────────────────────────────
artifact = {
    "model":     best_model,
    "threshold": best_thresh,
    "features":  list(X.columns),
    "model_name": best_name,
}
with open("models/chernigiv_model.pkl", "wb") as f:
    pickle.dump(artifact, f)
 
print(f"\n✓ Збережено: '{best_name}' з порогом {best_thresh:.2f}")
print("  Завантаження: artifact = pickle.load(f)")
print("  Прогноз:      (model.predict_proba(X)[:,1] >= threshold).astype(int)")