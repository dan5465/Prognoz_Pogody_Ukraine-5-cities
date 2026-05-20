import numpy as np
import pandas as pd

from matplotlib import pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, f1_score, balanced_accuracy_score, precision_score, recall_score
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
import warnings
import pickle
warnings.filterwarnings('ignore')

df = pd.read_csv("data/weather_lviv.csv")

df.info()
df.head()

df = df.drop(columns=["date"])
df = df.dropna()

X = df.drop(columns=["precipitation_sum", "rain_sum", "snowfall_sum", "precipitation_hours"])
y_raw = df["precipitation_sum"]

stratify_labels = (y_raw > 0).astype(int)

X_train, X_test, y_train_raw, y_test_raw = train_test_split(
    X, y_raw, test_size=0.2, random_state=42, stratify=stratify_labels
)

median_val = y_train_raw.median()

y_train = (y_train_raw > median_val).astype(int)
y_test  = (y_test_raw  > median_val).astype(int)

print(f"Медіана (train): {median_val}")
print(f"Розподіл класів (train):\n{y_train.value_counts()}")
print(f"Розподіл класів (test):\n{y_test.value_counts()}")

# --- Baseline ---
dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(X_train, y_train)
dummy_f1  = f1_score(y_test, dummy.predict(X_test), zero_division=0)
dummy_auc = roc_auc_score(y_test, dummy.predict_proba(X_test)[:, 1])
print(f"\nBaseline (most_frequent): F1={dummy_f1:.3f}, ROC-AUC={dummy_auc:.3f}")
print("Кожна навчена модель має бути краще за ці цифри.\n")

# --- Пайплайни ---
# LR: додано saga для підтримки L1/L2 на більших датасетах
pipeline_lr = Pipeline(steps=[
    ('scaler', StandardScaler()),
    ('classifier', LogisticRegression(max_iter=2000, class_weight='balanced'))
])
param_grid_lr = {
    'classifier__C': [0.01, 0.1, 1, 10, 100],
    'classifier__penalty': ['l1', 'l2'],
    'classifier__solver': ['liblinear', 'saga']
}

pipeline_dt = Pipeline(steps=[
    ('classifier', DecisionTreeClassifier(random_state=42, class_weight='balanced'))
])
param_grid_dt = {
    'classifier__max_depth': [3, 5, 7, None],
    'classifier__min_samples_leaf': [5, 10, 20]
}

pipeline_rf = Pipeline(steps=[
    ('classifier', RandomForestClassifier(random_state=42, n_jobs=-1, class_weight='balanced'))
])
param_grid_rf = {
    'classifier__n_estimators': [100, 200],
    'classifier__max_depth': [5, 10, None]
}

# GBM: scaler прибрано — дерева не потребують масштабування
pipeline_gb = Pipeline(steps=[
    ('classifier', GradientBoostingClassifier(random_state=42))
])
param_grid_gb = {
    'classifier__n_estimators': [100, 200],
    'classifier__max_depth': [3, 5],
    'classifier__learning_rate': [0.05, 0.1]
}

models = {
    'Logistic Regression': (pipeline_lr, param_grid_lr),
    'Decision Tree':       (pipeline_dt, param_grid_dt),
    'Random Forest':       (pipeline_rf, param_grid_rf),
    'Gradient Boosting':   (pipeline_gb, param_grid_gb),
}

# --- Навчання з мульти-метриками ---
results = {}

for name, (pipeline, param_grid) in models.items():
    print(f"Навчаємо: {name}...")
    grid_search = GridSearchCV(
        pipeline, param_grid,
        cv=5,
        scoring={'f1': 'f1', 'roc_auc': 'roc_auc'},
        refit='f1',   # фінальна модель вибирається по f1
        n_jobs=-1
    )
    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    prediction = best_model.predict(X_test)
    y_prob     = best_model.predict_proba(X_test)[:, 1]

    # CV ROC-AUC для найкращих параметрів
    best_idx      = grid_search.best_index_
    cv_roc_auc    = grid_search.cv_results_['mean_test_roc_auc'][best_idx]

    results[name] = {
        'cv_f1':      grid_search.best_score_,
        'cv_roc_auc': cv_roc_auc,
        'test_f1':    f1_score(y_test, prediction),
        'roc_auc':    roc_auc_score(y_test, y_prob),
        'bal_acc':    balanced_accuracy_score(y_test, prediction),
        'precision':  precision_score(y_test, prediction, zero_division=0),
        'recall':     recall_score(y_test, prediction, zero_division=0),
        'model':      best_model,
        'y_pred':     prediction,
        'y_prob':     y_prob,
        'params':     grid_search.best_params_,
    }

# --- Порівняння ---
print(f"\n{'='*90}")
print(f"{'Модель':<22} {'CV F1':>7} {'CV AUC':>7} {'Test F1':>8} {'AUC':>7} {'Prec':>7} {'Rec':>7} {'Δ':>7} {'OK?':>5}")
print(f"{'-'*90}")

for name, m in results.items():
    delta = m['cv_f1'] - m['test_f1']
    ok = "✓" if (m['test_f1'] > dummy_f1 and abs(delta) < 0.07) else "⚠"
    print(f"{name:<22} {m['cv_f1']:>7.4f} {m['cv_roc_auc']:>7.4f} {m['test_f1']:>8.4f} "
          f"{m['roc_auc']:>7.4f} {m['precision']:>7.4f} {m['recall']:>7.4f} "
          f"{delta:>+7.4f} {ok:>5}")

print(f"\n{'Baseline (dummy)':<22} {'—':>7} {'—':>7} {dummy_f1:>8.4f} {dummy_auc:>7.4f}")
print(f"{'='*90}")

# --- Фінальна модель ---
best_name   = max(results, key=lambda k: results[k]['test_f1'])
best_result = results[best_name]

print(f"\n🏆 Фінальна модель: {best_name}")
print(f"   Найкращі параметри: {best_result['params']}")
print(f"   CV F1:       {best_result['cv_f1']:.4f}")
print(f"   CV ROC-AUC:  {best_result['cv_roc_auc']:.4f}")
print(f"   Test F1:     {best_result['test_f1']:.4f}")
print(f"   ROC-AUC:     {best_result['roc_auc']:.4f}")
print(f"   Precision:   {best_result['precision']:.4f}")
print(f"   Recall:      {best_result['recall']:.4f}")
print(f"   Bal.Acc:     {best_result['bal_acc']:.4f}")

with open("models/lviv_model.pkl", "wb") as f:
    pickle.dump(best_result['model'], f)
print(f"\nМодель збережена: models/lviv_model.pkl")

print(f"\nClassification Report — {best_name}:")
print(classification_report(y_test, best_result['y_pred'],
                             target_names=["немає опадів", "є опади"]))

# --- Важливість ознак ---
clf = best_result['model'].named_steps['classifier']

if hasattr(clf, 'feature_importances_'):
    feature_importance = pd.DataFrame({
        'features':   X_train.columns,
        'importance': clf.feature_importances_
    }).sort_values(by='importance', ascending=False)
elif hasattr(clf, 'coef_'):
    feature_importance = pd.DataFrame({
        'features':   X_train.columns,
        'importance': clf.coef_[0]
    }).sort_values(by='importance', key=abs, ascending=False)

print(f"\nВажливість ознак:\n{feature_importance}")

# --- Precision–Recall vs Threshold ---
y_prob = best_model.predict_proba(X_test)[:, 1]
thresholds = np.linspace(0, 1, 50)
precisions, recalls = [], []

for t in thresholds:
    y_pred_thr = (y_prob >= t).astype(int)
    precisions.append(precision_score(y_test, y_pred_thr, zero_division=0))
    recalls.append(recall_score(y_test, y_pred_thr, zero_division=0))

plt.figure(figsize=(10,6))
plt.plot(thresholds, precisions, label="Precision", color="blue")
plt.plot(thresholds, recalls, label="Recall", color="red")
plt.axvline(x=0.5, color="gray", linestyle="--", label="Default 0.5")
plt.axvline(x=0.3, color="green", linestyle="--", label="Custom 0.3")
plt.xlabel("Threshold")
plt.ylabel("Score")
plt.title("Precision–Recall vs Threshold (Львів)")
plt.legend()
plt.grid(True)
plt.show()
