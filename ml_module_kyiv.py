import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from imblearn.over_sampling import SMOTE
import pickle

# --- Завантаження даних ---
df = pd.read_csv("data/weather_kyiv.csv")
df = df.dropna()

# --- Цільова змінна: опади
y_raw = df["precipitation_sum"]

# --- Ознаки (без leakage)
X = df.drop(columns=[
    "date",
    "precipitation_sum",   # ціль
    "rain_sum",            # leakage
    "snowfall_sum",        # leakage
    "precipitation_hours"  # leakage
], errors="ignore")

# --- Train/Test split ---
X_train, X_test, y_train_raw, y_test_raw = train_test_split(
    X, y_raw, test_size=0.2, random_state=42
)

# --- Бінаризація цілі ---
y_train = (y_train_raw > 0).astype(int)
y_test = (y_test_raw > 0).astype(int)

print("Train класів:\n", y_train.value_counts())
print("Test класів:\n", y_test.value_counts())

# --- Балансування класів через SMOTE ---
smote = SMOTE(random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)

print("Після SMOTE:\n", y_train_bal.value_counts())

# --- RandomForest з class_weight="balanced" ---
rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    random_state=42,
    class_weight="balanced"
)

param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [None, 10, 20],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2]
}

grid_search_rf = GridSearchCV(rf, param_grid, cv=5, scoring="f1", n_jobs=-1)
grid_search_rf.fit(X_train_bal, y_train_bal)

best_model = grid_search_rf.best_estimator_

with open("models/kyiv_model.pkl", "wb") as f:
    pickle.dump(best_model, f)

# --- Прогноз на тесті ---
y_pred = best_model.predict(X_test)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.3f}")