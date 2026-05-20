import pickle
import pandas as pd
from api_module import get_weather_data, get_forecast_data
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

def load_model(city: str):
    mapping = {
        "Київ": "kyiv_model.pkl",
        "Харків": "harkiv_model.pkl",
        "Львів": "lviv_model.pkl",
        "Одеса": "odessa_model.pkl",
        "Чернігів": "chernigiv_model.pkl"
    }
    filename = f"models/{mapping[city]}"
    with open(filename, "rb") as f:
        return pickle.load(f)

def predict_precipitation(city: str, start_date: str, end_date: str):
    model = load_model(city)

    today = pd.Timestamp.today().strftime("%Y-%m-%d")
    if start_date > today or end_date > today:
        df = get_forecast_data(city, start_date, end_date)
    else:
        df = get_weather_data(city, start_date, end_date)

    # ознаки = всі крім date та leakage
    X = df.drop(columns=[
        "date",
        "precipitation_sum",   # ціль
        "rain_sum",            # leakage
        "snowfall_sum",        # leakage
        "precipitation_hours"  # leakage
    ], errors="ignore").dropna()

    # узгоджуємо ознаки з тими, що були при fit()
    features = X.reindex(columns=model.feature_names_in_, fill_value=0)
    

   
    y_proba = model.predict_proba(features)[:, 1]

    y_pred = (y_proba >= 0.35).astype(int)

    result = pd.DataFrame({
    "date": df["date"],
    "temperature_2m_mean": df["temperature_2m_mean"],   # назва збігається з інтерфейсом
    "wind_speed_10m_max": df["wind_speed_10m_max"],     # назва збігається з інтерфейсом
    "precipitation_sum": df.get("precipitation_sum", None),
    "predicted_class": y_pred,
    "prob_rain": y_proba,
    "prob_no_rain": 1 - y_proba
})

    # якщо є реальні значення precipitation_sum → показати якість
    if "precipitation_sum" in df.columns and df["precipitation_sum"].notna().any():
        y_true = (df["precipitation_sum"] > 0).astype(int)
        print("\nClassification Report (на вибраному періоді):")
        print(classification_report(y_true, y_pred, zero_division=0))
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_true, y_pred))
        print(f"\nAccuracy: {accuracy_score(y_true, y_pred):.3f}")

    return result

# --- Виклики функції ---
res_hist = predict_precipitation("Київ", "2025-01-01", "2025-03-31")
print("\nРезультати історичного періоду:")
print(res_hist)

res_future = predict_precipitation("Київ", "2026-05-21", "2026-05-27")
print("\nПрогноз на майбутній період:")
print(res_future)





