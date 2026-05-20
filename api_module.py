import openmeteo_requests
import time
import pandas as pd
import requests_cache
from retry_requests import retry

# Setup the Open-Meteo API client with cache and retry on error
cache_session = requests_cache.CachedSession('.cache', expire_after=-1)
retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
openmeteo = openmeteo_requests.Client(session=retry_session)

CITIES = {
    "Київ": (50.4547, 30.5238),
    "Харків": (49.9818, 36.2548),
    "Одеса": (46.4857, 30.7438),
    "Чернігів": (51.5054, 31.2866),
    "Львів": (49.8383, 24.0232)
}

def get_weather_data(city, start_date, end_date):
    latitude, longitude = CITIES[city]
    url = "https://archive-api.open-meteo.com/v1/archive"

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "daily": [
            "temperature_2m_mean", "temperature_2m_max", "temperature_2m_min",
            "rain_sum", "precipitation_sum", "snowfall_sum", "precipitation_hours",
            "sunrise", "sunset", "daylight_duration", "sunshine_duration",
            "apparent_temperature_mean", "apparent_temperature_max", "apparent_temperature_min",
            "wind_speed_10m_max", "wind_gusts_10m_max", "wind_direction_10m_dominant",
            "shortwave_radiation_sum", "et0_fao_evapotranspiration"
        ],
        "timezone": "Europe/London",
    }
    responses = openmeteo.weather_api(url, params=params)
    response = responses[0]
    daily = response.Daily()

    data = {"date": pd.date_range(
        start=pd.to_datetime(daily.Time(), unit="s"),
        end=pd.to_datetime(daily.TimeEnd(), unit="s"),
        freq=pd.Timedelta(seconds=daily.Interval()),
        inclusive="left"
    )}

    variables = [
        "temperature_2m_mean", "temperature_2m_max", "temperature_2m_min",
        "rain_sum", "precipitation_sum", "snowfall_sum", "precipitation_hours",
        "sunrise", "sunset", "daylight_duration", "sunshine_duration",
        "apparent_temperature_mean", "apparent_temperature_max", "apparent_temperature_min",
        "wind_speed_10m_max", "wind_gusts_10m_max", "wind_direction_10m_dominant",
        "shortwave_radiation_sum", "et0_fao_evapotranspiration"
    ]

    for i, var in enumerate(variables):
        if var in ["sunrise", "sunset"]:
            data[var] = daily.Variables(i).ValuesInt64AsNumpy()
        else:
            data[var] = daily.Variables(i).ValuesAsNumpy()

    return pd.DataFrame(data)

def get_forecast_data(city: str, start_date: str, end_date: str):
    lat, lon = CITIES[city]
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "daily": [
        "temperature_2m_max", "temperature_2m_min",
        "apparent_temperature_max", "apparent_temperature_min",
        "sunrise", "sunset", "daylight_duration", "sunshine_duration",  # ← виправлено порядок
        "uv_index_max", "uv_index_clear_sky_max",
        "showers_sum", "snowfall_sum", "precipitation_sum",
        "precipitation_probability_max", "precipitation_hours",
        "wind_speed_10m_max", "wind_gusts_10m_max",
        "wind_direction_10m_dominant", "shortwave_radiation_sum",
        "et0_fao_evapotranspiration"
    ],
        "timezone": "Europe/Kyiv"
    }
    responses = openmeteo_requests.Client().weather_api(url, params=params)
    daily = responses[0].Daily()

    data = {"date": pd.date_range(
        start=pd.to_datetime(daily.Time(), unit="s"),
        end=pd.to_datetime(daily.TimeEnd(), unit="s"),
        freq=pd.Timedelta(seconds=daily.Interval()),
        inclusive="left"
    )}

    variables = [
    "temperature_2m_max", "temperature_2m_min",
    "apparent_temperature_max", "apparent_temperature_min",
    "sunrise", "sunset", "daylight_duration", "sunshine_duration",  # ← той самий порядок
    "uv_index_max", "uv_index_clear_sky_max",
    "showers_sum", "snowfall_sum", "precipitation_sum",
    "precipitation_probability_max", "precipitation_hours",
    "wind_speed_10m_max", "wind_gusts_10m_max",
    "wind_direction_10m_dominant", "shortwave_radiation_sum",
    "et0_fao_evapotranspiration"
]

    for i, var in enumerate(variables):
        if var in ["sunrise", "sunset"]:
            data[var] = daily.Variables(i).ValuesInt64AsNumpy()
        else:
            data[var] = daily.Variables(i).ValuesAsNumpy()

    df = pd.DataFrame(data)

    # Уніфікація ознак під Historical API
    df["temperature_2m_mean"] = (df["temperature_2m_max"] + df["temperature_2m_min"]) / 2
    df["apparent_temperature_mean"] = (df["apparent_temperature_max"] + df["apparent_temperature_min"]) / 2
    df["rain_sum"] = df["showers_sum"]

    return df

# Київ
df_kyiv = get_weather_data("Київ", "2023-01-01", "2025-12-31")
df_kyiv.to_csv("data/weather_kyiv.csv", index=False)
time.sleep(60)
# Харків
df_harkiv = get_weather_data("Харків", "2023-01-01", "2025-12-31")
df_harkiv.to_csv("data/weather_harkiv.csv", index=False)
time.sleep(60)
# Одеса
df_odessa = get_weather_data("Одеса", "2023-01-01", "2025-12-31")
df_odessa.to_csv("data/weather_odessa.csv", index=False)
time.sleep(60)
# Чернігів
df_chernigiv = get_weather_data("Чернігів", "2023-01-01", "2025-12-31")
df_chernigiv.to_csv("data/weather_chernigiv.csv", index=False)
time.sleep(60)
# Львів
df_lviv = get_weather_data("Львів", "2023-01-01", "2025-12-31")
df_lviv.to_csv("data/weather_lviv.csv", index=False)