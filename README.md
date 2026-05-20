# 🌧️ Prognoz — Прогнозування опадів в Україні

ML-застосунок для прогнозування наявності опадів у п'яти містах України на основі метеорологічних даних. Підтримує як аналіз історичних даних, так і прогноз на майбутні дати.

---

## Призначення проєкту

Проєкт вирішує задачу бінарної класифікації: **чи будуть опади в конкретний день** (0 — немає, 1 — є). Користувач обирає місто та діапазон дат через графічний інтерфейс і отримує прогноз з ймовірністю опадів по кожному дню.

---

## Дані

**Джерело:** [Open-Meteo API](https://open-meteo.com/)

- Архівні дані: `archive-api.open-meteo.com` — для навчання моделей (2023–2025)
- Прогнозні дані: `api.open-meteo.com/v1/forecast` — для передбачення майбутніх дат

**Міста:** Київ, Харків, Одеса, Чернігів, Львів

**Ознаки для навчання** (після видалення витоків даних):

| Ознака | Опис |
|--------|------|
| `temperature_2m_mean/max/min` | Температура повітря на висоті 2м |
| `apparent_temperature_mean/max/min` | Відчутна температура |
| `sunshine_duration` | Тривалість сонячного сяйва |
| `daylight_duration` | Тривалість світлового дня |
| `wind_speed_10m_max` | Максимальна швидкість вітру |
| `wind_gusts_10m_max` | Пориви вітру |
| `wind_direction_10m_dominant` | Домінуючий напрям вітру |
| `shortwave_radiation_sum` | Сонячна радіація |
| `et0_fao_evapotranspiration` | Евапотранспірація |
| `sunrise` / `sunset` | Час сходу та заходу сонця |

**Видалено як витік даних:**
- `precipitation_sum` — цільова змінна
- `rain_sum` — складова цільової змінної
- `snowfall_sum` — складова цільової змінної
- `precipitation_hours` — кількість годин з опадами напряму визначає наявність опадів

**Цільова змінна:** `precipitation_sum > 0 → 1 (є опади)`, інакше `0`

---

## Моделі

Для кожного міста навчається окрема модель. Підхід відрізняється залежно від міста:

| Місто | Моделі | Особливості |
|-------|--------|-------------|
| **Київ** | RandomForest | SMOTE для балансування, GridSearchCV |
| **Харків** | LR + RF + GBM + Ensemble (Voting) | Threshold tuning, ROC-AUC як метрика |
| **Львів** | LR + DecisionTree + RF + GBM | Мульти-метрики (F1 + ROC-AUC), StandardScaler для LR |
| **Одеса** | LR + XGBoost + LightGBM + Stacking | CalibratedClassifierCV, Undersampling + SMOTE |
| **Чернігів** | RF + GBM + Ensemble (Voting) | Feature engineering (лаги, rolling mean, сезонність), хронологічний split |

**Загальні принципи:**
- Балансування класів: `class_weight='balanced'` та/або SMOTE
- Підбір гіперпараметрів: `GridSearchCV` з крос-валідацією (5 folds)
- Оцінка: F1, ROC-AUC, Balanced Accuracy, Precision, Recall
- Baseline: `DummyClassifier(strategy='most_frequent')` для перевірки адекватності

---

## Структура проєкту

```
ПРОГНОЗ/
│
├── data/                          # Датасети
│   ├── weather_kyiv.csv
│   ├── weather_harkiv.csv
│   ├── weather_lviv.csv
│   ├── weather_odessa.csv
│   └── weather_chernigiv.csv
│
├── models/                        # Збережені моделі (.pkl)
│   ├── kyiv_model.pkl
│   ├── harkiv_model.pkl
│   ├── lviv_model.pkl
│   ├── odessa_model.pkl
│   └── chernigiv_model.pkl
│
├── ui/
│   └── interface.py               # Графічний інтерфейс (Tkinter)
│
├── api_module.py                  # Завантаження даних з Open-Meteo API
├── ml_module_kyiv.py              # Навчання моделі для Києва
├── ml_module_harkiv.py            # Навчання моделі для Харкова
├── ml_module_lviv.py              # Навчання моделі для Львова
├── ml_module_odessa.py            # Навчання моделі для Одеси
├── ml_module_chernigiv.py         # Навчання моделі для Чернігова
├── predict_module.py              # Інференс: завантаження моделі та прогноз
├── validate.py                    # Валідація якості моделі (backtest)
└── main.py                        # Точка входу, запуск інтерфейсу
```

---

## Послідовність дій

### 1. Збір даних (`api_module.py`)

Завантажує архівні метеодані для кожного міста через Open-Meteo Archive API та зберігає в `data/*.csv`. Також містить `get_forecast_data()` для отримання прогнозних даних на майбутні дати з уніфікацією колонок під формат архівних даних.

### 2. Навчання моделей (`ml_module_*.py`)

Запускається окремо для кожного міста. Загальний пайплайн:
1. Завантаження `data/weather_<city>.csv`
2. Видалення витоків і формування цільової змінної
3. Train/Test split зі стратифікацією
4. Балансування класів
5. GridSearchCV по кількох моделях
6. Оцінка на тестовій вибірці
7. Збереження найкращої моделі в `models/<city>_model.pkl`

### 3. Прогноз (`predict_module.py`)

- Якщо дати в минулому → завантажує реальні архівні дані, оцінює якість моделі
- Якщо дати в майбутньому → завантажує прогнозні дані з API, повертає ймовірності
- Узгоджує ознаки з `model.feature_names_in_` через `reindex`
- Поріг класифікації: `0.35` (замість дефолтного `0.5`)

### 4. Валідація (`validate.py`)

Для майбутніх дат робить backtest на останніх N днях де є реальні значення. Будує confusion matrix та ROC-AUC криву.

### 5. Інтерфейс (`ui/interface.py`, `main.py`)

Tkinter-застосунок з вибором міста, діапазону дат, таблицею результатів і графіком ймовірностей. Запуск через `main.py`.

---

## Запуск

```bash
# 1. Зібрати дані (один раз)
python api_module.py

# 2. Навчити моделі (один раз для кожного міста)
python ml_module_kyiv.py
python ml_module_harkiv.py
python ml_module_lviv.py
python ml_module_odessa.py
python ml_module_chernigiv.py

# 3. Запустити застосунок
python main.py
```

---

## Залежності

```
scikit-learn
imbalanced-learn
xgboost
lightgbm
pandas
numpy
matplotlib
seaborn
openmeteo-requests
requests-cache
retry-requests
tkinter
```
