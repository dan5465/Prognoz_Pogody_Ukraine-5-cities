# validate.py
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import seaborn as sns
import matplotlib.pyplot as plt
from predict_module import predict_precipitation

def validate_model(city: str, start_date: str, end_date: str, backtest_days: int = 90):
    # 1. Отримуємо прогноз (майбутні або історичні дати)
    df_result = predict_precipitation(city, start_date, end_date)

    today = pd.Timestamp.today().strftime("%Y-%m-%d")

    # 2. Якщо це майбутні дати → робимо backtest на минулому періоді
    if end_date > today:
        backtest_start = (pd.Timestamp.today() - pd.Timedelta(days=backtest_days)).strftime("%Y-%m-%d")
        backtest_end = today
        df_backtest = predict_precipitation(city, backtest_start, backtest_end)

        y_true = (df_backtest["precipitation_sum"] > 0).astype(int)
        y_pred = df_backtest["predicted_class"]
        y_proba = df_backtest["prob_rain"]

        print(f"📊 Backtest на останніх {backtest_days} днів:")
        print(classification_report(y_true, y_pred))

        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Немає опадів", "Є опади"],
                    yticklabels=["Немає опадів", "Є опади"])
        plt.xlabel("Прогноз")
        plt.ylabel("Реальність")
        plt.show()

        # ROC-AUC
        auc = roc_auc_score(y_true, y_proba)
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        plt.plot(fpr, tpr, label=f"AUC = {auc:.2f}")
        plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.legend()
        plt.show()

        print("⚠️ Для майбутніх дат ground truth ще немає, але адекватність перевірена на минулому періоді.")
    else:
        # 3. Якщо це історичні дати → одразу рахуємо метрики
        y_true = (df_result["precipitation_sum"] > 0).astype(int)
        y_pred = df_result["predicted_class"]
        y_proba = df_result["rain_probability"]

        print(classification_report(y_true, y_pred))

    return df_result

# Перевірка адекватності на історичних датах
validate_model("Київ", "2023-04-01", "2025-04-30")

# Виклик прикладу для майбутніх дат (backtest на 90 днів)
validate_model("Київ", "2026-05-15", "2026-05-20")
