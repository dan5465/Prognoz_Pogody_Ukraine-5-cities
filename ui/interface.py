import tkinter as tk
from tkinter import ttk
import api_module
import predict_module
import matplotlib.pyplot as plt

def create_interface():
    root = tk.Tk()
    root.title("Prognoz")
    root.geometry("1200x600")

    # Вибір міста
    city_combobox = ttk.Combobox(
        root,
        values=list(api_module.CITIES.keys())
    )
    city_combobox.pack(pady=10)
    city_combobox.set("Київ")

    # Поле для початкової дати
    start_entry = tk.Entry(root)
    start_entry.pack(pady=5)
    start_entry.insert(0, "2026-05-15")

    # Поле для кінцевої дати
    end_entry = tk.Entry(root)
    end_entry.pack(pady=5)
    end_entry.insert(0, "2026-05-20")

    # Таблиця для результатів
    tree = ttk.Treeview(
        root,
        columns=("date", "temperature_2m_mean", "wind_speed_10m_max",
                 "precipitation_sum", "predicted_class", "prob_rain", "prob_no_rain"),
        show="headings"
    )

    tree.heading("date", text="Дата")
    tree.heading("temperature_2m_mean", text="Температура (°C)")
    tree.heading("wind_speed_10m_max", text="Вітер (м/с)")
    tree.heading("precipitation_sum", text="Опади (мм)")
    tree.heading("predicted_class", text="Прогноз")
    tree.heading("prob_rain", text="Ймовірність опадів (%)")
    tree.heading("prob_no_rain", text="Ймовірність без опадів (%)")

    tree.pack(pady=10)

    forecast_data = None  # змінна для збереження останнього прогнозу

    # Функція для запуску прогнозу
    def run_forecast():
        nonlocal forecast_data
        city = city_combobox.get()
        start_date = start_entry.get()
        end_date = end_entry.get()

        forecast_data = predict_module.predict_precipitation(city, start_date, end_date)

        # Очистити таблицю перед новим прогнозом
        for row in tree.get_children():
            tree.delete(row)

        # Додати нові дані
        for _, row in forecast_data.iterrows():
            tree.insert(
    "",
    "end",
    values=(
        row["date"],
        row.get("temperature_2m_mean", ""),
        row.get("wind_speed_10m_max", ""),
        row.get("precipitation_sum", ""),
        "Опади" if row["predicted_class"] == 1 else "Без опадів",
        f"{row['prob_rain']*100:.0f}%",
        f"{row['prob_no_rain']*100:.0f}%"
    )
)

    # Функція для показу графіка
    def show_graph():
        if forecast_data is not None:
            plt.figure(figsize=(10,5))
            plt.plot(forecast_data["date"], forecast_data["prob_rain"], marker="o", color="red", label="Ймовірність опадів")
            plt.plot(forecast_data["date"], forecast_data["prob_no_rain"], marker="o", color="blue", label="Ймовірність без опадів")
            plt.title("Ймовірності опадів / без опадів по днях")
            plt.xlabel("Дата")
            plt.ylabel("Ймовірність")
            plt.xticks(rotation=45)
            plt.grid(True)
            plt.legend()
            plt.show()

    # Кнопка «Прогноз»
    forecast_button = tk.Button(root, text="Прогноз", command=run_forecast)
    forecast_button.pack(pady=10)

    # Кнопка «Показати графік»
    graph_button = tk.Button(root, text="Показати графік", command=show_graph)
    graph_button.pack(pady=10)

    root.mainloop()

if __name__ == "__main__":
    create_interface()