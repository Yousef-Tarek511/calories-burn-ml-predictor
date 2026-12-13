from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox
import joblib
import numpy as np
import pandas as pd
import xgboost

MODEL_PATH = Path(__file__).resolve().parent / "calories_xgb_model.pkl"

root = tk.Tk()
root.title("Calories Burnt Predictor")
root.geometry("460x580")
root.resizable(False, False)
root.configure(bg="#F5F7FA")

if not MODEL_PATH.exists():
    messagebox.showerror("Missing Model", f"Could not find '{MODEL_PATH.name}' next to app.py.")
    root.destroy()
    raise SystemExit

bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
feature_cols = bundle["features"]

tk.Label(
    root, text="Hourly Calories Burnt Predictor",
    font=("Segoe UI", 14, "bold"), bg="#F5F7FA", fg="#1E293B"
).pack(pady=(14, 2))

tk.Label(
    root, text="Powered by Tuned XGBoost Regressor",
    font=("Segoe UI", 9), bg="#F5F7FA", fg="#64748B"
).pack(pady=(0, 12))

form = tk.Frame(root, bg="white", padx=20, pady=14, highlightbackground="#CBD5E1", highlightthickness=1)
form.pack(padx=20, fill="x")

fields = [
    ("Total Steps (per hour):", "1450"),
    ("Total Intensity (0 - 180):", "32"),
    ("Sleep Minutes (0 - 60):", "0"),
    ("Hour of Day (0 - 23):", "17"),
    ("Avg Heart Rate (bpm):", "88"),
    ("Min Heart Rate (bpm):", "67"),
    ("Max Heart Rate (bpm):", "114"),
    ("Weight in kg (Optional):", "68"),
    ("Height in cm (Optional):", "172"),
]

entries = {}
for i, (label_text, default_val) in enumerate(fields):
    tk.Label(form, text=label_text, font=("Segoe UI", 9), bg="white", fg="#334155").grid(row=i, column=0, sticky="w", pady=5)
    ent = tk.Entry(form, width=18, font=("Segoe UI", 9))
    ent.insert(0, default_val)
    ent.grid(row=i, column=1, sticky="e", pady=5, padx=(15, 0))
    entries[label_text] = ent

tk.Label(form, text="Day of Week:", font=("Segoe UI", 9), bg="white", fg="#334155").grid(row=len(fields), column=0, sticky="w", pady=5)
day_var = tk.StringVar(value="Wednesday")
ttk.Combobox(
    form, textvariable=day_var, state="readonly", width=15,
    values=["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
).grid(row=len(fields), column=1, sticky="e", pady=5)


def predict_calories():
    try:
        steps = int(float(entries["Total Steps (per hour):"].get()))
        intensity = int(float(entries["Total Intensity (0 - 180):"].get()))
        sleep = float(entries["Sleep Minutes (0 - 60):"].get())
        hour = int(float(entries["Hour of Day (0 - 23):"].get()))
        avg_hr = float(entries["Avg Heart Rate (bpm):"].get())
        min_hr = int(float(entries["Min Heart Rate (bpm):"].get()))
        max_hr = int(float(entries["Max Heart Rate (bpm):"].get()))
        day = day_var.get()

        if steps < 0 or not (0 <= intensity <= 180):
            raise ValueError("Steps must be >= 0 and Total Intensity must be 0-180.")
        if not (0 <= hour <= 23) or not (0 <= sleep <= 60):
            raise ValueError("Hour must be 0-23 and Sleep Minutes must be 0-60.")
        if min_hr <= 0 or not (min_hr <= avg_hr <= max_hr):
            raise ValueError("Heart rates must be positive with Min <= Avg <= Max.")

        w_txt = entries["Weight in kg (Optional):"].get().strip()
        h_txt = entries["Height in cm (Optional):"].get().strip()

        if w_txt == "" and h_txt == "":
            weight, bmi, has_weight = np.nan, np.nan, 0
            meta_info = "Body Metrics: Omitted (XGBoost Native NaN)"
        elif w_txt == "" or h_txt == "":
            raise ValueError("Enter both Weight and Height, or leave both empty.")
        else:
            weight = float(w_txt)
            height = float(h_txt)
            if weight <= 0 or height <= 0:
                raise ValueError("Weight and Height must be greater than 0.")
            bmi = weight / ((height / 100) ** 2)
            has_weight = 1
            meta_info = f"Calculated BMI: {bmi:.1f}"

        row = {
            "StepTotal": steps,
            "TotalIntensity": intensity,
            "AvgHeartRate": avg_hr,
            "MaxHeartRate": max_hr,
            "MinHeartRate": min_hr,
            "SleepMinutes": sleep,
            "WeightKg": weight,
            "BMI": bmi,
            "Hour": hour,
            "HasWeight": has_weight,
            "HR_Range": max_hr - min_hr,
            "Steps_per_Intensity": steps / (intensity + 1),
            "Hour_sin": np.sin(2 * np.pi * hour / 24),
            "Hour_cos": np.cos(2 * np.pi * hour / 24),
            "DayOfWeek_Monday": int(day == "Monday"),
            "DayOfWeek_Saturday": int(day == "Saturday"),
            "DayOfWeek_Sunday": int(day == "Sunday"),
            "DayOfWeek_Thursday": int(day == "Thursday"),
            "DayOfWeek_Tuesday": int(day == "Tuesday"),
            "DayOfWeek_Wednesday": int(day == "Wednesday"),
        }

        input_df = pd.DataFrame([row])[feature_cols]
        pred = float(model.predict(input_df)[0])
        level = "Rest / Light" if pred < 100 else ("Moderate" if pred < 220 else "High Workout")

        result_box.config(bg="#DCFCE7")
        result_label.config(text=f"Predicted Calories: {pred:.1f} kcal / hr", bg="#DCFCE7", fg="#166534")
        detail_label.config(text=f"Level: {level}  |  {meta_info}", bg="#DCFCE7", fg="#15803D")

    except ValueError as err:
        messagebox.showerror("Input Error", str(err))


tk.Button(
    root, text="Predict Calories Burnt", command=predict_calories,
    font=("Segoe UI", 10, "bold"), bg="#2563EB", fg="white", relief="flat", pady=9, cursor="hand2"
).pack(padx=20, pady=(14, 10), fill="x")

result_box = tk.Frame(root, bg="#E2E8F0", pady=10, padx=10)
result_box.pack(padx=20, fill="x")

result_label = tk.Label(
    result_box, text="Predicted Calories: -- kcal / hr",
    font=("Segoe UI", 13, "bold"), bg="#E2E8F0", fg="#0F172A"
)
result_label.pack()

detail_label = tk.Label(
    result_box, text="Click Predict to estimate hourly calories",
    font=("Segoe UI", 9), bg="#E2E8F0", fg="#475569"
)
detail_label.pack(pady=(2, 0))

root.mainloop()