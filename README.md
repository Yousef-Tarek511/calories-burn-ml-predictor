# 🔥 Calories Burnt Prediction (Regression)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Gradient%20Boosting-189FDD?logo=xgboost&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas&logoColor=white)
![Best R2](https://img.shields.io/badge/Best%20R%C2%B2-0.9370%20(XGBoost)-brightgreen)
![GUI](https://img.shields.io/badge/Desktop%20App-Tkinter%20GUI-blueviolet)

A Machine Learning regression project developed for the **Machine Learning Course** at **Helwan National University — Faculty of Computers and Information Technology (Fall 2026/2027)**.

---

## 📌 Project Overview

This project predicts **hourly calories burned (`Calories`, in kcal)** using real-world wearable sensor signals and physiological measurements collected from FitBit fitness trackers. Rather than relying on a clean synthetic dataset or a fixed formula, the project covers the full end-to-end ML lifecycle: merging multi-granularity sensor logs, removing duplicates and target leakage, applying leak-free preprocessing, benchmarking multiple regression models with `GridSearchCV`, validating unseen-user generalization, and deploying the top-performing **Tuned XGBoost** model in an offline **Tkinter Desktop GUI**.

---

## 📊 Dataset & Data Engineering

The dataset is sourced from the real-world **FitBit Fitness Tracker Data** (`arashnic/fitbit` on Kaggle). **6 raw sensor files** were cleaned, aggregated to a unified **hourly granularity**, and merged into `cleaned_dataset.csv`.

### Raw Files Used
| File | Granularity | Purpose in Pipeline |
| :--- | :--- | :--- |
| `hourlyCalories_merged.csv` | Hourly | Core table & continuous target variable (`Calories`) |
| `hourlyIntensities_merged.csv` | Hourly | Activity intensity (`TotalIntensity`) |
| `hourlySteps_merged.csv` | Hourly | Step count per hour (`StepTotal`) |
| `heartrate_seconds_merged.csv` | Seconds (1.15M rows) | Aggregated to hourly `AvgHeartRate`, `MaxHeartRate`, `MinHeartRate` |
| `minuteSleep_merged.csv` | Minutes (198K rows) | Deduplicated & aggregated to hourly `SleepMinutes` |
| `weightLogInfo_merged.csv` | User Logs | User body metrics (`WeightKg`, `BMI`) |

### Deliberate Exclusions (Data Quality & Leakage Prevention)
- **`minuteMETsNarrow_merged.csv`:** Excluded to prevent **Data Leakage** (`METs` has a `0.959` correlation with `Calories` because FitBit derives calorie estimates directly from METs).
- **`minuteCaloriesNarrow_merged.csv` & `minuteStepsNarrow_merged.csv`:** Excluded as redundant (1.44M rows each; already represented accurately at the hourly level).
- **`dailyActivity_merged.csv`:** Excluded due to mismatched temporal granularity (457 daily rows vs. hourly sensor tracking).

### Final Merged Dataset (`cleaned_dataset.csv`)
- **Shape:** `2,532 rows × 11 columns` (`15` features for baseline models; `20` features with domain feature engineering for XGBoost)
- **Raw Features (10):** `StepTotal`, `TotalIntensity`, `AvgHeartRate`, `MaxHeartRate`, `MinHeartRate`, `SleepMinutes`, `WeightKg`, `BMI`, `Hour`, `DayOfWeek`
- **Target (1):** `Calories` (Continuous numerical value, range: `47` – `933 kcal/hour`, mean: `117.51 kcal/hour`)

---

## 🧹 Preprocessing & Feature Engineering

To guarantee fair model comparison with **zero Data Leakage**, all notebooks use the exact same data split (`test_size=0.2, random_state=0`) and fit transformations strictly on training folds:

1. **Deduplication:** Detected and removed **525 exact duplicate rows** in `minuteSleep_merged.csv` prior to hourly aggregation.
2. **Redundancy & Sparsity Filtering:** Dropped `AverageIntensity` (perfect collinearity `r = 1.0000` with `TotalIntensity`) and `Fat` (`93.9%` missing values).
3. **Outlier Detection & Physiological Domain Validation:** Audited all numerical columns with the `1.5 × IQR` rule (`137` high-calorie hours `> 241.6 kcal/hr`) and verified physiological/sensor bounds (`SleepMinutes ≤ 60`, `TotalIntensity ≤ 180`, `HR ∈ [30, 220]`, `MaxHR ≥ MinHR`, `Calories > 0` → **0 invalid rows**). Scatter analysis and Top-5 inspection confirm extreme values (up to `933 kcal/hr`) reflect legitimate vigorous running sessions (`~9,000–10,565 steps/hr`, `AvgHeartRate = 147–162 bpm`), so all valid extremes are retained rather than clipped.
4. **Domain Feature Engineering (XGBoost Pipeline — 20 Features):**
   - `HasWeight`: Binary missingness indicator (`1` if body metrics recorded, `0` otherwise).
   - `HR_Range`: Intra-hour heart rate fluctuation (`MaxHeartRate - MinHeartRate`).
   - `Steps_per_Intensity`: Movement efficiency ratio (`StepTotal / (TotalIntensity + 1)`).
   - `Hour_sin` & `Hour_cos`: Cyclical encoding of `Hour` ($2\pi \cdot \text{Hour} / 24$) to preserve midnight continuity between `23:00` and `00:00`.
5. **Unified Categorical Encoding:** Applied One-Hot Encoding on `DayOfWeek` (`pd.get_dummies(..., columns=['DayOfWeek'], drop_first=True, dtype=int)`) across all models to avoid the Dummy Variable Trap.
6. **Model-Aware Missing Value Handling:** Imputed **1,520 real missing values** in `WeightKg` and `BMI` using `SimpleImputer(strategy='median')` inside `scikit-learn` `Pipeline`s for linear, SVR, and tree baselines, while leveraging **XGBoost's native sparsity-aware split finding** to handle `NaN` values directly without synthetic imputation.
7. **Model-Aware Feature Scaling:** Applied `StandardScaler()` inside the `Pipeline` for scale-sensitive models (Multiple Linear Regression, SVR), and omitted it for scale-invariant tree-based models.

---

## 📈 Models & Evaluation Results

All models are evaluated on the exact same held-out test set (**80/20 split, `random_state=0`, 507 test samples**) using **$R^2$ Score**, **MAE**, **MSE**, and **RMSE**.

### Model Benchmark Comparison
| Model | Features | Train R² | Test R² | MAE (kcal) | MSE | RMSE (kcal) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Multiple Linear Regression** *(Baseline)* | 15 | `0.8653` | `0.8711` | `19.35` | `797.45` | `28.24` | ✅ Done |
| **Decision Tree Regressor** *(Default)* | 15 | `1.0000` | `0.8592` | `17.81` | `871.42` | `29.52` | ✅ Done |
| **Decision Tree Regressor** *(Tuned — GridSearchCV)* | 15 | `0.9473` | `0.8835` | `17.66` | `721.14` | `26.85` | ✅ Done |
| **Support Vector Regression (SVR)** *(Default)* | 15 | `0.3859` | `0.3736` | `27.88` | `3875.87` | `62.26` | ✅ Done |
| **Support Vector Regression (SVR)** *(Tuned — GridSearchCV)* | 15 | `0.9500` | `0.9205` | `12.75` | `491.72` | `22.17` | ✅ Done |
| **Random Forest Regressor** *(Default)* | 15 | `0.9887` | `0.9209` | `13.27` | `489.64` | `22.13` | ✅ Done |
| **Random Forest Regressor** *(Tuned — GridSearchCV)* | 15 | `0.9899` | `0.9265` | `13.08` | `454.84` | `21.33` | ✅ Done |
| **XGBoost Regressor** *(Default + Feature Eng.)* | 20 | `0.9992` | `0.9363` | `11.88` | `394.28` | `19.86` | ✅ Done |
| **🏆 XGBoost Regressor** *(Tuned + Feature Eng.)* | **20** | **`0.9929`** | **`0.9370`** | **`10.96`** | **`389.68`** | **`19.74`** | ✅ **Best Model** |

---

## ⚙️ Hyperparameter Tuning & Generalization Analysis

### `GridSearchCV` Summary (5-Fold Cross-Validation)
| Model | Best Hyperparameters Found | Best 5-Fold CV Score | Test Metric Improvement |
| :--- | :--- | :---: | :--- |
| **Decision Tree Regressor** | `max_depth=7`, `min_samples_split=2`, `min_samples_leaf=2` | `R² = 0.8672` | `Test R²`: `0.8592` → `0.8835` (`+0.0243`) |
| **Support Vector Regression (SVR)** | `kernel='rbf'`, `C=3000`, `gamma=0.01`, `epsilon=5.0` | `R² = 0.9246` | `Test R²`: `0.3736` → `0.9205` (`+0.5469`) |
| **Random Forest Regressor** | `n_estimators=300`, `max_features=0.7`, `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1` | `R² = 0.9212` | `Test R²`: `0.9209` → `0.9265` (`+0.0056`) |
| **XGBoost Regressor** | `n_estimators=400`, `learning_rate=0.05`, `max_depth=5`, `subsample=0.8`, `colsample_bytree=0.8`, `min_child_weight=3`, `reg_lambda=1` | `RMSE = 17.34` | `Test R²`: `0.9363` → **`0.9370`** \| `MAE`: `11.88` → **`10.96`** |

### Key Modeling & Generalization Insights
- **Overfitting Resolution in Decision Tree:** The unconstrained default tree grew to depth `29` (`1,626` leaves), memorizing the training set (`Train R² = 1.0000`) while underperforming the linear baseline (`Test R² = 0.8592`). Pruning via `GridSearchCV` (`max_depth=7, min_samples_leaf=2`) cut overfitting and raised `Test R²` to **`0.8835`**.
- **Underfitting Resolution & Strong Generalization in SVR:** Default SVR (`C=1.0`, `gamma='scale'`, `epsilon=0.1`) severely underfit (`Test R² = 0.3736`) due to the wide target scale (`47–933 kcal/hr`). Tuning with `GridSearchCV` (`kernel='rbf'`, `C=3000`, `gamma=0.01`, `epsilon=5.0`, `5-Fold CV R² = 0.9246`) lifted `Test R²` to **`0.9205`** (`MAE = 12.75`, `RMSE = 22.17`) with a tight train-test gap (`0.9500` vs. `0.9205`) and outperformed linear SVR (`CV R² = 0.8517`).
- **Peak Accuracy with Feature-Engineered XGBoost:** Combining cyclic time features, heart-rate range, movement efficiency (`Steps_per_Intensity`), and native `NaN` handling pushed performance to **`Test R² = 0.9370`**, breaking below `20 kcal/hr` in RMSE (**`19.74`**) and `11 kcal/hr` in MAE (**`10.96`**), while maintaining `R² = 0.9357` even under a `60/40` train-test split.
- **Ablation Study (Body Metrics Impact):** Removing `WeightKg`, `BMI`, and `HasWeight` yields **`Test R² = 0.9014`** (`RMSE = 24.70`), demonstrating that activity intensity, step count, and heart rate drive ~90% of predictive power while body metrics provide user-specific BMR calibration.
- **Unseen-User Generalization Test:** Evaluated across completely disjoint user groups (training on weighted users and testing on unseen non-weighted users, and vice versa) without body metrics, XGBoost achieves **`R² = 0.7355 – 0.7729`** and cuts RMSE by **49.7% – 53.2%** compared to a dummy mean baseline (`37.06` vs. `73.61`, and `38.39` vs. `81.96`).

---

## 🖥️ Interactive Desktop GUI Application (`app/app.py`)

The trained **Tuned XGBoost** model bundle (`calories_xgb_model.pkl`, containing the estimator and exact 20-column schema) is deployed as a lightweight, offline **Tkinter** desktop application:

- **Streamlined User Input:** Accepts 10 raw sensor/user metrics (`StepTotal`, `TotalIntensity`, `SleepMinutes`, `Hour`, `AvgHeartRate`, `MinHeartRate`, `MaxHeartRate`, `DayOfWeek`, and optional `Weight`/`Height`).
- **Automatic Feature Pipeline:** Validates physiological input constraints, calculates `BMI` automatically, computes all 5 engineered features (`HR_Range`, `Steps_per_Intensity`, `Hour_sin`, `Hour_cos`, `HasWeight`), and encodes `DayOfWeek` in real time.
- **Native Missing-Value Support:** Leaving `Weight` and `Height` blank passes `NaN` directly to XGBoost without requiring manual imputation.

### Running the Application Locally
```bash
# 1. Install required dependencies
pip install numpy pandas scikit-learn xgboost joblib

# 2. Launch the desktop GUI
python app/app.py
```

---

## 📁 Project Structure
```text
├── preprocessing.ipynb                                    # Raw FitBit merging, cleaning & outlier validation
├── data/
│   └── cleaned_dataset.csv                                # Unified hourly dataset (2,532 × 11)
├── notebooks/
│   ├── Linear_regression/Calories_Burnt_linear_regression(1).ipynb
│   ├── Decision_tree/Decision_Tree_Regression.ipynb
│   ├── SVR/SVR.ipynb
│   ├── Random_Forest/Random_Forest.ipynb
│   └── XGBoost/XGBREGRESSION.ipynb
└── app/
    ├── app.py                                             # Offline Tkinter Desktop GUI
    └── calories_xgb_model.pkl                             # Saved Tuned XGBoost model bundle
```
