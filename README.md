<<<<<<< HEAD
<<<<<<< HEAD
# 🚦 NYC Motor Vehicle Collision — Injury Prediction ML Pipeline

> End-to-end binary classification system that predicts whether a crash will result in injury, built on 9,000 real NYC collision records with an interactive Streamlit dashboard.

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=flat-square&logo=python)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=flat-square&logo=streamlit)](https://streamlit.io)
[![XGBoost](https://img.shields.io/badge/XGBoost-ML-orange?style=flat-square)](https://xgboost.readthedocs.io)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

---

## 📌 Project Summary

This project builds a complete machine learning pipeline on the [NYC Motor Vehicle Collisions dataset](https://data.cityofnewyork.us/Public-Safety/Motor-Vehicle-Collisions-Crashes/h9gi-nx95/about_data) to classify whether a crash resulted in at least one person being injured (`INJURED_FLAG = 1`).

The pipeline covers everything from raw data ingestion and cleaning, through feature engineering across two versions (v3 → v4), hyperparameter tuning, model evaluation, and a fully interactive Streamlit dashboard for live predictions.

---

## 📁 Project Structure

```
NYC_Crash_ML_Project/
│
├── Motor_Vehicle_Collision_NY.csv              # Raw dataset (9,000 rows × 29 cols)
├── NYC_Motor_Vehicle_Collision_ML_v4.ipynb     # Main Jupyter notebook (full pipeline)
├── nyc_crash_dashboard_v4.py                   # Streamlit dashboard app
└── README.md                                   # This file
```

---

## 🗂️ Dataset

| Property | Value |
|---|---|
| Source | NYC Open Data |
| Rows | 9,000 |
| Columns | 29 raw → 21 engineered |
| Target | `INJURED_FLAG` (1 = injury, 0 = no injury) |
| Class split | 65.8% No Injury / 34.2% Injury |
| Coordinate filter | Lat 40.4–41.0, Lon −74.3–−73.6 (valid NYC bounds) |

---

## ⚙️ Prerequisites

### Python Version
```
Python 3.8 or higher
```

### Install Dependencies
```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost imbalanced-learn streamlit
```

Or install from a requirements file:
```bash
pip install -r requirements.txt
```

### `requirements.txt`
```
pandas>=1.3.0
numpy>=1.21.0
matplotlib>=3.4.0
seaborn>=0.11.0
scikit-learn>=1.0.0
xgboost>=1.5.0
imbalanced-learn>=0.9.0
streamlit>=1.10.0
```

---

## 🚀 How to Run

### Option 1 — Jupyter Notebook
```bash
jupyter notebook NYC_Motor_Vehicle_Collision_ML_v4.ipynb
```
Run cells top to bottom. The CSV must be in the same folder as the notebook.

### Option 2 — Streamlit Dashboard
```bash
streamlit run nyc_crash_dashboard_v4.py
```
Then open `http://localhost:8501` in your browser and upload `Motor_Vehicle_Collision_NY.csv` from the sidebar.

> **Note:** On Windows, if the filename contains special characters wrap it in quotes:
> ```bash
> streamlit run "nyc_crash_dashboard_v4.py"
> ```

---

## 🔧 Pipeline Overview

```
Raw CSV (9,000 rows × 29 cols)
        │
        ▼
  Data Cleaning
  ├── Drop columns with >70% missing values
  ├── Parse datetime fields
  ├── Fill nulls (median for numeric, 'Unknown' for categorical)
  └── Filter invalid GPS coordinates
        │
        ▼
  Feature Engineering (21 features)
  ├── v3 original (15): temporal, spatial, danger flags
  └── v4 new (6): vulnerable road user, ZIP rate, CF2, vehicle count, pedestrian flag, rush×borough
        │
        ▼
  Train/Test Split (80/20, stratified)
        │
        ▼
  SMOTE Oversampling → balances 65/35 to 50/50
        │
        ▼
  One-Hot Encoding (OHE) + High-Cardinality Capping (Top 15)
        │
        ▼
  Model Training (5 models)
        │
        ▼
  Evaluation: Accuracy, Precision, Recall, F1, ROC-AUC
        │
        ▼
  Streamlit Dashboard (EDA + Models + Live Prediction)
```

---

## 🧠 Feature Engineering

### v3 Features (15)

| Feature | Description |
|---|---|
| `BOROUGH` | NYC borough (OHE) |
| `CRASH_HOUR` | Hour extracted from crash time |
| `CRASH_MONTH` | Month of crash |
| `CRASH_DOW` | Day of week (0=Mon, 6=Sun) |
| `IS_WEEKEND` | 1 if Saturday or Sunday |
| `IS_RUSH_HOUR` | 1 if 7–9 AM or 4–7 PM |
| `IS_NIGHT` | 1 if 10 PM–5 AM |
| `SEASON` | 1=Winter 2=Spring 3=Summer 4=Fall |
| `TIME_OF_DAY` | Morning / Afternoon / Evening / Night |
| `IS_MULTI_VEHICLE` | 1 if more than one vehicle involved |
| `IS_DANGEROUS_FACTOR` | 1 if contributing factor is high-risk |
| `LAT_BIN` | Latitude binned into 10 zones |
| `LON_BIN` | Longitude binned into 10 zones |
| `CONTRIBUTING FACTOR VEHICLE 1` | Top-15 capped, OHE |
| `VEHICLE TYPE CODE 1` | Top-15 capped, OHE |

### v4 New Features (6) — Key Accuracy Improvements

| Feature | Source Column | Signal |
|---|---|---|
| `IS_VULNERABLE_ROAD_USER` | `VEHICLE TYPE CODE 2` | Bike/Moto as 2nd vehicle → **68–76%** injury rate |
| `ZIP_INJURY_RATE` | `ZIP CODE` | Historical injury rate per ZIP — **35% spread** across zones |
| `CF2_IS_DANGEROUS` | `CONTRIBUTING FACTOR VEHICLE 2` | Unsafe Speed CF2 → **74.3%** injury rate |
| `NUM_VEHICLES` | VTC 1/2/3 | Count of vehicles — severity proxy |
| `IS_PEDESTRIAN_CRASH` | Pedestrian columns | Pedestrian involved → **100%** injury rate |
| `RUSH_X_BOROUGH` | `IS_RUSH_HOUR` × `BOROUGH` | Borough-specific rush hour risk interaction |

---

## 🤖 Models

| Model | ROC-AUC (v3) | ROC-AUC (v4 expected) |
|---|---|---|
| Logistic Regression | 0.6542 | ~0.67 |
| Random Forest | 0.6509 | ~0.68 |
| Gradient Boosting | 0.6553 | ~0.69 |
| XGBoost | 0.6630 | ~0.70+ |
| Voting Ensemble | ~0.663 | ~0.70+ |

**Ensemble weights:** LR=1, RF=2, GB=2, XGB=3 (soft voting)

### Imbalance Handling
- **SMOTE** — Synthetic Minority Oversampling on training data (50/50 balance)
- **`class_weight="balanced"`** — Applied to LR and RF
- **`scale_pos_weight`** — Applied to XGBoost (ratio = 1.93)

### Hyperparameter Tuning
`HalvingRandomSearchCV` applied to RF, XGBoost, and Gradient Boosting with:
- `n_jobs=2` (laptop-safe — tested on Intel i5 + Iris Xe)
- `cv=3`, `factor=3`
- Estimated runtime: 2–4 min per model

---

## 📊 Streamlit Dashboard

The dashboard runs the full pipeline in the browser with 4 tabs:

| Tab | Contents |
|---|---|
| 📋 **Overview** | Dataset snapshot, all 21 engineered features, v4 feature cards, target distribution |
| 📊 **EDA** | Borough/hour/temporal charts, v4 signal analysis, ZIP rate distribution, heatmaps, geospatial scatter |
| 🤖 **Models** | Leaderboard, metrics table, confusion matrices, ROC curves, colour-coded feature importance |
| 🎯 **Prediction** | 21-parameter crash configurator, multi-model comparison, risk gauge, downloadable results |

### Download Buttons Available
- ⬇️ Model metrics CSV
- ⬇️ Classification report per model
- ⬇️ Individual prediction result

---

## 📈 Version History

| Version | Features | ROC-AUC | Notes |
|---|---|---|---|
| v2 baseline | 8 | ~0.650 | Original columns only |
| v3 tuned | 15 | ~0.663 | +7 engineered + SMOTE + tuning |
| v4 enhanced | 21 | ~0.690–0.730 | +6 new from unused CSV columns |

---

## 🔭 Future Improvements

- **Weather data join** — NYC weather API by crash date/time → estimated +0.05–0.08 ROC-AUC
- **Speed limit join** — NYC DOT open data by street name → estimated +0.04–0.06 ROC-AUC
- **Deep learning** — TabNet or gradient-boosted neural networks for tabular data
- **Real-time pipeline** — Stream live NYC crash feed via Socrata API

---

## 📄 License

This project is licensed under the MIT License.

---

## 🙏 Acknowledgements

- Dataset: [NYC Open Data — Motor Vehicle Collisions](https://data.cityofnewyork.us/Public-Safety/Motor-Vehicle-Collisions-Crashes/h9gi-nx95/about_data)
- Libraries: scikit-learn, XGBoost, imbalanced-learn, Streamlit, Pandas, Matplotlib, Seaborn
=======
# Ml-project-1
>>>>>>> 02e8a6b62f59c318937619b1075325996a532c20
=======
# nyc-crash-severity-prediction
>>>>>>> dac7a5f7d5a3e19cb8ff316c42e3320d0daf5d50
