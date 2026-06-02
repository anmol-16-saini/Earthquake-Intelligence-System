# 🌋 Earthquake Intelligence System — How To Run

## Prerequisites
- Python 3.9 or higher
- pip (comes bundled with Python)

---

## Step 1 — Clone / Download the Project

Place the two files in a folder, e.g. `earthquake_app/`:
```
earthquake_app/
├── app.py
└── requirements.txt
```

---

## Step 2 — Create a Virtual Environment (Recommended)

```bash
# Create venv
python -m venv venv

# Activate on macOS / Linux
source venv/bin/activate

# Activate on Windows (Command Prompt)
venv\Scripts\activate.bat

# Activate on Windows (PowerShell)
venv\Scripts\Activate.ps1
```

---

## Step 3 — Install Dependencies

```bash
pip install -r requirements.txt
```

This installs: streamlit, pandas, numpy, matplotlib, seaborn, scikit-learn, xgboost, joblib.

Installation takes ~2–4 minutes on first run.

---

## Step 4 — Run the App

```bash
streamlit run app.py
```

Streamlit will print something like:

```
  You can now view your Streamlit app in your browser.
  Local URL:  http://localhost:8501
  Network URL: http://192.168.x.x:8501
```

Open **http://localhost:8501** in your browser.

---

## Step 5 — Using the App

### Option A — Use Built-in Sample Data (no CSV needed)
1. In the sidebar, choose **"Use Sample Data"**
2. Go to **📊 Data Overview** tab → click **"Load & Prepare Data"**
3. Explore **🔍 EDA & Trends** tab for visualizations
4. Go to **🤖 Train Models** tab → click **"🚀 Start Training Pipeline"**
5. View results in **📈 Results** tab
6. Make predictions in **🎯 Predict** tab

### Option B — Use the Real USGS Dataset
1. Download the dataset from Kaggle:
   `global-earthquake-events-m4-5-1900-present` → `earthquakes.csv`
2. In the sidebar, choose **"Upload CSV"**
3. Upload your `earthquakes.csv`
4. Follow steps 2–6 from Option A

**Required CSV columns:**
`year, month, lat, lon, depth_km, magnitude, mag_type, n_stations, azimuthal_gap, rms, review_status`

---

## Sidebar Configuration Options

| Option | Description |
|--------|-------------|
| Test Split % | Percentage of data used for evaluation (default 20%) |
| RF n_estimators | Number of trees in Random Forest (higher = slower but better) |
| Include Stacking Ensemble | Trains the advanced stacking model (adds ~1 min) |
| Hyperparameter Tuning | Runs RandomizedSearchCV (adds ~3–5 min) |

---

## Trained Model Export

After training, the best model is automatically saved as:
```
earthquake_app/earthquake_model.pkl
```
This can be loaded for inference:
```python
import joblib
model = joblib.load('earthquake_model.pkl')
```

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError: xgboost` | Run `pip install xgboost` |
| `Port 8501 already in use` | Run `streamlit run app.py --server.port 8502` |
| App is slow during training | Reduce `n_estimators` in the sidebar or disable Stacking |
| CSV upload not recognized | Ensure your CSV has the required column names listed above |
| `sparse_output` error | Ensure scikit-learn >= 1.2.0: `pip install -U scikit-learn` |

---

## Tech Stack

- **Frontend** — Streamlit 1.32+
- **ML** — scikit-learn, XGBoost
- **Data** — Pandas, NumPy
- **Visualization** — Matplotlib, Seaborn
- **Serialization** — Joblib
