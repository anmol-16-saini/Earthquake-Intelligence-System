# 🌋 Earthquake Intelligence System

> Predictive Modeling & Seismic Trend Analysis (1900–2026)

A production-style Machine Learning web application built with **Streamlit** that predicts M7.0+ earthquake occurrences using 230K+ USGS seismic records.

---

## Features

- 📊 **Data Overview** — Load, clean, and inspect the dataset
- 🔍 **EDA & Trends** — Magnitude distribution, yearly frequency, monitoring improvement charts
- 🤖 **Train Models** — Logistic Regression, Random Forest, XGBoost, Stacking Ensemble
- 📈 **Results** — Metric comparison, confusion matrices, classification reports
- 🎯 **Predict** — Real-time M7+ probability prediction from seismic parameters
- 💡 **Insights** — Key findings and interview Q&A reference

## Tech Stack

| Category | Tools |
|----------|-------|
| Frontend | Streamlit |
| ML | scikit-learn, XGBoost |
| Data | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Serialization | Joblib |

## Quick Start

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/earthquake-intelligence-system.git
cd earthquake-intelligence-system

# Create virtual environment
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

## Docker

```bash
docker build -t earthquake-app .
docker run -p 8501:8501 earthquake-app
```

## Dataset

Uses the [Global Earthquake Events M4.5+ (1900–Present)](https://www.kaggle.com/datasets/belbino/global-earthquake-events-m4-5-1900-present) dataset from Kaggle / USGS.

A built-in synthetic data generator is included so the app runs without the CSV.

## License

MIT
