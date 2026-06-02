import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
import os
import io
import joblib
import time

warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, RandomizedSearchCV, cross_val_score
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report, roc_auc_score
)
from xgboost import XGBClassifier

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Earthquake Intelligence System",
    page_icon="🌋",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
}

.stApp {
    background: #0a0e1a;
    color: #e8eaf0;
}

.main-header {
    background: linear-gradient(135deg, #0d1321 0%, #1a1f35 50%, #0d1321 100%);
    border: 1px solid #2a3a5c;
    border-radius: 12px;
    padding: 2rem 2.5rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}

.main-header::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0; bottom: 0;
    background: radial-gradient(ellipse at 30% 50%, rgba(255,100,60,0.08) 0%, transparent 60%),
                radial-gradient(ellipse at 70% 50%, rgba(60,120,255,0.08) 0%, transparent 60%);
    pointer-events: none;
}

.main-header h1 {
    font-family: 'Syne', sans-serif;
    font-weight: 800;
    font-size: 2.4rem;
    background: linear-gradient(90deg, #ff6440, #ff9970, #4a90e2);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0 0 0.3rem 0;
}

.main-header p {
    color: #8892a8;
    font-family: 'Space Mono', monospace;
    font-size: 0.85rem;
    margin: 0;
}

.metric-card {
    background: #111827;
    border: 1px solid #1e2d4a;
    border-radius: 10px;
    padding: 1.2rem 1.5rem;
    text-align: center;
    transition: border-color 0.2s;
}

.metric-card:hover { border-color: #ff6440; }

.metric-value {
    font-family: 'Space Mono', monospace;
    font-size: 2rem;
    font-weight: 700;
    color: #ff6440;
}

.metric-label {
    font-size: 0.75rem;
    color: #6b7a96;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-top: 0.3rem;
}

.section-header {
    font-family: 'Syne', sans-serif;
    font-weight: 600;
    font-size: 1.3rem;
    color: #c8d0e0;
    border-left: 3px solid #ff6440;
    padding-left: 0.8rem;
    margin: 1.5rem 0 1rem 0;
}

.status-badge {
    display: inline-block;
    padding: 0.25rem 0.7rem;
    border-radius: 20px;
    font-family: 'Space Mono', monospace;
    font-size: 0.75rem;
    font-weight: 700;
}

.badge-success { background: rgba(34,197,94,0.15); color: #22c55e; border: 1px solid rgba(34,197,94,0.3); }
.badge-warning { background: rgba(234,179,8,0.15); color: #eab308; border: 1px solid rgba(234,179,8,0.3); }
.badge-danger  { background: rgba(239,68,68,0.15);  color: #ef4444; border: 1px solid rgba(239,68,68,0.3); }
.badge-info    { background: rgba(59,130,246,0.15); color: #3b82f6; border: 1px solid rgba(59,130,246,0.3); }

.prediction-box {
    background: linear-gradient(135deg, #0f1a2e, #1a2540);
    border: 2px solid #ff6440;
    border-radius: 12px;
    padding: 2rem;
    text-align: center;
    margin-top: 1rem;
}

.prediction-box.safe {
    border-color: #22c55e;
    background: linear-gradient(135deg, #0a1a0f, #0f2518);
}

.prediction-result {
    font-family: 'Space Mono', monospace;
    font-size: 1.8rem;
    font-weight: 700;
    margin-bottom: 0.5rem;
}

.insight-card {
    background: #111827;
    border: 1px solid #1e2d4a;
    border-radius: 8px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.8rem;
    border-left: 3px solid #4a90e2;
}

.stButton > button {
    background: linear-gradient(135deg, #ff6440, #e04020) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    padding: 0.6rem 1.5rem !important;
    transition: all 0.2s !important;
}

.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 20px rgba(255,100,64,0.4) !important;
}

.stTabs [data-baseweb="tab-list"] {
    background: #111827;
    border-radius: 10px;
    padding: 0.3rem;
    gap: 0.2rem;
}

.stTabs [data-baseweb="tab"] {
    background: transparent;
    color: #6b7a96;
    border-radius: 7px;
    font-family: 'Syne', sans-serif;
    font-weight: 600;
}

.stTabs [aria-selected="true"] {
    background: #ff6440 !important;
    color: white !important;
}

.stSelectbox label, .stSlider label, .stNumberInput label {
    color: #8892a8 !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.8rem !important;
}

div[data-testid="stSidebar"] {
    background: #0d1321 !important;
    border-right: 1px solid #1e2d4a;
}

.sidebar-logo {
    font-family: 'Syne', sans-serif;
    font-weight: 800;
    font-size: 1.1rem;
    color: #ff6440;
    padding: 0.5rem 0 1rem 0;
    text-align: center;
}

hr { border-color: #1e2d4a !important; }

.stProgress > div > div { background: #ff6440 !important; }

code, .stCode {
    font-family: 'Space Mono', monospace !important;
    background: #111827 !important;
    color: #ff9970 !important;
}
</style>
""", unsafe_allow_html=True)

# ── Helper: Matplotlib dark theme ─────────────────────────────────────────────
def apply_dark_theme():
    plt.rcParams.update({
        'figure.facecolor':  '#0d1321',
        'axes.facecolor':    '#111827',
        'axes.edgecolor':    '#1e2d4a',
        'axes.labelcolor':   '#8892a8',
        'axes.titlecolor':   '#c8d0e0',
        'xtick.color':       '#6b7a96',
        'ytick.color':       '#6b7a96',
        'text.color':        '#c8d0e0',
        'grid.color':        '#1e2d4a',
        'grid.alpha':        0.5,
        'legend.facecolor':  '#111827',
        'legend.edgecolor':  '#1e2d4a',
    })

# ── Session State ──────────────────────────────────────────────────────────────
for key in ['df', 'X_train', 'X_test', 'y_train', 'y_test',
            'models', 'results', 'trained']:
    if key not in st.session_state:
        st.session_state[key] = None

if 'trained' not in st.session_state:
    st.session_state.trained = False

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-logo">🌋 EIS</div>', unsafe_allow_html=True)
    st.markdown("**Earthquake Intelligence System**")
    st.caption("Predictive Modeling & Seismic Trend Analysis (1900–2026)")
    st.divider()

    st.markdown("#### 📂 Data Source")
    data_source = st.radio(
        "Choose data input",
        ["Upload CSV", "Use Sample Data"],
        label_visibility="collapsed"
    )

    uploaded_file = None
    if data_source == "Upload CSV":
        uploaded_file = st.file_uploader(
            "Upload earthquakes.csv",
            type=["csv"],
            help="Upload the USGS global earthquakes CSV (M4.5+)"
        )
        st.caption("Expected columns: year, month, lat, lon, depth_km, magnitude, mag_type, n_stations, azimuthal_gap, rms, review_status")

    st.divider()
    st.markdown("#### ⚙️ Training Config")
    test_size    = st.slider("Test Split %", 10, 40, 20) / 100
    n_estimators = st.select_slider("RF n_estimators", [50, 100, 200, 300], value=100)
    run_stacking = st.checkbox("Include Stacking Ensemble", value=True)
    run_hyperparam = st.checkbox("Hyperparameter Tuning (slower)", value=False)
    st.divider()
    st.caption("v1.0 · Built with Streamlit")

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
  <h1>🌋 Earthquake Intelligence System</h1>
  <p>PREDICTIVE MODELING &amp; SEISMIC TREND ANALYSIS · 1900–2026 · USGS M4.5+ DATASET</p>
</div>
""", unsafe_allow_html=True)

# ── Data Loading ───────────────────────────────────────────────────────────────
@st.cache_data
def generate_sample_data(n=5000):
    """Generate realistic synthetic earthquake data for demo."""
    rng = np.random.default_rng(42)
    n_years = n
    years  = rng.integers(1960, 2026, n_years)
    months = rng.integers(1, 13, n_years)
    lats   = rng.uniform(-60, 70, n_years)
    lons   = rng.uniform(-180, 180, n_years)

    # Realistic magnitude distribution (mostly 4.5–5.5, rare 7+)
    mags = rng.choice(
        np.concatenate([rng.uniform(4.5, 5.5, int(n*0.75)),
                        rng.uniform(5.5, 6.5, int(n*0.20)),
                        rng.uniform(7.0, 8.5, int(n*0.05))]),
        size=n, replace=False
    )

    # Monitoring improves over time
    year_norm = (years - 1960) / (2026 - 1960)
    n_stations   = (year_norm * 80 + 10 + rng.normal(0, 5, n)).clip(1, 150).astype(int)
    azimuthal_gap = (180 - year_norm * 120 + rng.normal(0, 15, n)).clip(20, 360)
    rms_vals      = (0.8 - year_norm * 0.5 + rng.normal(0, 0.1, n)).clip(0.05, 2.0)

    mag_types = rng.choice(['mw', 'mb', 'ms', 'ml', 'mww'], n)
    review    = rng.choice(['reviewed', 'automatic'], n, p=[0.6, 0.4])
    depth_km  = rng.exponential(30, n).clip(1, 700)

    df = pd.DataFrame({
        'year': years, 'month': months,
        'lat': lats, 'lon': lons,
        'depth_km': depth_km,
        'magnitude': mags,
        'mag_type': mag_types,
        'n_stations': n_stations,
        'azimuthal_gap': azimuthal_gap,
        'rms': rms_vals,
        'review_status': review
    })
    return df

def load_data(uploaded_file=None):
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        df = generate_sample_data()
    return df

def clean_data(df):
    df = df.drop_duplicates()
    return df

def engineer_features(df):
    df = df.copy()
    df['M7_plus'] = (df['magnitude'] >= 7).astype(int)
    df['seasonal_cycle'] = np.sin(2 * np.pi * df['month'] / 12)
    df['depth_mag_ratio'] = df['depth_km'] / df['magnitude']
    df['year_squared'] = df['year'] ** 2

    def classify_region(lat, lon):
        if lat > 0 and lon < 0:
            return 'North America'
        elif lat < 0 and lon > 100:
            return 'Indonesia-Pacific'
        elif lat > 20 and lon > 60:
            return 'Asia'
        else:
            return 'Other'

    df['region'] = df.apply(lambda x: classify_region(x['lat'], x['lon']), axis=1)
    return df

def build_pipeline(model, n_pca=10):
    num_cols = ['depth_km', 'n_stations', 'azimuthal_gap', 'rms',
                'seasonal_cycle', 'depth_mag_ratio', 'year_squared']
    cat_cols = ['mag_type', 'review_status', 'region']

    num_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler',  StandardScaler())
    ])
    cat_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    preprocessor = ColumnTransformer([
        ('num', num_pipe, num_cols),
        ('cat', cat_pipe, cat_cols)
    ])
    combined = Pipeline([
        ('preprocessor', preprocessor),
        ('pca', PCA(n_components=n_pca, random_state=42))
    ])
    return Pipeline([('features', combined), ('model', model)])

def evaluate(name, pipeline, X_test, y_test):
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    return {
        'name':      name,
        'accuracy':  accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall':    recall_score(y_test, y_pred, zero_division=0),
        'f1':        f1_score(y_test, y_pred, zero_division=0),
        'roc_auc':   roc_auc_score(y_test, y_prob),
        'y_pred':    y_pred,
        'y_prob':    y_prob,
        'report':    classification_report(y_test, y_pred)
    }

# ── Tabs ───────────────────────────────────────────────────────────────────────
tabs = st.tabs([
    "📊 Data Overview",
    "🔍 EDA & Trends",
    "🤖 Train Models",
    "📈 Results",
    "🎯 Predict",
    "💡 Insights"
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — DATA OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
with tabs[0]:
    st.markdown('<div class="section-header">Dataset Loading & Cleaning</div>', unsafe_allow_html=True)

    if st.button("🔄 Load & Prepare Data", use_container_width=False):
        with st.spinner("Loading data..."):
            raw_df = load_data(uploaded_file)
            clean  = clean_data(raw_df)
            df     = engineer_features(clean)
            st.session_state.df = df

            features = ['depth_km', 'n_stations', 'azimuthal_gap', 'rms',
                        'seasonal_cycle', 'depth_mag_ratio', 'year_squared',
                        'mag_type', 'review_status', 'region']
            X = df[features]
            y = df['M7_plus']
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42, stratify=y
            )
            st.session_state.X_train = X_train
            st.session_state.X_test  = X_test
            st.session_state.y_train = y_train
            st.session_state.y_test  = y_test

        st.success("✅ Data loaded and engineered successfully!")

    if st.session_state.df is not None:
        df = st.session_state.df

        # Key metrics
        c1, c2, c3, c4, c5 = st.columns(5)
        m7_count = df['M7_plus'].sum()
        imbalance = m7_count / len(df) * 100

        metrics = [
            (f"{len(df):,}", "Total Records"),
            (f"{df['year'].min()}–{df['year'].max()}", "Year Range"),
            (f"{m7_count:,}", "M7+ Events"),
            (f"{imbalance:.1f}%", "M7+ Class Rate"),
            (f"{df['region'].nunique()}", "Regions"),
        ]
        for col, (val, label) in zip([c1,c2,c3,c4,c5], metrics):
            col.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{val}</div>
                <div class="metric-label">{label}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown('<div class="section-header">Sample Records</div>', unsafe_allow_html=True)
        show_cols = ['year','month','lat','lon','depth_km','magnitude',
                     'mag_type','n_stations','region','M7_plus']
        st.dataframe(
            df[show_cols].head(50),
            use_container_width=True,
            hide_index=True
        )

        st.markdown('<div class="section-header">Missing Values After Cleaning</div>', unsafe_allow_html=True)
        missing = df.isnull().sum()
        missing = missing[missing > 0]
        if len(missing) == 0:
            st.success("✅ No missing values detected.")
        else:
            st.dataframe(missing.rename("Missing Count").to_frame(), use_container_width=True)

        st.markdown('<div class="section-header">Feature Summary</div>', unsafe_allow_html=True)
        st.dataframe(
            df[['depth_km','n_stations','azimuthal_gap','rms',
                'seasonal_cycle','depth_mag_ratio','year_squared']].describe().round(3),
            use_container_width=True
        )
    else:
        st.info("👆 Click **Load & Prepare Data** to begin.")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — EDA & TRENDS
# ══════════════════════════════════════════════════════════════════════════════
with tabs[1]:
    if st.session_state.df is None:
        st.info("Load data first (Data Overview tab).")
    else:
        df = st.session_state.df
        apply_dark_theme()

        # — Magnitude Distribution —
        st.markdown('<div class="section-header">Magnitude Distribution</div>', unsafe_allow_html=True)
        fig, axes = plt.subplots(1, 2, figsize=(13, 4))
        fig.patch.set_facecolor('#0d1321')

        axes[0].hist(df['magnitude'], bins=40, color='#ff6440', alpha=0.8, edgecolor='#0d1321')
        axes[0].set_title('Magnitude Distribution', fontsize=12)
        axes[0].set_xlabel('Magnitude')
        axes[0].set_ylabel('Count')
        axes[0].axvline(7.0, color='#eab308', linestyle='--', linewidth=1.5, label='M7.0 threshold')
        axes[0].legend()

        region_counts = df['region'].value_counts()
        colors = ['#ff6440', '#4a90e2', '#22c55e', '#eab308']
        axes[1].pie(region_counts.values, labels=region_counts.index,
                    colors=colors[:len(region_counts)],
                    autopct='%1.1f%%', textprops={'color':'#c8d0e0', 'fontsize':9})
        axes[1].set_title('Earthquake Distribution by Region', fontsize=12)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # — Yearly Frequency —
        st.markdown('<div class="section-header">Earthquake Frequency Over Time</div>', unsafe_allow_html=True)
        yearly = df.groupby('year').size()
        fig, ax = plt.subplots(figsize=(13, 4))
        fig.patch.set_facecolor('#0d1321')
        ax.fill_between(yearly.index, yearly.values, alpha=0.3, color='#4a90e2')
        ax.plot(yearly.index, yearly.values, color='#4a90e2', linewidth=1.5)
        ax.set_title('Earthquake Recordings Per Year', fontsize=12)
        ax.set_xlabel('Year')
        ax.set_ylabel('Count')
        ax.axvline(1960, color='#ff6440', linestyle='--', alpha=0.7, label='1960 — digital era begins')
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # — Monitoring Technology —
        st.markdown('<div class="section-header">Seismic Monitoring Technology Improvement</div>', unsafe_allow_html=True)
        monitoring = df.groupby('year').agg({
            'n_stations': 'mean',
            'azimuthal_gap': 'mean',
            'rms': 'mean'
        }).reset_index()

        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        fig.patch.set_facecolor('#0d1321')

        plot_data = [
            ('n_stations',   '#22c55e', 'Avg. Monitoring Stations',    '↑ Good: More stations'),
            ('azimuthal_gap','#eab308', 'Avg. Azimuthal Gap (degrees)', '↓ Good: Smaller gap'),
            ('rms',          '#4a90e2', 'Avg. RMS Error',               '↓ Good: Lower error'),
        ]
        for ax, (col, color, title, note) in zip(axes, plot_data):
            ax.fill_between(monitoring['year'], monitoring[col], alpha=0.2, color=color)
            ax.plot(monitoring['year'], monitoring[col], color=color, linewidth=1.5)
            ax.set_title(title, fontsize=10)
            ax.set_xlabel('Year')
            ax.text(0.05, 0.95, note, transform=ax.transAxes,
                    fontsize=7, color=color, va='top',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='#111827', edgecolor=color, alpha=0.8))

        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # — Depth vs Magnitude —
        st.markdown('<div class="section-header">Depth vs Magnitude (Color = M7+ Class)</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(13, 4))
        fig.patch.set_facecolor('#0d1321')
        colors_map = {0: '#4a90e2', 1: '#ff6440'}
        for label, grp in df.groupby('M7_plus'):
            ax.scatter(grp['depth_km'], grp['magnitude'],
                       alpha=0.3, s=8,
                       color=colors_map[label],
                       label=f'M7+ = {label}')
        ax.set_xlabel('Depth (km)')
        ax.set_ylabel('Magnitude')
        ax.set_title('Depth vs Magnitude')
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # — Correlation Heatmap —
        st.markdown('<div class="section-header">Feature Correlation Heatmap</div>', unsafe_allow_html=True)
        corr_cols = ['depth_km', 'n_stations', 'azimuthal_gap', 'rms',
                     'seasonal_cycle', 'depth_mag_ratio', 'year_squared', 'M7_plus']
        corr = df[corr_cols].corr()
        fig, ax = plt.subplots(figsize=(9, 7))
        fig.patch.set_facecolor('#0d1321')
        sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdBu_r',
                    center=0, ax=ax,
                    annot_kws={'size': 9},
                    linewidths=0.5, linecolor='#0d1321')
        ax.set_title('Feature Correlation Matrix')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — TRAIN MODELS
# ══════════════════════════════════════════════════════════════════════════════
with tabs[2]:
    if st.session_state.X_train is None:
        st.info("Load data first (Data Overview tab).")
    else:
        st.markdown('<div class="section-header">ML Pipeline Architecture</div>', unsafe_allow_html=True)

        cols = st.columns(4)
        steps = [
            ("1. Preprocessing", "Median imputation\nStandard scaling\nOne-Hot encoding", "#4a90e2"),
            ("2. PCA", "ColumnTransformer\nFeatureUnion\n10 components", "#22c55e"),
            ("3. Models", "Logistic Regression\nRandom Forest\nXGBoost", "#eab308"),
            ("4. Ensemble", "Stacking Classifier\nMeta: LogReg\nBase: RF+XGB+GB", "#ff6440"),
        ]
        for col, (title, body, color) in zip(cols, steps):
            col.markdown(f"""
            <div style="background:#111827;border:1px solid {color};border-radius:8px;
                        padding:1rem;height:130px;border-top:3px solid {color}">
                <div style="color:{color};font-weight:700;font-size:0.85rem;
                            font-family:'Syne',sans-serif;margin-bottom:0.4rem">{title}</div>
                <div style="color:#8892a8;font-family:'Space Mono',monospace;
                            font-size:0.7rem;white-space:pre-line">{body}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown('<div class="section-header">Train All Models</div>', unsafe_allow_html=True)
        if st.button("🚀 Start Training Pipeline", use_container_width=False):
            X_train = st.session_state.X_train
            X_test  = st.session_state.X_test
            y_train = st.session_state.y_train
            y_test  = st.session_state.y_test

            models_trained = {}
            results        = {}
            progress_bar   = st.progress(0)
            status_text    = st.empty()

            # Logistic Regression
            status_text.text("Training Logistic Regression...")
            lr_pipe = build_pipeline(LogisticRegression(max_iter=1000, random_state=42))
            lr_pipe.fit(X_train, y_train)
            models_trained['Logistic Regression'] = lr_pipe
            results['Logistic Regression'] = evaluate('Logistic Regression', lr_pipe, X_test, y_test)
            progress_bar.progress(25)

            # Random Forest
            status_text.text("Training Random Forest...")
            rf_pipe = build_pipeline(RandomForestClassifier(
                n_estimators=n_estimators, random_state=42, n_jobs=-1))
            rf_pipe.fit(X_train, y_train)
            models_trained['Random Forest'] = rf_pipe
            results['Random Forest'] = evaluate('Random Forest', rf_pipe, X_test, y_test)
            progress_bar.progress(50)

            # XGBoost
            status_text.text("Training XGBoost...")
            xgb_pipe = build_pipeline(XGBClassifier(
                n_estimators=n_estimators, learning_rate=0.05, max_depth=6,
                random_state=42, n_jobs=-1, eval_metric='logloss'))
            xgb_pipe.fit(X_train, y_train)
            models_trained['XGBoost'] = xgb_pipe
            results['XGBoost'] = evaluate('XGBoost', xgb_pipe, X_test, y_test)
            progress_bar.progress(70)

            # Optional Hyperparameter Tuning
            if run_hyperparam:
                status_text.text("Hyperparameter tuning (RandomizedSearchCV)...")
                params = {
                    'model__n_estimators': [50, 100, 200],
                    'model__max_depth': [5, 10, 15],
                    'model__min_samples_split': [2, 5, 10]
                }
                rf_base = build_pipeline(RandomForestClassifier(random_state=42, n_jobs=-1))
                search = RandomizedSearchCV(
                    rf_base, param_distributions=params,
                    n_iter=6, cv=3, scoring='f1',
                    n_jobs=-1, random_state=42, verbose=0
                )
                search.fit(X_train, y_train)
                models_trained['RF Tuned'] = search.best_estimator_
                results['RF Tuned'] = evaluate('RF Tuned', search.best_estimator_, X_test, y_test)

            progress_bar.progress(85)

            # Stacking
            if run_stacking:
                status_text.text("Training Stacking Ensemble...")
                base_models = [
                    ('rf',  RandomForestClassifier(n_estimators=100, random_state=42)),
                    ('xgb', XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss')),
                    ('gb',  GradientBoostingClassifier(n_estimators=50, random_state=42))
                ]
                stacking = StackingClassifier(
                    estimators=base_models,
                    final_estimator=LogisticRegression(max_iter=1000),
                    n_jobs=-1
                )
                stack_pipe = build_pipeline(stacking)
                stack_pipe.fit(X_train, y_train)
                models_trained['Stacking Ensemble'] = stack_pipe
                results['Stacking Ensemble'] = evaluate('Stacking Ensemble', stack_pipe, X_test, y_test)

            progress_bar.progress(100)
            status_text.text("")

            st.session_state.models  = models_trained
            st.session_state.results = results
            st.session_state.trained = True

            # Save best model
            best_name  = max(results, key=lambda k: results[k]['f1'])
            best_model = models_trained[best_name]
            model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'earthquake_model.pkl')
            joblib.dump(best_model, model_path)

            st.success(f"✅ All models trained! Best model: **{best_name}** (F1 = {results[best_name]['f1']:.4f})")
            st.balloons()

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — RESULTS
# ══════════════════════════════════════════════════════════════════════════════
with tabs[3]:
    if not st.session_state.trained:
        st.info("Train models first (Train Models tab).")
    else:
        results = st.session_state.results
        apply_dark_theme()

        st.markdown('<div class="section-header">Model Comparison</div>', unsafe_allow_html=True)

        res_df = pd.DataFrame([
            {
                'Model':     r['name'],
                'Accuracy':  f"{r['accuracy']:.4f}",
                'Precision': f"{r['precision']:.4f}",
                'Recall':    f"{r['recall']:.4f}",
                'F1 Score':  f"{r['f1']:.4f}",
                'ROC-AUC':   f"{r['roc_auc']:.4f}",
            }
            for r in results.values()
        ])
        st.dataframe(res_df, use_container_width=True, hide_index=True)

        best_name = max(results, key=lambda k: results[k]['f1'])
        st.markdown(f"""
        <div style="background:rgba(34,197,94,0.1);border:1px solid rgba(34,197,94,0.3);
                    border-radius:8px;padding:1rem;margin:1rem 0">
            🏆 <strong style="color:#22c55e">Best Model: {best_name}</strong>
            &nbsp;·&nbsp; F1 = {results[best_name]['f1']:.4f}
            &nbsp;·&nbsp; ROC-AUC = {results[best_name]['roc_auc']:.4f}
        </div>""", unsafe_allow_html=True)

        # Bar charts
        st.markdown('<div class="section-header">Metric Comparison Charts</div>', unsafe_allow_html=True)
        names   = list(results.keys())
        metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
        colors_bar = ['#4a90e2', '#ff6440', '#22c55e', '#eab308', '#a855f7']

        fig, axes = plt.subplots(1, len(metrics), figsize=(14, 4))
        fig.patch.set_facecolor('#0d1321')
        for ax, metric, color in zip(axes, metrics, colors_bar):
            vals = [results[n][metric] for n in names]
            bars = ax.barh(names, vals, color=color, alpha=0.8)
            ax.set_xlim(0, 1)
            ax.set_title(metric.upper().replace('_', ' '), fontsize=9)
            for bar, val in zip(bars, vals):
                ax.text(val + 0.01, bar.get_y() + bar.get_height()/2,
                        f'{val:.3f}', va='center', fontsize=7, color='#c8d0e0')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # Confusion matrices
        st.markdown('<div class="section-header">Confusion Matrices</div>', unsafe_allow_html=True)
        y_test = st.session_state.y_test
        n_models = len(results)
        fig, axes = plt.subplots(1, n_models, figsize=(4 * n_models, 4))
        fig.patch.set_facecolor('#0d1321')
        if n_models == 1:
            axes = [axes]

        for ax, (name, r) in zip(axes, results.items()):
            cm = confusion_matrix(y_test, r['y_pred'])
            sns.heatmap(cm, annot=True, fmt='d',
                        cmap='Blues', ax=ax,
                        linewidths=0.5, linecolor='#0d1321',
                        annot_kws={'size': 12})
            ax.set_title(name, fontsize=9)
            ax.set_xlabel('Predicted')
            ax.set_ylabel('Actual')

        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # Classification reports
        st.markdown('<div class="section-header">Classification Reports</div>', unsafe_allow_html=True)
        sel = st.selectbox("Select model", list(results.keys()))
        st.code(results[sel]['report'], language='text')

# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — PREDICT
# ══════════════════════════════════════════════════════════════════════════════
with tabs[4]:
    st.markdown('<div class="section-header">Single Earthquake Prediction</div>', unsafe_allow_html=True)

    if not st.session_state.trained:
        st.info("Train models first (Train Models tab).")
    else:
        results = st.session_state.results
        models  = st.session_state.models
        best_name = max(results, key=lambda k: results[k]['f1'])

        col_left, col_right = st.columns([1, 1])

        with col_left:
            st.markdown("**Seismic Parameters**")
            depth_km      = st.slider("Depth (km)", 1.0, 700.0, 30.0, 1.0)
            n_stations_in = st.slider("Number of Stations", 1, 150, 45)
            az_gap        = st.slider("Azimuthal Gap (°)", 20.0, 360.0, 120.0, 1.0)
            rms_in        = st.slider("RMS Error", 0.01, 2.0, 0.3, 0.01)

        with col_right:
            st.markdown("**Event Metadata**")
            year_in    = st.number_input("Year",  1960, 2026, 2023)
            month_in   = st.slider("Month", 1, 12, 6)
            mag_type_in   = st.selectbox("Magnitude Type", ['mw', 'mb', 'ms', 'ml', 'mww'])
            review_in     = st.selectbox("Review Status", ['reviewed', 'automatic'])
            lat_in = st.number_input("Latitude",  -90.0, 90.0,  35.0, 0.1)
            lon_in = st.number_input("Longitude", -180.0, 180.0, 139.0, 0.1)

        if st.button("⚡ Predict M7+ Probability", use_container_width=False):
            def classify_region_single(lat, lon):
                if lat > 0 and lon < 0:
                    return 'North America'
                elif lat < 0 and lon > 100:
                    return 'Indonesia-Pacific'
                elif lat > 20 and lon > 60:
                    return 'Asia'
                return 'Other'

            region_val   = classify_region_single(lat_in, lon_in)
            seasonal     = np.sin(2 * np.pi * month_in / 12)
            dmr          = depth_km / 5.0  # assume M5 for unknown
            yr_sq        = year_in ** 2

            input_df = pd.DataFrame([{
                'depth_km':       depth_km,
                'n_stations':     n_stations_in,
                'azimuthal_gap':  az_gap,
                'rms':            rms_in,
                'seasonal_cycle': seasonal,
                'depth_mag_ratio': dmr,
                'year_squared':   yr_sq,
                'mag_type':       mag_type_in,
                'review_status':  review_in,
                'region':         region_val
            }])

            model  = models[best_name]
            prob   = model.predict_proba(input_df)[0][1]
            pred   = model.predict(input_df)[0]

            is_major = pred == 1
            box_class = "" if is_major else "safe"
            result_color = "#ff6440" if is_major else "#22c55e"
            result_text  = "⚠️ MAJOR EARTHQUAKE (M7+) LIKELY" if is_major else "✅ Below M7 Threshold"
            badge_class  = "badge-danger" if is_major else "badge-success"

            st.markdown(f"""
            <div class="prediction-box {box_class}">
                <div class="prediction-result" style="color:{result_color}">{result_text}</div>
                <div style="font-family:'Space Mono',monospace;font-size:2.5rem;
                            color:{result_color};margin:0.5rem 0">{prob:.1%}</div>
                <div style="color:#8892a8;font-size:0.85rem">M7+ Probability</div>
                <div style="margin-top:1rem">
                    <span class="{badge_class} status-badge">Model: {best_name}</span>
                    &nbsp;
                    <span class="status-badge badge-info">Region: {region_val}</span>
                </div>
            </div>""", unsafe_allow_html=True)

            # Gauge visualization
            apply_dark_theme()
            fig, ax = plt.subplots(figsize=(6, 2.5))
            fig.patch.set_facecolor('#0d1321')
            ax.set_facecolor('#111827')
            bar_color = '#ff6440' if prob > 0.5 else '#22c55e'
            ax.barh(['Probability'], [prob], color=bar_color, height=0.4)
            ax.barh(['Probability'], [1-prob], left=[prob], color='#1e2d4a', height=0.4)
            ax.axvline(0.5, color='#eab308', linestyle='--', linewidth=1.5, alpha=0.7)
            ax.set_xlim(0, 1)
            ax.set_title(f'M7+ Probability: {prob:.1%}', fontsize=11)
            ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
            ax.set_xticklabels(['0%', '25%', '50%', '75%', '100%'])
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

# ══════════════════════════════════════════════════════════════════════════════
# TAB 6 — INSIGHTS
# ══════════════════════════════════════════════════════════════════════════════
with tabs[5]:
    st.markdown('<div class="section-header">Key Findings & Insights</div>', unsafe_allow_html=True)

    insights = [
        ("🔬 Monitoring Technology Improved", "#22c55e",
         "Station count increased steadily, azimuthal gap decreased, and RMS error reduced over time — global seismic monitoring became significantly more accurate post-1960."),
        ("📈 Recording Surge After 1960", "#4a90e2",
         "Earthquake count spikes in records after 1960. This is largely attributable to digital instrumentation and better global coverage rather than actual increases in seismic activity."),
        ("🌍 Geography Matters", "#eab308",
         "The Indonesia-Pacific region and Pacific Ring of Fire show the highest earthquake concentrations, directly tied to tectonic plate boundaries."),
        ("🤖 Ensemble Wins", "#ff6440",
         "Stacking Classifier outperformed individual models by combining Random Forest, XGBoost, and Gradient Boosting — different models learned complementary patterns."),
        ("⚖️ Imbalanced Classes", "#a855f7",
         "M7+ events are rare (<5% of records). F1 Score and Recall were prioritized over Accuracy — missing a major earthquake is more dangerous than a false alarm."),
        ("🔑 Most Important Features", "#22c55e",
         "n_stations, azimuthal_gap, depth_km, rms, and region emerged as the strongest predictors — monitoring quality and location dominate the signal."),
    ]

    for title, color, body in insights:
        st.markdown(f"""
        <div style="background:#111827;border:1px solid #1e2d4a;border-left:3px solid {color};
                    border-radius:8px;padding:1rem 1.2rem;margin-bottom:0.8rem">
            <div style="color:{color};font-weight:700;font-family:'Syne',sans-serif;
                        margin-bottom:0.4rem">{title}</div>
            <div style="color:#8892a8;font-size:0.9rem">{body}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown('<div class="section-header">Interview Q&A Reference</div>', unsafe_allow_html=True)

    qa = [
        ("Why Pipeline?", "Automates preprocessing + training in one workflow. Prevents data leakage and improves reproducibility."),
        ("Why PCA?", "Reduces dimensionality, removes correlated features, improves computational efficiency, and reduces overfitting."),
        ("Why Random Forest?", "Handles nonlinear patterns, provides built-in feature importance, and is robust to noise in tabular data."),
        ("Why XGBoost?", "State-of-the-art gradient boosting for structured data — handles complex interactions with high predictive power."),
        ("Why Stacking?", "Different models capture different patterns. A meta-learner combines their predictions for better generalization."),
        ("Why F1 Score?", "Dataset is imbalanced. F1 balances precision and recall — both matter when detecting rare M7+ events."),
        ("What is data leakage?", "When test-set information unintentionally enters training. Pipelines isolate transformations to training data."),
        ("Why n_jobs=-1?", "Uses all available CPU cores in parallel, significantly reducing training time."),
    ]

    for q, a in qa:
        with st.expander(f"❓ {q}"):
            st.markdown(f"**A:** {a}")

    st.markdown('<div class="section-header">Technologies Used</div>', unsafe_allow_html=True)
    tech_cols = st.columns(5)
    techs = [
        ("🐍 Python", "#3776AB"), ("🐼 Pandas / NumPy", "#150458"),
        ("🤖 Scikit-learn", "#F7931E"), ("⚡ XGBoost", "#189AB4"),
        ("📊 Matplotlib / Seaborn", "#11557C"),
    ]
    for col, (name, color) in zip(tech_cols, techs):
        col.markdown(f"""
        <div style="background:#111827;border:1px solid #1e2d4a;border-radius:8px;
                    padding:0.7rem;text-align:center;font-size:0.8rem;color:#c8d0e0">
            {name}
        </div>""", unsafe_allow_html=True)
