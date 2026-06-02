# ── Base image ────────────────────────────────────────────────────────────────
FROM python:3.11-slim

# ── Set working directory ──────────────────────────────────────────────────────
WORKDIR /app

# ── Copy dependency list first (layer caching) ────────────────────────────────
COPY requirements.txt .

# ── Install dependencies ───────────────────────────────────────────────────────
RUN pip install --no-cache-dir -r requirements.txt

# ── Copy application code ──────────────────────────────────────────────────────
COPY app.py .

# ── Expose Streamlit's default port ───────────────────────────────────────────
EXPOSE 8501

# ── Streamlit config: disable telemetry & browser auto-open ───────────────────
ENV STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
ENV STREAMLIT_SERVER_HEADLESS=true

# ── Run the app ────────────────────────────────────────────────────────────────
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
