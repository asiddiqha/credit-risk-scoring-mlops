# Credit Risk Scoring: inference service (serves the model trained on the committed synthetic data)
FROM python:3.13-slim

# libgomp1: OpenMP runtime needed by LightGBM / XGBoost
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV DATA_SOURCE=synthetic
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY app.py config.py ./
COPY src ./src
COPY artifacts/best_model.pkl artifacts/metrics.json artifacts/input_schema.json ./artifacts/

EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
