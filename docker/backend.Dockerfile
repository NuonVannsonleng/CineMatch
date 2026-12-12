# CineMatch API. Build context: project root.
#   docker compose up --build
# The image expects trained artifacts (artifacts/) and processed data (data/processed/) from the ML pipeline.
FROM python:3.14-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY ml ./ml
COPY backend ./backend
COPY artifacts ./artifacts
COPY data/processed ./data/processed
COPY data/raw/dataset_manifest.json ./data/raw/dataset_manifest.json
COPY reports ./reports
WORKDIR /app/backend
EXPOSE 8000
# Migrate + seed on start (idempotent), then serve.
CMD ["sh", "-c", "python -m app.manage init && python -m uvicorn app.main:app --host 0.0.0.0 --port 8000"]
