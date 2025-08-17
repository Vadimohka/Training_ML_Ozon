FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONFAULTHANDLER=1 \
    PIP_NO_CACHE_DIR=1

# лёгкие системные deps (Pillow / OCR-хук; можно убрать, если не нужны)
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr libglib2.0-0 libgl1 ca-certificates && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt ./
RUN python -m pip install --upgrade pip && pip install -r requirements.txt

# копируем код (и API, если есть)
COPY src ./src
COPY api ./api
COPY README.md ./


# Production-ready запуск API
EXPOSE 8000
HEALTHCHECK CMD curl --fail http://localhost:8000/health || exit 1

# Для API: запускать через uvicorn с несколькими воркерами
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
