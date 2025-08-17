import logging
import os
import platform
from typing import List

import pandas as pd
import psutil
import sentry_sdk
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel

from src.utils import load

# Настройка логирования
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

app = FastAPI(title="GPT-1 API", max_request_size=2 * 1024 * 1024)  # 2MB limit

# Sentry
sentry_dsn = os.environ.get("SENTRY_DSN")
if sentry_dsn:
    sentry_sdk.init(dsn=sentry_dsn, traces_sample_rate=0.1)
    print("[INFO] Sentry enabled")

# Prometheus
Instrumentator().instrument(app).expose(app, endpoint="/metrics/prometheus")

MODEL_PATH = os.path.join("artifacts", "model.joblib")
_model = load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None


@app.get("/metrics")
def metrics():
    mem = psutil.virtual_memory()
    cpu = psutil.cpu_percent(interval=0.1)
    model_size = os.path.getsize(MODEL_PATH) if os.path.exists(MODEL_PATH) else 0
    return {
        "os": platform.system(),
        "cpu_percent": cpu,
        "mem_total_mb": round(mem.total / 1024 / 1024, 2),
        "mem_used_mb": round(mem.used / 1024 / 1024, 2),
        "model_loaded": _model is not None,
        "model_size_mb": round(model_size / 1024 / 1024, 2),
    }


# Разрешаем CORS только с доверенных источников (можно расширить)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # для продакшена лучше указать конкретные домены
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class Item(BaseModel):
    id: int | str
    title: str
    description: str


class BatchRequest(BaseModel):
    items: List[Item]


@app.post("/predict_batch")
def predict_batch(batch: BatchRequest):
    logging.info(f"/predict_batch request: {len(batch.items)} items")
    if _model is None:
        logging.error("Model not loaded; train first")
        return {"error": "model not loaded; train first"}
    try:
        df = pd.DataFrame([item.dict() for item in batch.items])
        proba = _model.predict_proba(df)[:, 1]
        thr = getattr(_model, "best_threshold_", 0.5)
        labels = (proba >= thr).astype(int)
        results = [
            {"id": item.id, "label": int(label), "probability": float(p)}
            for item, label, p in zip(batch.items, labels, proba)
        ]
        return {"results": results}
    except Exception as e:
        logging.exception(f"Batch prediction error: {e}")
        return {"error": str(e)}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _model is not None}


@app.post("/predict")
def predict_item(item: Item):
    logging.info(f"/predict request: {item}")
    if _model is None:
        logging.error("Model not loaded; train first")
        return {"error": "model not loaded; train first"}
    try:
        df = pd.DataFrame([item.dict()])
        p = float(_model.predict_proba(df)[:, 1][0])
        label = int(p >= getattr(_model, "best_threshold_", 0.5))
        logging.info(f"Prediction: id={item.id}, label={label}, probability={p:.4f}")
        return {"id": item.id, "label": label, "probability": p}
    except Exception as e:
        logging.exception(f"Prediction error: {e}")
        return {"error": str(e)}
