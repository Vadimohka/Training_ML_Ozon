import argparse
import os

import pandas as pd

from .schemas import REQUIRED_COLUMNS
from .utils import load


def predict(args):
    df = pd.read_csv(args.input_csv)
    miss = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if miss:
        raise ValueError(f"Missing: {miss}")
    model = load(os.path.join(args.artifacts_dir, "model.joblib"))
    # Для LGBM: согласуем признаки только если модель действительно LGBM
    feature_names_path = os.path.join(args.artifacts_dir, "feature_names.txt")
    if os.path.exists(feature_names_path):
        with open(feature_names_path, "r", encoding="utf-8") as f:
            feat_names = [line.strip() for line in f if line.strip()]
        # Проверяем, что это LGBM
        is_lgbm = False
        if hasattr(model, "named_steps") and "lgbm" in str(model.named_steps.get("clf", "")).lower():
            is_lgbm = True
        elif hasattr(model, "steps") and any(
            "lgbm" in str(step[0]).lower() for step in getattr(model, "steps", [])
        ):
            is_lgbm = True
        if is_lgbm:
            import logging
            try:
                df = df[[c for c in feat_names if c in df.columns]]
            except Exception as e:
                logging.error(f"Feature alignment failed: {e}")
    proba = model.predict_proba(df)[:, 1]
    thr = getattr(model, "best_threshold_", 0.5)
    yhat = (proba >= thr).astype(int)
    out = pd.DataFrame({"id": df["id"], "label": yhat, "probability": proba.clip(0, 1)})
    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    out.to_csv(args.out_csv, index=False)
    print(f"-> {args.out_csv} [{len(out)} rows]")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_csv", required=True)
    ap.add_argument("--artifacts_dir", default="artifacts")
    ap.add_argument("--out_csv", default="predictions.csv")
    args = ap.parse_args()
    predict(args)
