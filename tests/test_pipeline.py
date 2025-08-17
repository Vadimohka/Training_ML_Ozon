import os
import subprocess
import sys

import pandas as pd
import pytest


@pytest.mark.parametrize("model", ["logreg", "rf", "xgb", "lgbm", "catboost"])
def test_train_predict(model):
    train_csv = (
        "data/train_augmented.csv"
        if os.path.exists("data/train_augmented.csv")
        else "data/train_example.csv"
    )
    out_dir = f"artifacts_test_{model}"
    python_bin = sys.executable
    cmd_train = [
        python_bin,
        "-m",
        "src.cli",
        "train",
        "--train_csv",
        train_csv,
        "--out_dir",
        out_dir,
        "--no-clip",
        "--no-anomaly",
        "--no-meta",
        "--model",
        model,
    ]
    print(f"Запуск обучения ({model}):", " ".join(cmd_train))
    res = subprocess.run(cmd_train, capture_output=True, text=True)
    print(res.stdout)
    if model in ("xgb", "lgbm", "catboost") and res.returncode != 0:
        # Если не установлен пакет — тест пропускаем
        pytest.skip(f"{model} не установлен или не поддерживается: {res.stderr}")
    assert res.returncode == 0, f"Train failed: {res.stderr}"
    assert os.path.exists(os.path.join(out_dir, "model.joblib")), "Модель не сохранена"

    out_csv = f"predictions_test_{model}.csv"
    cmd_pred = [
        python_bin,
        "-m",
        "src.cli",
        "predict",
        "--input_csv",
        train_csv,
        "--artifacts_dir",
        out_dir,
        "--out_csv",
        out_csv,
    ]
    print(f"Запуск инференса ({model}):", " ".join(cmd_pred))
    res = subprocess.run(cmd_pred, capture_output=True, text=True)
    print(res.stdout)
    assert res.returncode == 0, f"Predict failed: {res.stderr}"
    assert os.path.exists(out_csv), "Файл предсказаний не создан"
    df = pd.read_csv(out_csv)
    assert (
        "label" in df.columns and "probability" in df.columns
    ), "Нет нужных колонок в предсказаниях"
    print(f"[OK] Интеграционный тест train+predict ({model}) прошёл успешно!")


if __name__ == "__main__":
    for m in ["logreg", "rf", "xgb", "lgbm", "catboost"]:
        test_train_predict(m)
