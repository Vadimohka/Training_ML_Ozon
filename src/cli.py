import argparse

from .predict import predict
from .train import train


def main():
    ap = argparse.ArgumentParser(description="GPT-1 anti-counterfeit pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)

    tr = sub.add_parser("train")
    tr.add_argument("--train_csv", required=True)
    tr.add_argument("--out_dir", default="artifacts")
    tr.add_argument("--no-meta", action="store_true", help="Отключить мета-фичи (экономия)")
    tr.add_argument(
        "--no-anomaly", action="store_true", help="Отключить аномалийные фичи (экономия)"
    )
    tr.add_argument("--no-clip", action="store_true", help="Отключить CLIP-фичи (экономия)")
    tr.add_argument(
        "--profile", action="store_true", help="Профилировать время и память при обучении"
    )
    tr.add_argument(
        "--model",
        choices=["logreg", "rf", "xgb", "lgbm", "catboost", "auto"],
        default="logreg",
        help=(
            "Базовый классификатор: logreg (по умолчанию), rf (RandomForest), xgb (XGBoost), "
            "lgbm (LightGBM), catboost (CatBoost), auto (автовыбор по F1)"
        ),
    )
    tr.add_argument(
        "--tune",
        action="store_true",
        help="Включить автоматический подбор гиперпараметров (GridSearchCV)",
    )

    pr = sub.add_parser("predict")
    pr.add_argument("--input_csv", required=True)
    pr.add_argument("--artifacts_dir", default="artifacts")
    pr.add_argument("--out_csv", default="predictions.csv")

    args = ap.parse_args()
    if args.cmd == "train":
        train(args)
    else:
        predict(args)


if __name__ == "__main__":
    main()
