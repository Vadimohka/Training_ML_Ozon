from sklearn.ensemble import RandomForestClassifier

try:
    from xgboost import XGBClassifier

    _xgb_available = True
except ImportError:
    _xgb_available = False

try:
    from lightgbm import LGBMClassifier

    _lgbm_available = True
except ImportError:
    _lgbm_available = False
try:
    from catboost import CatBoostClassifier

    _catboost_available = True
except ImportError:
    _catboost_available = False
import argparse
import os
import time
import tracemalloc

import mlflow
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, TunedThresholdClassifierCV
from sklearn.pipeline import Pipeline

from .features import build_union
from .schemas import LABEL_COLUMN, REQUIRED_COLUMNS
from .utils import save, set_seeds


def train(args):
    # SHAP объяснения (после обучения)
    def compute_shap(tuned, X, out_dir):
        import logging
        try:
            import shap
            est = tuned
            for attr in ["best_estimator_", "estimator", "estimator_"]:
                if hasattr(est, attr):
                    est = getattr(est, attr)
            if not hasattr(est, "named_steps"):
                return
            pipe = est
            feats = pipe.named_steps["feat"].transform(X)
            clf = pipe.named_steps["clf"]
            if hasattr(clf, "estimator"):
                clf = clf.estimator
            if hasattr(clf, "predict_proba"):
                explainer = shap.Explainer(clf, feats)
                shap_values = explainer(feats[:20])
                shap_path = os.path.join(out_dir, "shap_summary.png")
                shap.plots.beeswarm(shap_values, show=False)
                import matplotlib.pyplot as plt
                plt.savefig(shap_path, bbox_inches="tight")
                plt.close()
                logging.info(f"SHAP summary plot сохранён: {shap_path}")
        except Exception as e:
            logging.warning(f"SHAP explain failed: {e}")

    set_seeds(42)
    df = pd.read_csv(args.train_csv)
    for c in REQUIRED_COLUMNS + [LABEL_COLUMN]:
        if c not in df.columns:
            raise ValueError(f"Missing column: {c}")
    y = df[LABEL_COLUMN].astype(int).values

    # Передаём параметры отключения фичей
    use_meta = not getattr(args, "no_meta", False)
    use_anomaly = not getattr(args, "no_anomaly", False)
    use_clip = not getattr(args, "no_clip", False)
    do_profile = getattr(args, "profile", False)

    # Проверка на количество классов и примеров
    unique_classes, class_counts = np.unique(y, return_counts=True)
    if len(unique_classes) < 2:
        raise ValueError(
            (
                f"Недостаточно классов для обучения: найдено {len(unique_classes)} класс(ов) "
                f"({unique_classes}). Нужно минимум 2 класса."
            )
        )
    if np.any(class_counts < 2):
        msg = [
            f"Класс '{cls}' содержит только {cnt} пример(ов). Для кросс-валидации нужно минимум 2 на каждый класс."
            for cls, cnt in zip(unique_classes, class_counts)
            if cnt < 2
        ]
        raise ValueError("\n".join(msg))

    # Выбор базовой модели
    model_type = getattr(args, "model", "logreg")
    if model_type != "auto":
        if model_type == "logreg":
            base_clf = LogisticRegression(max_iter=2000, class_weight="balanced")
            param_grid = (
                {"clf__estimator__C": [0.1, 1, 10]} if getattr(args, "tune", False) else None
            )
        elif model_type == "rf":
            base_clf = RandomForestClassifier(
                n_estimators=100, n_jobs=-1, class_weight="balanced", random_state=42
            )
            param_grid = (
                {
                    "clf__estimator__n_estimators": [100, 200],
                    "clf__estimator__max_depth": [3, 5, 10],
                }
                if getattr(args, "tune", False)
                else None
            )
        elif model_type == "xgb":
            if not _xgb_available:
                raise ImportError("Для XGBoost установите пакет xgboost: pip install xgboost")
            base_clf = XGBClassifier(
                n_estimators=100, use_label_encoder=False, eval_metric="logloss", random_state=42
            )
            param_grid = (
                {
                    "clf__estimator__n_estimators": [100, 200],
                    "clf__estimator__max_depth": [3, 5, 10],
                }
                if getattr(args, "tune", False)
                else None
            )
        elif model_type == "lgbm":
            if not _lgbm_available:
                raise ImportError("Для LightGBM установите пакет lightgbm: pip install lightgbm")
            base_clf = LGBMClassifier(n_estimators=100, class_weight="balanced", random_state=42)
            param_grid = (
                {
                    "clf__estimator__n_estimators": [100, 200],
                    "clf__estimator__max_depth": [3, 5, 10],
                }
                if getattr(args, "tune", False)
                else None
            )
        elif model_type == "catboost":
            if not _catboost_available:
                raise ImportError("Для CatBoost установите пакет catboost: pip install catboost")
            base_clf = CatBoostClassifier(
                n_estimators=100, verbose=0, random_state=42, auto_class_weights="Balanced"
            )
            param_grid = (
                {"clf__estimator__n_estimators": [100, 200], "clf__estimator__depth": [3, 5, 10]}
                if getattr(args, "tune", False)
                else None
            )
        else:
            raise ValueError(f"Unknown model: {model_type}")
        models_to_try = [(model_type, base_clf, param_grid)]
    else:
        # Автоматический перебор всех моделей
        models_to_try = []
        models_to_try.append(
            (
                "logreg",
                LogisticRegression(max_iter=2000, class_weight="balanced"),
                {"clf__estimator__C": [0.1, 1, 10]} if getattr(args, "tune", False) else None,
            )
        )
        models_to_try.append(
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=100, n_jobs=-1, class_weight="balanced", random_state=42
                ),
                (
                    {
                        "clf__estimator__n_estimators": [100, 200],
                        "clf__estimator__max_depth": [3, 5, 10],
                    }
                    if getattr(args, "tune", False)
                    else None
                ),
            )
        )
        if _xgb_available:
            models_to_try.append(
                (
                    "xgb",
                    XGBClassifier(
                        n_estimators=100,
                        use_label_encoder=False,
                        eval_metric="logloss",
                        random_state=42,
                    ),
                    (
                        {
                            "clf__estimator__n_estimators": [100, 200],
                            "clf__estimator__max_depth": [3, 5, 10],
                        }
                        if getattr(args, "tune", False)
                        else None
                    ),
                )
            )
        if _lgbm_available:
            models_to_try.append(
                (
                    "lgbm",
                    LGBMClassifier(n_estimators=100, class_weight="balanced", random_state=42),
                    (
                        {
                            "clf__estimator__n_estimators": [100, 200],
                            "clf__estimator__max_depth": [3, 5, 10],
                        }
                        if getattr(args, "tune", False)
                        else None
                    ),
                )
            )
        if _catboost_available:
            models_to_try.append(
                (
                    "catboost",
                    CatBoostClassifier(
                        n_estimators=100, verbose=0, random_state=42, auto_class_weights="Balanced"
                    ),
                    (
                        {
                            "clf__estimator__n_estimators": [100, 200],
                            "clf__estimator__depth": [3, 5, 10],
                        }
                        if getattr(args, "tune", False)
                        else None
                    ),
                )
            )

    best_f1 = -1
    # best_model = None  # удалено как неиспользуемое
    best_name = None
    best_tuned = None
    for mname, base_clf, param_grid in models_to_try:
        pipe = Pipeline(
            [
                (
                    "feat",
                    build_union(use_meta=use_meta, use_anomaly=use_anomaly, use_clip=use_clip),
                ),
                (
                    "clf",
                    CalibratedClassifierCV(
                        estimator=base_clf,
                        method="isotonic",
                        cv=2,
                    ),
                ),
            ]
        )
        if getattr(args, "tune", False) and param_grid:
            search = GridSearchCV(pipe, param_grid, scoring="f1", cv=2, n_jobs=-1)
            tuned = TunedThresholdClassifierCV(estimator=search, scoring="f1", cv=2)
        else:
            tuned = TunedThresholdClassifierCV(estimator=pipe, scoring="f1", cv=2)
        import logging
        try:
            tuned.fit(df, y)
            y_pred = tuned.predict(df)
            from sklearn.metrics import f1_score
            f1 = f1_score(y, y_pred)
            logging.info(f"[AUTO] {mname}: F1={f1:.4f}")
            if f1 > best_f1:
                best_f1 = f1
                best_name = mname
                best_tuned = tuned
        except ValueError as e:
            logging.warning(f"[AUTO] {mname} failed: {e}")
            continue
    if model_type == "auto":
        if best_tuned is None:
            raise RuntimeError("Не удалось обучить ни одну модель!")
        tuned = best_tuned
    import logging
    logging.info(f"[AUTO] Лучшая модель: {best_name} (F1={best_f1:.4f})")

    if do_profile:
        tracemalloc.start()
        t0 = time.time()

    # --- обучение ---

    with mlflow.start_run():
        mlflow.log_param("train_csv", args.train_csv)
        mlflow.log_param("out_dir", args.out_dir)
        mlflow.log_param(
            "model",
            (
                f"{best_name if model_type == 'auto' else model_type}+CalibratedCV+meta={use_meta}"
                f"+anomaly={use_anomaly}+clip={use_clip}"
            ),
        )
        # Логируем метрики на трейне
        y_pred = tuned.predict(df)
        y_proba = tuned.predict_proba(df)[:, 1] if hasattr(tuned, "predict_proba") else None
        from sklearn.metrics import (
            f1_score,
            precision_score,
            recall_score,
            roc_auc_score,
        )

        f1 = f1_score(y, y_pred)
        precision = precision_score(y, y_pred)
        recall = recall_score(y, y_pred)
        mlflow.log_metric("f1_train", f1)
        mlflow.log_metric("precision_train", precision)
        mlflow.log_metric("recall_train", recall)
        if y_proba is not None and len(np.unique(y)) == 2:
            try:
                auc = roc_auc_score(y, y_proba)
                mlflow.log_metric("auc_train", auc)
            except Exception as e:
                import logging
                logging.warning(f"mlflow.log_metric failed: {e}")

        # Feature importance (если возможно)
        def get_importance(model):
            est = model
            for attr in ["best_estimator_", "estimator", "estimator_"]:
                if hasattr(est, attr):
                    est = getattr(est, attr)
            if hasattr(est, "named_steps"):
                clf = est.named_steps.get("clf")
                if hasattr(clf, "estimator"):
                    clf = clf.estimator
            else:
                clf = est
            if hasattr(clf, "coef_"):
                return clf.coef_.ravel()
            if hasattr(clf, "feature_importances_"):
                return clf.feature_importances_
            return None

        importances = get_importance(tuned)
        if importances is not None:
            try:
                n_importances = len(importances)
            except Exception:
                n_importances = None
            if n_importances is not None:
                feat_names = []
                try:
                    union = (
                        tuned.estimator.best_estimator_.named_steps["feat"]
                        if hasattr(tuned.estimator, "best_estimator_")
                        else tuned.estimator.named_steps["feat"]
                    )
                    for name, trans in union.transformer_list:
                        # Безопасно получаем имена признаков, не падаем на NotFittedError
                        if hasattr(trans, "w") and hasattr(trans.w, "get_feature_names_out"):
                            try:
                                feat_names += [f"{name}_w_{f}" for f in trans.w.get_feature_names_out()]
                            except Exception:
                                feat_names += []
                        if hasattr(trans, "c") and hasattr(trans.c, "get_feature_names_out"):
                            try:
                                feat_names += [f"{name}_c_{f}" for f in trans.c.get_feature_names_out()]
                            except Exception:
                                feat_names += []
                        if name == "meta":
                            feat_names += ["brand_sim", "sus", "price"]
                        if name == "anomaly":
                            feat_names += ["anomaly"]
                        if name == "clip":
                            feat_names += [f"clip_{i}" for i in range(512)]
                except Exception:
                    feat_names = [f"f{i}" for i in range(n_importances)]
                # Если длина не совпадает — заполняем фиктивными именами
                if len(feat_names) < n_importances:
                    feat_names += [f"f{i}" for i in range(len(feat_names), n_importances)]
                imp_df = pd.DataFrame(
                    {"feature": feat_names[: n_importances], "importance": importances}
                )
                imp_path = os.path.join(args.out_dir, "feature_importance.csv")
                imp_df.to_csv(imp_path, index=False)
                mlflow.log_artifact(imp_path)
                import logging
                logging.info(f"Feature importance сохранён: {imp_path}\nТоп-10 признаков:")
                logging.info(imp_df.sort_values("importance", ascending=False).head(10))
        # SHAP объяснения
        compute_shap(tuned, df, args.out_dir)
        # Сохраняем модель как артефакт
        os.makedirs(args.out_dir, exist_ok=True)
        model_path = os.path.join(args.out_dir, "model.joblib")
        # Сохраняем имена признаков для lgbm
        feature_names_path = os.path.join(args.out_dir, "feature_names.txt")
        try:
            union = (
                tuned.estimator.best_estimator_.named_steps["feat"]
                if hasattr(tuned.estimator, "best_estimator_")
                else tuned.estimator.named_steps["feat"]
            )
            all_feat_names = []
            for name, trans in union.transformer_list:
                if hasattr(trans, "w") and hasattr(trans.w, "get_feature_names_out"):
                    try:
                        all_feat_names += [f"{name}_w_{f}" for f in trans.w.get_feature_names_out()]
                    except Exception:
                        all_feat_names += []
                if hasattr(trans, "c") and hasattr(trans.c, "get_feature_names_out"):
                    try:
                        all_feat_names += [f"{name}_c_{f}" for f in trans.c.get_feature_names_out()]
                    except Exception:
                        all_feat_names += []
                if name == "meta":
                    all_feat_names += ["brand_sim", "sus", "price"]
                if name == "anomaly":
                    all_feat_names += ["anomaly"]
                if name == "clip":
                    all_feat_names += [f"clip_{i}" for i in range(512)]
            with open(feature_names_path, "w", encoding="utf-8") as f:
                for feat in all_feat_names:
                    f.write(feat + "\n")
        except Exception:
            import logging
            logging.warning("Не удалось сохранить feature_names.txt")
        save(tuned, model_path)
        mlflow.log_artifact(model_path)
        import logging
        logging.info(
            f"OK: trained -> {model_path} | F1={f1:.4f} | MLflow run: {mlflow.active_run().info.run_id}"
        )

    if do_profile:
        try:
            t1 = time.time()
            current, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            import logging
            logging.info(f"[PROFILE] Время обучения: {t1-t0:.2f} сек | Пик памяти: {peak/1024/1024:.2f} MB")
        except Exception as e:
            import logging
            logging.warning(f"[PROFILE] Не удалось получить статистику профилирования: {e}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_csv", required=True)
    ap.add_argument("--out_dir", default="artifacts")
    args = ap.parse_args()
    train(args)
