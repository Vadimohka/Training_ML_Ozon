"""
Пример: визуализация предсказаний и изображений через FiftyOne
"""

import os

import fiftyone as fo
import fiftyone.core.labels as fol
import pandas as pd

# Путь к CSV с предсказаниями (id, label, probability, image_path)
pred_csv = "predictions.csv"
img_dir = "images"  # если изображения лежат в отдельной папке

df = pd.read_csv(pred_csv)
samples = []
for _, row in df.iterrows():
    img_path = row.get("image_path")
    if img_path and os.path.exists(img_path):
        filepath = img_path
    elif os.path.exists(os.path.join(img_dir, str(row["id"]) + ".jpg")):
        filepath = os.path.join(img_dir, str(row["id"]) + ".jpg")
    else:
        filepath = None
    sample = fo.Sample(
        filepath=filepath,
        tags=["predicted" if row["label"] else "normal"],
        ground_truth=None,
        predictions=fol.Classification(
            label=str(row["label"]), confidence=row.get("probability", 0)
        ),
        id=row["id"],
    )
    samples.append(sample)

# Создаём датасет и открываем сессию
name = "predictions_view"
dataset = fo.Dataset(name)
dataset.add_samples(samples)
session = fo.launch_app(dataset)
session.wait()
