import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from src.features import AnomalyFeats, ImageCLIPFeats, MetaFeats, TextFeats


def test_text_feats():
    df = pd.DataFrame(
        {
            "title": ["Test product", "Another"],
            "description": ["Description here", "Second desc"],
        }
    )
    tf = TextFeats(min_df=1)
    tf.fit(df)
    X = tf.transform(df)
    assert X.shape[0] == 2
    assert X.shape[1] > 0


def test_meta_feats():
    df = pd.DataFrame(
        {
            "title": ["BrandX", "BrandY"],
            "description": ["desc1", "desc2"],
            "brand": ["BrandX", "BrandZ"],
            "price": [100, 200],
        }
    )
    mf = MetaFeats()
    mf.fit(df)
    X = mf.transform(df)
    assert X.shape == (2, 3)


# Тест для аномалийных признаков (PyOD)
def test_anomaly_feats():
    # Используем больше строк для устойчивости PyOD
    df = pd.DataFrame(
        {
            "title": ["A"] * 10,
            "description": ["desc"] * 10,
            "price": [100, 120, 130, 150, 170, 200, 10000, 110, 115, 105],
        }
    )
    af = AnomalyFeats()
    af.fit(df)
    X = af.transform(df)
    assert X.shape == (10, 1)
    # Проверяем, что оценки не все одинаковые (есть аномалия)
    assert len(set(X.toarray().flatten())) > 1


# Тест для ImageCLIPFeats (работает даже если нет файлов)
def test_clip_feats_handles_missing_images():
    df = pd.DataFrame(
        {
            "title": ["A"],
            "description": ["desc"],
            "image_path": ["nonexistent.jpg"],
        }
    )
    clip_feats = ImageCLIPFeats()
    clip_feats.fit(df)
    X = clip_feats.transform(df)
    assert X.shape[0] == 1
    assert X.shape[1] == 512
    assert np.allclose(X.toarray(), 0)  # если файла нет, эмбеддинг нулевой


@pytest.mark.skipif(not hasattr(ImageCLIPFeats, "fit"), reason="CLIP not available")
def test_clip_feats_with_real_image():
    try:
        from PIL import Image

        img = Image.new("RGB", (32, 32), color="red")
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            img.save(tmp.name)
            df = pd.DataFrame(
                {
                    "title": ["A"],
                    "description": ["desc"],
                    "image_path": [tmp.name],
                }
            )
            clip_feats = ImageCLIPFeats()
            clip_feats.fit(df)
            X = clip_feats.transform(df)
            assert X.shape[0] == 1
            assert X.shape[1] == 512
    finally:
        if "tmp" in locals():
            os.remove(tmp.name)
