import os
import re

import numpy as np
import pandas as pd


from pyod.models.iforest import IForest
from rapidfuzz import fuzz
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import StandardScaler
_clip_available = None

SUSPECT = [
    "реплика",
    "копия",
    "oem",
    "aaa",
    "grade a",
    "premium replica",
    "совместим",
    "style",
    "like",
    "as original",
]


def _clean(s: str) -> str:
    s = (s or "").lower()
    s = re.sub(r"<[^>]+>", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _concat(df):
    return (df["title"].fillna("") + " " + df["description"].fillna("")).map(_clean)


class TextFeats(BaseEstimator, TransformerMixin):
    def __init__(self, min_df=1, word_ng=(1, 2), char_ng=(3, 5)):
        self.min_df = min_df
        self.word_ng = word_ng
        self.char_ng = char_ng
        self.w = TfidfVectorizer(ngram_range=tuple(word_ng), min_df=min_df, max_features=200_000)
        self.c = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=tuple(char_ng),
            min_df=min_df,
            max_features=100_000,
        )

    def fit(self, X, y=None):
        s = _concat(X)
        self.w.fit(s)
        self.c.fit(s)
        return self

    def transform(self, X):
        s = _concat(X)
        return sparse.hstack([self.w.transform(s), self.c.transform(s)]).tocsr()


class MetaFeats(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.scaler = StandardScaler()
        # Fit with zeros just to initialize shape; scaler will be fitted on transform call that passes numpy
        return self

    def transform(self, X):
        txt = _concat(X)
        brand = X["brand"] if "brand" in X.columns else pd.Series([""] * len(X))
        price = (
            X["price"].astype(float)
            if "price" in X.columns
            else pd.Series([0.0] * len(X), dtype=float)
        )
        brand_sim = np.array(
            [fuzz.token_set_ratio(str(b or ""), t) for b, t in zip(brand, txt)], dtype=float
        )
        sus = np.array([sum(1 for tok in SUSPECT if tok in t) for t in txt], dtype=float)
        price_arr = price.fillna(0.0).to_numpy(dtype=float)
        M = np.vstack([brand_sim, sus, price_arr]).T
        M = self.scaler.fit_transform(M)
        return sparse.csr_matrix(M)


class AnomalyFeats(BaseEstimator, TransformerMixin):
    """Генерирует аномалийные признаки по табличным данным с помощью IsolationForest (PyOD)."""

    def __init__(self):
        self.model = IForest(contamination=0.05, random_state=42)
        self.fitted = False

    def fit(self, X, y=None):
        feats = []
        if "price" in X.columns:
            feats.append(X["price"].fillna(0.0).astype(float).values.reshape(-1, 1))
        if feats:
            arr = np.hstack(feats)
            self.model.fit(arr)
            self.fitted = True
        return self

    def transform(self, X):
        feats = []
        if "price" in X.columns:
            feats.append(X["price"].fillna(0.0).astype(float).values.reshape(-1, 1))
        if feats and self.fitted:
            arr = np.hstack(feats)
            scores = self.model.decision_function(arr).reshape(-1, 1)
            return sparse.csr_matrix(scores)
        return sparse.csr_matrix(np.zeros((len(X), 1)))


class ImageCLIPFeats(BaseEstimator, TransformerMixin):
    """Генерирует эмбеддинги изображений через OpenAI CLIP (ViT-B/32)."""

    def __init__(self, image_col="image_path", device=None):
        self.image_col = image_col
        self.device = device
        self.model = None
        self.preprocess = None
        self._clip_available = None

    def fit(self, X, y=None):
        try:
            import torch
            import clip
        except ImportError:
            self._clip_available = False
            return self
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.preprocess = clip.load("ViT-B/32", device=self.device)
        self._clip_available = True
        return self

    def transform(self, X):
        try:
            import torch
            import clip
            from PIL import Image
        except ImportError:
            return sparse.csr_matrix(np.zeros((len(X), 512)))
        if not getattr(self, "_clip_available", False):
            return sparse.csr_matrix(np.zeros((len(X), 512)))
        if self.model is None or self.preprocess is None:
            self.model, self.preprocess = clip.load("ViT-B/32", device=self.device)
        paths = X[self.image_col] if self.image_col in X.columns else [None] * len(X)
        feats = []
        for p in paths:
            if p and os.path.exists(p):
                try:
                    img = Image.open(p).convert("RGB")
                    img_tensor = self.preprocess(img).unsqueeze(0).to(self.device)
                    with torch.no_grad():
                        emb = self.model.encode_image(img_tensor).cpu().numpy().flatten()
                except Exception as e:
                    # Логируем ошибку загрузки изображения
                    import logging
                    logging.warning(f"CLIP image error: {e}")
                    emb = np.zeros(512)
            else:
                emb = np.zeros(512)
            feats.append(emb)
        return sparse.csr_matrix(np.vstack(feats))


def build_union(use_meta=True, use_anomaly=True, use_clip=True):
    feats = [
        ("text", TextFeats()),
    ]
    if use_meta:
        feats.append(("meta", MetaFeats()))
    if use_anomaly:
        feats.append(("anomaly", AnomalyFeats()))
    if use_clip:
        feats.append(("clip", ImageCLIPFeats()))
    return FeatureUnion(feats)
