import os
import random

import joblib
import numpy as np


def set_seeds(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)


def save(obj, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(obj, path)


def load(path: str):
    return joblib.load(path)
