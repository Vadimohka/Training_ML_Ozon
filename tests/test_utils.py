import os
import tempfile
import numpy as np
from src import utils
def test_set_seeds():
    utils.set_seeds(123)
    a = np.random.rand()
    utils.set_seeds(123)
    b = np.random.rand()
    assert a == b, "set_seeds не детерминирует random/np.random"

def test_save_and_load():
    arr = np.arange(5)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "obj.joblib")
        utils.save(arr, path)
        arr2 = utils.load(path)
        assert np.all(arr == arr2)
