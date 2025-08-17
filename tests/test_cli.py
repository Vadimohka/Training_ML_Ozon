import os
import sys
import subprocess
def test_cli_train_predict():
    train_csv = (
        "data/train_augmented.csv"
        if os.path.exists("data/train_augmented.csv")
        else "data/train_example.csv"
    )
    out_dir = "artifacts_test_cli"
    python_bin = sys.executable
    # train
    res = subprocess.run([
        python_bin, "-m", "src.cli", "train",
        "--train_csv", train_csv,
        "--out_dir", out_dir,
        "--no-clip", "--no-anomaly", "--no-meta"
    ], capture_output=True, text=True)
    assert res.returncode == 0, f"CLI train failed: {res.stderr}"
    # predict
    out_csv = "predictions_test_cli.csv"
    res = subprocess.run([
        python_bin, "-m", "src.cli", "predict",
        "--input_csv", train_csv,
        "--artifacts_dir", out_dir,
        "--out_csv", out_csv
    ], capture_output=True, text=True)
    assert res.returncode == 0, f"CLI predict failed: {res.stderr}"
    assert os.path.exists(out_csv)
