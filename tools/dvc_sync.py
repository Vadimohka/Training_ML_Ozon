# Быстрая синхронизация DVC-артефактов (pull + push)
import os

os.system("dvc pull && dvc push")
print("DVC sync complete!")
