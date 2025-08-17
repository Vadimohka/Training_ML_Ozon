# Makefile для удобного запуска основных команд


.PHONY: train predict test lint format mlflow dvc-init dvc-push dvc-pull fiftyone profile security pre-commit all docs deploy
profile:
	python -m src.cli train --train_csv data/train.csv --out_dir artifacts --profile

security:
	bandit -r src

pre-commit:
	pre-commit run --all-files

all: lint format test security pre-commit

docs:
	pandoc README.md -o README.pdf || echo "Pandoc не установлен, пропущено."

deploy:
	docker compose up --build api -d
	echo "API поднят на http://localhost:8000"

train:
	python -m src.cli train --train_csv data/train.csv --out_dir artifacts

predict:
	python -m src.cli predict --input_csv data/test.csv --artifacts_dir artifacts --out_csv predictions.csv

test:
	pytest tests

lint:
	flake8 src tests

format:
	black src tests
	isort src tests

mlflow:
	mlflow ui

dvc-init:
	dvc init

dvc-push:
	dvc push

dvc-pull:
	dvc pull

fiftyone:
	python -m fiftyone
