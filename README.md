## Быстрый старт с Git и .gitignore

В проекте присутствует файл `.gitignore`, который исключает из индексации:
- временные и кэш-файлы Python (`__pycache__`, *.pyc, .venv/ и др.)
- артефакты моделей и предсказаний (`artifacts*/`, `predictions_test*.csv`)
- логи, данные DVC, MLflow, Docker, VSCode, системные файлы

**Рекомендация:**
Перед первым коммитом убедитесь, что все чувствительные и временные файлы не попали в репозиторий. Для этого выполните:
```sh
git status
```
Если что-то лишнее — добавьте в `.gitignore`.

---

## DVC: Быстрая работа с удалёнными хранилищами

### Пример настройки remote для S3
```sh
dvc remote add -d myremote s3://mybucket/path
dvc remote modify myremote access_key_id <ACCESS_KEY>
dvc remote modify myremote secret_access_key <SECRET_KEY>
dvc remote modify myremote region us-east-1
```

### Пример настройки remote для Google Drive
```sh
dvc remote add -d gdrive gdrive://<folder-id>
```

### Быстрая выгрузка/загрузка артефактов
- Выгрузить: `dvc push`
- Загрузить: `dvc pull`

### Скрипт для быстрой синхронизации (tools/dvc_sync.py)
```python
import os
os.system('dvc pull && dvc push')
print('DVC sync complete!')
```

---
## Monitoring & Alerting

### Пример алерта Prometheus (Alertmanager)
```yaml
groups:
	- name: api-alerts
		rules:
			- alert: HighErrorRate
				expr: sum(rate(http_request_total{status=~"5.."}[5m])) by (job) > 1
				for: 5m
				labels:
					severity: critical
				annotations:
					summary: "High 5xx error rate on API"
```

### Интеграция Sentry
Для алертов по ошибкам установите переменную окружения `SENTRY_DSN` (см. https://sentry.io/). Все ошибки автоматически отправляются в Sentry.

### Экспорт метрик в Grafana
1. Добавьте Prometheus как datasource в Grafana.
2. Постройте дашборд по метрикам с endpoint `/metrics/prometheus`.
3. Пример запроса: `sum(rate(http_request_duration_seconds_count[1m])) by (method)`

---
## Автоматизация и производительность

### Makefile
В проекте есть Makefile для автоматизации:

- `make all` — линтинг, форматирование, тесты, security, pre-commit
- `make profile` — профилирование времени/памяти при обучении
- `make security` — проверка безопасности (bandit)
- `make pre-commit` — запуск всех хуков
- `make deploy` — автосборка и запуск API
- `make docs` — генерация PDF-документации из README (если есть pandoc)

### Генератор примеров API
В папке `tools/` есть интерактивный скрипт `api_examples.py` для генерации и отправки примеров запросов к API:

```sh
python tools/api_examples.py
```

### Документация
Вся документация — в README.md. Для PDF-версии используйте:
```sh
make docs
```

---
# Badges
![build](https://github.com/<your-username>/<your-repo>/actions/workflows/ci.yml/badge.svg)
![deploy](https://github.com/<your-username>/<your-repo>/actions/workflows/deploy.yml/badge.svg)

## Примеры запросов к API

### Предсказание одного объекта
```bash
curl -X POST "http://localhost:8000/predict" \
	-H "Content-Type: application/json" \
	-d '{"id": 1, "title": "Adidas Originals", "description": "Кроссовки мужские"}'
```

### Batch-предсказание
```bash
curl -X POST "http://localhost:8000/predict_batch" \
	-H "Content-Type: application/json" \
	-d '{"items": [
		{"id": 1, "title": "Adidas Originals", "description": "Кроссовки мужские"},
		{"id": 2, "title": "Nike Air", "description": "Оригинальные кроссовки Nike"}
	]}'
```

### Метрики и мониторинг
```bash
curl http://localhost:8000/metrics
curl http://localhost:8000/metrics/prometheus
```

### Healthcheck
```bash
curl http://localhost:8000/health
```

## FAQ

**Q: Как обучить модель в Google Colab и скачать для деплоя?**
A: Используйте colab_train_export.ipynb — он содержит все шаги для обучения и экспорта модели.

**Q: Как добавить новые признаки или модели?**
A: Добавьте класс в src/features.py или реализуйте новый pipeline в src/train.py, затем используйте --model в CLI.

**Q: Как деплоить API в облако?**
A: Используйте DockerHub-образ, автосборка происходит через GitHub Actions. Запустите контейнер в любом облаке (Yandex.Cloud, AWS, GCP, Azure).

**Q: Как мониторить и получать алерты?**
A: Метрики доступны на /metrics и /metrics/prometheus. Для алертов используйте Sentry (переменная окружения SENTRY_DSN).

**Q: Как версионировать данные и модели?**
A: Используйте DVC (см. dvc.yaml и команды в README).

## Troubleshooting

- **Ошибка ModuleNotFoundError:** Убедитесь, что используете правильный python (venv) и установлены все зависимости из requirements.txt.
- **Модель делает константные предсказания:** Проверьте качество и разнообразие данных, используйте аугментацию.
- **Ошибка кросс-валидации (not enough samples):** Увеличьте количество примеров каждого класса.
- **API не стартует (model not loaded):** Сначала обучите модель и убедитесь, что model.joblib лежит в папке artifacts.
- **Проблемы с Docker:** Проверьте, что Dockerfile и compose.yaml актуальны, используйте свежий requirements.txt.
- **Проблемы с Colab:** Установите все зависимости через !pip install, загрузите данные через форму или Google Drive.
## Экономия ресурсов и lightweight-режим

### Примеры запуска с отключением фичей

- Только текстовые признаки (минимум памяти/CPU):
	```sh
	python -m src.cli train --train_csv data/train_example.csv --out_dir artifacts --no-meta --no-anomaly --no-clip
	```
- Текст + мета (без аномалий и CLIP):
	```sh
	python -m src.cli train --train_csv data/train_example.csv --out_dir artifacts --no-anomaly --no-clip
	```
- Текст + мета + аномалии (без CLIP):
	```sh
	python -m src.cli train --train_csv data/train_example.csv --out_dir artifacts --no-clip
	```

Проект работает на минимальных ресурсах: все heavy-зависимости (torch, clip, fiftyone) опциональны. Если они не установлены, мультимодальные фичи (CLIP) автоматически отключаются, pipeline работает только с текстом и табличными данными.

**Рекомендации:**
- Для экономии памяти уменьшайте max_features в TextFeats/MetaFeats.
- Не устанавливайте torch/clip, если не нужны эмбеддинги изображений.
- Используйте только CPU, уменьшайте batch-size при обработке больших датасетов.
- Для визуализации ошибок используйте только при необходимости (fiftyone не обязателен).

**Запуск lightweight-режима:**
```sh
pip uninstall torch clip-by-openai fiftyone -y
python -m src.cli train --train_csv data/train_example.csv --out_dir artifacts
```

## Мониторинг и логирование

В API реализовано логирование всех запросов и ошибок (stdout, INFO/ERROR). Для production рекомендуется собирать логи через Docker/Cloud и настраивать алерты на ошибки.

**Пример логов:**
```
2025-08-17 12:00:00 INFO /predict request: id=1, ...
2025-08-17 12:00:00 INFO Prediction: id=1, label=0, probability=0.98
2025-08-17 12:01:00 ERROR Model not loaded; train first
2025-08-17 12:02:00 ERROR Prediction error: ...
```

**Рекомендация:**
- Для сбора ошибок используйте Sentry, Prometheus, ELK или облачные сервисы мониторинга.
## Production-деплой API

API FastAPI теперь защищён CORS и ограничением размера запроса (2MB). Для production используется оптимизированный Dockerfile с запуском uvicorn в многопроцессорном режиме и healthcheck.

**Запуск production-сервера:**
```sh
docker build -t gpt1-api .
docker run -p 8000:8000 gpt1-api
```
или через compose:
```sh
docker compose up --build api
```
Swagger UI: http://localhost:8000/docs

**Рекомендация:**
- Для публичного доступа укажите конкретные домены в allow_origins (CORS)
- Используйте reverse proxy (nginx) для HTTPS и rate limiting
# GPT-1 Anti-Counterfeit Baseline

## Описание

Этот проект — воспроизводимый baseline ML-пайплайн для автоматического выявления контрафакта по тексту и метаданным товара. Поддерживает обучение, инференс и API (FastAPI). Запуск возможен как через Docker, так и локально.

---

## Структура проекта

- `src/` — основной код (CLI, фичи, обучение, инференс, схемы)
- `api/` — FastAPI-сервер (если требуется API)
- `tests/` — unit-тесты
- `Dockerfile`, `compose.yaml` — контейнеризация
- `requirements.txt`, `pyproject.toml` — зависимости и настройки инструментов

---

## Быстрый старт

### Makefile: автоматизация команд

Для удобства добавлен Makefile с основными командами:

```sh
make train      # обучение
make predict    # инференс
make test       # тесты
make lint       # проверка стиля
make format     # автоформатирование
make mlflow     # запуск MLflow UI
make dvc-init   # инициализация DVC
make dvc-push   # отправка данных/моделей в remote
make dvc-pull   # загрузка данных/моделей
make fiftyone   # запуск визуализации FiftyOne
```


### Новое: Мультимодальные фичи (CLIP)

В пайплайн добавлен автоматический извлекатель эмбеддингов изображений через OpenAI CLIP (ViT-B/32). Если в данных есть колонка `image_path` с путями к изображениям, они будут автоматически преобразованы в векторные признаки и учтены при обучении модели.

**Требования:**
- Для ускорения рекомендуется запускать на GPU (CUDA), но работает и на CPU.
- Поддерживаются любые форматы изображений, которые открывает PIL.

### Новое: Визуализация ошибок через FiftyOne

FiftyOne позволяет интерактивно анализировать предсказания модели, находить ошибки и аномалии, просматривать изображения и метаданные.

**Быстрый старт:**
```sh
python -m fiftyone
```
или используйте пример скрипта для загрузки предсказаний и изображений в сессию FiftyOne.

**Подробнее:** https://voxel51.com/docs/fiftyone/

### Новое: Версионирование данных и моделей через DVC

DVC позволяет отслеживать версии датасетов и артефактов моделей, делая эксперименты воспроизводимыми и удобными для командной работы.

**Быстрый старт:**

1. Инициализация DVC:
	```sh
	dvc init
	```
2. Добавление данных под контроль версий:
	```sh
	dvc add data/train.csv
	git add data/train.csv.dvc .gitignore
	git commit -m "Add train data to DVC"
	```
3. Синхронизация с удалённым хранилищем (например, S3, Google Drive):
	```sh
	dvc remote add -d myremote <url>
	dvc push
	```

**Подробнее:** https://dvc.org/doc/start

### Новое: Трекинг экспериментов через MLflow

В проект интегрирован MLflow — теперь все параметры, метрики и артефакты обучения логируются автоматически. Для просмотра истории экспериментов запустите:

```sh
mlflow ui
```

и откройте http://localhost:5000 в браузере.

Каждый запуск обучения (`train`) будет отображаться как отдельный эксперимент с параметрами, F1-метрикой и моделью.
### Новое: Аномалийные признаки (PyOD)

В пайплайн добавлен автоматический поиск аномалий в табличных данных с помощью PyOD (IsolationForest). Это позволяет выявлять нетипичные товары даже без явных признаков контрафакта.
### 1. Запуск через Docker (рекомендуется)

1. Соберите и запустите контейнер:
	```sh
	docker compose up --build api -d
	```
2. Для обучения:
	```sh
	docker compose run --rm api python -m src.cli train --train_csv /app/your_train.csv --out_dir /app/artifacts
	```
3. Для инференса:
	```sh
	docker compose run --rm api python -m src.cli predict --input_csv /app/your_test.csv --artifacts_dir /app/artifacts --out_csv /app/predictions.csv
	```

> Файлы должны быть внутри папки проекта или смонтированы в контейнер.

### 2. Локальный запуск (Python 3.13)

1. Установите зависимости:
	```sh
	pip install -r requirements.txt
	```
2. Обучение:
	```sh
	python -m src.cli train --train_csv your_train.csv --out_dir artifacts
	```
3. Инференс:
	```sh
	python -m src.cli predict --input_csv your_test.csv --artifacts_dir artifacts --out_csv predictions.csv
	```

### 3. API (FastAPI)

1. Запустите сервер:
	```sh
	docker compose up --build api
	```
	или
	```sh
	uvicorn api.app:app --reload
	```
2. Откройте Swagger UI: http://localhost:8000/docs

---

## Описание CLI

- `train` — обучение модели
  - `--train_csv` — путь к CSV с обучающими данными (обязателен)
  - `--out_dir` — папка для артефактов (по умолчанию: artifacts)
- `predict` — инференс
  - `--input_csv` — путь к CSV для предсказаний (обязателен)
  - `--artifacts_dir` — папка с моделью (по умолчанию: artifacts)
  - `--out_csv` — куда сохранить предсказания (по умолчанию: predictions.csv)

---

## Формат данных

- Для обучения: CSV с колонками `id`, `title`, `description`, `label` (+ опционально: `brand`, `category`, `price`, `seller_id`, `image_path`, `ocr_text`)
- Для инференса: CSV с колонками `id`, `title`, `description` (+ опционально: остальные)

**Пример:**
```csv
id,title,description,label,brand,price,image_path
1,Adidas Originals,Кроссовки мужские,0,Adidas,7990,images/1.jpg
2,Adibas Replica,Кроссовки "Adibas" топ-копия,1,Adibas,1990,images/2.jpg
3,Nike Air,Оригинальные кроссовки Nike,0,Nike,8990,images/3.jpg
4,Nike Like,Кроссовки Nike style,1,Nike,2490,images/4.jpg
5,NoBrand,Дешевые кроссовки,1,,990,images/5.jpg
```
## DVC: автоматизация пайплайна

В проекте есть пример dvc.yaml для автоматизации обучения и инференса:

```yaml
stages:
	train:
		cmd: python -m src.cli train --train_csv data/train_example.csv --out_dir artifacts
		deps:
			- data/train_example.csv
			- src/
		outs:
			- artifacts/model.joblib
	predict:
		cmd: python -m src.cli predict --input_csv data/train_example.csv --artifacts_dir artifacts --out_csv predictions.csv
		deps:
			- artifacts/model.joblib
			- data/train_example.csv
		outs:
			- predictions.csv
```

Запуск всего пайплайна одной командой:
```sh
dvc repro
```

---

## Фичи и модель

- TF-IDF по тексту (title+description)
- Метапризнаки: схожесть бренда и названия, подозрительные токены, MAD-скор по цене
- **Аномалийные признаки (PyOD IsolationForest):** автоматическое выявление нетипичных товаров по числовым данным (например, price)
- Логистическая регрессия с калибровкой вероятностей
- Кросс-валидация с подбором F1-оптимального порога
- Групповые разбиения по seller/brand/category для честной оценки
- (Опционально) OCR и CLIP (текст↔картинка)

---

## Тесты и качество кода

## Визуализация предсказаний через FiftyOne

В папке `tools/` есть пример скрипта `fiftyone_viz.py` для визуализации предсказаний и изображений:

```sh
python tools/fiftyone_viz.py
```
Скрипт автоматически создаёт интерактивную сессию для анализа ошибок и аномалий.

- Запуск тестов:
  ```sh
  pytest tests
  ```
- Проверка стиля:
  ```sh
  flake8 src tests
  black src tests --check
  isort src tests --check-only
  ```
- Автоматическая проверка при push/pull request (GitHub Actions)

---

## Контакты и поддержка

- Вопросы и баги — через Issues или Pull Requests
- Для расширения baseline: добавляйте новые фичи, модели, улучшайте пайплайн!