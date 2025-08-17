# Скрипт-генератор примеров запросов к API

import json

import requests

API_URL = "http://localhost:8000"

examples = [
    {
        "desc": "Одиночное предсказание",
        "endpoint": "/predict",
        "data": {"id": 1, "title": "Adidas Originals", "description": "Кроссовки мужские"},
    },
    {
        "desc": "Batch-предсказание",
        "endpoint": "/predict_batch",
        "data": {
            "items": [
                {"id": 1, "title": "Adidas Originals", "description": "Кроссовки мужские"},
                {"id": 2, "title": "Nike Air", "description": "Оригинальные кроссовки Nike"},
            ]
        },
    },
    {"desc": "Метрики Prometheus", "endpoint": "/metrics/prometheus", "data": None},
    {"desc": "Healthcheck", "endpoint": "/health", "data": None},
]


def main():
    for ex in examples:
        print(f"\n=== {ex['desc']} ===")
        url = API_URL + ex["endpoint"]
        if ex["data"] is not None:
            resp = requests.post(url, json=ex["data"])
            print(f"POST {url}\nRequest: {json.dumps(ex['data'], ensure_ascii=False)}")
        else:
            resp = requests.get(url)
            print(f"GET {url}")
        print(f"Status: {resp.status_code}")
        print(f"Response: {resp.text[:500]}")


if __name__ == "__main__":
    main()
