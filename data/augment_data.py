import itertools
import os
import random

import pandas as pd

SYNONYMS = {
    "оригинал": ["оригинальные", "настоящие", "подлинные"],
    "копия": ["реплика", "подделка", "имитация", "фейк"],
    "кроссовки": ["обувь", "ботинки", "шузи"],
    "мужские": ["муж", "мужчинам", "мужской"],
    "женские": ["жен", "женщинам", "женский"],
}


def random_typo(s):
    # Вставляет случайную опечатку в строку
    if len(s) < 4:
        return s
    i = random.randint(1, len(s) - 2)
    return s[:i] + random.choice("йцукенгшщзхъфывапролджэячсмитьбю") + s[i + 1 :]


def augment_row(row):
    # Генерирует варианты title/description с синонимами и опечатками
    titles = [row["title"]]
    descs = [row["description"]]
    for word, syns in SYNONYMS.items():
        if word in row["title"]:
            titles += [row["title"].replace(word, s) for s in syns]
        if word in row["description"]:
            descs += [row["description"].replace(word, s) for s in syns]
    # Добавим опечатки
    titles += [random_typo(row["title"])]
    descs += [random_typo(row["description"])]
    # Декартово произведение
    for t, d in itertools.product(set(titles), set(descs)):
        yield {**row, "title": t, "description": d}


def main():
    src = "data/train_example.csv"
    out = "data/train_augmented.csv"
    df = pd.read_csv(src)
    rows = []
    for _, row in df.iterrows():
        for aug in augment_row(row):
            rows.append(aug)
    aug_df = pd.DataFrame(rows)
    # Перемешать и оставить не более 1000 строк (чтобы не раздувать)
    aug_df = aug_df.sample(frac=1, random_state=42).reset_index(drop=True)
    aug_df = aug_df.head(1000)
    aug_df.to_csv(out, index=False)
    print(f"Сгенерировано {len(aug_df)} строк -> {out}")


if __name__ == "__main__":
    main()
