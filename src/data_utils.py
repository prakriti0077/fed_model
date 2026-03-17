from __future__ import annotations

import csv
import random
from pathlib import Path


def load_dataset(path: str | Path) -> list[dict[str, object]]:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = []
        for row in reader:
            text = str(row.get("text", "")).strip()
            label = row.get("label")
            if not text or label is None:
                continue
            rows.append({"text": text, "label": int(label)})
    if not rows:
        raise ValueError(f"Dataset {path} is empty or invalid")
    return rows


def split_dataset(
    rows: list[dict[str, object]],
    test_size: float = 0.25,
    random_state: int = 42,
):
    rng = random.Random(random_state)
    grouped: dict[int, list[dict[str, object]]] = {0: [], 1: []}
    for row in rows:
        grouped[int(row["label"])].append(row)

    train_rows: list[dict[str, object]] = []
    test_rows: list[dict[str, object]] = []

    for label_rows in grouped.values():
        shuffled = label_rows[:]
        rng.shuffle(shuffled)
        split_index = max(1, int(len(shuffled) * (1 - test_size)))
        if split_index >= len(shuffled):
            split_index = len(shuffled) - 1
        train_rows.extend(shuffled[:split_index])
        test_rows.extend(shuffled[split_index:])

    rng.shuffle(train_rows)
    rng.shuffle(test_rows)

    return (
        [str(row["text"]) for row in train_rows],
        [int(row["label"]) for row in train_rows],
        [str(row["text"]) for row in test_rows],
        [int(row["label"]) for row in test_rows],
    )


def collect_all_texts(paths: list[str | Path]) -> list[str]:
    all_texts: list[str] = []
    for path in paths:
        rows = load_dataset(path)
        all_texts.extend(str(row["text"]) for row in rows)
    return all_texts
