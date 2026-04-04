from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Iterable

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = ROOT / "data" / "raw" / "ucf101_top5" / "ucf101_top5"
DEFAULT_CACHE_ROOT = ROOT / "data" / "python_sequences"
DEFAULT_RESULTS_ROOT = ROOT / "results" / "python_cnn_lstm"
SELECTED_CLASSES = ["CricketShot", "PlayingGuitar", "Punch"]
RANDOM_SEED = 42


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def set_seed(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def cache_root(image_size: int, sequence_length: int) -> Path:
    return DEFAULT_CACHE_ROOT / f"img_{image_size}_seq_{sequence_length}"


def load_csv_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader)


def select_rows(
    split: str,
    classes: list[str],
    limit_per_class: int,
) -> list[dict[str, str]]:
    rows = load_csv_rows(RAW_ROOT / f"{split}.csv")
    selected: list[dict[str, str]] = []
    for label in classes:
        class_rows = [
            row
            for row in rows
            if row["tag"] == label
            and row["video_name"].endswith(".avi")
            and not row["video_name"].startswith("._")
        ]
        selected.extend(class_rows[:limit_per_class])
    return selected


def write_json(path: Path, payload: dict) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_manifest(path: Path, rows: Iterable[dict]) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(list(rows), indent=2) + "\n", encoding="utf-8")


def read_manifest(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))

