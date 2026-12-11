"""Мелкие утилиты: decay, ключи пар, безопасное сохранение JSON."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np


def decay_factor(age_seconds: np.ndarray | float, half_life_seconds: Optional[float]) -> np.ndarray:
    """Экспоненциальный временной decay: 0.5 ** (age / half_life).

    ``age_seconds`` — возраст события в секундах относительно опорного момента.
    ``half_life_seconds=None`` (или бесконечность) означает «decay выключен»: 1.0.
    Отрицательный возраст (событие «из будущего» относительно опоры) обрезается до 0.
    """
    if half_life_seconds is None or not math.isfinite(float(half_life_seconds)):
        return np.ones_like(np.asarray(age_seconds, dtype=np.float64))
    age = np.clip(np.asarray(age_seconds, dtype=np.float64), 0.0, None)
    return np.power(0.5, age / float(half_life_seconds))


def pair_key(item_lo: np.ndarray, item_hi: np.ndarray, multiplier: int) -> np.ndarray:
    """Упаковка упорядоченной пары (lo, hi) в один int64-ключ."""
    return item_lo.astype(np.int64) * np.int64(multiplier) + item_hi.astype(np.int64)


def unpack_pair_key(keys: np.ndarray, multiplier: int) -> tuple[np.ndarray, np.ndarray]:
    keys = np.asarray(keys, dtype=np.int64)
    return keys // multiplier, keys % multiplier


def write_json(path: Path, payload: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
