"""Загрузка, валидация и подготовка событийных данных Retailrocket.

Модуль отвечает за пункты 1–3 и 5 методички:
  * загрузка events.csv и проверка типов/пропусков/дубликатов/диапазона времени;
  * преобразование timestamp в дату-время и сортировка по времени;
  * временное разбиение train/test (последние 20% диапазона);
  * разметка сессий по разрыву более ``session_gap_min`` минут.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .config import REQUIRED_COLUMNS, Config
from .io_utils import decay_factor

# Пределы для эвристики «секунды или миллисекунды».
_MS_THRESHOLD = 10 ** 11


class DataError(RuntimeError):
    """Ошибка чтения или проверки данных."""


def load_events(path: Path, nrows: Optional[int] = None) -> pd.DataFrame:
    """Читает events.csv с компактными типами колонок."""
    path = Path(path)
    if not path.exists():
        raise DataError(
            f"Файл не найден: {path}\n"
            "Скачайте Retailrocket events.csv с Kaggle и положите его в data/events.csv "
            "(см. README, раздел «Данные»)."
        )
    try:
        df = pd.read_csv(
            path,
            nrows=nrows,
            dtype={
                "timestamp": "int64",
                "visitorid": "int64",
                "itemid": "int64",
                "event": "string",
                "transactionid": "float64",
            },
        )
    except (ValueError, TypeError) as exc:  # битый CSV или иные колонки
        raise DataError(f"Не удалось прочитать {path}: {exc}") from exc

    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataError(
            f"В {path.name} отсутствуют колонки {missing}. "
            f"Найдены: {list(df.columns)}"
        )
    return df


def prepare_events(df: pd.DataFrame, drop_duplicates: bool = True) -> tuple[pd.DataFrame, Dict]:
    """Приводит типы, чистит явный мусор и сортирует по времени.

    Возвращает (подготовленный DataFrame, статистику очистки).
    """
    work = df.copy()

    # --- типы ---
    for col in ("timestamp", "visitorid", "itemid"):
        work[col] = pd.to_numeric(work[col], errors="coerce").astype("Int64")
    work["event"] = work["event"].astype("string").str.strip().str.lower()

    stats: Dict[str, object] = {"rows_raw": int(len(work))}

    # --- пропуски ---
    stats["missing_before"] = {
        c: int(work[c].isna().sum()) for c in work.columns
    }

    # --- разрешение timestamp (мс или с) ---
    ts_max = work["timestamp"].dropna().max()
    unit = "ms" if ts_max is not None and int(ts_max) >= _MS_THRESHOLD else "s"
    stats["timestamp_unit"] = unit
    work["ts"] = pd.to_datetime(
        work["timestamp"].astype("int64"), unit=unit, utc=True, errors="coerce"
    )

    # --- отбрасываем строки без ключевых полей ---
    valid_event = work["event"].isin(["view", "addtocart", "transaction"])
    keep = (
        work["visitorid"].notna()
        & work["itemid"].notna()
        & work["ts"].notna()
        & valid_event
    )
    stats["dropped_rows"] = int((~keep).sum())
    work = work.loc[keep].copy()

    # --- дубликаты ---
    dup_cols = ["timestamp", "visitorid", "event", "itemid"]
    n_dup = int(work.duplicated(subset=dup_cols).sum())
    stats["duplicate_rows"] = n_dup
    stats["duplicates_dropped"] = 0
    if drop_duplicates and n_dup:
        work = work.drop_duplicates(subset=dup_cols, keep="first")
        stats["duplicates_dropped"] = n_dup

    # --- нормализация в миллисекунды (внутренний формат) ---
    if unit == "s":
        work["timestamp_ms"] = (work["timestamp"].astype("int64") * 1000).astype("int64")
    else:
        work["timestamp_ms"] = work["timestamp"].astype("int64")

    # --- сортировка по времени (устойчивая, требование п.2) ---
    work = work.sort_values("timestamp_ms", kind="mergesort").reset_index(drop=True)
    work["visitorid"] = work["visitorid"].astype("int64")
    work["itemid"] = work["itemid"].astype("int64")
    work["event"] = work["event"].astype("string")

    stats["rows_clean"] = int(len(work))
    return work, stats


def dataset_stats(df: pd.DataFrame, stats_raw: Dict | None = None) -> Dict:
    """Сводная статистика по загруженной выборке (для отчёта)."""
    ts = df["ts"]
    event_counts = df["event"].value_counts().to_dict()
    span = ts.max() - ts.min()
    out = {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "visitors": int(df["visitorid"].nunique()),
        "items": int(df["itemid"].nunique()),
        "events": {str(k): int(v) for k, v in event_counts.items()},
        "ts_min": str(ts.min()),
        "ts_max": str(ts.max()),
        "span_days": round(float(span.total_seconds()) / 86400.0, 2) if len(df) else 0.0,
        "seed": None,
    }
    if stats_raw:
        out.update(stats_raw)
    return out


def add_session_id(df: pd.DataFrame, gap_min: float) -> pd.DataFrame:
    """Размечает сессии: новый сеанс при смене visitorid или разрыве > gap_min.

    События перед вызовом должны быть отсортированы по времени.
    """
    work = df.sort_values(["visitorid", "timestamp_ms"], kind="mergesort").copy()
    ts = work["timestamp_ms"].to_numpy(dtype=np.int64)
    vid = work["visitorid"].to_numpy(dtype=np.int64)

    same_visitor = np.ones(len(work), dtype=bool)
    if len(work) > 1:
        same_visitor[1:] = vid[1:] == vid[:-1]

    gap_sec = np.zeros(len(work), dtype=np.float64)
    if len(work) > 1:
        gap_sec[1:] = (ts[1:] - ts[:-1]) / 1000.0

    new_session = (~same_visitor) | (gap_sec > float(gap_min) * 60.0)
    work["session_id"] = (np.cumsum(new_session) - 1).astype(np.int64)
    return work


def split_by_time(df: pd.DataFrame, test_fraction: float) -> Tuple[pd.DataFrame, pd.DataFrame, int]:
    """Временное разбиение: последние ``test_fraction`` диапазона — test.

    Возвращает (train, test, cutoff_ms). Разбиение строго по времени,
    без случайного перемешивания и без пересечения событий.
    """
    t_min = int(df["timestamp_ms"].min())
    t_max = int(df["timestamp_ms"].max())
    cutoff = int(t_min + (t_max - t_min) * (1.0 - float(test_fraction)))
    train = df.loc[df["timestamp_ms"] < cutoff].copy()
    test = df.loc[df["timestamp_ms"] >= cutoff].copy()
    if train.empty or test.empty:
        raise DataError(
            "После временного разбиения одна из частей пуста — "
            "проверьте диапазон timestamp и test_fraction."
        )
    return train, test, cutoff


def split_info(train: pd.DataFrame, test: pd.DataFrame, cutoff_ms: int) -> Dict:
    return {
        "cutoff": str(pd.to_datetime(cutoff_ms, unit="ms", utc=True)),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "train_share": round(len(train) / max(len(train) + len(test), 1), 4),
        "test_share": round(len(test) / max(len(train) + len(test), 1), 4),
        "train_visitors": int(train["visitorid"].nunique()),
        "test_visitors": int(test["visitorid"].nunique()),
        "train_items": int(train["itemid"].nunique()),
        "test_items": int(test["itemid"].nunique()),
        "leak_check": {
            "train_max_ts": str(train["ts"].max()),
            "test_min_ts": str(test["ts"].min()),
        },
    }


def session_item_weights(
    df: pd.DataFrame,
    event_weights: Dict[str, float],
    ref_ms: int,
    half_life_seconds: Optional[float],
) -> pd.DataFrame:
    """Агрегирует события сессии в веса товаров с учётом decay (вариант 7).

    weight(item | session) = sum( event_weight * 0.5 ** (age / half_life) ),
    где age = ref_ms - timestamp события.
    """
    work = df.loc[:, ["session_id", "itemid", "event", "timestamp_ms"]].copy()
    w_event = work["event"].map(event_weights).astype("float64").fillna(0.0).to_numpy()
    age_sec = (int(ref_ms) - work["timestamp_ms"].to_numpy(dtype=np.int64)) / 1000.0
    decay = decay_factor(age_sec, half_life_seconds)
    work["w"] = w_event * decay

    agg = (
        work.groupby(["session_id", "itemid"], as_index=False)
        .agg(weight=("w", "sum"), last_ts=("timestamp_ms", "max"), n_events=("w", "size"))
        .sort_values(["session_id", "last_ts"], kind="mergesort")
        .reset_index(drop=True)
    )
    return agg


def user_history(
    df: pd.DataFrame,
    event_weights: Dict[str, float],
    limit: int = 50,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Возвращает (последние ``limit`` событий на пользователя, все уникальные товары).

    Нужно для выдачи по visitorid и для исключения истории из рекомендаций.
    """
    recent = (
        df.sort_values(["visitorid", "timestamp_ms"], kind="mergesort")
        .groupby("visitorid", sort=False)
        .tail(limit)
        .copy()
    )
    recent["w"] = recent["event"].map(event_weights).astype("float64").fillna(0.0)

    seen = df.loc[:, ["visitorid", "itemid"]].drop_duplicates()
    return recent.reset_index(drop=True), seen.reset_index(drop=True)


def format_span_days(seconds: float) -> float:
    return round(float(seconds) / 86400.0, 2)
