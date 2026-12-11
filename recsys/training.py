"""Общий пайплайн обучения: данные -> разбиение -> модели -> артефакты."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from .artifacts import Artifacts, build_history_arrays
from .config import Config
from .data import (
    DataError,
    add_session_id,
    dataset_stats,
    load_events,
    prepare_events,
    session_item_weights,
    split_by_time,
    split_info,
    user_history,
)
from .models import ItemItemModel, PopularityModel

# Сентинел: «взять half_life из конфига» (None означает «decay выключен»).
INHERIT = object()


@dataclass
class Dataset:
    df: pd.DataFrame
    train: pd.DataFrame
    test: pd.DataFrame
    stats: Dict
    split: Dict
    cutoff_ms: int


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_dataset(cfg: Config, nrows: Optional[int] = None) -> Dataset:
    """Загрузка, проверка, сортировка, разметка сессий и временное разбиение."""
    t0 = time.perf_counter()
    raw = load_events(cfg.events_path, nrows=nrows)
    df, clean_stats = prepare_events(raw)
    df = add_session_id(df, cfg.session_gap_min)
    df = df.sort_values("timestamp_ms", kind="mergesort").reset_index(drop=True)

    stats = dataset_stats(df, clean_stats)
    stats["session_gap_min"] = float(cfg.session_gap_min)
    stats["sessions"] = int(df["session_id"].nunique())
    stats["events_per_session"] = round(
        float(len(df)) / max(int(df["session_id"].nunique()), 1), 3
    )
    stats["transactionid_filled"] = (
        int(df["transactionid"].notna().sum()) if "transactionid" in df.columns else 0
    )

    train, test, cutoff = split_by_time(df, cfg.test_fraction)
    split = split_info(train, test, cutoff)
    split["cutoff_ms"] = int(cutoff)
    split["train_end_ms"] = int(train["timestamp_ms"].max())
    split["train_start_ms"] = int(train["timestamp_ms"].min())
    split["test_end_ms"] = int(test["timestamp_ms"].max())
    split["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    return Dataset(df=df, train=train, test=test, stats=stats, split=split, cutoff_ms=int(cutoff))


def train_models(
    cfg: Config,
    dataset: Dataset,
    half_life_days: object = INHERIT,
    verbose: bool = True,
) -> tuple[Artifacts, Dict]:
    """Строит popularity и item-item модели и упаковывает артефакты.

    ``half_life_days`` по умолчанию берётся из конфига; явный ``None``
    означает «decay выключен» (контрольный прогон).
    """
    hl = cfg.half_life_days if half_life_days is INHERIT else half_life_days
    hl_seconds = None if (hl is None or not cfg.use_decay) else float(hl) * 86400.0
    ref_ms = int(dataset.cutoff_ms)

    t0 = time.perf_counter()
    weights_df = session_item_weights(
        dataset.train, cfg.event_weights, ref_ms=ref_ms, half_life_seconds=hl_seconds
    )
    t_weights = time.perf_counter() - t0

    t0 = time.perf_counter()
    pop = PopularityModel().fit(weights_df)
    t_pop = time.perf_counter() - t0

    t0 = time.perf_counter()
    item_model = ItemItemModel(
        min_pair_count=int(cfg.min_pair_count),
        max_neighbors=int(cfg.max_neighbors),
        max_session_len=int(cfg.max_session_len),
        max_items=int(cfg.max_items),
    ).fit(weights_df)
    t_item = time.perf_counter() - t0

    recent, seen = user_history(dataset.train, cfg.event_weights, limit=50)
    arrays = build_history_arrays(recent, seen)

    meta = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": cfg.describe(),
        "dataset": {
            "path": str(cfg.events_path),
            "name": Path(cfg.events_path).name,
            "sha256": sha256_of(Path(cfg.events_path)) if Path(cfg.events_path).exists() else None,
            "stats": dataset.stats,
        },
        "split": dataset.split,
        "model_params": {
            "min_pair_count": int(cfg.min_pair_count),
            "max_neighbors": int(cfg.max_neighbors),
            "max_session_len": int(cfg.max_session_len),
            "max_items": int(cfg.max_items),
        },
        "half_life_days": hl,
        "half_life_seconds": hl_seconds,
        "ref_ms": ref_ms,
        "multiplier": int(item_model.multiplier),
        "n_pairs": int(item_model.n_pairs),
        "n_sessions": int(item_model.n_sessions),
        "n_items_popularity": int(len(pop.items)),
        "n_edges": int(item_model.n_edges),
        "users_with_history": int(len(arrays[0])),
        "timing_sec": {
            "weights": round(t_weights, 2),
            "popularity": round(t_pop, 2),
            "item_item": round(t_item, 2),
        },
    }
    # target_rule удобно видеть в meta и в /health
    meta["config"]["target_rule"] = (
        f"visitorid % {cfg.target_modulus} == {cfg.target_remainder}"
    )

    art = Artifacts(
        pop=pop,
        item_item=item_model,
        meta=meta,
        users=arrays[0],
        hist_indptr=arrays[1],
        hist_items=arrays[2],
        hist_ts=arrays[3],
        hist_w=arrays[4],
        hist_ecode=arrays[5],
        seen_indptr=arrays[6],
        seen_items=arrays[7],
    )
    if verbose:
        n_pairs = item_model.n_pairs
        print(
            f"  товаров в popularity: {len(pop.items):,}; "
            f"пар: {n_pairs:,}; рёбер: {item_model.n_edges:,}; "
            f"сессий: {item_model.n_sessions:,}"
        )
    return art, meta


def train_and_save(cfg: Config, nrows: Optional[int] = None, verbose: bool = True) -> tuple[Artifacts, Dataset]:
    cfg.validate()
    dataset = prepare_dataset(cfg, nrows=nrows)
    art, meta = train_models(cfg, dataset, half_life_days=cfg.half_life_days, verbose=verbose)
    art.meta = meta
    art.save(cfg.artifacts_dir)
    return art, dataset
