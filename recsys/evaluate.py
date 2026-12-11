"""Метрики качества Top-N и протокол оценки на целевой группе варианта."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd

from .artifacts import Artifacts
from .config import Config
from .io_utils import decay_factor


# --------------------------------------------------------------------------- #
# базовые метрики
# --------------------------------------------------------------------------- #
def precision_at_k(recs: Sequence[int], relevant: Iterable[int], k: int) -> float:
    if k <= 0:
        return 0.0
    top = list(recs)[:k]
    rel = set(int(x) for x in relevant)
    return sum(1 for r in top if int(r) in rel) / float(k)


def recall_at_k(recs: Sequence[int], relevant: Iterable[int], k: int) -> float:
    rel = set(int(x) for x in relevant)
    if not rel:
        return 0.0
    top = list(recs)[:k]
    return sum(1 for r in top if int(r) in rel) / float(len(rel))


def ndcg_at_k(recs: Sequence[int], relevant: Iterable[int], k: int) -> float:
    rel = set(int(x) for x in relevant)
    if not rel:
        return 0.0
    dcg = 0.0
    for pos, item in enumerate(list(recs)[:k], start=1):
        if int(item) in rel:
            dcg += 1.0 / math.log2(pos + 1)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(rel), k) + 1))
    return dcg / ideal if ideal > 0 else 0.0


def hit_rate_at_k(recs: Sequence[int], relevant: Iterable[int], k: int) -> float:
    rel = set(int(x) for x in relevant)
    return 1.0 if any(int(r) in rel for r in list(recs)[:k]) else 0.0


# --------------------------------------------------------------------------- #
# подготовка целевой группы
# --------------------------------------------------------------------------- #
def target_mask(visitorids: np.ndarray, cfg: Config) -> np.ndarray:
    """Условие варианта: visitorid % modulus == remainder."""
    return (np.asarray(visitorids, dtype=np.int64) % cfg.target_modulus) == cfg.target_remainder


def build_targets(test_df: pd.DataFrame, cfg: Config) -> tuple[Dict[int, set], int]:
    """Целевые товары test-периода для посетителей целевой группы.

    Возвращает (словарь visitorid -> множество itemid, число посетителей группы в test).
    """
    events = test_df.loc[test_df["event"].isin(cfg.target_events)]
    if events.empty:
        return {}, 0
    group = events.loc[target_mask(events["visitorid"].to_numpy(), cfg)]
    total_group_users = int(
        test_df.loc[target_mask(test_df["visitorid"].to_numpy(), cfg), "visitorid"].nunique()
    )
    targets: Dict[int, set] = {}
    for visitor, item in group.groupby("visitorid", sort=False)["itemid"]:
        targets[int(visitor)] = set(int(x) for x in item.unique())
    return targets, total_group_users


# --------------------------------------------------------------------------- #
# контекст и оценка
# --------------------------------------------------------------------------- #
def build_context(
    events: List[dict], cfg: Config, ref_ms: int, half_life_seconds: float | None
) -> Dict[int, float]:
    """Последние N взаимодействий пользователя -> {itemid: decay-вес}."""
    if not events:
        return {}
    tail = events[-int(cfg.history_len) :]
    context: Dict[int, float] = {}
    for ev in tail:
        base = float(cfg.event_weights.get(ev["event"], 0.0))
        age_sec = (int(ref_ms) - int(ev["timestamp_ms"])) / 1000.0
        d = float(decay_factor(age_sec, half_life_seconds))
        context[int(ev["itemid"])] = context.get(int(ev["itemid"]), 0.0) + base * d
    return context


def _recommend(
    art: Artifacts, context: Dict[int, float], exclude: set, k: int, model: str
) -> List[int]:
    if model == "popularity":
        return [item for item, _ in art.pop.top(k, exclude=exclude)]
    return [item for item, _ in art.item_item.top(context, k, exclude=exclude)]


def evaluate(
    art: Artifacts,
    test_df: pd.DataFrame,
    cfg: Config,
    k: int | None = None,
    models: Sequence[str] = ("popularity", "item_item"),
) -> Dict:
    """Считает P@k, R@k, NDCG@k на целевой группе варианта.

    Контекст — последние ``history_len`` событий train-периода, поэтому
    test-события не попадают ни в контекст, ни в обучение.
    """
    k = int(k or cfg.top_n)
    targets, group_users = build_targets(test_df, cfg)
    seen_cache: Dict[int, set] = {}
    rows: List[Dict] = []
    cold = 0
    no_gt = 0
    targets_total = 0
    targets_seen = 0

    for visitor, gt_items in targets.items():
        targets_total += len(gt_items)
        if not art.has_user(visitor):
            cold += 1
            continue
        events = art.user_events(visitor)
        seen = seen_cache.get(visitor)
        if seen is None:
            seen = set(art.seen_items_of(visitor))
            seen_cache[visitor] = seen
        gt_all = {int(x) for x in gt_items}
        targets_seen += len(gt_all & seen)
        gt = gt_all - seen
        if not gt:
            no_gt += 1
            continue
        context = build_context(events, cfg, art.cutoff_ms, cfg.half_life_seconds)

        row = {"visitorid": visitor, "gt_size": len(gt), "ctx_size": len(context)}
        for model in models:
            recs = _recommend(art, context, seen, k, model)
            row[f"{model}_recs"] = recs
            row[f"{model}_p"] = precision_at_k(recs, gt, k)
            row[f"{model}_r"] = recall_at_k(recs, gt, k)
            row[f"{model}_n"] = ndcg_at_k(recs, gt, k)
            row[f"{model}_hit"] = hit_rate_at_k(recs, gt, k)
            row[f"{model}_nrec"] = len(recs)
        rows.append(row)

    detail = pd.DataFrame(rows)
    summary = {
        "k": k,
        "target_multiplier": cfg.target_modulus,
        "target_remainder": cfg.target_remainder,
        "target_group_test_users": group_users,
        "users_with_targets": len(targets),
        "users_evaluated": int(len(detail)),
        "users_cold_start": cold,
        "users_gt_only_seen": no_gt,
        "target_items_total": targets_total,
        "target_items_seen_excluded": targets_seen,
        "share_targets_excluded": round(targets_seen / targets_total, 4) if targets_total else 0.0,
        "avg_gt_size": float(detail["gt_size"].mean()) if len(detail) else 0.0,
        "avg_context_size": float(detail["ctx_size"].mean()) if len(detail) else 0.0,
    }
    for model in models:
        if len(detail):
            summary[model] = {
                "precision@k": float(detail[f"{model}_p"].mean()),
                "recall@k": float(detail[f"{model}_r"].mean()),
                "ndcg@k": float(detail[f"{model}_n"].mean()),
                "hit_rate@k": float(detail[f"{model}_hit"].mean()),
                "avg_recs": float(detail[f"{model}_nrec"].mean()),
                "catalog_coverage": _coverage(detail[f"{model}_recs"], art),
            }
        else:
            summary[model] = {"precision@k": 0.0, "recall@k": 0.0, "ndcg@k": 0.0,
                              "hit_rate@k": 0.0, "avg_recs": 0.0, "catalog_coverage": 0.0}
    return {"summary": summary, "detail": detail}


def _coverage(recs_series: pd.Series, art: Artifacts) -> float:
    """Доля каталога train, попавшая хотя бы в одну выдачу."""
    total_items = int(len(art.pop.items))
    if total_items == 0:
        return 0.0
    distinct: set = set()
    for recs in recs_series:
        distinct.update(int(x) for x in recs)
    return len(distinct) / float(total_items)


def evaluate_with_models(
    art: Artifacts,
    test_df: pd.DataFrame,
    cfg: Config,
    pop,
    item_item,
    k: int | None = None,
) -> Dict:
    """Оценка с подменой моделей (для ablation по half-life)."""
    swapped = replace(art, pop=pop, item_item=item_item)
    return evaluate(swapped, test_df, cfg, k=k)
