"""Популярностный baseline и item-item/co-visitation модель (вариант 7).

Особенность варианта 7 — «умножать вклад события на временной decay»:
и популярность, и матрица совместных появлений строятся по весам
``event_weight * 0.5 ** (age / half_life)``, где ``age`` отсчитывается
от опорного момента (для train-статистики — от cutoff).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .io_utils import pair_key, unpack_pair_key

# Бюджет пар в одном буфере перед промежуточной агрегацией (~128 МБ).
_PAIR_BUFFER = 8_000_000


# --------------------------------------------------------------------------- #
# Популярностный baseline
# --------------------------------------------------------------------------- #
class PopularityModel:
    """Top-N по сумме (decay-взвешенных) весов событий на товар."""

    name = "popularity"

    def __init__(self) -> None:
        self.items: np.ndarray = np.empty(0, dtype=np.int64)
        self.scores: np.ndarray = np.empty(0, dtype=np.float64)
        self.n_events: np.ndarray = np.empty(0, dtype=np.int64)
        self._index: Dict[int, int] = {}

    def fit(self, session_weights: pd.DataFrame) -> "PopularityModel":
        agg = (
            session_weights.groupby("itemid", as_index=False)
            .agg(score=("weight", "sum"), n=("n_events", "sum"))
            .sort_values(
                ["score", "itemid"], ascending=[False, True], kind="mergesort"
            )
            .reset_index(drop=True)
        )
        self.items = agg["itemid"].to_numpy(dtype=np.int64)
        self.scores = agg["score"].to_numpy(dtype=np.float64)
        self.n_events = agg["n"].to_numpy(dtype=np.int64)
        self._index = {int(i): k for k, i in enumerate(self.items)}
        return self

    def rank_of(self, itemid: int) -> Optional[int]:
        pos = self._index.get(int(itemid))
        return None if pos is None else int(pos) + 1

    def score_of(self, itemid: int) -> float:
        pos = self._index.get(int(itemid))
        return 0.0 if pos is None else float(self.scores[pos])

    def top(
        self, n: int, exclude: Iterable[int] | None = None
    ) -> List[Tuple[int, float]]:
        banned = set(int(x) for x in (exclude or ()))
        out: List[Tuple[int, float]] = []
        for item, score in zip(self.items, self.scores):
            item = int(item)
            if item in banned:
                continue
            out.append((item, float(score)))
            if len(out) >= n:
                break
        return out


# --------------------------------------------------------------------------- #
# Item-item / co-visitation
# --------------------------------------------------------------------------- #
def session_pairs(
    items: np.ndarray,
    weights: np.ndarray,
    sizes: np.ndarray,
    starts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Все пары «товар-товар» внутри сессий (индексы массива, не id).

    ``items``/``weights`` — плоские массивы, сгруппированные по сессиям;
    ``sizes``/``starts`` описывают границы сессий. Возвращает
    (first_index, second_index) для всех пар first < second.
    """
    n = len(items)
    if n < 2:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty

    pos = np.arange(n, dtype=np.int64) - np.repeat(starts, sizes)
    k = np.repeat(sizes, sizes)
    counts = k - 1 - pos
    counts = np.where(counts > 0, counts, 0)
    total = int(counts.sum())
    if total == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty

    gidx = np.arange(n, dtype=np.int64)
    first = np.repeat(gidx, counts)
    cum = np.cumsum(counts) - counts
    second = np.repeat(gidx + 1, counts) + (
        np.arange(total, dtype=np.int64) - np.repeat(cum, counts)
    )
    return first, second


def _compact(keys: Sequence[np.ndarray], sums: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Склеивает части и суммирует дубликаты ключей."""
    all_keys = np.concatenate(keys) if len(keys) > 1 else keys[0]
    all_sums = np.concatenate(sums) if len(sums) > 1 else sums[0]
    uniq, inv = np.unique(all_keys, return_inverse=True)
    agg = np.bincount(inv, weights=all_sums, minlength=len(uniq))
    return uniq, agg.astype(np.float64, copy=False)


@dataclass
class ItemItemModel:
    """Симметричная модель совместных появлений товаров в сессии.

    Матрица хранится в CSR-подобном виде: для каждого «якорного» товара —
    отсортированный по убыванию score список соседей (не более ``max_neighbors``).
    """

    name: str = "item_item"
    min_pair_count: int = 1
    max_neighbors: int = 100
    max_session_len: int = 50
    max_items: int = 200_000

    anchor_items: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    indptr: np.ndarray = field(default_factory=lambda: np.zeros(1, dtype=np.int64))
    neighbor_items: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    neighbor_scores: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    n_pairs: int = 0
    n_edges: int = 0
    n_sessions: int = 0
    multiplier: int = 0
    _row: Dict[int, int] = field(default_factory=dict, repr=False)

    # ------------------------------------------------------------------ fit
    def fit(self, session_weights: pd.DataFrame) -> "ItemItemModel":
        sw = session_weights
        if self.max_items and sw["itemid"].nunique() > self.max_items:
            top_items = sw.groupby("itemid")["weight"].sum().nlargest(self.max_items).index
            sw = sw.loc[sw["itemid"].isin(top_items)]

        sw = sw.sort_values(["session_id", "last_ts"], kind="mergesort")
        sw = sw.groupby("session_id", sort=False, observed=True).tail(self.max_session_len)
        sw = sw.sort_values(["session_id", "last_ts"], kind="mergesort").reset_index(drop=True)

        items = sw["itemid"].to_numpy(dtype=np.int64)
        weights = sw["weight"].to_numpy(dtype=np.float64)
        sess = sw["session_id"].to_numpy(dtype=np.int64)
        if len(items) < 2:
            self._empty_state()
            return self

        starts = np.flatnonzero(np.r_[True, sess[1:] != sess[:-1]])
        sizes = np.diff(np.r_[starts, len(items)])
        self.n_sessions = int(len(starts))

        self.multiplier = int(items.max()) + 1
        self._empty_state()

        # Пары считаем блоками сессий, чтобы ограничить пиковую память.
        per_session_pairs = sizes * (sizes - 1) // 2
        keys_parts: List[np.ndarray] = []
        sums_parts: List[np.ndarray] = []
        buf_keys: List[np.ndarray] = []
        buf_sums: List[np.ndarray] = []
        buffered = 0
        total_pairs = 0
        i = 0
        n_sess = len(starts)
        while i < n_sess:
            j = i
            block_pairs = 0
            while j < n_sess and (block_pairs == 0 or block_pairs + per_session_pairs[j] <= _PAIR_BUFFER):
                block_pairs += int(per_session_pairs[j])
                j += 1
                if block_pairs >= _PAIR_BUFFER:
                    break
            if j == i:  # одна гигантская сессия (не должно случаться из-за max_session_len)
                j = i + 1
                block_pairs = int(per_session_pairs[i])

            a0 = int(starts[i])
            a1 = int(starts[j - 1] + sizes[j - 1])
            first, second = session_pairs(
                items[a0:a1], weights[a0:a1], sizes[i:j], starts[i:j] - a0
            )
            if first.size:
                lo = np.minimum(items[a0:a1][first], items[a0:a1][second])
                hi = np.maximum(items[a0:a1][first], items[a0:a1][second])
                keep = lo != hi
                if keep.any():
                    k = pair_key(lo[keep], hi[keep], self.multiplier)
                    s = weights[a0:a1][first[keep]] * weights[a0:a1][second[keep]]
                    buf_keys.append(k)
                    buf_sums.append(s)
                    buffered += int(k.size)
                    total_pairs += int(k.size)
            if buffered >= _PAIR_BUFFER:
                mk, ms = _compact(buf_keys, buf_sums)
                keys_parts.append(mk)
                sums_parts.append(ms)
                buf_keys, buf_sums, buffered = [], [], 0
            i = j

        self.n_pairs = total_pairs
        if buf_keys:
            keys_parts.append(np.concatenate(buf_keys))
            sums_parts.append(np.concatenate(buf_sums))
        if not keys_parts:
            return self

        keys, sums = _compact(keys_parts, sums_parts)
        mask = sums >= float(self.min_pair_count)
        keys, sums = keys[mask], sums[mask]
        if keys.size == 0:
            return self

        src_a, src_b = unpack_pair_key(keys, self.multiplier)
        self._build_csr(src_a, src_b, sums)
        return self

    # ------------------------------------------------------------------ CSR
    def _build_csr(
        self, src_a: np.ndarray, src_b: np.ndarray, sums: np.ndarray
    ) -> None:
        src = np.concatenate([src_a, src_b])
        dst = np.concatenate([src_b, src_a])
        sc = np.concatenate([sums, sums])

        order = np.lexsort((dst, -sc, src))
        src, dst, sc = src[order], dst[order], sc[order]

        new_group = np.empty(len(src), dtype=bool)
        new_group[0] = True
        new_group[1:] = src[1:] != src[:-1]
        group_start = np.flatnonzero(new_group)
        sizes = np.diff(np.r_[group_start, len(src)])
        rank = np.arange(len(src), dtype=np.int64) - np.repeat(group_start, sizes)
        keep = rank < int(self.max_neighbors)

        src, dst, sc = src[keep], dst[keep], sc[keep]
        self.anchor_items, first_idx = np.unique(src, return_index=True)
        self.indptr = np.r_[first_idx, len(src)].astype(np.int64)
        self.neighbor_items = dst.astype(np.int64)
        self.neighbor_scores = sc.astype(np.float64)
        self._row = {int(a): i for i, a in enumerate(self.anchor_items)}
        self.n_edges = int(len(self.neighbor_items))

    def _empty_state(self) -> None:
        self.anchor_items = np.empty(0, dtype=np.int64)
        self.indptr = np.zeros(1, dtype=np.int64)
        self.neighbor_items = np.empty(0, dtype=np.int64)
        self.neighbor_scores = np.empty(0, dtype=np.float64)
        self._row = {}
        self.n_edges = 0

    # -------------------------------------------------------------- запросы
    def neighbors(self, itemid: int) -> Tuple[np.ndarray, np.ndarray]:
        row = self._row.get(int(itemid))
        if row is None:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
        a, b = self.indptr[row], self.indptr[row + 1]
        return self.neighbor_items[a:b], self.neighbor_scores[a:b]

    def score_candidates(
        self, context: Dict[int, float], normalize: bool = False
    ) -> Dict[int, float]:
        """score(c) = sum_i w_i * sim(i, c) по товарам контекста."""
        scores: Dict[int, float] = {}
        for item, w in context.items():
            nbrs, sims = self.neighbors(item)
            if nbrs.size == 0:
                continue
            contrib = sims * float(w)
            for nb, s in zip(nbrs.tolist(), contrib.tolist()):
                scores[nb] = scores.get(nb, 0.0) + s
        if normalize:
            total_w = float(sum(context.values()))
            if total_w > 0:
                scores = {k: v / total_w for k, v in scores.items()}
        return scores

    def top(
        self,
        context: Dict[int, float],
        n: int,
        exclude: Iterable[int] | None = None,
    ) -> List[Tuple[int, float]]:
        banned = set(int(x) for x in (exclude or ()))
        scores = self.score_candidates(context)
        ranked = sorted(
            ((item, score) for item, score in scores.items() if item not in banned),
            key=lambda kv: (-kv[1], kv[0]),
        )
        return ranked[:n]

    def explain(
        self, itemid: int, context: Dict[int, float], top_sources: int = 3
    ) -> List[Tuple[int, float]]:
        """Вклад товаров контекста в score конкретной рекомендации."""
        contrib: List[Tuple[int, float]] = []
        for src, w in context.items():
            nbrs, sims = self.neighbors(src)
            if nbrs.size == 0:
                continue
            hits = np.flatnonzero(nbrs == int(itemid))
            if hits.size:
                contrib.append((int(src), float(sims[hits[0]]) * float(w)))
        contrib.sort(key=lambda kv: -kv[1])
        return contrib[:top_sources]
