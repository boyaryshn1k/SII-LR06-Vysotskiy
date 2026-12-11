"""Сервисный слой: выдача Top-N по visitorid или по товарам текущей сессии."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from .artifacts import CODE_EVENT, Artifacts
from .config import Config
from .io_utils import decay_factor


class RecommenderService:
    """Фасад над обученными артефактами (используется CLI и HTTP API)."""

    def __init__(self, artifacts: Artifacts, config: Optional[Config] = None) -> None:
        self.art = artifacts
        self.cfg = config or Config()
        meta_cfg = artifacts.meta.get("config") or {}
        # параметры выдачи берём из обученного конфига, если он есть
        self.history_len = int(meta_cfg.get("history_len", self.cfg.history_len))
        self.event_weights = dict(meta_cfg.get("event_weights", self.cfg.event_weights))
        self.half_life_seconds = meta_cfg.get(
            "half_life_seconds", self.cfg.half_life_seconds
        )

    # ------------------------------------------------------------------ utils
    def _context_weights(
        self, events: Sequence[dict], ref_ms: int
    ) -> Dict[int, float]:
        tail = list(events)[-self.history_len :]
        context: Dict[int, float] = {}
        for ev in tail:
            base = float(self.event_weights.get(ev["event"], 0.0))
            age_sec = (int(ref_ms) - int(ev["timestamp_ms"])) / 1000.0
            d = float(decay_factor(age_sec, self.half_life_seconds))
            context[int(ev["itemid"])] = context.get(int(ev["itemid"]), 0.0) + base * d
        return context

    def _exclude(self, visitorid: Optional[int], extra: Iterable[int]) -> set:
        excluded = {int(x) for x in extra}
        if visitorid is not None:
            excluded.update(self.art.seen_items_of(visitorid))
        return excluded

    # --------------------------------------------------------------- выдача
    def recommend(
        self,
        visitorid: Optional[int] = None,
        items: Optional[Sequence[int]] = None,
        n: int = 10,
        model: str = "item_item",
        as_of_ms: Optional[int] = None,
        explain: bool = True,
        pad_with_popularity: bool = True,
        weights: Optional[Dict[int, float]] = None,
    ) -> dict:
        """Возвращает Top-N с оценками и пояснениями.

        ``visitorid``  — история событий train-периода пользователя;
        ``items``      — товары текущей сессии (порядок = порядок событий).
        """
        if model not in ("item_item", "popularity"):
            raise ValueError("model должен быть 'item_item' или 'popularity'")
        if visitorid is None and not items:
            raise ValueError("Нужен visitorid или непустой список items")

        n = int(n)
        if n < 1:
            raise ValueError("n должен быть >= 1")

        ref_ms = int(as_of_ms) if as_of_ms is not None else int(self.art.train_end_ms)

        if visitorid is not None and not items:
            events = self.art.user_events(int(visitorid))
            context = self._context_weights(events, ref_ms)
            session_note = "история visitorid"
        else:
            # товары «живой» сессии считаем только что просмотренными:
            # age = 0 -> decay = 1, веса задаются явно (по умолчанию view).
            base_w = float(self.event_weights.get("view", 1.0))
            context = {
                int(item): float((weights or {}).get(int(item), base_w))
                for item in dict.fromkeys(int(i) for i in (items or []))
            }
            session_note = "товары текущей сессии"

        excluded = self._exclude(visitorid, context.keys())

        if model == "popularity":
            ranked = self.art.pop.top(n, exclude=excluded)
            source = "popularity"
        else:
            ranked = self.art.item_item.top(context, n, exclude=excluded)
            source = "item_item"

        fallback: List[int] = []
        if pad_with_popularity and len(ranked) < n:
            have = {item for item, _ in ranked}
            for item, score in self.art.pop.top(n, exclude=excluded | have):
                ranked.append((item, float(score)))
                fallback.append(int(item))
                if len(ranked) >= n:
                    break

        payload_items = []
        for rank, (item, score) in enumerate(ranked, start=1):
            entry = {
                "rank": rank,
                "itemid": int(item),
                "score": float(score),
                "source": "popularity_fallback" if item in fallback else source,
            }
            if explain and item not in fallback:
                if model == "item_item":
                    contrib = self.art.item_item.explain(int(item), context)
                    entry["because"] = [
                        {"itemid": int(src), "contribution": float(val)}
                        for src, val in contrib
                    ]
                else:
                    entry["because"] = [
                        {
                            "reason": "popularity",
                            "train_weight": self.art.pop.score_of(int(item)),
                            "rank": self.art.pop.rank_of(int(item)),
                        }
                    ]
            payload_items.append(entry)

        return {
            "model": model,
            "session": session_note,
            "visitorid": int(visitorid) if visitorid is not None else None,
            "items": payload_items,
            "context": [
                {"itemid": int(k), "weight": float(v)}
                for k, v in sorted(context.items(), key=lambda kv: -kv[1])
            ],
            "excluded_count": len(excluded),
            "as_of": int(ref_ms),
        }

    def info(self) -> dict:
        meta = self.art.meta
        return {
            "variant": meta.get("config", {}).get("variant"),
            "target_rule": meta.get("config", {}).get("target_rule"),
            "trained_at": meta.get("trained_at"),
            "dataset": meta.get("dataset"),
            "split": meta.get("split"),
            "popularity_items": int(len(self.art.pop.items)),
            "item_item_edges": int(self.art.item_item.n_edges),
            "users_with_history": int(len(self.art.users)),
            "history_len": self.history_len,
            "half_life_days": meta.get("config", {}).get("half_life_days"),
        }
