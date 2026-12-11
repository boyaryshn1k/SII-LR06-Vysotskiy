"""Сохранение и загрузка обученных артефактов (npz + meta.json).

Артефакты пишутся в ``artifacts/`` и читаются CLI/HTTP-сервисом, чтобы
выдача работала без повторного обучения.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from .config import Config
from .io_utils import read_json, write_json
from .models import ItemItemModel, PopularityModel

EVENT_CODE = {"view": 0, "addtocart": 1, "transaction": 2}
CODE_EVENT = {v: k for k, v in EVENT_CODE.items()}


@dataclass
class Artifacts:
    """Обученная модель + история пользователей + метаданные."""

    pop: PopularityModel
    item_item: ItemItemModel
    meta: Dict

    # история: пользователи -> последние события
    users: np.ndarray            # (U,) int64, отсортированы
    hist_indptr: np.ndarray      # (U+1,)
    hist_items: np.ndarray
    hist_ts: np.ndarray          # мс
    hist_w: np.ndarray           # веса событий (без decay)
    hist_ecode: np.ndarray       # 0=view, 1=addtocart, 2=transaction

    # полный набор «уже виденных» товаров пользователя (для фильтра)
    seen_indptr: np.ndarray
    seen_items: np.ndarray

    _user_row: Dict[int, int] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self._user_row is None:
            self._user_row = {int(u): i for i, u in enumerate(self.users)}

    # ------------------------------------------------------------------ meta
    @property
    def cutoff_ms(self) -> int:
        return int(self.meta["split"]["cutoff_ms"])

    @property
    def train_end_ms(self) -> int:
        return int(self.meta["split"]["train_end_ms"])

    # -------------------------------------------------------------- история
    def has_user(self, visitorid: int) -> bool:
        return int(visitorid) in self._user_row

    def user_events(self, visitorid: int) -> list[dict]:
        row = self._user_row.get(int(visitorid))
        if row is None:
            return []
        a, b = self.hist_indptr[row], self.hist_indptr[row + 1]
        return [
            {
                "itemid": int(self.hist_items[k]),
                "timestamp_ms": int(self.hist_ts[k]),
                "event": CODE_EVENT.get(int(self.hist_ecode[k]), "view"),
                "weight": float(self.hist_w[k]),
            }
            for k in range(a, b)
        ]

    def seen_items_of(self, visitorid: int) -> list[int]:
        row = self._user_row.get(int(visitorid))
        if row is None:
            return []
        a, b = self.seen_indptr[row], self.seen_indptr[row + 1]
        return [int(x) for x in self.seen_items[a:b]]

    # -------------------------------------------------------------------- io
    def save(self, artifacts_dir: Path) -> None:
        out = Path(artifacts_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out / "model.npz",
            pop_items=self.pop.items,
            pop_scores=self.pop.scores,
            pop_n=self.pop.n_events,
            anchor_items=self.item_item.anchor_items,
            indptr=self.item_item.indptr,
            neighbor_items=self.item_item.neighbor_items,
            neighbor_scores=self.item_item.neighbor_scores,
            users=self.users,
            hist_indptr=self.hist_indptr,
            hist_items=self.hist_items,
            hist_ts=self.hist_ts,
            hist_w=self.hist_w,
            hist_ecode=self.hist_ecode,
            seen_indptr=self.seen_indptr,
            seen_items=self.seen_items,
        )
        write_json(out / "meta.json", self.meta)

    @classmethod
    def load(cls, artifacts_dir: Path) -> "Artifacts":
        src = Path(artifacts_dir)
        if not (src / "model.npz").exists():
            raise FileNotFoundError(
                f"Нет обученной модели в {src}. Сначала выполните: python -m recsys.cli train"
            )
        meta = read_json(src / "meta.json")
        data = np.load(src / "model.npz", allow_pickle=False)

        pop = PopularityModel()
        pop.items = data["pop_items"]
        pop.scores = data["pop_scores"]
        pop.n_events = data["pop_n"]
        pop._index = {int(i): k for k, i in enumerate(pop.items)}

        params = meta.get("model_params", {})
        item_model = ItemItemModel(
            min_pair_count=int(params.get("min_pair_count", 1)),
            max_neighbors=int(params.get("max_neighbors", 100)),
            max_session_len=int(params.get("max_session_len", 50)),
            max_items=int(params.get("max_items", 200_000)),
        )
        item_model.anchor_items = data["anchor_items"]
        item_model.indptr = data["indptr"]
        item_model.neighbor_items = data["neighbor_items"]
        item_model.neighbor_scores = data["neighbor_scores"]
        item_model.multiplier = int(meta.get("multiplier", 0))
        item_model.n_pairs = int(meta.get("n_pairs", 0))
        item_model.n_edges = int(len(item_model.neighbor_items))
        item_model.n_sessions = int(meta.get("n_sessions", 0))
        item_model._row = {
            int(a): i for i, a in enumerate(item_model.anchor_items)
        }

        return cls(
            pop=pop,
            item_item=item_model,
            meta=meta,
            users=data["users"],
            hist_indptr=data["hist_indptr"],
            hist_items=data["hist_items"],
            hist_ts=data["hist_ts"],
            hist_w=data["hist_w"],
            hist_ecode=data["hist_ecode"],
            seen_indptr=data["seen_indptr"],
            seen_items=data["seen_items"],
        )


def build_history_arrays(
    recent: pd.DataFrame, seen: pd.DataFrame
) -> tuple[np.ndarray, ...]:
    """Упаковывает историю пользователей в CSR-массивы.

    ``recent`` — последние события (visitorid, itemid, timestamp_ms, w, event),
    ``seen``  — все уникальные товары пользователя (visitorid, itemid).
    """
    recent = recent.sort_values(["visitorid", "timestamp_ms"], kind="mergesort").reset_index(drop=True)
    users = np.sort(recent["visitorid"].unique()).astype(np.int64)
    if len(recent):
        starts = np.flatnonzero(
            np.r_[True, recent["visitorid"].to_numpy()[1:] != recent["visitorid"].to_numpy()[:-1]]
        )
        sizes = np.diff(np.r_[starts, len(recent)])
    else:
        starts = np.empty(0, dtype=np.int64)
        sizes = np.empty(0, dtype=np.int64)
    hist_indptr = np.r_[starts, len(recent)].astype(np.int64)

    seen = seen.sort_values(["visitorid", "itemid"], kind="mergesort").reset_index(drop=True)
    seen_users = np.sort(seen["visitorid"].unique()).astype(np.int64)
    if len(seen):
        s_starts = np.flatnonzero(
            np.r_[True, seen["visitorid"].to_numpy()[1:] != seen["visitorid"].to_numpy()[:-1]]
        )
    else:
        s_starts = np.empty(0, dtype=np.int64)
    seen_indptr = np.r_[s_starts, len(seen)].astype(np.int64)

    # обе структуры должны описывать один и тот же список пользователей
    if not np.array_equal(users, seen_users):
        raise ValueError("Списки пользователей в истории и в seen не совпадают")

    return (
        users,
        hist_indptr,
        recent["itemid"].to_numpy(dtype=np.int64),
        recent["timestamp_ms"].to_numpy(dtype=np.int64),
        recent["w"].to_numpy(dtype=np.float64),
        recent["event"].map(EVENT_CODE).fillna(0).to_numpy(dtype=np.uint8),
        seen_indptr,
        seen["itemid"].to_numpy(dtype=np.int64),
    )
