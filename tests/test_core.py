"""Тесты: decay, метрики, разметка сессий, пары товар-товар, сквозной сервис."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from recsys.data import add_session_id, prepare_events, split_by_time
from recsys.evaluate import ndcg_at_k, precision_at_k, recall_at_k
from recsys.io_utils import decay_factor
from recsys.models import session_pairs


class TestDecay(unittest.TestCase):
    def test_zero_age_is_one(self):
        self.assertAlmostEqual(float(decay_factor(0.0, 7 * 86400)), 1.0)

    def test_half_life_halves(self):
        self.assertAlmostEqual(float(decay_factor(7 * 86400, 7 * 86400)), 0.5)
        self.assertAlmostEqual(float(decay_factor(14 * 86400, 7 * 86400)), 0.25)

    def test_negative_age_clipped(self):
        self.assertAlmostEqual(float(decay_factor(-100.0, 86400)), 1.0)

    def test_no_decay(self):
        self.assertAlmostEqual(float(decay_factor(10 ** 9, None)), 1.0)


class TestMetrics(unittest.TestCase):
    def test_precision_recall(self):
        recs = [1, 2, 3, 4]
        rel = {2, 4, 9}
        self.assertAlmostEqual(precision_at_k(recs, rel, 4), 2 / 4)
        self.assertAlmostEqual(recall_at_k(recs, rel, 4), 2 / 3)

    def test_ndcg_perfect(self):
        self.assertAlmostEqual(ndcg_at_k([1, 2], {1, 2}, 2), 1.0)

    def test_ndcg_order_matters(self):
        rel = {1}
        # релевантный товар выше в выдаче -> больше NDCG
        self.assertGreater(ndcg_at_k([1, 2], rel, 2), ndcg_at_k([2, 1], rel, 2))

    def test_ndcg_zero(self):
        self.assertAlmostEqual(ndcg_at_k([5, 6], {1}, 2), 0.0)


class TestSessions(unittest.TestCase):
    def _frame(self):
        t0 = 1_700_000_000_000
        return pd.DataFrame(
            {
                "visitorid": [1, 1, 1, 2],
                "timestamp_ms": [t0, t0 + 5 * 60_000, t0 + 60 * 60_000, t0],
                "itemid": [10, 11, 12, 20],
                "event": ["view", "view", "view", "view"],
                "ts": pd.to_datetime([t0, t0 + 5 * 60_000, t0 + 60 * 60_000, t0], unit="ms", utc=True),
            }
        )

    def test_gap_creates_new_session(self):
        df = add_session_id(self._frame(), gap_min=30)
        by_item = dict(zip(df["itemid"], df["session_id"]))
        self.assertEqual(by_item[10], by_item[11])  # 5 минут — та же сессия
        self.assertNotEqual(by_item[11], by_item[12])  # 55 минут — новая сессия

    def test_time_split_no_overlap(self):
        df = add_session_id(self._frame(), gap_min=30)
        train, test, cutoff = split_by_time(df, 0.5)
        self.assertTrue((train["timestamp_ms"] < cutoff).all())
        self.assertTrue((test["timestamp_ms"] >= cutoff).all())


class TestPairs(unittest.TestCase):
    def test_pair_count(self):
        items = np.array([1, 2, 3], dtype=np.int64)
        weights = np.array([1.0, 1.0, 1.0])
        first, second = session_pairs(items, weights, np.array([3]), np.array([0]))
        self.assertEqual(len(first), 3)  # 3 пары из 3 товаров
        pairs = {tuple(sorted((int(items[a]), int(items[b])))) for a, b in zip(first, second)}
        self.assertEqual(pairs, {(1, 2), (1, 3), (2, 3)})

    def test_single_item_session(self):
        first, second = session_pairs(
            np.array([7], dtype=np.int64), np.array([1.0]), np.array([1]), np.array([0])
        )
        self.assertEqual(len(first), 0)


class TestServices(unittest.TestCase):
    """Сквозной тест на демо-данных (пропускается, если файла нет)."""

    @classmethod
    def setUpClass(cls):
        cls.path = Path("data/demo_events.csv")
        if not cls.path.exists():
            raise unittest.SkipTest("нет data/demo_events.csv — запустите scripts/make_demo_data.py")

        from recsys.config import config_for_variant
        from recsys.training import prepare_dataset

        cls.cfg = config_for_variant(7).with_overrides(events_path=cls.path)
        cls.ds = prepare_dataset(cls.cfg)

    def test_history_excluded(self):
        from recsys.training import train_models
        from recsys.service import RecommenderService

        art, _ = train_models(self.cfg, self.ds, verbose=False)
        service = RecommenderService(art, self.cfg)
        visitor = int(art.users[len(art.users) // 2])
        seen = set(art.seen_items_of(visitor))
        payload = service.recommend(visitorid=visitor, n=10, model="item_item")
        returned = {i["itemid"] for i in payload["items"]}
        self.assertFalse(returned & seen)
        self.assertEqual(len(returned), 10)

    def test_session_items(self):
        from recsys.training import train_models
        from recsys.service import RecommenderService

        art, _ = train_models(self.cfg, self.ds, verbose=False)
        payload = RecommenderService(art, self.cfg).recommend(
            items=[1, 2, 3], n=5, model="item_item"
        )
        self.assertEqual(len(payload["items"]), 5)
        self.assertNotIn(1, {i["itemid"] for i in payload["items"]})


if __name__ == "__main__":
    unittest.main()
