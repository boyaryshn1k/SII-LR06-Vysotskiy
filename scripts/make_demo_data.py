"""Генератор синтетического демо-набора в схеме Retailrocket events.csv.

Нужен только для проверки работоспособности пайплайна без Kaggle-аккаунта.
Итоговые числа отчёта должны быть получены на настоящем events.csv.

Структура данных намеренно «удобная» для рекомендаций: у посетителя есть
устойчивая любимая категория, а покупка совершается в той же сессии, где
он смотрел товары. Это позволяет проверить, что item-item модель ловит
совместные появления, а popularity — глобальные хиты.

Запуск:
    python scripts/make_demo_data.py --out data/demo_events.csv --visitors 12000
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

CATEGORIES = 20
ITEMS_PER_CATEGORY = 20


def generate(
    out_path: Path,
    n_visitors: int = 12_000,
    days: int = 90,
    seed: int = 42,
) -> Path:
    rng = np.random.default_rng(seed)
    n_items = CATEGORIES * ITEMS_PER_CATEGORY

    # смещённая популярность внутри категории: 1-й товар популярнее 20-го
    base_pop = 1.0 / np.power(np.arange(1, ITEMS_PER_CATEGORY + 1), 0.9)
    base_pop = base_pop / base_pop.sum()

    # у каждого товара свой «пик» популярности: ассортимент живёт во времени,
    # поэтому decay (вариант 7) действительно должен помогать
    item_peak_day = rng.uniform(0, days, size=n_items + 1)  # индекс = itemid
    trend_width = max(8.0, days / 6.0)

    t_end = datetime(2024, 6, 30, tzinfo=timezone.utc)
    t_start = t_end - timedelta(days=days)
    span_ms = int((t_end - t_start).total_seconds() * 1000)
    t0_ms = int(t_start.timestamp() * 1000)

    rows: list[tuple] = []
    transaction_id = 1_000_000

    visitor_ids = np.unique(rng.integers(10_000, 999_999, size=n_visitors * 2))[:n_visitors]

    for visitor in visitor_ids:
        fav_cat = int(rng.integers(0, CATEGORIES))
        n_sessions = int(1 + rng.poisson(0.8))
        for _ in range(n_sessions):
            start_ms = int(rng.integers(0, span_ms))
            day = start_ms / 86_400_000.0
            cat = fav_cat if rng.random() < 0.9 else int(rng.integers(0, CATEGORIES))
            n_events = int(np.clip(rng.normal(5.5, 2.0), 2, 12))

            # текущий «тренд» товаров категории на этот день
            idxs = np.arange(1, ITEMS_PER_CATEGORY + 1)
            items_cat = cat * ITEMS_PER_CATEGORY + idxs
            trend = 0.35 + 0.65 * np.exp(
                -((day - item_peak_day[items_cat]) / trend_width) ** 2
            )
            pop_now = base_pop * trend
            pop_now = pop_now / pop_now.sum()

            for k in range(n_events):
                if rng.random() < 0.93:
                    item = int(items_cat[int(rng.choice(ITEMS_PER_CATEGORY, p=pop_now))])
                else:
                    item = int(rng.integers(1, n_items + 1))

                start_ms += int(rng.exponential(200) * 1000) + 4_000
                if start_ms >= span_ms:
                    start_ms = span_ms - 1

                if k == n_events - 1 and rng.random() < 0.45:
                    event = "transaction"  # покупка последнего просмотренного
                elif k >= n_events - 2 and rng.random() < 0.35:
                    event = "addtocart"
                else:
                    event = "view"

                ts = t0_ms + start_ms
                tid = None
                if event == "transaction":
                    tid = transaction_id
                    transaction_id += 1
                rows.append((ts, int(visitor), event, int(item), tid))

    df = pd.DataFrame(rows, columns=["timestamp", "visitorid", "event", "itemid", "transactionid"])
    df["itemid"] = df["itemid"].astype("int64")

    # немного полных дубликатов, чтобы проверить очистку
    n_dup = max(1, len(df) // 400)
    dup = df.sample(n=n_dup, random_state=seed)
    df = pd.concat([df, dup], ignore_index=True)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Сгенерировано {len(df):,} строк -> {out_path}")
    print(f"  посетителей: {df['visitorid'].nunique():,}; товаров: {df['itemid'].nunique():,}")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Демо-данные в схеме Retailrocket")
    parser.add_argument("--out", default="data/demo_events.csv")
    parser.add_argument("--visitors", type=int, default=12_000)
    parser.add_argument("--days", type=int, default=90)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate(Path(args.out), args.visitors, args.days, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
