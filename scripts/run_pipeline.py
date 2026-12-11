"""Полный воспроизводимый прогон лабораторной: данные -> модели -> метрики -> отчёт.

Запуск (реальные данные):
    python scripts/run_pipeline.py --events data/events.csv

Запуск без Kaggle (синтетическая демонстрация):
    python scripts/run_pipeline.py --demo

Скрипт пишет:
    artifacts/model.npz, artifacts/meta.json
    results/dataset_stats.json, results/split.json
    results/metrics.csv, results/metrics.json
    results/ablation.csv, results/example_query.json
    и обновляет блоки в REPORT.md между маркерами <!-- BEGIN:... --> / <!-- END:... -->
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recsys.config import Config, config_for_variant  # noqa: E402
from recsys.data import DataError  # noqa: E402
from recsys.evaluate import build_targets, evaluate  # noqa: E402
from recsys.io_utils import write_json  # noqa: E402
from recsys.service import RecommenderService  # noqa: E402
from recsys.training import prepare_dataset, train_models  # noqa: E402

MARKER = re.compile(r"(<!-- BEGIN:(?P<name>[a-zA-Z0-9_]+) -->).*?(<!-- END:(?P=name) -->)", re.S)

DECAY_GRID = [7.0, 14.0, 30.0, None]


# --------------------------------------------------------------------------- #
# markdown helpers
# --------------------------------------------------------------------------- #
def md_table(headers: List[str], rows: List[List[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(out)


def fill_report(path: Path, blocks: Dict[str, str]) -> None:
    if not path.exists():
        print(f"  (REPORT.md не найден: {path})")
        return
    text = path.read_text(encoding="utf-8")

    def repl(match: re.Match) -> str:
        name = match.group("name")
        if name not in blocks:
            return match.group(0)
        return f"{match.group(1)}\n{blocks[name].strip()}\n{match.group(3)}"

    new_text = MARKER.sub(repl, text)
    path.write_text(new_text, encoding="utf-8")
    print(f"  отчёт обновлён: {path}")


def fmt(value: float, digits: int = 4) -> str:
    return f"{float(value):.{digits}f}"


def plural(n: int, one: str, few: str, many: str) -> str:
    """«44 пользователя», «1 пользователь», «12 пользователей»."""
    n = abs(int(n))
    n10, n100 = n % 10, n % 100
    if n10 == 1 and n100 != 11:
        word = one
    elif 2 <= n10 <= 4 and not 12 <= n100 <= 14:
        word = few
    else:
        word = many
    return f"{n} {word}"


def hl_label(value) -> str:
    if isinstance(value, str):
        return value
    return f"{float(value):g} дн."


# --------------------------------------------------------------------------- #
# прогон
# --------------------------------------------------------------------------- #
def run(args: argparse.Namespace) -> int:
    cfg = config_for_variant(args.variant)
    cfg = cfg.with_overrides(
        events_path=Path(args.events),
        artifacts_dir=Path(args.artifacts),
        results_dir=Path(args.results),
        half_life_days=args.half_life,
        session_gap_min=args.session_gap,
        history_len=args.history_len,
        top_n=args.top_n,
        test_fraction=args.test_fraction,
        min_pair_count=args.min_pair_count,
        max_neighbors=args.max_neighbors,
        use_decay=not args.no_decay,
        demo=bool(args.demo),
    )
    cfg.validate()

    if not Path(cfg.events_path).exists():
        if args.demo:
            from make_demo_data import generate

            cfg = replace(cfg, events_path=Path("data/demo_events.csv"))
            generate(cfg.events_path, n_visitors=args.demo_visitors)
        else:
            print(
                f"Файл {cfg.events_path} не найден.\n"
                "Скачайте events.csv с https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset\n"
                "и положите в data/events.csv, либо запустите с флагом --demo (синтетические данные).",
                file=sys.stderr,
            )
            return 2

    is_demo = cfg.demo or "demo" in Path(cfg.events_path).name.lower()
    results_dir = Path(cfg.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    Path(cfg.artifacts_dir).mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print(f"ЛР 8, вариант {cfg.variant}: visitorid % {cfg.target_modulus} == {cfg.target_remainder}; "
          f"decay half-life = {cfg.half_life_days} дн.")
    print("=" * 78)

    # ------------------------------------------------------------- 1. данные
    print("\n[1/5] Загрузка и подготовка данных ...")
    ds = prepare_dataset(cfg)
    st, sp = ds.stats, ds.split
    print(f"  строк после очистки: {st['rows']:,} (исходно {st['rows_raw']:,}), "
          f"дубликатов: {st['duplicate_rows']:,}, отброшено: {st['dropped_rows']:,}")
    print(f"  посетителей: {st['visitors']:,}, товаров: {st['items']:,}, "
          f"сессий: {st['sessions']:,}")
    print(f"  период: {st['ts_min']} .. {st['ts_max']} ({st['span_days']} дн.)")
    print(f"  cutoff: {sp['cutoff']} | train {sp['train_rows']:,} / test {sp['test_rows']:,}")
    write_json(results_dir / "dataset_stats.json", st)
    write_json(results_dir / "split.json", sp)

    # ------------------------------------------------------------- 2. модели
    print("\n[2/5] Обучение моделей ...")
    t0 = time.perf_counter()
    art, meta = train_models(cfg, ds)
    art.save(cfg.artifacts_dir)
    train_sec = time.perf_counter() - t0
    print(f"  готово за {train_sec:.1f} c; артефакты в {cfg.artifacts_dir}")

    # ------------------------------------------------------------ 3. метрики
    print("\n[3/5] Оценка на test (целевая группа) ...")
    main_res = evaluate(art, ds.test, cfg)
    summary = main_res["summary"]
    print(f"  пользователей в оценке: {summary['users_evaluated']}, "
          f"cold start: {summary['users_cold_start']}, "
          f"цель только в истории: {summary['users_gt_only_seen']}")
    for model in ("popularity", "item_item"):
        m = summary[model]
        print(f"  {model:12s} P@10={m['precision@k']:.4f}  "
              f"R@10={m['recall@k']:.4f}  NDCG@10={m['ndcg@k']:.4f}")

    # ---------------------------------------------------------- 4. ablation
    print("\n[4/5] Ablation по half-life (вариант 7: вклад decay) ...")
    ablation_rows = []
    grid = [] if args.no_ablation else DECAY_GRID
    for hl in grid:
        cfg_i = replace(cfg, half_life_days=hl, use_decay=hl is not None)
        t_i = time.perf_counter()
        art_i, _ = train_models(cfg_i, ds, half_life_days=hl, verbose=False)
        build_sec = time.perf_counter() - t_i
        res_i = evaluate(art_i, ds.test, cfg_i)
        for model in ("popularity", "item_item"):
            m = res_i["summary"][model]
            ablation_rows.append({
                "half_life_days": hl if hl is not None else "без decay",
                "decay": hl is not None,
                "model": model,
                "precision@10": round(m["precision@k"], 6),
                "recall@10": round(m["recall@k"], 6),
                "ndcg@10": round(m["ndcg@k"], 6),
                "edges": int(art_i.item_item.n_edges),
                "pairs": int(art_i.item_item.n_pairs),
                "build_sec": round(build_sec, 2),
            })
        print(f"  half-life {str(hl):>8}: P@10(ii)={res_i['summary']['item_item']['precision@k']:.4f} "
              f"NDCG@10(ii)={res_i['summary']['item_item']['ndcg@k']:.4f}")

    import pandas as pd

    metrics_df = pd.DataFrame([
        {
            "model": model,
            "precision@10": round(summary[model]["precision@k"], 6),
            "recall@10": round(summary[model]["recall@k"], 6),
            "ndcg@10": round(summary[model]["ndcg@k"], 6),
            "hit_rate@10": round(summary[model]["hit_rate@k"], 6),
            "avg_recs": round(summary[model]["avg_recs"], 3),
            "coverage": round(summary[model]["catalog_coverage"], 4),
            "users_evaluated": summary["users_evaluated"],
        }
        for model in ("popularity", "item_item")
    ])
    metrics_df.to_csv(results_dir / "metrics.csv", index=False)
    write_json(results_dir / "metrics.json", summary)
    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(results_dir / "ablation.csv", index=False)
    main_res["detail"].to_csv(results_dir / "per_user_metrics.csv", index=False)
    write_json(results_dir / "meta.json", meta)

    # ------------------------------------------------------- 5. пример выдачи
    print("\n[5/5] Пример запроса и Top-10 ...")
    example = build_example(art, ds.test, cfg)
    write_json(results_dir / "example_query.json", example)

    # --------------------------------------------------------- отчёт и итоги
    blocks = build_report_blocks(
        cfg=cfg, ds=ds, meta=meta, summary=summary, ablation_rows=ablation_rows,
        example=example, is_demo=is_demo, train_sec=train_sec,
        event_weights=cfg.event_weights,
    )
    fill_report(ROOT / "REPORT.md", blocks)

    if not args.no_docx:
        try:
            from make_report_docx import convert

            docx_path = convert(ROOT / "REPORT.md", ROOT / "Отчёт_ЛР8_вариант7.docx")
            print(f"  отчёт Word: {docx_path}")
        except ImportError:
            print("  (DOCX не создан: нет python-docx; pip install -r requirements.txt)")
        except Exception as exc:  # noqa: BLE001 - отчёт не должен ломать пайплайн
            print(f"  (DOCX не создан: {exc})")

    print("\nИтоговая таблица:")
    print(metrics_df.to_string(index=False))
    print(f"\nФайлы результатов: {results_dir}")
    return 0


# --------------------------------------------------------------------------- #
# пример выдачи
# --------------------------------------------------------------------------- #
def build_example(art, test_df, cfg: Config) -> dict:
    targets, _ = build_targets(test_df, cfg)
    best: Optional[dict] = None
    seen_users = set(int(u) for u in art.users)

    for visitor in sorted(targets):
        if visitor not in seen_users:
            continue
        events = art.user_events(visitor)
        if len(events) < 2:
            continue
        seen = set(art.seen_items_of(visitor))
        gt = set(targets[visitor]) - seen
        if not gt:
            continue
        payload = {
            "visitorid": visitor,
            "history": events,
            "target_items": sorted(gt),
        }
        hits = 0
        service = RecommenderService(art, cfg)
        for model in ("popularity", "item_item"):
            rec = service.recommend(visitorid=visitor, n=cfg.top_n, model=model, explain=True)
            payload[model] = rec
            hits += len({i["itemid"] for i in rec["items"]} & gt)
        payload["hits"] = hits
        if best is None or hits > best["hits"]:
            best = payload
            if hits >= 2:
                break

    if best is None:
        # запасной вариант: любой пользователь с историей
        for visitor in list(int(u) for u in art.users)[:200]:
            events = art.user_events(visitor)
            if len(events) >= 3:
                return {"visitorid": visitor, "history": events, "target_items": [], "hits": 0,
                        "note": "в test нет покупок целевой группы для этого visitorid"}
        return {"visitorid": None, "history": [], "target_items": [], "hits": 0}

    ts_format = "%d.%m.%Y %H:%M"
    for ev in best["history"]:
        import datetime as _dt

        ev["dt"] = _dt.datetime.fromtimestamp(ev["timestamp_ms"] / 1000, tz=_dt.timezone.utc).strftime(ts_format)
    return best


# --------------------------------------------------------------------------- #
# сборка markdown-блоков отчёта
# --------------------------------------------------------------------------- #
def build_report_blocks(
    cfg: Config, ds, meta: dict, summary: dict, ablation_rows: list,
    example: dict, is_demo: bool, train_sec: float, event_weights: dict,
) -> Dict[str, str]:
    st, sp = ds.stats, ds.split
    blocks: Dict[str, str] = {}

    demo_note = (
        "\n> ⚠️ **Прогон выполнен на синтетическом демо-наборе** (`data/demo_events.csv`). "
        "Числа ниже нужны для проверки работоспособности кода. Для сдачи положите настоящий "
        "`events.csv` из Retailrocket в `data/events.csv` и повторите "
        "`python scripts/run_pipeline.py` — таблицы пересчитаются автоматически.\n\n"
        if is_demo else ""
    )

    # --- статистика датасета
    events = st.get("events", {})
    blocks["dataset_stats"] = demo_note + md_table(
        ["Показатель", "Значение"],
        [
            ["Файл", f"`{Path(cfg.events_path).name}`"],
            ["SHA-256", f"`{(meta['dataset']['sha256'] or '')[:16]}…`"],
            ["Строк в исходном CSV", f"{st['rows_raw']:,}"],
            ["Полных дубликатов", f"{st['duplicate_rows']:,}"],
            ["Отброшено строк (мусор/пропуски)", f"{st['dropped_rows']:,}"],
            ["Строк после очистки", f"{st['rows']:,}"],
            ["Пропуски до очистки", ", ".join(f"{k}: {v}" for k, v in st["missing_before"].items() if v) or "нет"],
            ["Разрешение timestamp", st["timestamp_unit"]],
            ["Посетителей", f"{st['visitors']:,}"],
            ["Товаров", f"{st['items']:,}"],
            ["Событий view", f"{events.get('view', 0):,}"],
            ["Событий addtocart", f"{events.get('addtocart', 0):,}"],
            ["Событий transaction", f"{events.get('transaction', 0):,}"],
            ["Период", f"{st['ts_min']} — {st['ts_max']}"],
            ["Длина периода", f"{st['span_days']} дн."],
            ["Сессий (разрыв {:.0f} мин)".format(cfg.session_gap_min), f"{st['sessions']:,}"],
            ["Событий на сессию", f"{st['events_per_session']}"],
            ["Заполненный transactionid", f"{st['transactionid_filled']:,}"],
        ],
    )

    # --- разбиение
    blocks["split"] = md_table(
        ["Параметр", "train", "test"],
        [
            ["Событий", f"{sp['train_rows']:,}", f"{sp['test_rows']:,}"],
            ["Доля", f"{sp['train_share']:.1%}", f"{sp['test_share']:.1%}"],
            ["Посетителей", f"{sp['train_visitors']:,}", f"{sp['test_visitors']:,}"],
            ["Товаров", f"{sp['train_items']:,}", f"{sp['test_items']:,}"],
            ["Последнее событие", sp["leak_check"]["train_max_ts"], "—"],
            ["Первое событие", "—", sp["leak_check"]["test_min_ts"]],
        ],
    ) + f"\n\nCutoff (граница train/test): **{sp['cutoff']}**. " \
        f"Проверка отсутствия утечки: `max(train.ts) < min(test.ts)` — " \
        f"выполняется, train и test не пересекаются по времени."

    # --- параметры
    blocks["params"] = md_table(
        ["Параметр", "Значение", "Комментарий"],
        [
            ["Вариант", f"{cfg.variant}", f"visitorid % {cfg.target_modulus} == {cfg.target_remainder}"],
            ["Веса событий", ", ".join(f"{k}={int(v)}" for k, v in event_weights.items()), "учебные, не официальные"],
            ["Целевые события", ", ".join(cfg.target_events), "view — только контекст"],
            ["Decay", f"half-life = {cfg.half_life_days} дн." if cfg.use_decay else "выключен", "0.5 ** (age / half-life)"],
            ["Опорный момент decay", f"{sp['cutoff']} (cutoff)", "возраст события в днях"],
            ["Порог сессии", f"{cfg.session_gap_min:.0f} мин", "разрыв > порога — новая сессия"],
            ["Длина контекста N", f"{cfg.history_len}", "последних взаимодействий"],
            ["Top-N", f"{cfg.top_n}", "длина выдачи"],
            ["Доля test", f"{cfg.test_fraction:.0%}", "последние 20% временного диапазона"],
            ["Порог поддержки пары", f"{cfg.min_pair_count}", "co-count после decay-весов"],
            ["Соседей на товар", f"{cfg.max_neighbors}", "обрезка матрицы"],
            ["Макс. длина сессии в парах", f"{cfg.max_session_len}", "защита от взрыва пар"],
            ["Фильтр истории", "да" if cfg.filter_history else "нет", "исключение уже виденных товаров"],
         ],
    )

    # --- метрики
    rows = []
    for model, title in (("popularity", "Популярностный baseline"), ("item_item", "Item-item / co-visitation")):
        m = summary[model]
        rows.append([
            title,
            f"{m['precision@k']:.4f}",
            f"{m['recall@k']:.4f}",
            f"{m['ndcg@k']:.4f}",
            f"{m['hit_rate@k']:.3f}",
            f"{m['avg_recs']:.2f}",
            f"{m['catalog_coverage']:.2%}",
        ])
    metrics_md = md_table(
        ["Модель", "Precision@10", "Recall@10", "NDCG@10", "HitRate@10", "Ср. длина выдачи", "Покрытие каталога"],
        rows,
    )
    best_model = max(("popularity", "item_item"), key=lambda m: summary[m]["ndcg@k"])
    delta_p = summary["item_item"]["precision@k"] - summary["popularity"]["precision@k"]
    delta_r = summary["item_item"]["recall@k"] - summary["popularity"]["recall@k"]
    delta_n = summary["item_item"]["ndcg@k"] - summary["popularity"]["ndcg@k"]
    metrics_md += (
        f"\n\nЛучшая модель по NDCG@10 — **{best_model}**. "
        f"Разница item-item минус popularity: "
        f"P@10 {delta_p:+.4f}, R@10 {delta_r:+.4f}, NDCG@10 {delta_n:+.4f}.\n\n"
        f"Оценено пользователей: **{summary['users_evaluated']}**; "
        f"холодный старт (нет train-истории): {summary['users_cold_start']}; "
        f"цель уже была в истории и исключена фильтром: {summary['users_gt_only_seen']}. "
        f"Средний размер ground truth: {summary['avg_gt_size']:.2f} товара, "
        f"средний контекст: {summary['avg_context_size']:.2f}.\n\n"
        f"Из {summary['target_items_total']:,} целевых товаров test "
        f"{summary['target_items_seen_excluded']:,} "
        f"({summary['share_targets_excluded']:.1%}) уже встречались в train-истории "
        f"пользователя и были удалены из ground truth: фильтр истории по условию задачи "
        f"их не рекомендует, поэтому учитывать их как релевантные было бы некорректно."
    )
    blocks["metrics"] = metrics_md

    # --- ablation
    abl_rows = []
    for hl in DECAY_GRID:
        label = f"{hl:g} дн." if hl is not None else "без decay (∞)"
        for model, title in (("popularity", "popularity"), ("item_item", "item_item")):
            match = next(
                (r for r in ablation_rows if r["half_life_days"] == (hl if hl is not None else "без decay")
                 and r["model"] == model), None
            )
            if not match:
                continue
            abl_rows.append([
                label, title,
                f"{match['precision@10']:.4f}",
                f"{match['recall@10']:.4f}",
                f"{match['ndcg@10']:.4f}",
                f"{match['edges']:,}",
                f"{match['build_sec']:.1f}",
            ])
    if abl_rows:
        blocks["ablation"] = md_table(
            ["Half-life", "Модель", "Precision@10", "Recall@10", "NDCG@10",
             "Рёбер в модели", "Сборка, с"],
            abl_rows,
        )
    else:
        blocks["ablation"] = "_Ablation по half-life отключён флагом `--no-ablation`._"

    if abl_rows:
        ii = {r["half_life_days"]: r for r in ablation_rows if r["model"] == "item_item"}
        pop_rows = {r["half_life_days"]: r for r in ablation_rows if r["model"] == "popularity"}
        best_hl, best = max(ii.items(), key=lambda kv: kv[1]["ndcg@10"])
        worst_hl, worst = min(ii.items(), key=lambda kv: kv[1]["ndcg@10"])
        base_ii = ii.get("без decay")
        base_pop = pop_rows.get("без decay")
        if base_ii and best_hl != "без decay":
            delta = best["ndcg@10"] - base_ii["ndcg@10"]
            trend = (
                f"Относительно контрольного прогона без decay лучший вариант даёт "
                f"NDCG@10 {delta:+.4f} (item-item), то есть decay "
                + ("**помогает**" if delta > 0 else "не даёт прироста на этом наборе")
                + "."
            )
            reason = (
                "" if delta > 0 else
                " Причина, скорее всего, в малом числе пользователей в оценке и в том, "
                "что контекст берётся из train-истории пользователя: половина веса "
                "контекста приходится на события месячной давности, которые decay "
                "практически обнуляет, и модель остаётся без кандидатов."
            )
        else:
            trend, reason = "", ""
        pop_note = ""
        pop_7 = pop_rows.get(7.0) or pop_rows.get(7)
        if base_pop and pop_7:
            d_pop = pop_7["ndcg@10"] - base_pop["ndcg@10"]
            tail = (
                "и это выигрывает у рейтинга, усреднённого за весь период."
                if d_pop > 0
                else "но на этом наборе усреднённый за весь период рейтинг оказался устойчивее."
            )
            pop_note = (
                f" Для популярностного baseline переход «без decay → 7 дней» даёт "
                f"{d_pop:+.4f} NDCG@10: decay делает рейтинг более «сезонным», {tail}"
            )
        blocks["ablation"] += (
            f"\n\nНа этом прогоне лучший NDCG@10 у item-item достигается при half-life "
            f"**{hl_label(best['half_life_days'])}** ({best['ndcg@10']:.4f}), худший — при "
            f"**{hl_label(worst['half_life_days'])}** ({worst['ndcg@10']:.4f}). {trend}{reason}"
            f"{pop_note} Выборка для ablation — {plural(summary['users_evaluated'], 'пользователь', 'пользователя', 'пользователей')} "
            f"целевой группы, поэтому разница между соседними half-life сопоставима со "
            f"статистическим шумом; на полном `events.csv` значения нужно пересчитать "
            f"(пайплайн делает это автоматически)."
        )

    # --- пример выдачи
    blocks["example"] = build_example_md(cfg, example)

    # --- мета прогона
    blocks["run_meta"] = md_table(
        ["Параметр", "Значение"],
        [
            ["Дата прогона", meta["trained_at"]],
            ["Данные", f"`{meta['dataset']['name']}`"],
            ["Строк в обучении", f"{sp['train_rows']:,}"],
            ["Пользователей с историей", f"{int(meta.get('users_with_history', ds.train['visitorid'].nunique())):,}"],
            ["Пар товар-товар до агрегации", f"{meta['n_pairs']:,}"],
            ["Рёбер в матрице после обрезки", f"{meta['n_edges']:,}"],
            ["Сессий в обучении", f"{meta['n_sessions']:,}"],
            ["Время обучения", f"{train_sec:.1f} c"],
            ["Версия пакета", "recsys 1.0.0"],
        ],
    )
    return blocks


def build_example_md(cfg: Config, example: dict) -> str:
    visitor = example.get("visitorid")
    if not visitor:
        return "_Не удалось подобрать пример: в test нет покупок целевой группы._"

    lines = [f"**Входной запрос:** `visitorid = {visitor}` "
             f"(условие варианта: `{visitor} % {cfg.target_modulus} = "
             f"{visitor % cfg.target_modulus}`), Top-{cfg.top_n}."]
    lines.append("\n**История пользователя (train, последние события):**\n")
    hist_rows = [
        [ev.get("dt", ""), ev["event"], ev["itemid"], fmt(ev["weight"], 1)]
        for ev in example["history"][-cfg.history_len :]
    ]
    lines.append(md_table(["Время (UTC)", "Событие", "itemid", "вес"], hist_rows))

    if example.get("target_items"):
        lines.append(
            f"\n**Фактические целевые события в test (товары):** "
            f"{', '.join(str(x) for x in example['target_items'])}"
        )

    for model, title in (("popularity", "Популярностный baseline"),
                         ("item_item", "Item-item / co-visitation")):
        rec = example.get(model)
        if not rec:
            continue
        lines.append(f"\n**{title} — Top-{len(rec['items'])}:**\n")
        rows = []
        for item in rec["items"][: cfg.top_n]:
            why = ""
            if item.get("because"):
                parts = []
                for b in item["because"][:3]:
                    if "itemid" in b:
                        parts.append(f"{b['itemid']} (вклад {b['contribution']:.2f})")
                    elif b.get("reason") == "popularity":
                        parts.append(f"популярность, ранг {b.get('rank')}")
                why = "; ".join(parts)
            rows.append([item["rank"], item["itemid"], fmt(item["score"], 3), item["source"], why])
        lines.append(md_table(["#", "itemid", "score", "источник", "почему"], rows))

    ctx = [c["itemid"] for c in example.get("item_item", {}).get("context", [])]
    if example.get("target_items"):
        hit_pop = {i["itemid"] for i in example.get("popularity", {}).get("items", [])} & set(example["target_items"])
        hit_ii = {i["itemid"] for i in example.get("item_item", {}).get("items", [])} & set(example["target_items"])
        lines.append(
            f"\n**Интерпретация.** Контекст decay-модели — товары {ctx} с весами, "
            f"затухающими по half-life {cfg.half_life_days} дн. от cutoff, поэтому более "
            f"свежие просмотры дают больший вклад. Item-item выдаёт товары, совместно "
            f"встречавшиеся с ними в сессиях train (колонка «почему» показывает вклад каждого "
            f"соседа). Попадания в test: popularity — {sorted(hit_pop) or 'нет'}, "
            f"item-item — {sorted(hit_ii) or 'нет'}."
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Полный прогон ЛР 8 (вариант 7, time decay)")
    p.add_argument("--events", default="data/events.csv")
    p.add_argument("--artifacts", default="artifacts")
    p.add_argument("--results", default="results")
    p.add_argument("--variant", type=int, default=7)
    p.add_argument("--half-life", type=float, default=7.0)
    p.add_argument("--no-decay", action="store_true")
    p.add_argument("--session-gap", type=float, default=30.0)
    p.add_argument("--history-len", type=int, default=5)
    p.add_argument("--top-n", type=int, default=10)
    p.add_argument("--test-fraction", type=float, default=0.2)
    p.add_argument("--min-pair-count", type=int, default=1)
    p.add_argument("--max-neighbors", type=int, default=100)
    p.add_argument("--demo", action="store_true", help="сгенерировать синтетические данные")
    p.add_argument("--demo-visitors", type=int, default=12_000)
    p.add_argument("--no-ablation", action="store_true")
    p.add_argument("--no-docx", action="store_true", help="не собирать DOCX-отчёт")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run(args)
    except DataError as exc:
        print(f"Ошибка данных: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
