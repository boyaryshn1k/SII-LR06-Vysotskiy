"""CLI рекомендательного сервиса.

Примеры:
    python -m recsys.cli train --events data/events.csv
    python -m recsys.cli evaluate
    python -m recsys.cli query --visitor 123456 --n 10
    python -m recsys.cli query --items 100 200 300 --model popularity
    python -m recsys.cli serve --port 8000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from .artifacts import Artifacts
from .config import Config, config_for_variant
from .evaluate import evaluate
from .service import RecommenderService
from .training import prepare_dataset, train_and_save


def _base_config(args: argparse.Namespace) -> Config:
    cfg = config_for_variant(int(args.variant))
    return cfg.with_overrides(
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
    )


def cmd_train(args: argparse.Namespace) -> int:
    cfg = _base_config(args)
    print(f"Обучение: {cfg.events_path}  (вариант {cfg.variant})")
    art, dataset = train_and_save(cfg, nrows=args.nrows)
    print("Готово. Артефакты:", cfg.artifacts_dir)
    print(f"  train: {dataset.split['train_rows']:,} событий, "
          f"test: {dataset.split['test_rows']:,}, cutoff: {dataset.split['cutoff']}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    cfg = _base_config(args)
    art = Artifacts.load(cfg.artifacts_dir)
    # оценка всегда идёт с теми параметрами, с которыми модель обучалась
    meta_cfg = art.meta.get("config") or {}
    if meta_cfg:
        cfg = Config.from_describe(meta_cfg, fallback=cfg)
        if not Path(cfg.events_path).exists():  # данные переехали — берём аргумент CLI
            cfg = cfg.with_overrides(events_path=Path(args.events))
    dataset = prepare_dataset(cfg, nrows=args.nrows)
    result = evaluate(art, dataset.test, cfg)
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    return 0


def cmd_query(args: argparse.Namespace) -> int:
    cfg = _base_config(args)
    art = Artifacts.load(cfg.artifacts_dir)
    service = RecommenderService(art, cfg)
    payload = service.recommend(
        visitorid=args.visitor,
        items=args.items,
        n=args.n,
        model=args.model,
        explain=args.explain,
        pad_with_popularity=not args.strict,
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from .api import serve

    cfg = _base_config(args)
    art = Artifacts.load(cfg.artifacts_dir)
    serve(art, cfg, host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--events", default="data/events.csv", help="путь к events.csv")
    common.add_argument("--artifacts", default="artifacts", help="папка артефактов")
    common.add_argument("--results", default="results", help="папка результатов")
    common.add_argument("--variant", type=int, default=7, help="номер варианта (7)")
    common.add_argument("--half-life", type=float, default=7.0,
                        help="период полураспада decay в днях")
    common.add_argument("--no-decay", action="store_true", help="выключить decay")
    common.add_argument("--session-gap", type=float, default=30.0,
                        help="порог разрыва сессии, минуты")
    common.add_argument("--history-len", type=int, default=5,
                        help="сколько последних событий в контексте")
    common.add_argument("--top-n", type=int, default=10, help="длина выдачи")
    common.add_argument("--test-fraction", type=float, default=0.2)
    common.add_argument("--min-pair-count", type=int, default=1)
    common.add_argument("--max-neighbors", type=int, default=100)
    common.add_argument("--nrows", type=int, default=None,
                        help="прочитать только первые N строк (отладка)")

    parser = argparse.ArgumentParser(
        prog="recsys", description="Рекомендательный сервис Retailrocket (ЛР 8, вариант 7)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", parents=[common], help="обучить и сохранить модели")
    p_train.set_defaults(func=cmd_train)

    p_eval = sub.add_parser("evaluate", parents=[common], help="метрики на test")
    p_eval.set_defaults(func=cmd_evaluate)

    p_query = sub.add_parser("query", parents=[common], help="Top-N для visitorid/сессии")
    p_query.add_argument("--visitor", type=int, default=None)
    p_query.add_argument("--items", type=int, nargs="*", default=None)
    p_query.add_argument("--n", type=int, default=10)
    p_query.add_argument("--model", choices=["item_item", "popularity"], default="item_item")
    p_query.add_argument("--no-explain", dest="explain", action="store_false", default=True)
    p_query.add_argument("--strict", action="store_true",
                         help="не дополнять выдачу популярностным fallback")
    p_query.set_defaults(func=cmd_query)

    p_serve = sub.add_parser("serve", parents=[common], help="HTTP API")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.set_defaults(func=cmd_serve)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except FileNotFoundError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - CLI должен печатать понятную ошибку
        from .data import DataError

        if isinstance(exc, DataError):
            print(f"Ошибка данных: {exc}", file=sys.stderr)
            return 3
        raise


if __name__ == "__main__":
    raise SystemExit(main())
