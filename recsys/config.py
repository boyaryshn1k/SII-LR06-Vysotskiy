"""Конфигурация эксперимента.

Все параметры собраны в одном месте, чтобы их можно было
менять из CLI, из скрипта пайплайна и из HTTP API.

Лабораторная работа № 8, вариант 7:
    visitorid % 30 == 6, сценарий «Свежесть»,
    индивидуальное условие — умножать вклад события на временной decay.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, Optional

# Учебные веса событий из методички (это НЕ официальные веса Retailrocket).
DEFAULT_EVENT_WEIGHTS: Dict[str, float] = {
    "view": 1.0,
    "addtocart": 3.0,
    "transaction": 5.0,
}

# Поля, которые обязаны присутствовать в events.csv.
REQUIRED_COLUMNS = ("timestamp", "visitorid", "event", "itemid")


@dataclass
class Config:
    """Параметры загрузки данных, моделей и оценки."""

    # ---------- пути ----------
    events_path: Path = Path("data/events.csv")
    artifacts_dir: Path = Path("artifacts")
    results_dir: Path = Path("results")

    # ---------- вариант задания ----------
    variant: int = 7
    target_modulus: int = 30
    target_remainder: int = 6  # variant - 1, можно переопределить

    # ---------- веса и decay (вариант 7) ----------
    event_weights: Dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_EVENT_WEIGHTS)
    )
    # Период полураспада в днях. None -> decay выключен (контрольный прогон).
    half_life_days: Optional[float] = 7.0
    use_decay: bool = True

    # ---------- сессии и контекст ----------
    session_gap_min: float = 30.0  # учебный порог разрыва сессии
    history_len: int = 5  # сколько последних взаимодействий берём в контекст
    top_n: int = 10

    # ---------- разбиение ----------
    test_fraction: float = 0.2

    # ---------- item-item модель ----------
    min_pair_count: int = 1  # порог поддержки пары
    max_neighbors: int = 100  # сколько соседей храним на товар
    max_session_len: int = 50  # ограничение длины сессии при генерации пар
    max_items: int = 200_000  # ограничение числа товаров (память)

    # ---------- выдача ----------
    filter_history: bool = True  # исключать товары из истории пользователя
    target_events: tuple = ("addtocart", "transaction")  # целевые события
    context_events: tuple = ("view",)  # view — только контекст

    # ---------- прочее ----------
    demo: bool = False
    random_seed: int = 42

    # -------- производные величины --------
    @property
    def half_life_seconds(self) -> Optional[float]:
        if not self.use_decay or self.half_life_days is None:
            return None
        return float(self.half_life_days) * 86400.0

    def describe(self) -> Dict[str, Any]:
        """Параметры в виде словаря (для meta.json и отчёта)."""
        data = asdict(self)
        data["events_path"] = str(self.events_path)
        data["artifacts_dir"] = str(self.artifacts_dir)
        data["results_dir"] = str(self.results_dir)
        data["target_events"] = list(self.target_events)
        data["context_events"] = list(self.context_events)
        data["half_life_seconds"] = self.half_life_seconds
        return data

    def save_json(self, path: Path) -> None:
        Path(path).write_text(
            json.dumps(self.describe(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def with_overrides(self, **kwargs: Any) -> "Config":
        """Копия конфига с заменой отдельных полей (None-значения игнорируются)."""
        known = {f.name for f in fields(self)}
        unknown = set(kwargs) - known
        if unknown:
            raise TypeError(f"Неизвестные параметры конфигурации: {sorted(unknown)}")
        clean = {k: v for k, v in kwargs.items() if v is not None}
        data = {
            f.name: (clean[f.name] if f.name in clean else getattr(self, f.name))
            for f in fields(self)
        }
        new = Config(**data)
        new.event_weights = dict(self.event_weights)
        new.event_weights.update(clean.get("event_weights") or {})
        return new

    @classmethod
    def from_describe(cls, payload: Dict[str, Any], fallback: "Config") -> "Config":
        """Восстанавливает конфиг из ``meta.json`` (поле ``config``).

        Нужно, чтобы оценка и выдача использовали те же параметры, с которыми
        модель обучалась, а не аргументы командной строки по умолчанию.
        """
        known = {f.name for f in fields(cls)}
        data: Dict[str, Any] = {
            f.name: getattr(fallback, f.name) for f in fields(cls)
        }
        for key in known:
            if key in payload and payload[key] is not None:
                data[key] = payload[key]
        for path_field in ("events_path", "artifacts_dir", "results_dir"):
            data[path_field] = Path(str(data[path_field]))
        data["target_events"] = tuple(data["target_events"])
        data["context_events"] = tuple(data["context_events"])
        data["event_weights"] = {
            str(k): float(v) for k, v in dict(payload.get("event_weights") or {}).items()
        } or dict(fallback.event_weights)
        cfg = cls(**data)
        return cfg

    def validate(self) -> None:
        if self.variant != self.target_remainder + 1:
            raise ValueError(
                f"variant={self.variant} не согласован с target_remainder="
                f"{self.target_remainder} (ожидается variant - 1)"
            )
        if not 0.0 < float(self.test_fraction) < 1.0:
            raise ValueError("test_fraction должен быть в интервале (0, 1)")
        if int(self.history_len) < 1:
            raise ValueError("history_len должен быть >= 1")
        if int(self.top_n) < 1:
            raise ValueError("top_n должен быть >= 1")
        if self.half_life_days is not None and float(self.half_life_days) <= 0:
            raise ValueError("half_life_days должен быть > 0")
        missing = set(self.target_events) - set(self.event_weights)
        if missing:
            raise ValueError(f"Целевые события без весов: {sorted(missing)}")


def config_for_variant(variant: int, **kwargs: Any) -> Config:
    """Конфиг с автоматическим target_remainder = variant - 1."""
    cfg = Config(**kwargs)
    cfg.variant = variant
    cfg.target_remainder = variant - 1
    return cfg
