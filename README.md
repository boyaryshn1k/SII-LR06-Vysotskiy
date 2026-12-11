# Рекомендательный сервис товаров — ЛР № 8, вариант 7

Полный базовый цикл разработки рекомендательного сервиса на событийных данных
Retailrocket: очистка событий, временное разбиение, две модели (популярностный baseline
и item-item/co-visitation), оценка Top-10 по Precision/Recall/NDCG, CLI и HTTP API.

**Вариант 7** — сценарий «Свежесть»: вклад события умножается на временной decay.
Целевая группа: `visitorid % 30 == 6`. Подробный отчёт — в [REPORT.md](REPORT.md).

> Веса событий `view=1, addtocart=3, transaction=5` — учебные параметры из методички,
> а не официальные веса Retailrocket.

---

## Быстрый старт

```bash
# 1. окружение
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS
pip install -r requirements.txt

# 2. данные: скачать events.csv с Kaggle и положить в data/events.csv
#    https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset

# 3. полный прогон: обучение -> метрики -> ablation -> автозаполнение отчёта
python scripts/run_pipeline.py
```

Без Kaggle-аккаунта (проверка работоспособности на синтетических данных):

```bash
python scripts/run_pipeline.py --demo
```

Демо-набор генерируется в `data/demo_events.csv` той же схемой, что и `events.csv`;
все числа в отчёте при этом помечаются как демонстрационные.

Пайплайн сам обновляет блоки в `REPORT.md` и пересобирает
`Отчёт_ЛР8_вариант7.docx` (Word-версию отчёта).

## Команды

| Задача | Команда |
|---|---|
| Обучить и сохранить модели | `python -m recsys.cli train` |
| Пересчитать метрики | `python -m recsys.cli evaluate` |
| Top-10 по visitorid | `python -m recsys.cli query --visitor 123456 --n 10` |
| Top-10 по товарам сессии | `python -m recsys.cli query --items 100 200 300` |
| HTTP API + веб-страница | `python -m recsys.cli serve --port 8000` |
| Отчёт в Word | `python scripts/make_report_docx.py` |
| Тесты | `python -m unittest discover -s tests -v` |

Пример ответа CLI:

```json
{
  "model": "item_item",
  "visitorid": 126126,
  "items": [
    {"rank": 1, "itemid": 63, "score": 190.174, "source": "item_item",
     "because": [{"itemid": 65, "contribution": 127.2}, {"itemid": 62, "contribution": 62.97}]}
  ],
  "context": [{"itemid": 65, "weight": 5.0}, {"itemid": 62, "weight": 1.0}],
  "excluded_count": 2
}
```

## HTTP API

```text
GET  /health
GET  /recommend?visitorid=123456&n=10&model=item_item
GET  /recommend?items=100,200,300&n=10&model=popularity
POST /recommend   {"visitorid": 123456, "n": 10}
POST /recommend   {"items": [100, 200, 300], "n": 10, "explain": true}
```

```bash
curl "http://127.0.0.1:8000/recommend?visitorid=123456&n=10"
curl -X POST http://127.0.0.1:8000/recommend \
     -H "Content-Type: application/json" \
     -d "{\"items\": [100, 200, 300], \"n\": 10}"
```

Открыть `http://127.0.0.1:8000/` — простая страница выдачи (вход visitorid или список
товаров, выбор модели, таблица Top-N).

## Параметры эксперимента (вариант 7)

| Параметр | Значение | Где менять |
|---|---|---|
| Веса событий | view=1, addtocart=3, transaction=5 | `recsys/config.py` |
| Decay | half-life 7 дней (`0.5 ** (age/half_life)`) | `--half-life`, `--no-decay` |
| Опорный момент decay | cutoff (граница train/test) | — |
| Порог разрыва сессии | 30 минут | `--session-gap` |
| Контекст запроса | последние 5 взаимодействий | `--history-len` |
| Top-N | 10 | `--top-n` |
| Test | последние 20% временного диапазона | `--test-fraction` |
| Порог поддержки пары | 1 | `--min-pair-count` |
| Соседей на товар | 100 | `--max-neighbors` |

Всё, что использовалось при обучении, сохраняется в `artifacts/meta.json` — прогон
воспроизводим по этому файлу.

## Структура проекта

```
.
├── README.md                 этот файл
├── REPORT.md                 отчёт (блоки между маркерами пересчитывает пайплайн)
├── requirements.txt
├── data/                     events.csv / demo_events.csv (в git не попадают)
├── artifacts/                model.npz + meta.json (после train)
├── results/                  метрики, split, ablation, пример запроса
├── recsys/                   пакет с кодом
│   ├── config.py             параметры эксперимента
│   ├── data.py               загрузка, очистка, сессии, разбиение
│   ├── models.py             popularity + item-item/co-visitation
│   ├── evaluate.py           метрики и протокол оценки
│   ├── service.py            выдача Top-N (CLI и API)
│   ├── api.py                HTTP API + веб-страница
│   ├── cli.py                команды train/evaluate/query/serve
│   └── training.py           пайплайн обучения
├── scripts/
│   ├── run_pipeline.py       полный прогон + заполнение отчёта
│   ├── make_demo_data.py     синтетические данные
│   └── make_report_docx.py   REPORT.md -> Word-отчёт
└── tests/test_core.py        unittest-тесты
```

## VS Code

В проекте есть `.vscode/`:

* **F5** — конфигурации запуска: «Полный пайплайн (демо)», «Полный пайплайн (events.csv)»,
  «CLI: запрос по visitorid», «HTTP API», «Тесты».
* **Ctrl+Shift+B** — задачи: прогон пайплайна, обучение, тесты, HTTP-сервер.
* При первом открытии выберите интерпретатор `.venv\Scripts\python.exe`
  (`Ctrl+Shift+P` → `Python: Select Interpreter`).

## Данные и лицензия

Retailrocket Recommender System Dataset распространяется по лицензии
**CC BY-NC-SA 4.0** (атрибуция, некоммерческое использование, ShareAlike).
Поэтому `events.csv` в репозиторий не добавляется (см. `.gitignore`): файл скачивается
с Kaggle локально. Для обязательной части используется только `events.csv`.

## Возможные проблемы

| Симптом | Решение |
|---|---|
| `Файл не найден: data\events.csv` | положите файл в `data/` или запустите `--demo` |
| `ModuleNotFoundError: recsys` | запускайте команды из корня проекта |
| `No module named pandas` | активируйте venv и `pip install -r requirements.txt` |
| `Нет обученной модели в artifacts` | сначала `python -m recsys.cli train` |
| Долгое обучение на полном датасете | это нормально (2.7 млн событий); можно уменьшить `--max-neighbors` |
