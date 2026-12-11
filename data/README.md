# Данные

## Обязательная часть

Положите сюда `events.csv` из
[Retailrocket Recommender System Dataset](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset).

```
data/
└── events.csv        ← скачивается с Kaggle вручную, в git не попадает
```

Ожидаемые колонки: `timestamp`, `visitorid`, `event`, `itemid`, `transactionid`.
Полный датасет — около 2.7 млн событий; загрузка и обучение занимают несколько минут.

### Как скачать

1. Войдите в Kaggle и откройте карточку датасета.
2. Скачайте архив `ecommerce-dataset.zip` (кнопка *Download*).
3. Распакуйте и скопируйте `events.csv` в эту папку под именем `events.csv`.

Через Kaggle CLI:

```bash
pip install kaggle
kaggle datasets download -d retailrocket/ecommerce-dataset
unzip ecommerce-dataset.zip events.csv -d data/
```

## Демонстрационные данные

`data/demo_events.csv` создаётся скриптом `scripts/make_demo_data.py` (или
`python scripts/run_pipeline.py --demo`). Схема колонок та же, данные синтетические:
у посетителей есть устойчивая любимая категория и «трендовые» товары, поэтому обе модели
показывают осмысленные, но не «настоящие» числа. Используйте их только для проверки
работоспособности кода.

## Лицензия

Retailrocket Recommender System Dataset распространяется по
**CC BY-NC-SA 4.0**: атрибуция обязательна, коммерческое использование запрещено,
производные материалы — под той же лицензией. Исходный архив/CSV не публикуйте
в открытом репозитории.
