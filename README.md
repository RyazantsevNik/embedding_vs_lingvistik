# Практика по сравнению методов анализа тональности

В проекте подготовлена расширенная практическая работа на реальном датасете `RuSentiTweet`.

- `data/rusentitweet_train.csv` и `data/rusentitweet_test.csv` — реальные train/test файлы датасета
- `sentiment_practice.py` — скрипт для сравнения `TF-IDF`, `RuBERT embeddings` и готового `RuBERT`
- `requirements.txt` — зависимости проекта

## Что делает скрипт

Скрипт:

- загружает официальный train/test сплит `RuSentiTweet`
- оставляет только классы `positive` и `negative`
- обучает `TF-IDF + Logistic Regression` на train
- извлекает `RuBERT`-эмбеддинги и оценивает два варианта pooling: `CLS` и `mean`
- обучает одинаковый `Logistic Regression` на эмбеддингах для честного сравнения признаков
- оценивает готовый `RuBERT` как дополнительный baseline
- сохраняет несколько графиков, сводные метрики, предсказания и готовый `Markdown`-анализ

## Запуск

```bash
pip install -r requirements.txt
python sentiment_practice.py
```

Если нужно запустить только базовый метод без RuBERT:

```bash
python sentiment_practice.py --skip-rubert
```

## Что создает скрипт

После запуска появится папка `results` со следующими файлами:

- `class_distribution.png` — распределение классов
- `metrics_comparison.png` — сравнение ключевых метрик
- `roc_curves.png` — ROC-кривые
- `pr_curves.png` — Precision-Recall кривые
- `confusion_matrices.png` — матрицы ошибок
- `metrics_summary.csv` — сводная таблица метрик
- `metrics.json` — данные о датасете, ранжирование методов и подробные метрики
- `test_predictions.csv` — предсказания моделей на тестовой выборке
- `experiment_analysis.md` — подробный текстовый анализ эксперимента
- `experiments_analysis.md` — копия анализа с альтернативным именем файла

## Примечание

При первом запуске RuBERT Hugging Face скачает модель `blanchefort/rubert-base-cased-sentiment`, поэтому нужен интернет. После первой загрузки скрипт старается использовать локальный кэш модели и работать офлайн.
