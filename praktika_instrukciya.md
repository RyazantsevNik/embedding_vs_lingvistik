# Инструкция по созданию практической части доклада

## Цель
Провести простой эксперимент: сравнить точность классификации тональности на небольшом наборе русскоязычных текстов с использованием лингвистического подхода (TF-IDF + логистическая регрессия) и эмбеддингового подхода (готовая модель RuBERT).

---

## Требования

- Python 3.8+
- Интернет (для загрузки модели RuBERT, ~300 МБ)
- Google Colab (бесплатно, не нужен мощный ПК) или Jupyter Notebook

Установка библиотек:
```bash
pip install transformers torch scikit-learn pandas
```

---

## Шаг 1. Подготовка данных

Возьмите готовый датасет отзывов на русском языке. Самый простой вариант — **RuSentiment** или датасет с Kaggle «Russian Sentiment».

Альтернатива (если не хочется искать датасет): используйте мини-набор из 60–100 отзывов, которые вы разметите вручную. Например, отзывы с Wildberries, Яндекс.Карт или Ozon — скопируйте 30 позитивных и 30 негативных отзывов в CSV-файл с колонками `text` и `label` (1 — позитив, 0 — негатив).

Пример структуры файла `data.csv`:
```
text,label
"Отличный товар, очень доволен покупкой",1
"Ужасное качество, разочарован полностью",0
```

---

## Шаг 2. Метод 1 — Лингвистический (TF-IDF + логрегрессия)

```python
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score

df = pd.read_csv("data.csv")
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.3, random_state=42
)

vectorizer = TfidfVectorizer(max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

clf = LogisticRegression()
clf.fit(X_train_vec, y_train)
preds = clf.predict(X_test_vec)

print("TF-IDF + LogReg:")
print(f"  Accuracy: {accuracy_score(y_test, preds):.3f}")
print(f"  F1-score: {f1_score(y_test, preds):.3f}")
```

---

## Шаг 3. Метод 2 — Эмбеддинговый (готовая RuBERT-модель)

Здесь используется **уже обученная** модель — никакого обучения не нужно, только инференс.

```python
from transformers import pipeline

sentiment = pipeline(
    "sentiment-analysis",
    model="blanchefort/rubert-base-cased-sentiment"
)

# Маппинг меток модели
label_map = {"POSITIVE": 1, "NEGATIVE": 0, "NEUTRAL": 0}

preds_bert = []
for text in X_test:
    result = sentiment(text[:512])[0]  # Обрезаем длинные тексты
    preds_bert.append(label_map.get(result["label"], 0))

print("RuBERT (предобученный):")
print(f"  Accuracy: {accuracy_score(y_test, preds_bert):.3f}")
print(f"  F1-score: {f1_score(y_test, preds_bert):.3f}")
```

---

## Шаг 4. Визуализация результатов

```python
import matplotlib.pyplot as plt

methods = ["TF-IDF\n+ LogReg", "RuBERT\n(предобученный)"]
f1_scores = [f1_score(y_test, preds), f1_score(y_test, preds_bert)]

plt.bar(methods, f1_scores, color=["steelblue", "coral"])
plt.ylim(0, 1)
plt.ylabel("F1-score")
plt.title("Сравнение методов анализа тональности")
plt.savefig("comparison.png", dpi=150)
plt.show()
```

Полученный график `comparison.png` можно вставить в презентацию как иллюстрацию к практической части.

---

## Ожидаемые результаты

На типичных русскоязычных датасетах ожидается:
- TF-IDF + LogReg: F1 ≈ 0.75–0.82
- RuBERT (без дообучения): F1 ≈ 0.83–0.90

Это наглядно подтверждает тезис доклада о превосходстве эмбеддинговых методов.

---

## Если что-то пошло не так

Если эксперимент не удался или нет времени — доклад самодостаточен без практической части. При наличии результатов их можно добавить на последний слайд презентации в виде одного графика и двух строк вывода.

---

## Временные затраты

| Этап | Время |
|---|---|
| Сбор данных (готовый датасет) | 10 мин |
| Запуск кода Метода 1 | 5 мин |
| Загрузка модели и Метод 2 | 15–20 мин |
| Получение графика | 2 мин |
| **Итого** | **~35 минут** |
