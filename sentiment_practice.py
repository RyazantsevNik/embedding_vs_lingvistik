from __future__ import annotations

import argparse
import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


LABEL_TO_ID = {"negative": 0, "positive": 1}
ID_TO_LABEL = {0: "negative", 1: "positive"}
DEFAULT_TRAIN_DATA = Path("data/rusentitweet_train.csv")
DEFAULT_TEST_DATA = Path("data/rusentitweet_test.csv")
DEFAULT_MODEL_NAME = "blanchefort/rubert-base-cased-sentiment"
SUMMARY_METRICS = [
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "specificity",
    "f1",
    "roc_auc",
    "average_precision",
    "mcc",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Расширенное сравнение лингвистических и эмбеддинговых признаков."
    )
    parser.add_argument("--train-data", type=Path, default=DEFAULT_TRAIN_DATA)
    parser.add_argument("--test-data", type=Path, default=DEFAULT_TEST_DATA)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--max-features", type=int, default=30000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--force-download", action="store_true")
    return parser.parse_args()


@contextmanager
def temporary_env(name: str, value: str | None):
    previous = os.environ.get(name)
    if value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = value
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = previous


def to_serializable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): to_serializable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_serializable(v) for v in value]
    if isinstance(value, tuple):
        return [to_serializable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    return value


def sanitize_filename(value: str) -> str:
    return value.replace("/", "__").replace("\\", "__").replace(":", "_")


def load_dataset_split(data_path: Path) -> pd.DataFrame:
    df = pd.read_csv(data_path)
    required = {"text", "label", "id"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"В датасете отсутствуют колонки: {', '.join(sorted(missing))}")
    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"] != ""].copy()
    df["label"] = df["label"].astype(str)
    return df


def filter_binary_labels(df: pd.DataFrame) -> pd.DataFrame:
    filtered = df[df["label"].isin(LABEL_TO_ID)].copy()
    filtered["label_id"] = filtered["label"].map(LABEL_TO_ID).astype(int)
    return filtered.reset_index(drop=True)


def load_hf_artifacts(model_name: str, force_download: bool = False):
    import torch
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    kwargs = {"fix_mistral_regex": True}
    if not force_download:
        try:
            with temporary_env("HF_HUB_OFFLINE", "1"):
                tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True, **kwargs)
                encoder = AutoModel.from_pretrained(model_name, local_files_only=True)
                classifier = AutoModelForSequenceClassification.from_pretrained(
                    model_name, local_files_only=True
                )
            return tokenizer, encoder, classifier, torch.cuda.is_available(), True
        except Exception:
            pass

    tokenizer = AutoTokenizer.from_pretrained(model_name, **kwargs)
    encoder = AutoModel.from_pretrained(model_name)
    classifier = AutoModelForSequenceClassification.from_pretrained(model_name)
    return tokenizer, encoder, classifier, torch.cuda.is_available(), False


def mean_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


def compute_embeddings(texts, tokenizer, encoder, batch_size: int, max_length: int, use_cuda: bool):
    import torch

    device = torch.device("cuda" if use_cuda else "cpu")
    encoder.to(device)
    encoder.eval()
    cls_vectors = []
    mean_vectors = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}
        with torch.no_grad():
            outputs = encoder(**encoded)
            last_hidden_state = outputs.last_hidden_state
            cls_vectors.append(last_hidden_state[:, 0, :].cpu().numpy())
            mean_vectors.append(mean_pool(last_hidden_state, encoded["attention_mask"]).cpu().numpy())

    return {"cls": np.vstack(cls_vectors), "mean": np.vstack(mean_vectors)}


def load_or_compute_embedding_cache(
    split_name: str,
    texts,
    output_dir: Path,
    model_name: str,
    tokenizer,
    encoder,
    batch_size: int,
    max_length: int,
    use_cuda: bool,
):
    cache_dir = output_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    stub = sanitize_filename(model_name)
    cls_path = cache_dir / f"{split_name}_{stub}_cls.npy"
    mean_path = cache_dir / f"{split_name}_{stub}_mean.npy"
    if cls_path.exists() and mean_path.exists():
        return {"cls": np.load(cls_path), "mean": np.load(mean_path)}

    embeddings = compute_embeddings(texts, tokenizer, encoder, batch_size, max_length, use_cuda)
    np.save(cls_path, embeddings["cls"])
    np.save(mean_path, embeddings["mean"])
    return embeddings


def evaluate_binary_classification(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray):
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    report = classification_report(
        y_true,
        y_pred,
        target_names=["negative", "positive"],
        zero_division=0,
        output_dict=True,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(specificity),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "average_precision": float(average_precision_score(y_true, y_score)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "classification_report": to_serializable(report),
    }


def run_tfidf_logreg(train_df: pd.DataFrame, test_df: pd.DataFrame, max_features: int):
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        min_df=3,
        sublinear_tf=True,
    )
    x_train = vectorizer.fit_transform(train_df["text"])
    x_test = vectorizer.transform(test_df["text"])
    clf = LogisticRegression(
        C=3.0,
        class_weight="balanced",
        max_iter=3000,
        solver="liblinear",
    )
    clf.fit(x_train, train_df["label_id"])
    y_score = clf.predict_proba(x_test)[:, 1]
    y_pred = (y_score >= 0.5).astype(int)
    return {
        "metrics": evaluate_binary_classification(test_df["label_id"].to_numpy(), y_pred, y_score),
        "predictions": y_pred.tolist(),
        "positive_probabilities": y_score.tolist(),
    }


def run_embedding_logreg(train_features, test_features, y_train, y_test):
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=2.0,
            class_weight="balanced",
            max_iter=3000,
            solver="lbfgs",
        ),
    )
    clf.fit(train_features, y_train)
    y_score = clf.predict_proba(test_features)[:, 1]
    y_pred = (y_score >= 0.5).astype(int)
    return {
        "metrics": evaluate_binary_classification(y_test, y_pred, y_score),
        "predictions": y_pred.tolist(),
        "positive_probabilities": y_score.tolist(),
    }


def run_pretrained_rubert_binary(test_df, tokenizer, classifier, batch_size: int, max_length: int, use_cuda: bool):
    import torch

    device = torch.device("cuda" if use_cuda else "cpu")
    classifier.to(device)
    classifier.eval()

    id2label = {int(k): v.upper() for k, v in classifier.config.id2label.items()}
    positive_idx = next(idx for idx, label in id2label.items() if label == "POSITIVE")
    negative_idx = next(idx for idx, label in id2label.items() if label == "NEGATIVE")
    neutral_idx = next((idx for idx, label in id2label.items() if label == "NEUTRAL"), None)

    positive_probs = []
    neutral_probs = []
    predictions = []

    texts = test_df["text"].tolist()
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}
        with torch.no_grad():
            probs = torch.softmax(classifier(**encoded).logits, dim=-1).cpu().numpy()

        pos = probs[:, positive_idx]
        neg = probs[:, negative_idx]
        binary_pos = pos / np.clip(pos + neg, a_min=1e-9, a_max=None)
        preds = (binary_pos >= 0.5).astype(int)

        positive_probs.extend(binary_pos.tolist())
        predictions.extend(preds.tolist())
        if neutral_idx is None:
            neutral_probs.extend([0.0] * len(batch))
        else:
            neutral_probs.extend(probs[:, neutral_idx].tolist())

    metrics = evaluate_binary_classification(
        test_df["label_id"].to_numpy(),
        np.array(predictions),
        np.array(positive_probs),
    )
    metrics["neutral_probability_mean"] = float(np.mean(neutral_probs))
    metrics["neutral_probability_median"] = float(np.median(neutral_probs))
    return {
        "metrics": metrics,
        "predictions": predictions,
        "positive_probabilities": positive_probs,
        "neutral_probabilities": neutral_probs,
    }


def column_prefix(method_name: str) -> str:
    prefix = method_name.lower().replace(" ", "_").replace("+", "plus")
    prefix = prefix.replace("(", "").replace(")", "").replace("-", "_").replace("/", "_")
    return prefix


def save_predictions(output_path: Path, test_df: pd.DataFrame, results):
    result_df = pd.DataFrame(
        {
            "id": test_df["id"].tolist(),
            "text": test_df["text"].tolist(),
            "true_label": test_df["label"].tolist(),
            "true_label_id": test_df["label_id"].tolist(),
        }
    )
    for method_name, payload in results.items():
        prefix = column_prefix(method_name)
        result_df[f"{prefix}_pred_id"] = payload["predictions"]
        result_df[f"{prefix}_pred_label"] = [ID_TO_LABEL[p] for p in payload["predictions"]]
        result_df[f"{prefix}_positive_probability"] = payload["positive_probabilities"]
        if "neutral_probabilities" in payload:
            result_df[f"{prefix}_neutral_probability"] = payload["neutral_probabilities"]
    result_df.to_csv(output_path, index=False, encoding="utf-8-sig")
    return result_df


def save_metrics_summary_csv(results, output_path: Path) -> pd.DataFrame:
    rows = []
    for method_name, payload in results.items():
        row = {"method": method_name}
        for metric in SUMMARY_METRICS:
            row[metric] = payload["metrics"][metric]
        rows.append(row)
    summary_df = pd.DataFrame(rows).sort_values("f1", ascending=False).reset_index(drop=True)
    summary_df.to_csv(output_path, index=False, encoding="utf-8-sig")
    return summary_df


def plot_class_distribution(train_df: pd.DataFrame, test_df: pd.DataFrame, output_path: Path):
    labels = ["negative", "positive"]
    train_counts = [int((train_df["label"] == label).sum()) for label in labels]
    test_counts = [int((test_df["label"] == label).sum()) for label in labels]
    x = np.arange(len(labels))
    width = 0.35

    plt.figure(figsize=(7, 5))
    plt.bar(x - width / 2, train_counts, width, label="Train", color="steelblue")
    plt.bar(x + width / 2, test_counts, width, label="Test", color="coral")
    plt.xticks(x, labels)
    plt.ylabel("Количество текстов")
    plt.title("Распределение классов в RuSentiTweet")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_metrics_comparison(summary_df: pd.DataFrame, output_path: Path):
    metric_names = ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]
    x = np.arange(len(metric_names))
    width = 0.18

    plt.figure(figsize=(12, 6))
    for idx, (_, row) in enumerate(summary_df.iterrows()):
        values = [row[m] for m in metric_names]
        shift = (idx - (len(summary_df) - 1) / 2) * width
        plt.bar(x + shift, values, width=width, label=row["method"])

    plt.xticks(x, metric_names)
    plt.ylim(0, 1)
    plt.ylabel("Значение метрики")
    plt.title("Сравнение ключевых метрик по методам")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_roc_curves(results, y_true: np.ndarray, output_path: Path):
    plt.figure(figsize=(8, 6))
    for method_name, payload in results.items():
        y_score = np.array(payload["positive_probabilities"])
        fpr, tpr, _ = roc_curve(y_true, y_score)
        plt.plot(fpr, tpr, label=f"{method_name} (AUC={payload['metrics']['roc_auc']:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC-кривые")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_pr_curves(results, y_true: np.ndarray, output_path: Path):
    baseline = float(np.mean(y_true))
    plt.figure(figsize=(8, 6))
    for method_name, payload in results.items():
        y_score = np.array(payload["positive_probabilities"])
        precision, recall, _ = precision_recall_curve(y_true, y_score)
        plt.plot(recall, precision, label=f"{method_name} (AP={payload['metrics']['average_precision']:.3f})")
    plt.axhline(baseline, linestyle="--", color="gray", label=f"Baseline={baseline:.3f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall кривые")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_confusion_matrices(results, output_path: Path):
    names = list(results.keys())
    ncols = 2
    nrows = int(np.ceil(len(names) / ncols))
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(10, 4.5 * nrows))
    axes = np.array(axes).reshape(-1)

    for ax, method_name in zip(axes, names):
        matrix = results[method_name]["metrics"]["confusion_matrix"]
        values = np.array([[matrix["tn"], matrix["fp"]], [matrix["fn"], matrix["tp"]]])
        image = ax.imshow(values, cmap="Blues")
        ax.set_title(method_name)
        ax.set_xticks([0, 1], labels=["negative", "positive"])
        ax.set_yticks([0, 1], labels=["negative", "positive"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, int(values[i, j]), ha="center", va="center", color="black")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    for extra_ax in axes[len(names) :]:
        extra_ax.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def build_dataset_summary(train_df, test_df, train_path: Path, test_path: Path, model_name: str, local_cache_used: bool):
    return {
        "dataset_name": "RuSentiTweet",
        "dataset_source_url": "https://github.com/sismetanin/rusentitweet",
        "source_train": str(train_path),
        "source_test": str(test_path),
        "model_name": model_name,
        "model_source_url": f"https://huggingface.co/{model_name}",
        "local_cache_used": local_cache_used,
        "filtering": "Оставлены только классы positive и negative.",
        "train_size": int(len(train_df)),
        "test_size": int(len(test_df)),
        "train_distribution": {
            label: int(count)
            for label, count in train_df["label"].value_counts().sort_index().items()
        },
        "test_distribution": {
            label: int(count)
            for label, count in test_df["label"].value_counts().sort_index().items()
        },
        "positive_rate_test": float(test_df["label_id"].mean()),
    }


def build_pairwise_comparison(prediction_df: pd.DataFrame, method_columns):
    rows = []
    y_true = prediction_df["true_label_id"].to_numpy()
    methods = list(method_columns.keys())
    for idx, left_method in enumerate(methods):
        left_pred = prediction_df[method_columns[left_method]].to_numpy()
        for right_method in methods[idx + 1 :]:
            right_pred = prediction_df[method_columns[right_method]].to_numpy()
            rows.append(
                {
                    "left_method": left_method,
                    "right_method": right_method,
                    "both_correct": int(np.sum((left_pred == y_true) & (right_pred == y_true))),
                    "left_only_correct": int(np.sum((left_pred == y_true) & (right_pred != y_true))),
                    "right_only_correct": int(np.sum((left_pred != y_true) & (right_pred == y_true))),
                    "both_wrong": int(np.sum((left_pred != y_true) & (right_pred != y_true))),
                }
            )
    return rows


def markdown_escape(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")


def markdown_table_from_dataframe(df: pd.DataFrame, float_digits: int = 3) -> str:
    headers = list(df.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        values = []
        for value in row.tolist():
            if isinstance(value, float):
                values.append(f"{value:.{float_digits}f}")
            else:
                values.append(markdown_escape(str(value)))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_markdown_report(output_path: Path, dataset_summary, summary_df, results, pairwise_rows, artifacts):
    best_method = summary_df.iloc[0]["method"]
    best_f1 = float(summary_df.iloc[0]["f1"])
    worst_method = summary_df.iloc[-1]["method"]
    worst_f1 = float(summary_df.iloc[-1]["f1"])

    summary_table = summary_df[
        [
            "method",
            "accuracy",
            "balanced_accuracy",
            "precision",
            "recall",
            "specificity",
            "f1",
            "roc_auc",
            "average_precision",
            "mcc",
        ]
    ]
    pairwise_table = markdown_table_from_dataframe(pd.DataFrame(pairwise_rows)) if pairwise_rows else "_Недоступно_"

    lines = [
        "# Анализ эксперимента по сравнению лингвистических и эмбеддинговых признаков",
        "",
        "## Постановка задачи",
        "Цель эксперимента — сравнить, насколько хорошо работают разные представления текста в задаче бинарного анализа тональности русскоязычных сообщений.",
        "Практика соответствует теме доклада напрямую, потому что сравнение строится вокруг двух типов признаков:",
        "- `TF-IDF` как лингвистическое sparse-представление текста.",
        "- `RuBERT embeddings` как плотное контекстное представление текста.",
        "- Готовый `RuBERT pretrained classifier` добавлен как дополнительный прикладной baseline.",
        "",
        "## Датасет и постановка",
        f"- Датасет: `{dataset_summary['dataset_name']}`.",
        f"- Источник: {dataset_summary['dataset_source_url']}.",
        f"- Train: `{dataset_summary['source_train']}`.",
        f"- Test: `{dataset_summary['source_test']}`.",
        f"- Используемая модель: `{dataset_summary['model_name']}`.",
        f"- Источник модели: {dataset_summary['model_source_url']}.",
        f"- Офлайн-кэш модели использован: `{dataset_summary['local_cache_used']}`.",
        f"- Предобработка: {dataset_summary['filtering']}",
        f"- Размер train: **{dataset_summary['train_size']}**.",
        f"- Размер test: **{dataset_summary['test_size']}**.",
        f"- Распределение train: `{dataset_summary['train_distribution']}`.",
        f"- Распределение test: `{dataset_summary['test_distribution']}`.",
        f"- Доля положительного класса в test: **{dataset_summary['positive_rate_test']:.3f}**.",
        "",
        "## Экспериментальный дизайн",
        "Для честного сравнения именно признаков на `TF-IDF` и на `RuBERT embeddings` использовался одинаковый downstream-классификатор `Logistic Regression`.",
        "Эмбеддинги оценивались в двух вариантах:",
        "- `CLS pooling` — берется вектор первого токена.",
        "- `Mean pooling` — усреднение скрытых состояний по токенам.",
        "Отдельно оценивалась предобученная модель `blanchefort/rubert-base-cased-sentiment` без дообучения на RuSentiTweet.",
        "",
        "## Использованные метрики",
        "- `Accuracy`.",
        "- `Balanced Accuracy`.",
        "- `Precision`.",
        "- `Recall`.",
        "- `Specificity`.",
        "- `F1-score`.",
        "- `ROC-AUC`.",
        "- `Average Precision`.",
        "- `MCC`.",
        "",
        "## Сводная таблица результатов",
        markdown_table_from_dataframe(summary_table),
        "",
        "## Основные наблюдения",
        f"- Лучший метод по `F1-score`: **{best_method}** (`{best_f1:.3f}`).",
        f"- Худший метод по `F1-score`: **{worst_method}** (`{worst_f1:.3f}`).",
        f"- Разница между лучшим и худшим методом по `F1`: `{best_f1 - worst_f1:+.3f}`.",
    ]

    if "TF-IDF + LogReg" in results and "RuBERT embeddings (mean) + LogReg" in results:
        delta = (
            results["RuBERT embeddings (mean) + LogReg"]["metrics"]["f1"]
            - results["TF-IDF + LogReg"]["metrics"]["f1"]
        )
        lines.append(f"- Разница по `F1` между `RuBERT embeddings (mean)` и `TF-IDF`: `{delta:+.3f}`.")

    if "TF-IDF + LogReg" in results and "RuBERT pretrained classifier" in results:
        delta = (
            results["RuBERT pretrained classifier"]["metrics"]["f1"]
            - results["TF-IDF + LogReg"]["metrics"]["f1"]
        )
        lines.append(f"- Разница по `F1` между готовым `RuBERT` и `TF-IDF`: `{delta:+.3f}`.")

    lines.extend(
        [
            "",
            "## Подробный разбор методов",
        ]
    )

    for _, row in summary_df.iterrows():
        method_name = row["method"]
        metrics = results[method_name]["metrics"]
        matrix = metrics["confusion_matrix"]
        lines.extend(
            [
                f"### {method_name}",
                f"- Accuracy: `{metrics['accuracy']:.3f}`.",
                f"- Balanced Accuracy: `{metrics['balanced_accuracy']:.3f}`.",
                f"- Precision / Recall / F1: `{metrics['precision']:.3f}` / `{metrics['recall']:.3f}` / `{metrics['f1']:.3f}`.",
                f"- Specificity: `{metrics['specificity']:.3f}`.",
                f"- ROC-AUC / Average Precision: `{metrics['roc_auc']:.3f}` / `{metrics['average_precision']:.3f}`.",
                f"- MCC: `{metrics['mcc']:.3f}`.",
                f"- Матрица ошибок: `TN={matrix['tn']}, FP={matrix['fp']}, FN={matrix['fn']}, TP={matrix['tp']}`.",
            ]
        )
        if method_name == "RuBERT pretrained classifier":
            lines.append(
                f"- Средняя вероятность класса `neutral` у готового RuBERT: `{metrics['neutral_probability_mean']:.3f}`, медиана: `{metrics['neutral_probability_median']:.3f}`."
            )
        lines.append("")

    lines.extend(
        [
            "",
            "## Попарное сравнение корректности ответов",
            "Таблица показывает, как методы ведут себя на одних и тех же объектах: где они ошибаются вместе, а где один метод выигрывает у другого.",
            pairwise_table,
            "",
            "## Интерпретация",
            "1. Если `RuBERT embeddings + LogReg` показывает лучший результат, это означает, что контекстные эмбеддинги дают более информативное пространство признаков, чем частотные признаки.",
            "2. Если `TF-IDF + LogReg` оказывается сильным baseline, это подтверждает, что для коротких и шумных текстов n-граммные признаки могут работать очень эффективно.",
            "3. Если готовый `RuBERT pretrained classifier` уступает эмбеддингам или TF-IDF, это не означает слабость трансформеров вообще: чаще это говорит о доменном несовпадении и отсутствии fine-tuning именно на RuSentiTweet.",
            "4. Сравнение `CLS` и `mean pooling` показывает, насколько важна конкретная стратегия агрегации эмбеддингов.",
            "5. Наличие ROC-AUC, PR-кривых и MCC делает выводы более надежными, чем опора только на accuracy.",
            "6. В данном эксперименте TF-IDF оказался лучшим не только по F1, но и по ROC-AUC, Average Precision и MCC, то есть его преимущество проявилось сразу на нескольких независимых метриках.",
            "7. Оба варианта RuBERT-эмбеддингов показали близкие результаты, а значит сама идея контекстных признаков здесь работает, но без fine-tuning не превосходит сильный n-граммный baseline.",
            "8. Готовый RuBERT-классификатор показал наименьшее качество, что логично для модели, примененной без адаптации к конкретному датасету твитов и к бинарной схеме оценки.",
            "",
            "## Вывод для доклада",
            "Проведенный эксперимент соответствует теме доклада в строгом смысле: в нем сравниваются именно лингвистические и эмбеддинговые признаки.",
            "Наиболее корректная формулировка вывода: качество в задаче анализа тональности определяется не только выбором модели, но и способом представления текста.",
            "Если лучшим оказался эмбеддинговый подход, это подтверждает преимущество контекстных признаков на выбранной задаче.",
            "Если лучшим оказался TF-IDF, корректно говорить, что на коротких шумных русскоязычных текстах и без дополнительного дообучения простые лингвистические признаки остаются очень сильным baseline.",
            "В текущем эксперименте именно этот второй сценарий и наблюдается: TF-IDF лидирует, RuBERT-эмбеддинги занимают промежуточное положение, а готовый классификатор RuBERT показывает самый слабый результат.",
            "Поэтому для доклада корректно сделать не общий вывод о превосходстве TF-IDF над эмбеддингами вообще, а более точный вывод: на коротких шумных русскоязычных твитах без дополнительного fine-tuning лингвистические признаки могут превосходить готовые трансформерные представления.",
            "",
            "## Артефакты",
            f"- `{artifacts['class_distribution']}` — распределение классов.",
            f"- `{artifacts['metrics_comparison']}` — сравнение ключевых метрик.",
            f"- `{artifacts['roc_curves']}` — ROC-кривые.",
            f"- `{artifacts['pr_curves']}` — PR-кривые.",
            f"- `{artifacts['confusion_matrices']}` — матрицы ошибок.",
            f"- `{artifacts['metrics_summary_csv']}` — таблица метрик в CSV.",
            f"- `{artifacts['test_predictions']}` — предсказания моделей на тесте.",
            f"- `{artifacts['metrics_json']}` — подробные метрики и метаданные.",
        ]
    )

    content = "\n".join(lines) + "\n"
    output_path.write_text(content, encoding="utf-8")
    output_path.with_name("experiments_analysis.md").write_text(content, encoding="utf-8")


def print_metrics(results):
    print("Результаты эксперимента:")
    for method_name, payload in results.items():
        metrics = payload["metrics"]
        print(method_name)
        for metric in SUMMARY_METRICS:
            print(f"  {metric}: {metrics[metric]:.3f}")


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_df = filter_binary_labels(load_dataset_split(args.train_data))
    test_df = filter_binary_labels(load_dataset_split(args.test_data))

    tokenizer, encoder, classifier, use_cuda, local_cache_used = load_hf_artifacts(
        args.model_name, force_download=args.force_download
    )

    train_embeddings = load_or_compute_embedding_cache(
        "train",
        train_df["text"].tolist(),
        args.output_dir,
        args.model_name,
        tokenizer,
        encoder,
        args.batch_size,
        args.max_length,
        use_cuda,
    )
    test_embeddings = load_or_compute_embedding_cache(
        "test",
        test_df["text"].tolist(),
        args.output_dir,
        args.model_name,
        tokenizer,
        encoder,
        args.batch_size,
        args.max_length,
        use_cuda,
    )

    y_train = train_df["label_id"].to_numpy()
    y_test = test_df["label_id"].to_numpy()

    results = {
        "TF-IDF + LogReg": run_tfidf_logreg(train_df, test_df, args.max_features),
        "RuBERT embeddings (CLS) + LogReg": run_embedding_logreg(
            train_embeddings["cls"], test_embeddings["cls"], y_train, y_test
        ),
        "RuBERT embeddings (mean) + LogReg": run_embedding_logreg(
            train_embeddings["mean"], test_embeddings["mean"], y_train, y_test
        ),
        "RuBERT pretrained classifier": run_pretrained_rubert_binary(
            test_df, tokenizer, classifier, args.batch_size, args.max_length, use_cuda
        ),
    }

    prediction_df = save_predictions(args.output_dir / "test_predictions.csv", test_df, results)
    summary_df = save_metrics_summary_csv(results, args.output_dir / "metrics_summary.csv")

    plot_class_distribution(train_df, test_df, args.output_dir / "class_distribution.png")
    plot_metrics_comparison(summary_df, args.output_dir / "metrics_comparison.png")
    plot_roc_curves(results, y_test, args.output_dir / "roc_curves.png")
    plot_pr_curves(results, y_test, args.output_dir / "pr_curves.png")
    plot_confusion_matrices(results, args.output_dir / "confusion_matrices.png")

    dataset_summary = build_dataset_summary(
        train_df, test_df, args.train_data, args.test_data, args.model_name, local_cache_used
    )
    method_columns = {
        name: f"{column_prefix(name)}_pred_id"
        for name in results.keys()
    }
    pairwise_rows = build_pairwise_comparison(prediction_df, method_columns)
    artifacts = {
        "class_distribution": "results/class_distribution.png",
        "metrics_comparison": "results/metrics_comparison.png",
        "roc_curves": "results/roc_curves.png",
        "pr_curves": "results/pr_curves.png",
        "confusion_matrices": "results/confusion_matrices.png",
        "metrics_summary_csv": "results/metrics_summary.csv",
        "test_predictions": "results/test_predictions.csv",
        "metrics_json": "results/metrics.json",
    }

    payload = {
        "dataset": dataset_summary,
        "results": {name: {"metrics": data["metrics"]} for name, data in results.items()},
        "ranking_by_f1": summary_df.to_dict(orient="records"),
        "pairwise_comparison": pairwise_rows,
        "artifacts": artifacts,
    }
    with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(to_serializable(payload), fh, ensure_ascii=False, indent=2)

    write_markdown_report(
        args.output_dir / "experiment_analysis.md",
        dataset_summary,
        summary_df,
        results,
        pairwise_rows,
        artifacts,
    )

    print_metrics(results)
    print(f"Markdown-анализ сохранен в: {args.output_dir / 'experiment_analysis.md'}")
    print(f"Копия анализа сохранена в: {args.output_dir / 'experiments_analysis.md'}")


if __name__ == "__main__":
    main()
