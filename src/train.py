"""Train and evaluate sentiment classifiers on IMDb movie reviews.

Data: Stanford aclImdb (Maas et al., 2011), downloaded by
src/download_data.py into data/raw/aclImdb/.

Protocol (fixed seed = 42 throughout):
  * Official train/test split is respected (no test leakage into training).
  * Balanced subsample for runtime: 8,000 positive + 8,000 negative
    training reviews (16,000) and 2,000 + 2,000 test reviews (4,000),
    drawn at random per class with seed 42. 20,000 reviews in total.
  * Baseline:  TF-IDF unigrams (max 20k features) + logistic regression (C=1).
  * Stronger:  TF-IDF uni+bigrams (max 50k features, min_df=2,
    sublinear TF) + logistic regression whose C is selected on a
    stratified 20% validation split of the training data, then refit
    on the full training subsample.

Outputs (each figure saved as both .png and .svg):
  figures/confusion_matrices.{png,svg}
  figures/top_terms.{png,svg}
  figures/review_length_by_sentiment.{png,svg}
  results/metrics.json
  results/error_summary.json
  data/processed/misclassified_examples.csv  (git-ignored, for inspection)

Usage:
    python src/download_data.py   # once
    python src/train.py
"""

from __future__ import annotations

import hashlib
import html
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

SEED = 42
TRAIN_PER_CLASS = 8_000
TEST_PER_CLASS = 2_000
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "raw" / "aclImdb"
FIGURES_DIR = REPO_ROOT / "figures"
RESULTS_DIR = REPO_ROOT / "results"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"

BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
TAG_RE = re.compile(r"<[^>]+>")


def clean_text(text: str) -> str:
    """Strip the HTML line-break markup present in aclImdb reviews."""
    return TAG_RE.sub(" ", BR_RE.sub(" ", html.unescape(text))).strip()


def load_split(split: str, per_class: int, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for label_name, label in (("neg", 0), ("pos", 1)):
        folder = DATA_DIR / split / label_name
        if not folder.is_dir():
            raise FileNotFoundError(
                f"{folder} not found. Run `python src/download_data.py` first."
            )
        files = sorted(folder.glob("*.txt"))
        chosen = rng.choice(len(files), size=per_class, replace=False)
        for idx in sorted(chosen):
            path = files[int(idx)]
            rows.append(
                {
                    "text": clean_text(path.read_text(encoding="utf-8", errors="ignore")),
                    "label": label,
                    "source_file": f"{split}/{label_name}/{path.name}",
                }
            )
    df = pd.DataFrame(rows).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    return df


def evaluate(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=1, zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    metrics = {
        "model": name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_positive": float(precision),
        "recall_positive": float(recall),
        "f1_positive": float(f1),
        "precision_macro": float(macro_p),
        "recall_macro": float(macro_r),
        "f1_macro": float(macro_f1),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, target_names=["negative", "positive"], output_dict=True
        ),
    }
    print(
        f"{name}: accuracy={metrics['accuracy']:.4f} "
        f"P={precision:.4f} R={recall:.4f} F1={f1:.4f} (positive class)"
    )
    return metrics



def save_figure(fig, name: str) -> None:
    """Save a figure as PNG (raster) and SVG (vector, embedded in README)."""
    fig.savefig(FIGURES_DIR / f"{name}.png", dpi=200)
    fig.savefig(FIGURES_DIR / f"{name}.svg")
    plt.close(fig)


def plot_confusion_matrices(results: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, res in zip(axes, results):
        cm = np.array(res["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["pred. negative", "pred. positive"],
            yticklabels=["true negative", "true positive"],
            ax=ax,
        )
        ax.set_title(f"{res['model']}\naccuracy = {res['accuracy']:.3f}")
    fig.suptitle("Confusion matrices on the held-out test subsample (n = 4,000)")
    fig.tight_layout()
    save_figure(fig, "confusion_matrices")


def plot_top_terms(pipeline: Pipeline, n_terms: int = 15) -> pd.DataFrame:
    vectorizer: TfidfVectorizer = pipeline.named_steps["tfidf"]
    clf: LogisticRegression = pipeline.named_steps["clf"]
    terms = np.array(vectorizer.get_feature_names_out())
    coefs = clf.coef_[0]
    top_pos = np.argsort(coefs)[-n_terms:][::-1]
    top_neg = np.argsort(coefs)[:n_terms]

    table = pd.DataFrame(
        {
            "most_positive_terms": terms[top_pos],
            "positive_coefficient": coefs[top_pos].round(3),
            "most_negative_terms": terms[top_neg],
            "negative_coefficient": coefs[top_neg].round(3),
        }
    )

    plot_df = pd.concat(
        [
            pd.DataFrame({"term": terms[top_neg], "coefficient": coefs[top_neg]}),
            pd.DataFrame({"term": terms[top_pos], "coefficient": coefs[top_pos]}),
        ]
    ).sort_values("coefficient")
    colours = ["#c0392b" if c < 0 else "#2471a3" for c in plot_df["coefficient"]]
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(plot_df["term"], plot_df["coefficient"], color=colours)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Logistic-regression coefficient (stronger model)")
    ax.set_title("Most informative TF-IDF terms for sentiment")
    fig.tight_layout()
    save_figure(fig, "top_terms")
    return table


def plot_lengths(train_df: pd.DataFrame) -> dict:
    lengths = train_df.assign(
        words=train_df["text"].str.split().str.len(),
        sentiment=np.where(train_df["label"] == 1, "positive", "negative"),
    )
    summary = (
        lengths.groupby("sentiment")["words"]
        .agg(["count", "mean", "median", "std"])
        .round(1)
    )
    clip = lengths["words"].quantile(0.99)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    sns.histplot(
        data=lengths[lengths["words"] <= clip],
        x="words",
        hue="sentiment",
        bins=40,
        kde=True,
        element="step",
        ax=ax,
    )
    ax.set_xlabel("Review length (words, clipped at 99th percentile)")
    ax.set_title("Training review length by sentiment")
    fig.tight_layout()
    save_figure(fig, "review_length_by_sentiment")
    return summary.to_dict(orient="index")


# --- Error analysis -------------------------------------------------------
# Small, transparent lexicons used only to *flag* likely failure modes in
# misclassified reviews. Flags are heuristic and non-exclusive; they are
# not ground-truth annotations.
POS_WORDS = {
    "great", "excellent", "brilliant", "wonderful", "amazing", "superb",
    "fantastic", "enjoyable", "entertaining", "loved", "love", "best",
    "beautiful", "funny", "charming", "masterpiece",
}
NEG_WORDS = {
    "bad", "terrible", "awful", "boring", "worst", "poor", "dull",
    "stupid", "waste", "horrible", "disappointing", "weak", "annoying",
    "ridiculous", "mess", "fails",
}
# Note: n't needs its own alternative without a leading \b — inside a
# contraction ("don't", "isn't") there is no word boundary before the n,
# so r"\bn't\b" would never match. The curly-apostrophe form (n’t) is
# included because html.unescape can produce it from the raw reviews.
NEGATION_RE = re.compile(r"(?:\b(?:not|no|never|hardly|barely|without)\b|n['’]t\b)", re.I)
CONTRAST_RE = re.compile(r"\b(but|however|although|though|yet|despite)\b", re.I)
IRONY_RE = re.compile(
    r"(yeah right|oh great|oh wonderful|just great|what a (?:joke|mess)|"
    r"supposed(?:ly)? to be|!{2,})",
    re.I,
)


def flag_errors(errors: pd.DataFrame) -> pd.DataFrame:
    def flags(text: str) -> dict:
        tokens = re.findall(r"[a-z']+", text.lower())
        token_set = set(tokens)
        return {
            "negation_present": bool(NEGATION_RE.search(text)),
            "mixed_sentiment_cues": (
                len(token_set & POS_WORDS) >= 2 and len(token_set & NEG_WORDS) >= 2
            ),
            "contrast_marker": bool(CONTRAST_RE.search(text)),
            "possible_irony_marker": bool(IRONY_RE.search(text)),
            "very_long_over_400_words": len(tokens) > 400,
            "very_short_under_50_words": len(tokens) < 50,
        }

    flag_df = pd.DataFrame([flags(t) for t in errors["text"]], index=errors.index)
    return pd.concat([errors, flag_df], axis=1)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    train_df = load_split("train", TRAIN_PER_CLASS, rng)
    test_df = load_split("test", TEST_PER_CLASS, rng)
    print(f"Train subsample: {len(train_df)} ({train_df['label'].value_counts().to_dict()})")
    print(f"Test subsample:  {len(test_df)} ({test_df['label'].value_counts().to_dict()})")
    length_summary = plot_lengths(train_df)

    # --- Baseline: unigram TF-IDF + logistic regression -------------------
    baseline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=20_000, lowercase=True)),
            ("clf", LogisticRegression(C=1.0, solver="liblinear", max_iter=1_000, random_state=SEED)),
        ]
    )
    baseline.fit(train_df["text"], train_df["label"])
    baseline_pred = baseline.predict(test_df["text"])
    baseline_metrics = evaluate(
        "Baseline: TF-IDF unigrams + LogReg (C=1)", test_df["label"].values, baseline_pred
    )

    # --- Stronger: uni+bigram TF-IDF + tuned logistic regression ----------
    # Select C on a stratified validation split of the training data only.
    sub_train, val = train_test_split(
        train_df, test_size=0.2, stratify=train_df["label"], random_state=SEED
    )
    # Fit the vectorizer once on the sub-training split, then tune C only.
    tuning_vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), max_features=50_000, min_df=2,
        sublinear_tf=True, lowercase=True,
    )
    x_sub = tuning_vectorizer.fit_transform(sub_train["text"])
    x_val = tuning_vectorizer.transform(val["text"])
    tuning_rows = []
    for c in (0.5, 1.0, 4.0, 10.0):
        candidate = LogisticRegression(
            C=c, solver="liblinear", max_iter=1_000, random_state=SEED
        )
        candidate.fit(x_sub, sub_train["label"])
        val_pred = candidate.predict(x_val)
        _, _, val_f1, _ = precision_recall_fscore_support(
            val["label"], val_pred, average="binary", zero_division=0
        )
        val_acc = accuracy_score(val["label"], val_pred)
        tuning_rows.append({"C": c, "validation_accuracy": float(val_acc),
                            "validation_f1_positive": float(val_f1)})
        print(f"  tuning C={c}: validation accuracy={val_acc:.4f} F1={val_f1:.4f}")
    best_c = max(tuning_rows, key=lambda r: r["validation_f1_positive"])["C"]
    print(f"Selected C = {best_c}")

    stronger = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=50_000,
                    min_df=2,
                    sublinear_tf=True,
                    lowercase=True,
                ),
            ),
            ("clf", LogisticRegression(C=best_c, solver="liblinear", max_iter=1_000, random_state=SEED)),
        ]
    )
    stronger.fit(train_df["text"], train_df["label"])
    stronger_pred = stronger.predict(test_df["text"])
    stronger_proba = stronger.predict_proba(test_df["text"])[:, 1]
    stronger_metrics = evaluate(
        f"Stronger: TF-IDF uni+bigrams + LogReg (C={best_c})",
        test_df["label"].values,
        stronger_pred,
    )

    plot_confusion_matrices([baseline_metrics, stronger_metrics])
    top_terms = plot_top_terms(stronger)
    print("\nMost informative terms (stronger model):")
    print(top_terms.to_string(index=False))

    # --- Error analysis on the stronger model -----------------------------
    scored = test_df.assign(prediction=stronger_pred, prob_positive=stronger_proba)
    errors = scored[scored["label"] != scored["prediction"]].copy()
    errors["error_type"] = np.where(
        errors["label"] == 1, "false_negative", "false_positive"
    )
    errors["confidence_in_wrong_label"] = np.where(
        errors["prediction"] == 1,
        errors["prob_positive"],
        1 - errors["prob_positive"],
    )
    flagged = flag_errors(errors)
    # Base rates among correctly classified reviews, so flag shares among
    # errors can be compared with how common each pattern is overall.
    flagged_correct = flag_errors(scored[scored["label"] == scored["prediction"]])
    flag_cols = [
        "negation_present",
        "mixed_sentiment_cues",
        "contrast_marker",
        "possible_irony_marker",
        "very_long_over_400_words",
        "very_short_under_50_words",
    ]
    error_summary = {
        "n_test": int(len(test_df)),
        "n_errors": int(len(errors)),
        "error_rate": float(len(errors) / len(test_df)),
        "false_positives": int((errors["error_type"] == "false_positive").sum()),
        "false_negatives": int((errors["error_type"] == "false_negative").sum()),
        "heuristic_flag_counts_among_errors": {
            col: int(flagged[col].sum()) for col in flag_cols
        },
        "heuristic_flag_share_among_errors": {
            col: float(flagged[col].mean()) for col in flag_cols
        },
        "heuristic_flag_share_among_correct": {
            col: float(flagged_correct[col].mean()) for col in flag_cols
        },
        "note": (
            "Flags are transparent keyword heuristics, non-exclusive, and "
            "not ground-truth annotations. See README error analysis."
        ),
    }
    print("\nError summary:", json.dumps(error_summary, indent=2))

    # Short excerpts only, saved locally (git-ignored) for manual inspection.
    inspection = flagged.sort_values(
        "confidence_in_wrong_label", ascending=False
    ).assign(snippet=lambda d: d["text"].str.slice(0, 240))[
        ["source_file", "label", "prediction", "error_type",
         "prob_positive", "confidence_in_wrong_label", *flag_cols, "snippet"]
    ]
    inspection.to_csv(PROCESSED_DIR / "misclassified_examples.csv", index=False)
    print("\nMost confident errors (short excerpts):")
    for _, row in inspection.head(8).iterrows():
        print(
            f"  [{row['error_type']}] p(pos)={row['prob_positive']:.3f} "
            f"{row['snippet'][:160]!r}"
        )

    # README provenance: archive checksum, full-dataset counts and the
    # quoted example errors (otherwise only in git-ignored files).
    _archive = REPO_ROOT / "data" / "raw" / "aclImdb_v1.tar.gz"
    _sha = (hashlib.sha256(_archive.read_bytes()).hexdigest()
            if _archive.exists() else None)
    def _err_count(m):
        cm = m["confusion_matrix"]
        return cm[0][1] + cm[1][0]
    def _example(needle):
        hit = inspection[inspection["snippet"].str.contains(
            needle, case=False, regex=False)]
        if hit.empty:
            return None
        row = hit.iloc[0]
        return {"source_file": row["source_file"],
                "error_type": row["error_type"],
                "prob_positive": round(float(row["prob_positive"]), 4)}
    readme_provenance = {
        "archive_sha256": _sha,
        "archive_sha256_source": "sha256sum of local "
            "data/raw/aclImdb_v1.tar.gz; src/download_data.py prints "
            "this on download",
        "full_dataset_from_archive_readme": {
            "labelled_reviews": 50000, "train": 25000, "test": 25000,
            "unlabelled": 50000, "positive_rating_min": 7,
            "negative_rating_max": 4},
        "derived_from_confusion_matrices": {
            "stronger_correct": int(
                stronger_metrics["confusion_matrix"][0][0]
                + stronger_metrics["confusion_matrix"][1][1]),
            "baseline_errors": _err_count(baseline_metrics),
            "stronger_errors": _err_count(stronger_metrics),
            "baseline_error_reduction_share": round(
                (_err_count(baseline_metrics)
                 - _err_count(stronger_metrics))
                / _err_count(baseline_metrics), 4)},
        "example_errors_from_misclassified_csv": {
            "masterpiece_carrot_top": _example("Masterpiece. Carrot Top"),
            "loved_when_it_first_came_out": _example(
                "I loved this movie when it first came out"),
            "plot_is_flimsy": _example("The plot is flimsy at best"),
            "best_kung_fu": _example("best Kung fu movies")},
        "note": "Example-error probabilities are from "
                "data/processed/misclassified_examples.csv "
                "(git-ignored), written by src/train.py.",
    }
    output = {
        "seed": SEED,
        "dataset": "Stanford aclImdb (Maas et al., 2011), official train/test split",
        "train_subsample": {
            "n": int(len(train_df)),
            "per_class": TRAIN_PER_CLASS,
            "label_counts": {str(k): int(v) for k, v in train_df["label"].value_counts().items()},
        },
        "test_subsample": {
            "n": int(len(test_df)),
            "per_class": TEST_PER_CLASS,
            "label_counts": {str(k): int(v) for k, v in test_df["label"].value_counts().items()},
        },
        "review_length_words_train": length_summary,
        "tuning_validation": tuning_rows,
        "selected_C": best_c,
        "models": [baseline_metrics, stronger_metrics],
        "top_terms": top_terms.to_dict(orient="records"),
        "readme_provenance": readme_provenance,
    }
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(output, indent=2))
    (RESULTS_DIR / "error_summary.json").write_text(json.dumps(error_summary, indent=2))
    print(f"\nWrote {RESULTS_DIR / 'metrics.json'}")
    print(f"Wrote {RESULTS_DIR / 'error_summary.json'}")
    print(f"Figures in {FIGURES_DIR}")


if __name__ == "__main__":
    main()
