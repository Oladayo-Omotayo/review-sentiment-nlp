"""Compare Azure AI Language sentiment analysis with the local model.

STATUS: ready to run, but NOT run as part of this portfolio project
(no Azure resource / credentials were used, and no Azure results are
claimed anywhere in this repo).

What it does, once you supply your own Azure AI Language resource:
  1. Draws a balanced sample (default 100 reviews: 50 positive,
     50 negative, seed 42) from the aclImdb *test* split already
     downloaded by src/download_data.py.
  2. Sends the reviews to the Azure AI Language sentiment endpoint
     (azure-ai-textanalytics SDK), in batches, truncating each
     document to 5,000 characters (service document-size limit).
  3. Maps Azure's positive/negative labels to 1/0. Documents Azure
     labels neutral or mixed are reported separately and counted as
     incorrect in the headline accuracy (a strict, transparent rule —
     change `STRICT_NEUTRAL_AS_ERROR` if you prefer to exclude them).
  4. Prints accuracy / precision / recall / F1 for Azure on that
     sample, alongside the local stronger model's test metrics from
     results/metrics.json if present, and writes
     azure/azure_results.json.

Setup (your own Azure subscription required):
  1. Create an "Azure AI Language" (Text Analytics) resource in the
     Azure portal and copy its endpoint and a key.
  2. Install the extra dependency:
         pip install -r requirements-azure.txt
  3. Set environment variables (never hard-code or commit the key):
         export AZURE_LANGUAGE_ENDPOINT="https://<resource>.cognitiveservices.azure.com/"
         export AZURE_LANGUAGE_KEY="<your-key>"
     On Windows PowerShell use $env:AZURE_LANGUAGE_ENDPOINT = "..." etc.
  4. Run:
         python azure/compare_azure_ai_language.py --sample-per-class 50

Cost note: Azure AI Language is billed per text record analysed
(check current pricing / free-tier allowance in the Azure portal
before running a large sample). The default 100-document sample is
deliberately small.

Docs: https://learn.microsoft.com/azure/ai-services/language-service/sentiment-opinion-mining/overview
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

SEED = 42
BATCH_SIZE = 10          # documents per request (service limit)
MAX_CHARS = 5_000        # stay under the per-document character limit
STRICT_NEUTRAL_AS_ERROR = True
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "raw" / "aclImdb" / "test"


def load_sample(per_class: int) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    for label_name, label in (("neg", 0), ("pos", 1)):
        folder = DATA_DIR / label_name
        if not folder.is_dir():
            sys.exit(
                f"{folder} not found. Run `python src/download_data.py` first."
            )
        files = sorted(folder.glob("*.txt"))
        chosen = rng.choice(len(files), size=per_class, replace=False)
        for idx in sorted(chosen):
            text = files[int(idx)].read_text(encoding="utf-8", errors="ignore")
            rows.append({"text": text[:MAX_CHARS], "label": label})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-per-class", type=int, default=50,
                        help="Reviews per class to send to Azure (default 50).")
    args = parser.parse_args()

    endpoint = os.environ.get("AZURE_LANGUAGE_ENDPOINT")
    key = os.environ.get("AZURE_LANGUAGE_KEY")
    if not endpoint or not key:
        sys.exit(
            "Set AZURE_LANGUAGE_ENDPOINT and AZURE_LANGUAGE_KEY environment "
            "variables first (see the module docstring). No credentials are "
            "stored in this repo."
        )

    try:
        from azure.ai.textanalytics import TextAnalyticsClient
        from azure.core.credentials import AzureKeyCredential
    except ImportError:
        sys.exit("Install the Azure SDK first: pip install -r requirements-azure.txt")

    sample = load_sample(args.sample_per_class)
    client = TextAnalyticsClient(
        endpoint=endpoint, credential=AzureKeyCredential(key)
    )

    azure_labels: list[str] = []
    documents = sample["text"].tolist()
    for start in range(0, len(documents), BATCH_SIZE):
        batch = documents[start:start + BATCH_SIZE]
        results = client.analyze_sentiment(batch, show_opinion_mining=False)
        for doc in results:
            if doc.is_error:
                azure_labels.append("error")
            else:
                # doc.sentiment is one of: positive / neutral / negative / mixed
                azure_labels.append(doc.sentiment)
        print(f"Analysed {min(start + BATCH_SIZE, len(documents))}/{len(documents)}")

    sample = sample.assign(azure_sentiment=azure_labels)
    label_counts = sample["azure_sentiment"].value_counts().to_dict()
    print("Azure label counts:", label_counts)

    mapping = {"positive": 1, "negative": 0}
    if STRICT_NEUTRAL_AS_ERROR:
        # neutral / mixed / error never equal the true 0/1 label.
        y_pred = sample["azure_sentiment"].map(mapping).fillna(-1).astype(int)
        scored = sample.assign(prediction=y_pred)
    else:
        scored = sample[sample["azure_sentiment"].isin(mapping)].copy()
        scored["prediction"] = scored["azure_sentiment"].map(mapping).astype(int)

    precision, recall, f1, _ = precision_recall_fscore_support(
        scored["label"], scored["prediction"], average="binary",
        pos_label=1, zero_division=0,
    )
    azure_metrics = {
        "service": "Azure AI Language sentiment analysis",
        "n_sampled": int(len(sample)),
        "n_scored": int(len(scored)),
        "strict_neutral_as_error": STRICT_NEUTRAL_AS_ERROR,
        "azure_label_counts": {str(k): int(v) for k, v in label_counts.items()},
        "accuracy": float(accuracy_score(scored["label"], scored["prediction"])),
        "precision_positive": float(precision),
        "recall_positive": float(recall),
        "f1_positive": float(f1),
    }
    print(json.dumps(azure_metrics, indent=2))

    local_path = REPO_ROOT / "results" / "metrics.json"
    if local_path.exists():
        local = json.loads(local_path.read_text())
        stronger = local["models"][-1]
        print(
            "\nLocal stronger model (full 4,000-review test subsample, "
            "for context — not the same sample size): "
            f"accuracy={stronger['accuracy']:.4f} F1={stronger['f1_positive']:.4f}"
        )
        azure_metrics["local_stronger_model_for_context"] = {
            "accuracy": stronger["accuracy"],
            "f1_positive": stronger["f1_positive"],
            "n_test": local["test_subsample"]["n"],
        }

    out_path = Path(__file__).resolve().parent / "azure_results.json"
    out_path.write_text(json.dumps(azure_metrics, indent=2))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
