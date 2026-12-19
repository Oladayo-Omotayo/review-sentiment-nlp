# Review Sentiment Analysis with NLP

**Can a computer reliably tell whether a customer review is positive or
negative, so a team only has to read the ones that need attention?**
This project builds and honestly tests a model that does exactly that,
using 20,000 real, labelled movie reviews.

## The problem, in plain English

Businesses receive far more reviews, survey comments and support
messages than anyone can read. If software can sort the clearly happy
customers from the clearly unhappy ones, a team can:

- respond quickly to unhappy customers before they churn,
- track whether sentiment is improving after a product change, and
- spend human reading time only on the ambiguous or high-risk cases.

The risk is a model that *looks* accurate but quietly mislabels the
very customers who need help. So this project does not just build a
model — it measures how often it is wrong, in which direction, and
reads its mistakes to see where a human still needs to be involved.

## The data used

Real reviews from the **Stanford Large Movie Review Dataset
(aclImdb)**: movie reviews from IMDb that the dataset creators
labelled positive (rated 7/10 or higher) or negative (4/10 or lower).
I used a balanced sample of **20,000 reviews — 16,000 for the model to
learn from and 4,000 held back, unseen, to test it fairly**. Half of
each set is positive and half negative, so the model cannot cheat by
always guessing the majority class.

## How it works

![Workflow diagram](figures/workflow.svg)

1. **Collect reviews** — download the labelled dataset from Stanford.
2. **Clean and split** — strip web markup; keep 4,000 reviews aside
   that the model never sees during training.
3. **Turn words into numbers** — score each word and two-word phrase
   by how distinctive it is (a technique called TF-IDF).
4. **Train two models** — a simple baseline, then a stronger version
   that also learns phrases like "the worst" and is tuned on separate
   validation data.
5. **Test and inspect errors** — score both models on the 4,000 unseen
   reviews, then read the mistakes.
6. **Decide** — judge whether the accuracy is good enough for triage,
   and where human review is still needed.

## What I found

- The stronger model labelled **89.2% of unseen reviews correctly**
  (3,568 of 4,000), up from 87.7% for the simple baseline — phrases
  and tuning together removed about 1 in 8 of the baseline's errors.
- Mistakes were **roughly balanced**: 208 negative reviews were
  wrongly called positive, and 224 positive reviews were wrongly
  called negative. The model is not systematically blind to unhappy
  customers, which matters if the goal is finding them.
- The words driving decisions are mostly the ones you would expect —
  "excellent", "brilliant" and "the best" push positive; "awful",
  "boring" and "the worst" push negative — so the model's reasoning
  can be explained and sanity-checked, unlike a black box.
- The remaining errors are the hard cases a human would also pause
  over: sarcasm, mixed reviews ("great acting, terrible plot"), and
  reviews that change their mind halfway through.

## What this means for a business decision

- **Good enough for triage, not for unsupervised action.** At ~89%
  accuracy, this kind of model can safely *prioritise* a review queue
  (read predicted-negative first) and track overall sentiment trends.
  It should not automatically issue refunds, close complaints or
  contact customers without a person checking — roughly 1 in 9
  labels is wrong.
- **The error balance can be tuned to the cost of a mistake.** If
  missing an unhappy customer costs more than a false alarm, the
  decision threshold can be shifted to catch more negatives at the
  price of more false alarms. That is a business choice, and this
  project reports the numbers needed to make it.
- **Validate on your own reviews before trusting it.** Movie reviews
  are long and strongly worded; short product reviews or support
  tickets will behave differently. The honest next step for a client
  is a labelled sample of their own text.
- **Build vs buy is a real option.** A ready-made cloud service
  (Microsoft Azure AI Language) can do this with no training data.
  This repo includes a ready-to-run script to benchmark it against
  the local model, so the trade-off — cost and data leaving your
  systems vs. a free, explainable model you own — can be decided on
  evidence rather than marketing.

---

## Technical details

### Dataset and licence

- **Source:** Maas et al. (2011), *Learning Word Vectors for Sentiment
  Analysis*, ACL 2011 — the Stanford Large Movie Review Dataset
  (aclImdb v1.0), https://ai.stanford.edu/~amaas/data/sentiment/
- **Full dataset:** 50,000 labelled reviews (25,000 train / 25,000
  test, balanced), plus 50,000 unlabelled (unused here). Positive =
  IMDb rating ≥ 7/10, negative = ≤ 4/10; neutral reviews are excluded
  by design. Train and test movies are disjoint.
- **Sample used here:** official train/test split respected; balanced
  random subsample with seed 42 — 8,000 positive + 8,000 negative
  training reviews (16,000) and 2,000 + 2,000 test reviews (4,000).
- **Licence / attribution:** neither the dataset page nor the README
  inside the archive states an explicit licence; the creators ask
  users to cite the ACL 2011 paper (below). Reviews are therefore
  **not redistributed in this repository** — `src/download_data.py`
  fetches the archive (~80 MB) from Stanford into the git-ignored
  `data/raw/`. Check the dataset terms before any commercial use.
  Downloaded archive SHA-256:
  `c40f74a18d3b61f90feba1e17730e0d38e8b97c05fde7008942e91923d1658fe`.
- Training reviews average 236 words (positive) and 228 words
  (negative); median 173 words for both.

![Review length by sentiment](figures/review_length_by_sentiment.svg)

### Approach

| | Baseline | Stronger model |
|---|---|---|
| Features | TF-IDF unigrams, max 20,000 | TF-IDF uni+bigrams, max 50,000, `min_df=2`, sublinear TF |
| Classifier | Logistic regression, C = 1 | Logistic regression, C tuned (see below) |
| Solver | `liblinear` | `liblinear` |

HTML line-break markup is stripped before vectorisation. For the
stronger model, C was selected on a stratified 20% validation split
of the *training* data only (test data untouched), then the model was
refit on all 16,000 training reviews:

| C | Validation accuracy | Validation F1 (positive) |
|---|---|---|
| 0.5 | 0.891 | 0.893 |
| 1 | 0.898 | 0.900 |
| 4 | 0.907 | 0.909 |
| **10 (selected)** | **0.908** | **0.910** |

Note C = 10 is the edge of the grid searched; extending the grid is
an obvious follow-up (see Limitations).

### Results (held-out test subsample, n = 4,000)

All figures below are from an actual run of `src/train.py` and are
stored in [`results/metrics.json`](results/metrics.json).

| Model | Accuracy | Precision (pos) | Recall (pos) | F1 (pos) | F1 (macro) |
|---|---|---|---|---|---|
| Baseline: TF-IDF unigrams + LogReg (C=1) | 0.877 | 0.880 | 0.874 | 0.877 | 0.877 |
| **Stronger: TF-IDF uni+bigrams + LogReg (C=10)** | **0.892** | **0.895** | **0.888** | **0.892** | **0.892** |

![Confusion matrices](figures/confusion_matrices.svg)

Stronger model confusion matrix: 1,792 true negatives, 208 false
positives, 224 false negatives, 1,776 true positives (432 errors,
10.8% error rate, vs 491 errors for the baseline).

### Most informative terms

![Most informative terms](figures/top_terms.svg)

| Pushes positive | Coefficient | Pushes negative | Coefficient |
|---|---|---|---|
| great | 10.36 | bad | −11.90 |
| excellent | 8.93 | worst | −11.86 |
| perfect | 8.49 | awful | −10.25 |
| wonderful | 7.13 | boring | −9.34 |
| best | 6.94 | the worst | −9.04 |
| the best | 5.84 | waste | −8.20 |
| brilliant | 5.76 | poor | −7.87 |
| today | 5.72 | terrible | −7.09 |
| fun | 5.60 | worse | −6.83 |
| amazing | 5.57 | no | −6.71 |

Most terms are face-valid, and bigrams such as "the best" / "the
worst" show phrase features earning their keep. Two cautions: "today"
and "bit" (11th, +5.50) are almost certainly dataset artefacts rather
than sentiment words, and coefficient size is not word importance in
isolation — it interacts with TF-IDF scaling and correlated terms.

### Error analysis

The stronger model made 432 errors (208 false positives, 224 false
negatives). I flagged transparent keyword patterns in misclassified
vs correctly classified reviews (`results/error_summary.json`).
Flags are heuristics, not ground-truth labels, and they overlap:

| Pattern flagged | Share of errors | Share of correct |
|---|---|---|
| Contains a contrast marker (but, however, although…) | 84.5% | 79.2% |
| Contains negation (not, never, n't…) | 77.5% | 75.7% |
| Very long review (> 400 words) | 14.4% | 12.4% |
| Possible irony marker (e.g. "yeah right", "!!") | 9.0% | 8.8% |
| Mixed positive + negative cue words | 7.2% | 6.4% |
| Very short review (< 50 words) | 3.5% | 2.9% |

Every pattern is slightly more common among errors, but all are
common everywhere — keyword flags alone do not explain failure.
Reading the most confident mistakes (short excerpts) is more
informative:

- **Sarcasm read literally (false positive, p(positive) = 0.98):**
  "Masterpiece. Carrot Top blows the screen away." — glowing words,
  negative intent; a bag-of-words model has no way to know.
- **Opinion that changes over time (false positive, p = 0.98):**
  "I loved this movie when it first came out (but i was just 12…)" —
  the opening praise outweighs the later reversal.
- **Mixed review that recovers (false negative, p = 0.02):**
  "The plot is flimsy at best… However" — early criticism dominates
  the score even though the review turns positive.
- **Strong opening, negative verdict (false positive, p = 0.99):**
  "one of the best Kung fu movies in the history of Cinema" — the
  most confident error of all; the overall rating disagrees with the
  opening, a reminder that labels come from star ratings, not from
  the text alone.

Failure modes, summarised: **sarcasm/irony, mixed sentiment, and
sentiment that shifts across a long review** — exactly where word
counts lose to reading comprehension. Practical mitigations: route
low-confidence predictions to a human, and consider a contextual
(transformer) model if those cases are common in production data.

### Azure comparison (ready to run, not run here)

[`azure/compare_azure_ai_language.py`](azure/compare_azure_ai_language.py)
benchmarks **Azure AI Language** sentiment analysis against the local
model on a balanced 100-review sample from the same test split. It
was **not run for this project** — no Azure resource or credentials
were used, and no Azure results are claimed. To run it with your own
Azure AI Language resource:

```bash
pip install -r requirements-azure.txt
export AZURE_LANGUAGE_ENDPOINT="https://<your-resource>.cognitiveservices.azure.com/"
export AZURE_LANGUAGE_KEY="<your-key>"   # never commit this
python azure/compare_azure_ai_language.py --sample-per-class 50
```

It batches documents, truncates each to 5,000 characters, reports how
Azure's neutral/mixed labels were handled (counted as errors by
default — a strict, stated rule), and writes `azure/azure_results.json`.
Azure bills per text record analysed, so check current pricing /
free-tier allowance first; the default sample is deliberately small.
The same pattern extends to Azure Machine Learning for training and
deploying the local model as a managed endpoint.

### How to run

```bash
git clone https://github.com/Oladayo-Omotayo/review-sentiment-nlp.git
cd review-sentiment-nlp
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/download_data.py          # ~80 MB from Stanford, once
python src/train.py                  # trains, evaluates, writes figures/ + results/
python src/make_workflow_diagram.py  # regenerates the workflow diagram
```

Seed 42 throughout; figures are saved as both PNG and SVG (the README
embeds the SVGs). Misclassified examples for inspection are written
to the git-ignored `data/processed/misclassified_examples.csv`.

### Repository structure

```
├── README.md
├── requirements.txt            # local training dependencies
├── requirements-azure.txt      # only for the Azure comparison script
├── src/
│   ├── download_data.py        # fetch aclImdb from Stanford
│   ├── train.py                # train, tune, evaluate, error analysis
│   └── make_workflow_diagram.py
├── azure/
│   └── compare_azure_ai_language.py
├── figures/                    # PNG + SVG versions of every figure
└── results/
    ├── metrics.json            # full metrics from the reported run
    └── error_summary.json
```

### Limitations

- **Polarised data only.** Neutral reviews (5–6/10) are excluded by
  the dataset, so real-world accuracy on unfiltered reviews —
  including neutral ones — will be lower. This is a two-class model;
  production use needs a neutral/mixed route.
- **Domain transfer is unproven.** Long, strongly worded movie
  reviews are easier than short product reviews, tweets or support
  tickets. Re-validate on in-domain labelled data before deploying.
- **Subsample, single split.** 20,000 of 50,000 labelled reviews and
  one test split; no cross-validated confidence interval is reported.
  Using the full training set would likely add a little accuracy.
- **Tuning grid boundary.** The best C (10) was the largest value
  tried; a wider grid and probability-calibration check are natural
  next steps. Predicted probabilities were used only to rank errors,
  not assessed for calibration.
- **Bag of words.** Word order beyond two-word phrases, sarcasm and
  long-range contrast are structurally hard for this model class; a
  fine-tuned transformer would be the comparison to beat, at higher
  cost and lower interpretability.

### Citation

```bibtex
@InProceedings{maas-EtAl:2011:ACL-HLT2011,
  author    = {Maas, Andrew L. and Daly, Raymond E. and Pham, Peter T.
               and Huang, Dan and Ng, Andrew Y. and Potts, Christopher},
  title     = {Learning Word Vectors for Sentiment Analysis},
  booktitle = {Proceedings of the 49th Annual Meeting of the Association
               for Computational Linguistics: Human Language Technologies},
  year      = {2011},
  pages     = {142--150},
  url       = {http://www.aclweb.org/anthology/P11-1015}
}
```

## Author

**Oladayo Omotayo** — MSc Data Science, University of Aberdeen.
GitHub: [Oladayo-Omotayo](https://github.com/Oladayo-Omotayo)
