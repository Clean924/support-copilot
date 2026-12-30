# SupportCopilot

An intelligent customer-support ticket system that classifies, retrieves, cites — and knows when to hand over to a human.

> Status: in progress. Week 1 classifier done; Week 2 RAG drafting is live.

## Architecture

```text
ticket ──► ML classification ──► confidence check ──┬─► low confidence ──► human agent
                                                    │
                                                    └─► RAG retrieval ──► cited reply draft
                                                              │
                                                              └─► no evidence ──► human agent
```

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py
python scripts/train_classifier.py
uvicorn app.main:app --reload
```

Then open http://127.0.0.1:8000/docs and try `POST /tickets/classify` and `POST /tickets/draft`.

## Data

Classification data comes from the Bitext Customer Support dataset
(26,872 question/answer pairs, 11 categories, 27 intents), licensed under
CDLA-Sharing-1.0. The raw data is **not** committed to this repository;
`scripts/download_data.py` fetches it from Hugging Face. Note that the
dataset is synthetic, so offline scores are optimistic relative to real
support traffic — see `docs/roadmap.md`.

## Baseline results (Week 1)

TF-IDF + Logistic Regression, deduplicated to 24,274 rows, stratified
80/20 split (19,419 train / 4,855 test):

| Metric | Value |
|---|---|
| Intent macro F1 | 0.9929 |
| Category macro F1 | 0.9985 |
| Inference latency | 0.027 ms/ticket |

These numbers are **not** a claim about real-world performance: Bitext is
synthetic and template-generated, so the test set closely resembles the
training distribution. Hand-written paraphrases already show much lower
confidence, which is exactly why low-confidence tickets are routed to a
human and why a harder, hand-written evaluation set is on the roadmap.
Full metrics: `evals/tfidf_baseline.json`.

### TF-IDF vs sentence embeddings

Both models look near-perfect on the Bitext test split, so we also probe
them with 20 hand-written paraphrases (`evals/paraphrase_set.json`) that
mimic real user phrasing:

| Model | Bitext test macro F1 | Paraphrase accuracy |
|---|---|---|
| TF-IDF + Logistic Regression | 0.9929 | 0.35 |
| all-MiniLM-L6-v2 embeddings + Logistic Regression | 0.9953 | 0.70 |

The synthetic test split cannot distinguish the two models; the
paraphrase probe shows embeddings generalise far better to unseen
phrasing. This is why the paraphrase set will grow into a proper
hand-written evaluation set, and why low-confidence tickets are routed
to humans. Full results: `evals/classifier_comparison.json`, reproduced
by `scripts/compare_classifiers.py`.

## RAG reply drafting (Week 2)

The knowledge base is 12 fictional help-centre policy documents for
EchoThreads, a clothing store (`data/kb/`). Questions are embedded with a
multilingual sentence-transformer, matched by cosine similarity, and
answered with citations — or escalated to a human when the best match
scores below the evidence threshold (default 0.35). The drafter sits
behind an interface: a deterministic template fallback runs without an
API key, and a real LLM can be plugged in without touching retrieval.

First retrieval evaluation on a 10-question hand-written golden set
(8 answerable, 2 unanswerable, Chinese and English mixed):

| Metric | Value |
|---|---|
| Hit@1 | 0.625 |
| Hit@3 | 0.75 |
| Escalation accuracy | 0.5 |

Honest limitations: the golden set is tiny, an English-only embedding
model scored Chinese questions near zero (hence the multilingual model),
and near-duplicate policies (returns vs exchanges) still confuse
retrieval. Growing the golden set to 60 questions and a hybrid
keyword+vector comparison are next. Full results:
`evals/rag_retrieval.json`, reproduced by `scripts/eval_rag.py`.

## Principles

1. **Evaluate, don't vibe.** If it isn't measured, it isn't improved.
2. **Cite or escalate.** A confident wrong answer is worse than a handover.
3. **Ship the whole system.** Model, API, database, tests, deployment.
