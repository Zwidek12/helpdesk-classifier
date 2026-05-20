# Helpdesk Classifier

An NLP pipeline for automatic classification and priority assignment of IT helpdesk tickets. Built around a fine-tuned transformer model (DistilBERT / HerBERT), exposed through a FastAPI microservice, and containerised with Docker.

## What it does

The service accepts a ticket subject and body, runs it through a fine-tuned classification model, and returns:

- **Category** — predicted ticket category (e.g. Network, Hardware, Passwords)
- **Priority** — derived from category-to-priority mapping
- **Confidence score** — model's certainty expressed as a percentage

A `/health` endpoint is available for liveness/readiness checks.

## Architecture

```
POST /predict/
      │
      ▼
 Anonymisation       (regex / Presidio — strips PII before logging)
      │
      ▼
 Tokenisation        (DistilBERT / allegro/herbert-base-cased, max 512 tokens)
      │
      ▼
 Classification      (fine-tuned ForSequenceClassification head)
      │
      ▼
 Priority mapping    (category → priority tier)
      │
      ▼
 Response            { category, priority, confidence }
```

## Stack

| Component | Technology |
|-----------|-----------|
| Model | HuggingFace Transformers — DistilBERT or `allegro/herbert-base-cased` |
| Training | PyTorch + HuggingFace `Trainer`, early stopping, reproducible seeds |
| API | FastAPI + Pydantic (input length limits, OpenAPI docs auto-generated) |
| Rate limiting | Custom middleware |
| Containerisation | Docker + docker-compose |
| Testing | pytest — data cleaning, anonymisation, API smoke tests |
| Data | pandas, openpyxl; RODO-compliant logging (no raw PII in logs) |

## Getting started

**1. Clone and set up environment**

```bash
git clone https://github.com/Zwidek12/helpdesk-classifier
cd helpdesk-classifier
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

**2. Prepare data**

Place raw ticket data (CSV) in `data/raw/`. Run the preprocessing pipeline:

```bash
python -m src.utils.preprocess
```

Cleaned, anonymised data lands in `data/processed/`.

**3. Train**

```bash
python -m src.models.train
# Checkpoint saved to models/<date>_v<n>/ with metadata (data hash, git tag)
```

**4. Run the API**

```bash
uvicorn src.api.main:app --reload
# → http://localhost:8000
# → http://localhost:8000/docs  (Swagger UI)
```

Or with Docker:

```bash
docker compose up --build
```

## API reference

### `POST /predict/`

```json
// Request
{
  "subject": "Cannot connect to VPN",
  "body": "Since this morning I'm unable to establish a VPN connection from home."
}

// Response
{
  "category": "Network",
  "priority": "High",
  "confidence": 0.94
}
```

### `GET /health`

Returns `{ "status": "ok" }` — used for liveness/readiness probes.

## Training details

- **Reproducibility** — `random`, `numpy`, and `torch` seeds set before every training run
- **Class imbalance** — handled via per-class weights in the loss function
- **Early stopping** — best checkpoint saved; training halts on validation loss plateau
- **Versioning** — each checkpoint directory includes a `metadata.json` with data hash and git ref
- **Explainability** — LIME / SHAP analysis available in `notebooks/`

## Project layout

```
src/
├── api/
│   ├── main.py              FastAPI app (lifespan model loading, /health, /predict/)
│   ├── routes_predict.py    Prediction endpoint
│   ├── schemas.py           Pydantic I/O models with field length limits
│   ├── rate_limit.py        Simple per-IP rate limiter
│   ├── confidence_tier.py   Score → human-readable confidence label
│   ├── priority_map.py      Category → priority mapping
│   └── classifier_service.py  Model wrapper (loads once at startup)
├── models/                  Training scripts, dataset classes
└── utils/                   Preprocessing, anonymisation, cleaning
notebooks/                   EDA, confusion matrix, LIME/SHAP examples
tests/                       pytest — cleaning, anonymisation, API smoke tests
data/
├── raw/                     Source CSVs (not committed)
└── processed/               Cleaned data (not committed)
models/                      Saved checkpoints (not committed)
```
