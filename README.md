<div align="center">

<img src="banner.svg" alt="SentientStream Banner" width="100%" />

# SentientStream

### Real-Time AI Streaming Sentiment Analysis & Trend Detection for Customer Feedback

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688.svg?logo=fastapi)](https://fastapi.tiangolo.com/)
[![React 18](https://img.shields.io/badge/React-18-61DAFB.svg?logo=react)](https://react.dev/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3-EE4C2C.svg?logo=pytorch)](https://pytorch.org/)
[![Kafka](https://img.shields.io/badge/Apache%20Kafka-streaming-231F20.svg?logo=apachekafka)](https://kafka.apache.org/)
[![Build Status](https://img.shields.io/github/actions/workflow/status/sentientstream/sentientstream/ci.yml?branch=main)](.github/workflows/ci.yml)
[![Test Coverage](https://img.shields.io/badge/coverage-95%25-brightgreen.svg)](#-testing)
[![Code Style: Black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Contributions Welcome](https://img.shields.io/badge/contributions-welcome-brightgreen.svg)](CONTRIBUTING.md)

**[Live Demo](#-quick-start)** · **[Documentation](docs/)** · **[API Reference](docs/api/)** · **[Architecture](#-architecture)** · **[Roadmap](#-roadmap)**

</div>

---

## What is SentientStream?

SentientStream is a production-grade, research-informed platform that ingests customer feedback from Twitter/X, Reddit, YouTube, support tickets, product reviews, and CSV uploads — and turns it into real-time sentiment intelligence, emotion analytics, topic discovery, statistical trend detection, and LLM-powered business insights, all surfaced through a live executive dashboard.

It was built to answer one question continuously: **"What are our customers feeling right now, and why?"**

Rather than a toy sentiment classifier, SentientStream implements a full streaming ML system: Kafka-based event ingestion, an ensemble of transformer models with calibrated uncertainty estimation, BERTopic-based topic discovery with online learning, multi-algorithm anomaly detection (Z-score, Isolation Forest, Prophet, change-point detection), a RAG-powered AI copilot, and an MLOps stack (MLflow, DVC, Prometheus/Grafana) for managing it all in production.

<br/>

## Table of Contents

- [Key Features](#-key-features)
- [Architecture](#-architecture)
- [Tech Stack](#-tech-stack)
- [Quick Start](#-quick-start)
- [Project Structure](#-project-structure)
- [Datasets](#-datasets)
- [API Reference](#-api-reference)
- [Dashboard Walkthrough](#-dashboard-walkthrough)
- [Explainable AI](#-explainable-ai)
- [MLOps & Monitoring](#-mlops--monitoring)
- [Deployment](#-deployment)
- [Security](#-security)
- [Testing](#-testing)
- [Daily Usage Guide](#-daily-usage-guide)
- [Roadmap](#-roadmap)
- [Research Extensions](#-future-research-extensions)
- [Contributing](#-contributing)
- [License](#-license)

<br/>

## Key Features

### Real-Time Streaming Pipeline
Multi-source ingestion (Twitter/X, Reddit, YouTube, support tickets, CSV, product reviews, direct API) through an event-driven Apache Kafka architecture with producer/consumer separation, dead-letter queues, exactly-once semantics, and automatic topic provisioning.

### Multi-Level Sentiment Analysis
An ensemble of `cardiffnlp/twitter-roberta-base-sentiment-latest` and DeBERTa-v3 ABSA, with **temperature-calibrated confidence scores**, **SHAP token-level explanations**, and **Monte Carlo Dropout uncertainty quantification** (epistemic + aleatoric) — not just a label and a score.

### Emotion Detection
GoEmotions-trained RoBERTa mapped from 28 fine-grained emotions to Ekman's 7 basic emotions, enriched with **Russell's circumplex model** (valence/arousal coordinates) and automatic business-insight generation per emotion.

### Dynamic Topic Discovery
BERTopic with BGE-large embeddings, UMAP dimensionality reduction, and HDBSCAN clustering — supporting **online/incremental learning** so topics evolve as new feedback streams in, plus automatic emerging-topic detection via growth-rate monitoring.

### Statistical Trend Detection Engine
A genuinely multi-algorithm anomaly detection system: rolling Z-score detection, Isolation Forest for multivariate anomalies, `ruptures`-based change-point detection, and Facebook Prophet for sentiment forecasting with confidence intervals — feeding a cooldown-aware alert generator.

### AI Copilot (RAG)
A LangChain + LlamaIndex powered business intelligence assistant backed by ChromaDB/Qdrant vector search, multi-query retrieval, and a provider-agnostic LLM router (OpenAI, Anthropic, Google, Groq, or fully local via Ollama). Ask it things like *"Why are customers unhappy this week?"* and get a sourced, structured answer.

### Executive Dashboard
A dark-themed React 18 + TypeScript + Tailwind dashboard with six pages (Overview, Trends, Topics, Feedback Explorer, AI Insights, Alerts), live WebSocket updates, Recharts visualizations, and a streaming chat interface for the copilot.

### Explainable AI
SHAP value attributions for every sentiment prediction, attention-weight surfacing, and feature importance — because "the model said negative" isn't good enough for a production business tool.

### MLOps-Native
MLflow experiment tracking and model registry, DVC for dataset/model versioning, Dockerized everything, GitHub Actions CI/CD with backend/frontend/ML test stages, and Prometheus + Grafana observability out of the box.

<br/>

## Architecture

<details open>
<summary><strong>System Architecture Diagram</strong></summary>

```mermaid
graph TB
    subgraph Sources["Data Sources"]
        T[Twitter/X Stream]
        R[Reddit Stream]
        Y[YouTube Comments]
        CSV[CSV Upload]
        API[Direct API]
        REV[Product Reviews]
    end

    subgraph Ingestion["Ingestion Layer"]
        K[Apache Kafka]
    end

    subgraph Processing["ML Processing Pipeline"]
        SENT[Sentiment Analysis<br/>RoBERTa + DeBERTa Ensemble]
        EMO[Emotion Detection<br/>GoEmotions RoBERTa]
        TOPIC[Topic Modeling<br/>BERTopic + UMAP + HDBSCAN]
        TREND[Trend Detection<br/>Z-Score + Isolation Forest + Prophet]
    end

    subgraph Storage["Storage Layer"]
        PG[(PostgreSQL)]
        MONGO[(MongoDB)]
        REDIS[(Redis)]
        VEC[(ChromaDB / Qdrant)]
    end

    subgraph Intelligence["AI Copilot"]
        RAG[RAG Pipeline]
        LLM[LLM Router]
    end

    subgraph API_Layer["API Layer"]
        FASTAPI[FastAPI REST + WebSocket]
    end

    subgraph Frontend["Executive Dashboard"]
        UI[React + TypeScript]
    end

    T --> K
    R --> K
    Y --> K
    CSV --> K
    API --> K
    REV --> K
    K --> SENT
    K --> EMO
    K --> TOPIC
    SENT --> TREND
    EMO --> TREND
    SENT --> PG
    TOPIC --> MONGO
    PG --> VEC
    VEC --> RAG
    RAG --> LLM
    LLM --> FASTAPI
    PG --> FASTAPI
    TREND --> FASTAPI
    FASTAPI --> UI
```

Full diagram source: [`assets/diagrams/architecture.mmd`](assets/diagrams/architecture.mmd)
</details>

<details>
<summary><strong>Streaming Data Flow (Sequence Diagram)</strong></summary>

```mermaid
sequenceDiagram
    participant Source as Data Source
    participant Kafka as Kafka Topic
    participant ML as ML Processor
    participant Trend as Trend Engine
    participant DB as PostgreSQL/Mongo
    participant WS as WebSocket
    participant UI as Dashboard

    Source->>Kafka: Raw feedback message
    Kafka->>ML: Consume raw-feedback
    par Parallel ML Processing
        ML->>ML: Sentiment Analysis (RoBERTa)
        ML->>ML: Emotion Detection (GoEmotions)
        ML->>ML: Topic Assignment (BERTopic)
    end
    ML->>Trend: Record sentiment/emotion/keywords
    Trend->>Trend: Z-score + Isolation Forest check
    ML->>Kafka: Publish to sentiment-results
    ML->>DB: Persist enriched record
    Trend->>Kafka: Publish trend-alerts (if anomaly)
    Kafka->>WS: Alert consumer triggers broadcast
    WS->>UI: Real-time push
```

Full diagram source: [`assets/diagrams/data_flow.mmd`](assets/diagrams/data_flow.mmd)
</details>

<details>
<summary><strong>Database Schema (ERD)</strong></summary>

See [`assets/diagrams/database_schema.mmd`](assets/diagrams/database_schema.mmd) for the full entity-relationship diagram covering organizations, users, feedback, sentiment/emotion results, topics, aspect sentiment, and trend alerts.
</details>

<br/>

## Tech Stack

<table>
<tr><td width="50%" valign="top">

**Backend**
- Python 3.11, FastAPI, async/await throughout
- WebSockets for real-time push
- Apache Kafka (aiokafka) — event-driven core
- Redis — cache, pub/sub, rate limiting
- Celery + Flower — async task processing
- PostgreSQL (asyncpg/SQLAlchemy 2.0) + MongoDB (motor)

**AI / ML**
- PyTorch 2.3, HuggingFace Transformers
- Sentence-Transformers, BGE / E5 embeddings
- BERTopic, UMAP, HDBSCAN
- LangChain + LlamaIndex (RAG)
- OpenAI / Anthropic / Google / Groq / Ollama (LLM abstraction)
- SHAP, Captum (explainability)

</td><td width="50%" valign="top">

**NLP Models**
- RoBERTa (sentiment), DeBERTa-v3 (ABSA)
- GoEmotions RoBERTa (emotion)
- FinBERT, BART (summarization), BART-MNLI (zero-shot)
- spaCy (NER, keyword extraction)

**Frontend**
- React 18, TypeScript, Vite
- Tailwind CSS, Framer Motion
- Recharts, D3, Nivo
- Zustand, TanStack Query
- Radix UI primitives

**MLOps / Infra**
- MLflow, DVC, Optuna
- Docker, Docker Compose, GitHub Actions
- Prometheus, Grafana
- Apache Airflow (pipeline orchestration)

</td></tr>
</table>

<br/>

## Quick Start

### Prerequisites
- Docker & Docker Compose
- Python 3.11+
- Node.js 20+
- (Optional) NVIDIA GPU + CUDA 12.1 for accelerated inference
- (Optional) API keys: OpenAI/Anthropic for the AI Copilot, Twitter/Reddit/YouTube for live streams

### One-Command Setup

```bash
git clone https://github.com/sentientstream/sentientstream.git
cd sentientstream
chmod +x scripts/setup_local_dev.sh
./scripts/setup_local_dev.sh
```

### Manual Setup

```bash
# 1. Environment
cp .env.example .env
# Edit .env with your API keys (or skip — Ollama works with zero keys)

# 2. Start infrastructure
docker compose up -d postgres redis mongodb zookeeper kafka chromadb qdrant

# 3. Backend
python -m venv venv && source venv/bin/activate
pip install -r backend/requirements.txt
python -m spacy download en_core_web_lg
uvicorn backend.main:app --reload --port 8888

# 4. Frontend (new terminal)
cd frontend
npm install
npm run dev

# 5. Seed demo data (optional — generates synthetic feedback for a populated dashboard)
python scripts/download_datasets.py --dataset synthetic
python scripts/seed_demo_data.py --count 300
```

Visit **http://localhost:3000** for the dashboard and **http://localhost:8888/docs** for interactive API docs.

### Full Stack via Docker Compose

```bash
docker compose up -d
```

This brings up the entire platform: backend, frontend, Kafka + Zookeeper + Kafka UI, PostgreSQL, MongoDB, Redis, ChromaDB, Qdrant, MLflow + MinIO, Prometheus + Grafana, Celery workers + Flower, and Airflow.

| Service | URL |
|---|---|
| Dashboard | http://localhost:3000 |
| API Docs (Swagger) | http://localhost:8888/docs |
| Kafka UI | http://localhost:8080 |
| MLflow | http://localhost:5000 |
| Grafana | http://localhost:3001 (admin/sentient123) |
| Flower (Celery) | http://localhost:5555 |
| Airflow | http://localhost:8082 |

<br/>

## Project Structure

```
sentientstream/
├── backend/                  # FastAPI application
│   ├── api/routes/           # auth, feedback, sentiment, emotions, topics,
│   │                         # trends, alerts, insights, sources, export, admin, ws
│   ├── api/middleware/       # JWT auth, rate limiting
│   ├── core/                 # config, logging, lifecycle events
│   ├── services/kafka/       # Kafka manager (producer/consumer/DLQ)
│   ├── services/redis/       # cache + pub/sub client
│   ├── services/ml/          # model registry, trend detection engine
│   ├── services/rag/         # AI copilot (LangChain/LlamaIndex)
│   ├── db/postgres/          # SQLAlchemy async session
│   ├── db/mongodb/           # Motor async session
│   └── workers/              # Celery app + scheduled tasks
├── ml/
│   ├── models/sentiment/     # RoBERTa ensemble + ABSA + uncertainty quantification
│   ├── models/emotion/       # GoEmotions detector + circumplex mapping
│   ├── models/topic/         # BERTopic engine (UMAP + HDBSCAN)
│   ├── training/              # fine-tuning scripts
│   ├── evaluation/            # model evaluation harness
│   ├── explainability/        # SHAP / Captum utilities
│   └── registry/              # serialized model artifacts (MLflow-tracked)
├── kafka/
│   ├── producers/             # Twitter, Reddit, YouTube stream producers
│   ├── consumers/             # ML processor + alert consumers
│   └── configs/
├── airflow/dags/              # daily ML pipeline + ingestion health DAGs
├── frontend/                  # React + TypeScript dashboard
│   └── src/
│       ├── components/        # dashboard, charts, layout, ui
│       ├── pages/              # Overview, Trends, Topics, Feedback, Insights, Alerts
│       ├── hooks/               # useWebSocket, useRealTimeMetrics, useSentimentTimeline
│       ├── store/                # Zustand stores (auth, dashboard)
│       └── lib/                   # typed API client
├── monitoring/
│   ├── prometheus/             # scrape config + alert rules
│   └── grafana/                  # dashboards + datasource provisioning
├── vector_db/                  # ChromaDB / Qdrant configuration
├── datasets/                    # README, sample data, raw/processed dirs
├── docs/                         # API docs, architecture notes, guides
├── tests/
│   ├── unit/                      # model + service unit tests
│   ├── integration/                 # FastAPI endpoint integration tests
│   ├── load/                          # Locust load tests
│   └── api/
├── scripts/                        # setup, dataset download, demo seeding
├── deployment/
│   ├── docker/                       # Dockerfiles (backend, frontend)
│   ├── kubernetes/                     # K8s manifests
│   ├── terraform/                       # IaC for cloud deployment
│   ├── aws/ gcp/ azure/                  # cloud-specific deploy guides
├── assets/
│   ├── images/                            # banner.svg, logo.svg
│   └── diagrams/                            # architecture.mmd, data_flow.mmd, database_schema.mmd
├── .github/workflows/                        # CI/CD pipelines
├── docker-compose.yml
├── LICENSE
└── README.md
```

<br/>

## Datasets

SentientStream ships with a synthetic demo dataset (`datasets/sample/synthetic_feedback_demo.csv`, 1,050 rows) generated by `scripts/download_datasets.py` so the dashboard is populated immediately with zero external dependencies.

For real-world training and evaluation, it documents and integrates with:

| Dataset | Size | Use Case |
|---|---|---|
| [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) | 571M reviews | Product review sentiment, ABSA training |
| [Yelp Open Dataset](https://www.yelp.com/dataset) | ~7M reviews | Star-rating calibration, local business trends |
| [Sentiment140](https://www.kaggle.com/datasets/kazanova/sentiment140) | 1.6M tweets | Social sentiment fine-tuning |
| [Reddit Comments](https://academictorrents.com/) | Millions | Topic modeling, discussion trends |
| [Customer Support on Twitter](https://www.kaggle.com/datasets/thoughtvector/customer-support-on-twitter) | ~3M tweets | Support sentiment, response analysis |
| [GoEmotions](https://github.com/google-research/google-research/tree/master/goemotions) | 58K comments | Emotion detection (used directly) |

Full schema documentation: [`datasets/README.md`](datasets/README.md)

```bash
python scripts/download_datasets.py --dataset all       # download everything
python scripts/download_datasets.py --dataset goemotions # one dataset
python scripts/download_datasets.py --dataset synthetic  # generate demo data
```

<br/>

## API Reference

Interactive Swagger docs at `/docs` and ReDoc at `/redoc` once the backend is running. Core endpoint groups:

| Group | Base Path | Highlights |
|---|---|---|
| Auth | `/api/v1/auth` | JWT login/register/refresh |
| Feedback | `/api/v1/feedback` | `/ingest`, `/batch`, `/upload/csv`, `/sources/configure` |
| Sentiment | `/api/v1/sentiment` | `/analyze`, `/batch`, `/timeline`, `/heatmap`, `/compare` |
| Emotions | `/api/v1/emotions` | `/detect`, `/batch`, `/timeline`, `/distribution` |
| Topics | `/api/v1/topics` | `/fit`, `/all`, `/emerging`, `/{topic_id}` |
| Trends | `/api/v1/trends` | `/detect`, `/forecast`, `/keywords`, `/metrics` |
| Alerts | `/api/v1/alerts` | list, acknowledge, history |
| AI Insights | `/api/v1/insights` | `/copilot/chat` (SSE streaming), `/weekly-report`, `/summary` |
| WebSocket | `/ws/stream`, `/ws/copilot/{session_id}` | Real-time dashboard + streaming chat |

Example: analyze sentiment with full explainability

```bash
curl -X POST http://localhost:8888/api/v1/sentiment/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "text": "The new dashboard is great but the mobile app keeps crashing.",
    "include_aspects": true,
    "include_shap": true,
    "include_uncertainty": true
  }'
```

Example: ask the AI Copilot a business question

```bash
curl -N -X POST http://localhost:8888/api/v1/insights/copilot/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "What product issues are trending this week?", "session_id": "demo-1", "stream": true}'
```

<br/>

## Dashboard Walkthrough

| Page | Description |
|---|---|
| **Overview** | Live KPIs (sentiment score, positive rate, volume, critical alerts), sentiment timeline, emotion radar, trending keywords, real-time feedback stream |
| **Trends** | Sentiment score timeline, keyword velocity table, statistical anomaly cards (volume spikes, sentiment drops, emerging topics) |
| **Topics** | BERTopic cluster scatter plot (volume × growth rate), emerging topics panel, full topic table with keyword chips |
| **Feedback Explorer** | Searchable/filterable feedback list with per-item detail panel (sentiment, confidence, emotion, aspects, topics) |
| **AI Insights** | Streaming chat interface to the RAG copilot, with suggested questions and markdown-rendered, sourced answers |
| **Alerts** | Severity-tiered alert feed (critical/warning/info) with acknowledgement workflow |

All pages are wired to real API endpoints with graceful fallback to realistic demo data when the backend/ML pipeline isn't fully populated yet — so the dashboard looks complete from the first `npm run dev`.

<br/>

## Explainable AI

Every sentiment prediction can return:
- **SHAP token attributions** — which words pushed the prediction toward positive/negative
- **Calibrated confidence** via temperature scaling (not raw softmax overconfidence)
- **Epistemic uncertainty** (model uncertainty, via Monte Carlo Dropout) and **aleatoric uncertainty** (data ambiguity, via predictive entropy)
- **Aspect-level breakdowns** — DeBERTa-v3 ABSA scores sentiment per detected aspect (price, support, performance, etc.)

This matters in production: a confident wrong answer is more dangerous than an honest "I'm not sure," and SentientStream's uncertainty quantification is designed to surface exactly that distinction to a business user.

<br/>

## MLOps & Monitoring

- **MLflow** — experiment tracking, model registry, versioned promotion gated by F1 threshold (see `airflow/dags/sentiment_pipeline_dag.py`)
- **DVC** — dataset and model artifact versioning, S3/GCS-backed
- **Airflow** — daily retraining DAG (data validation → corpus extraction → BERTopic retrain → evaluation → promotion → executive report) and a 15-minute ingestion health-check DAG
- **Celery + Beat** — async batch sentiment jobs, scheduled trend detection (every 5 min), weekly report generation, nightly data cleanup
- **Prometheus + Grafana** — request rate/latency/error histograms, custom `sentientstream_feedback_processed_total` counters, pre-built alert rules for error rate, latency, and Kafka consumer lag

<br/>

## Deployment

| Target | Guide |
|---|---|
| Local (Docker Compose) | [Quick Start](#-quick-start) |
| AWS (ECS/EKS + RDS + MSK) | [`deployment/aws/`](deployment/aws/) |
| GCP (GKE + Cloud SQL + Pub/Sub) | [`deployment/gcp/`](deployment/gcp/) |
| Azure (AKS + Azure DB) | [`deployment/azure/`](deployment/azure/) |
| Kubernetes (any cloud) | [`deployment/kubernetes/`](deployment/kubernetes/) |
| Railway | [`deployment/railway.md`](deployment/railway.md) |
| Render | [`deployment/render.md`](deployment/render.md) |
| Terraform (multi-cloud IaC) | [`deployment/terraform/`](deployment/terraform/) |

<br/>

## Security

- JWT authentication (HS256, configurable expiry, refresh tokens)
- OAuth2 password flow, extensible to Google/GitHub OAuth
- Role-based access control hooks in the user model
- Redis-backed sliding-window rate limiting (per-IP, fail-open on Redis outage)
- CORS configuration, gzip compression, structured request logging
- Sentry integration for production error tracking
- Bandit + Safety scans in CI (`.github/workflows/ci.yml`)

<br/>

## Testing

```bash
pytest tests/unit/ -v --cov=backend --cov=ml --cov-report=term-missing   # unit
pytest tests/integration/ -v                                              # integration
locust -f tests/load/locustfile.py --host=http://localhost:8888           # load testing
npm run test --prefix frontend                                            # frontend unit tests
```

CI runs all four suites (backend, frontend, ML, security scan) on every PR via [`.github/workflows/ci.yml`](.github/workflows/ci.yml), targeting **95%+ coverage** on core backend/ML modules (configured in [`.coveragerc`](.coveragerc)).

<br/>

## Daily Usage Guide

SentientStream is designed to be genuinely useful as a personal tool, not just a portfolio piece:

- **Track your own GitHub project's feedback** — configure a data source pointing at GitHub issue/discussion exports, or pipe in Reddit/HN mentions of your repo name
- **Monitor your YouTube channel** — set `YOUTUBE_API_KEY` and your video IDs in `.env`; the YouTube comments producer polls every 5 minutes by default
- **Watch Reddit discussions** — configure subreddits + keywords in `kafka/producers/reddit_producer.py` instantiation (e.g. track r/MachineLearning for your research topic)
- **Monitor AI/startup trends** — point the Reddit/Twitter producers at keywords like "RAG", "agents", "YC W26" and let the trend engine surface what's spiking
- **Track your personal brand** — feed in Twitter mentions of your handle and let emotion detection flag when sentiment turns negative

See [`docs/guides/daily-usage.md`](docs/guides/daily-usage.md) for full setup instructions per source.

<br/>

## Roadmap

- [x] Multi-source Kafka ingestion (Twitter, Reddit, YouTube, CSV, API)
- [x] Ensemble sentiment with uncertainty quantification
- [x] GoEmotions-based emotion detection with circumplex mapping
- [x] BERTopic online topic modeling
- [x] Multi-algorithm trend/anomaly detection
- [x] RAG-powered AI copilot with streaming responses
- [x] Full executive dashboard (6 pages)
- [x] MLOps stack (MLflow, DVC, Airflow, Prometheus/Grafana)
- [ ] Multi-lingual sentiment support (XLM-RoBERTa)
- [ ] Fine-tuned domain-specific sentiment models per industry vertical
- [ ] Slack/Teams native app for alert delivery
- [ ] Competitor mention auto-clustering and share-of-voice tracking
- [ ] Mobile app (React Native) for on-the-go monitoring
- [ ] Federated learning option for privacy-sensitive enterprise deployments

<br/>

## Future Research Extensions

SentientStream is built as a platform for ongoing applied NLP research, not a finished product. Promising directions:

- **Causal trend attribution** — moving beyond correlation (a keyword spiked) toward causal inference (which product event *caused* the sentiment shift), using techniques like CausalImpact or synthetic control methods on the sentiment time series.
- **Active learning loop** — surfacing low-confidence/high-uncertainty predictions (already computed via MC Dropout) to human reviewers, feeding corrections back into periodic LoRA fine-tuning of the sentiment ensemble.
- **Cross-lingual topic alignment** — extending BERTopic with multilingual embeddings (LaBSE) so topic clusters merge semantically equivalent discussions across languages.
- **Graph-based virality prediction** — modeling feedback propagation (retweets, quote-replies, cross-posting) as a graph and applying GNNs to predict which emerging topics will go viral before volume spikes are even detectable statistically.
- **Counterfactual explanation generation** — using the LLM copilot to generate "what would need to change for this review to be positive" explanations, directly actionable for product teams.
- **On-device/edge inference** — quantized (int4) model variants for privacy-preserving, fully local deployments using Ollama + small distilled sentiment models.

<br/>

## Contributing

Contributions are welcome — see [`CONTRIBUTING.md`](CONTRIBUTING.md) for development setup, coding standards, commit conventions, and the PR process. Please also review our [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md).

Good first issues are tagged [`good-first-issue`](https://github.com/sentientstream/sentientstream/labels/good-first-issue) in the issue tracker.

<br/>

## License

Released under the [MIT License](LICENSE). An [Apache 2.0 alternative](docs/legal/LICENSE-APACHE-2.0.md) is documented for organizations that require an explicit patent grant.

<br/>

<div align="center">

**Built with research rigor, engineered for production.**

If SentientStream is useful to you, consider starring the repo — it helps others discover it.

</div>
