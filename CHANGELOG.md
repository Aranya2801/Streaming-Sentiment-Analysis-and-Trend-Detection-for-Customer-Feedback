# Changelog

All notable changes to SentientStream are documented in this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/).

## [1.0.0] — 2025-01-15

### Added — Initial Production Release

**Streaming Ingestion**
- Apache Kafka event-driven architecture with auto-topic provisioning, dead-letter queue, and exactly-once semantics
- Twitter/X streaming producer (Tweepy v2 Streaming API with rule-based filtering)
- Reddit streaming producer (AsyncPRAW, subreddit comment streams)
- YouTube comments producer (polling-based, YouTube Data API v3)
- CSV bulk upload endpoint with auto column detection
- Direct REST API ingestion (single + batch)

**ML Pipeline**
- Ensemble sentiment analysis: `cardiffnlp/twitter-roberta-base-sentiment-latest` + DeBERTa-v3 ABSA
- Temperature-calibrated confidence scoring
- Monte Carlo Dropout uncertainty quantification (epistemic + aleatoric)
- SHAP token-level explanations
- GoEmotions-based emotion detection (28 → Ekman 7 mapping) with circumplex valence/arousal coordinates
- BERTopic topic modeling with BGE-large embeddings, UMAP, HDBSCAN, online/incremental learning
- Trend detection engine: rolling Z-score, Isolation Forest, `ruptures` change-point detection, Prophet forecasting
- Cooldown-aware alert generation (sentiment decline, volume spike, emotion surge, trending keywords, change points)

**AI Copilot**
- RAG pipeline (LangChain + LlamaIndex) over ChromaDB/Qdrant vector store
- Multi-query retrieval for improved recall
- Provider-agnostic LLM router: OpenAI, Anthropic, Google, Groq, Ollama
- Server-Sent Events streaming chat endpoint + WebSocket streaming variant
- Automated weekly executive report generation

**API**
- FastAPI application with 11 route groups (auth, feedback, sentiment, emotions, topics, trends, alerts, insights, sources, export, admin)
- JWT authentication, OAuth2 password flow
- Redis-backed rate limiting middleware
- Prometheus metrics endpoint
- WebSocket connection manager with room-based pub/sub and heartbeat monitoring

**Frontend**
- React 18 + TypeScript + Vite dashboard
- 7 pages: Overview, Trends, Topics, Feedback Explorer, AI Insights, Alerts, Settings
- Recharts-based visualizations: sentiment timeline, emotion radar, trending keywords, sentiment gauge, topic scatter plot
- Zustand state management, TanStack Query data fetching
- Real-time WebSocket hook with auto-reconnect
- Streaming AI Copilot chat interface with markdown rendering

**MLOps**
- MLflow experiment tracking and model registry integration
- DVC configuration for dataset/model versioning
- Apache Airflow DAGs: daily ML pipeline (validate → retrain → evaluate → promote → report), 15-minute ingestion health checks
- Celery + Celery Beat for async batch processing and scheduled jobs (trend detection every 5 min, weekly reports, nightly cleanup)
- Prometheus + Grafana monitoring stack with pre-built alert rules

**Infrastructure**
- Full Docker Compose stack (20 services)
- Multi-stage Dockerfiles for backend (dev/production targets) and frontend
- GitHub Actions CI/CD: backend tests, frontend tests, ML model tests, security scanning (Bandit/Safety), Docker build/push, staging deploy
- 95%+ test coverage target across unit, integration, and load test suites (Locust)

### Datasets
- Synthetic demo dataset generator (1,050 rows, zero external dependencies)
- Documentation and download scripts for Amazon Reviews, Yelp, Sentiment140, Reddit Comments, Customer Support Twitter, and GoEmotions

### Documentation
- Comprehensive README with architecture diagrams (Mermaid), quick start, API reference, deployment guides
- CONTRIBUTING.md, CODE_OF_CONDUCT.md
- MIT License with documented Apache 2.0 alternative

---

## [Unreleased]

### Planned
- Multi-lingual sentiment support (XLM-RoBERTa)
- Slack/Teams native alert delivery app
- Competitor mention auto-clustering
- React Native mobile companion app

See the [Roadmap](README.md#-roadmap) for the full list.
