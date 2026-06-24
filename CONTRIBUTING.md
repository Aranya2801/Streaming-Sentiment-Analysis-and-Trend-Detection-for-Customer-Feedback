# Contributing to SentientStream

Thanks for considering a contribution. This document covers everything you need to get a development environment running, follow the project's conventions, and get a pull request merged smoothly.

## Code of Conduct

This project follows the [Code of Conduct](CODE_OF_CONDUCT.md). By participating you agree to uphold it.

## Development Setup

```bash
git clone https://github.com/sentientstream/sentientstream.git
cd sentientstream
cp .env.example .env
./scripts/setup_local_dev.sh
```

See the [Quick Start](README.md#-quick-start) section of the README for the manual setup path if you prefer not to run the script.

## Project Conventions

### Branching

- `main` — always deployable, protected, requires passing CI + 1 review
- `develop` — integration branch for the next release
- Feature branches: `feature/<short-description>`
- Fix branches: `fix/<short-description>`
- ML experiment branches: `ml/<experiment-name>`

### Commit Messages

We use [Conventional Commits](https://www.conventionalcommits.org/):

```
feat(sentiment): add temperature calibration to RoBERTa ensemble
fix(kafka): resolve consumer group rebalance deadlock
docs(readme): clarify Ollama setup for zero-API-key usage
test(trends): add Isolation Forest unit tests
chore(deps): bump transformers to 4.41.0
```

Types: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `chore`, `ci`

### Code Style

**Python (backend, ml)**
- Formatted with `black` (line length 100) and `isort`
- Type hints required on all new public functions
- Docstrings in Google style for any non-trivial function/class
- Run before committing:
  ```bash
  black backend/ ml/
  isort backend/ ml/
  flake8 backend/ ml/
  mypy backend/ --ignore-missing-imports
  ```

**TypeScript (frontend)**
- Formatted with Prettier, linted with ESLint (config in `frontend/.eslintrc`)
- Strict TypeScript — no `any` without a `// justified: ...` comment
- Functional components + hooks only, no class components
- Run before committing:
  ```bash
  npm run lint --prefix frontend
  npm run type-check --prefix frontend
  npm run format --prefix frontend
  ```

### Tests

Every new feature needs tests. Minimum bar:
- New API route → at least one integration test in `tests/integration/`
- New ML model/utility → unit test in `tests/unit/` covering edge cases (empty input, single class, etc.)
- New frontend component with logic (not pure presentational) → a Vitest test

Run the full suite before opening a PR:
```bash
pytest tests/unit/ tests/integration/ -v --cov=backend --cov=ml
npm run test --prefix frontend
```

We target 95%+ coverage on `backend/` and `ml/` core modules (configured in `.coveragerc`). PRs that drop coverage significantly will be asked to add tests before merge.

## Pull Request Process

1. Fork the repo and create your branch from `develop`
2. Make your changes with tests and documentation updates
3. Ensure `pytest`, `npm run lint`, and `npm run type-check` all pass locally
4. Open a PR against `develop` with a clear description: what changed, why, and how you tested it
5. Link any related issue (`Closes #123`)
6. A maintainer will review within a few days — please be patient and responsive to feedback
7. Once approved and CI is green, a maintainer will merge

## Adding a New Data Source

If you're adding a new streaming data source (e.g., LinkedIn, TikTok, App Store reviews):

1. Create `kafka/producers/<source>_producer.py` following the pattern in `twitter_producer.py` — implement `start()`, the message handler, and `stop()`
2. Use `FeedbackMessage.create()` from `backend/services/kafka/manager.py` to build the standardized message schema
3. Add any new settings (API keys, poll intervals) to `backend/core/config.py` under `DataSourceSettings`
4. Document the source's setup in `docs/guides/daily-usage.md`
5. Add a unit test that mocks the external API and verifies message formatting

## Adding a New ML Model

1. Place the model wrapper in `ml/models/<category>/`
2. Follow the async-wrapper pattern used in `roberta_sentiment.py` (lazy `initialize()`, thread-pool-executed inference, a dataclass result type with `to_dict()`)
3. Register it in `backend/services/ml/model_registry.py`
4. Add evaluation code under `ml/evaluation/`
5. If it's a fine-tuned model, log the training run to MLflow and document the dataset used

## Reporting Bugs

Use the [Bug Report template](.github/ISSUE_TEMPLATE/bug_report.md). Include reproduction steps, expected vs actual behavior, and relevant logs (`docker compose logs backend`).

## Suggesting Features

Use the [Feature Request template](.github/ISSUE_TEMPLATE/feature_request.md). Explain the use case, not just the implementation — we want to understand the underlying need.

## Questions

Open a [Discussion](https://github.com/sentientstream/sentientstream/discussions) rather than an issue for open-ended questions.
