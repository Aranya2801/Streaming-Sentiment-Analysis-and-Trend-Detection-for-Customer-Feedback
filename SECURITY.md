# Security Policy

## Supported Versions

| Version | Supported |
|---|---|
| 1.0.x | ✅ |
| < 1.0 | ❌ |

## Reporting a Vulnerability

If you discover a security vulnerability in SentientStream, please **do not** open a public GitHub issue.

Instead, email **security@sentientstream.ai** with:
- A description of the vulnerability
- Steps to reproduce
- Potential impact
- Any suggested fix (optional)

We aim to acknowledge reports within 48 hours and provide a resolution timeline within 7 days for critical issues.

## Security Measures in Place

- JWT-based authentication with configurable expiry
- Redis-backed rate limiting on all public endpoints
- Bandit static analysis and Safety dependency scanning in CI
- No secrets committed to the repository (`.env` is gitignored; `.env.example` contains no real credentials)
- Parameterized queries via SQLAlchemy (no raw SQL string interpolation)
- CORS configuration restricting allowed origins
- Dependency updates tracked via Dependabot (see `.github/dependabot.yml`)

## Disclosure Policy

We follow a coordinated disclosure process: once a fix is available, we will credit the reporter (unless they prefer to remain anonymous) in the release notes.
