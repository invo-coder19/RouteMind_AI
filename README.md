<div align="center">

# ⚡ RouteMind AI — LLM Cost Autopilot

**Stop paying frontier model prices for questions that don't need them.**

Route every prompt to the cheapest capable model — automatically.

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![PostgreSQL](https://img.shields.io/badge/Database-PostgreSQL-316192?logo=postgresql&logoColor=white)](https://postgresql.org)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](https://docker.com)

</div>

---

## What It Does

An intelligent routing layer that classifies each prompt by complexity, dispatches it to the cheapest model that can handle it, then asynchronously verifies quality — escalating and self-correcting when cheaper models underperform.

| Tier | Model | Cost |
|---|---|---|
| **Simple** | Ollama `llama3.2:3b` (local) | **$0.00** |
| **Moderate** | Groq `llama-3.1-8b-instant` | **~$0.00006 / 1K tok** |
| **Complex** | Gemini `gemini-2.0-flash` | **~$0.00030 / 1K tok** |

---

## Architecture

```mermaid
flowchart TD
    subgraph Client
        A[Your Application]
    end

    subgraph API["⚡ RouteMind API  (FastAPI)"]
        B[POST /v1/completions]
        C[Complexity Classifier\nPhase 2 — RandomForest]
        D[Router Client\nPhase 1 — send_request]
        E[Immediate Response]
        F[BackgroundTask]
    end

    subgraph Providers["LLM Providers"]
        G[🟢 Ollama — local free]
        H[🔵 Groq — fast cheap]
        I[🟣 Gemini / Mistral]
        J[⚪ OpenRouter]
    end

    subgraph Background["Phase 3 — Async Verification"]
        K[Reference Model Call]
        L[LLM-as-Judge Scoring]
        M[Escalation Decision]
    end

    subgraph Storage["Phase 4 — PostgreSQL"]
        N[(request_log)]
        O[(verification_log)]
    end

    subgraph Viz["Phase 4 — Dashboard"]
        P[Streamlit\nlocalhost:8501]
    end

    A -->|POST prompt| B
    B --> C
    C -->|tier: simple/moderate/complex| D
    D --> G & H & I & J
    G & H & I & J -->|LLMResponse| E
    E -->|instant| A
    B -.->|non-blocking| F
    F --> K --> L --> M
    F --> N
    M --> O
    N & O --> P
```

---

## Quick Start

```bash
# 1. Clone & install
git clone https://github.com/invo-coder19/RouteMind_AI.git
cd RouteMind_AI
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt

# 2. Fill in .env (Groq key minimum — it's free)
cp .env .env.local   # edit API keys

# 3. Train classifier
python data/split_dataset.py
python classifier/train.py

# 4. Start everything
docker compose up --build
```

| Service | URL |
|---|---|
| API | `http://localhost:8000` |
| Docs | `http://localhost:8000/docs` |
| Dashboard | `http://localhost:8501` |

---

## API

```bash
# Route a prompt automatically
curl -X POST http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Explain the CAP theorem."}'

# Check health
curl http://localhost:8000/health

# View cost savings metrics
curl http://localhost:8000/v1/stats

# Hot-reload routing config (no restart needed)
curl -X PUT http://localhost:8000/v1/routing-config \
  -H "Content-Type: application/json" \
  -d '{"routing": {"simple": "llama3.2:3b", "moderate": "llama-3.1-8b-instant", "complex": "gemini-2.0-flash"}}'
```

**Response includes:** `output_text`, `model_used`, `complexity_tier`, `cost_usd`, `latency_ms`, `fallback_used`, `request_id`

---

## Tests

```bash
pytest tests/ -v   # 7 tests, all providers mocked — zero API spend
```

---

## Load Test

```bash
python scripts/load_test.py --mode both --requests 500
# Writes load_test_report.md with savings %, latency comparison, tier distribution
```

---

## Contributors

| Name | Role |
|---|---|
| **Soham Deshpande** | Core Architecture & ML Pipeline |
| **Riya Gandhi** | API Design & Quality Verification System |
| **Avdhut Giri** | Dashboard, Deployment & Portfolio Polish |
