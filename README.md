<div align="center">

# ⚡ RouteMind AI

### Autonomous LLM Cost Autopilot

*Stop paying frontier model prices for prompts that don't need them.*  
Route every request to the cheapest capable model — with automatic fallback, background quality verification, and live cost analytics.

<br/>

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688?style=flat-square&logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/Classifier-scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/Database-PostgreSQL-4169E1?style=flat-square&logo=postgresql&logoColor=white)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Deploy-Docker_Compose-2496ED?style=flat-square&logo=docker&logoColor=white)

<br/>

[Overview](#overview) · [Architecture](#architecture) · [Quick Start](#quick-start) · [API Reference](#api-reference) · [Testing](#testing--benchmarking) · [Contributors](#contributors)

</div>

---

## Overview

RouteMind AI sits in front of your LLM providers as a drop-in FastAPI service. Every prompt is classified locally in milliseconds using a lightweight `RandomForest` model, routed to the lowest-cost tier that can answer it reliably, and audited asynchronously against a top-tier reference model — turning real mistakes into future training data.

| Tier | Default Model | Provider | Est. Cost |
| :--- | :--- | :--- | :--- |
| 🟢 **Simple** | `llama3.2:3b` | Ollama (local) | **$0.00** |
| 🔵 **Moderate** | `llama-3.1-8b-instant` | Groq | **~$0.00006 / 1K tok** |
| 🟣 **Complex** | `gemini-2.0-flash` | Gemini | **~$0.00030 / 1K tok** |

> **Key capabilities:** Non-blocking response path · Automatic tier fallback & retry on `429`/`503` · Hot-reloadable routing config · Live Streamlit cost dashboard · Self-correcting retraining pipeline.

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
# 1. Clone & set up environment
git clone https://github.com/invo-coder19/RouteMind_AI.git
cd RouteMind_AI
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 2. Configure API keys (at least one provider — Groq offers a free tier)
cp .env.example .env            # Windows cmd: copy .env.example .env

# 3. Train the complexity classifier
python data/split_dataset.py
python classifier/train.py

# 4. Launch API, PostgreSQL & Dashboard
docker compose up --build
```

> **Local Ollama in Docker:** The API container reaches your host Ollama server via `host.docker.internal:11434`.

| Service | Endpoint |
| :--- | :--- |
| **API** | `http://localhost:8000` |
| **OpenAPI Docs** | `http://localhost:8000/docs` |
| **Cost Dashboard** | `http://localhost:8501` |

---

## API Reference

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `POST` | `/v1/completions` | Classify prompt, route to cheapest capable model, verify asynchronously |
| `GET` | `/v1/models` | List registered models, tiers, and token pricing |
| `GET` | `/v1/stats` | Aggregate savings, cost, quality score, and escalation rate |
| `GET` | `/v1/routing-config` | View current tier → model mapping |
| `PUT` | `/v1/routing-config` | Validate & hot-reload `routing_map.yaml` (optional `X-API-Key`) |
| `GET` | `/health` | Readiness probe for classifier and database connectivity |

<details>
<summary><b>Example <code>curl</code> commands</b></summary>

```bash
# Route a prompt automatically
curl -X POST http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Explain the CAP theorem."}'

# Check readiness
curl http://localhost:8000/health

# Fetch live cost savings
curl http://localhost:8000/v1/stats

# Hot-reload routing config without restarting
curl -X PUT http://localhost:8000/v1/routing-config \
  -H "Content-Type: application/json" \
  -d '{"routing": {"simple": "llama3.2:3b", "moderate": "llama-3.1-8b-instant", "complex": "gemini-2.0-flash"}}'
```

**Response payload includes:** `output_text`, `model_used`, `provider`, `complexity_tier`, `input_tokens`, `output_tokens`, `cost_usd`, `latency_ms`, `fallback_used`, `request_id`.

</details>

---

## Testing & Benchmarking

```bash
# Unit & API tests (8 tests, all providers mocked — zero API spend)
pytest tests/ -v

# Load test: compare smart routing vs. all-top-tier baseline
python scripts/load_test.py --mode both --requests 500
```

`load_test.py` writes `load_test_report.md` with gross savings %, latency comparison, and tier distribution.  
Retrain the classifier on logged verification failures at any time with `python scripts/retrain_classifier.py`.

---

## Contributors

<div align="center">

| Name | Focus |
| :--- | :--- |
| **Soham Deshpande** | Core Architecture & ML Pipeline |
| **Riya Gandhi** | API Design & Quality Verification System |
| **Avdhut Giri** | Dashboard, Deployment & Portfolio Polish |

</div>
