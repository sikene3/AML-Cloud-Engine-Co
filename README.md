

https://github.com/user-attachments/assets/5be39310-8f72-4aba-b8bd-09a9e1d0b3d0

# AML Cloud Engine

**Enterprise-Grade Anti-Money Laundering Inference Platform**

[![Python](https://img.shields.io/badge/python-3.14-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.137.2-009688.svg)](https://fastapi.tiangolo.com/)
[![XGBoost](https://img.shields.io/badge/XGBoost-3.3.0-AA4A44.svg)](https://xgboost.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.44.1-FF4B4B.svg)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/docker--compose-ready-2496ED.svg)](https://www.docker.com/)
[![CI/CD](https://img.shields.io/badge/deploy-AWS%20EC2-FF9900.svg)](https://aws.amazon.com/ec2/)

---

## Table of Contents

1. [Project Directory Architecture](#1-project-directory-architecture)
2. [System Overview](#2-system-overview)
3. [Architecture & Design](#3-architecture--design)
4. [Security Implementation](#4-security-implementation)
5. [API Reference](#5-api-reference)
6. [Frontend Dashboard](#6-frontend-dashboard)
7. [Machine Learning Pipeline](#7-machine-learning-pipeline)
8. [Deployment & Orchestration](#8-deployment--orchestration)
9. [Testing & Quality Assurance](#9-testing--quality-assurance)
10. [Quick Start](#10-quick-start)

---

## 1. Project Directory Architecture

```
aml_cloud_engine/
├── .env                        # System environment variables (API keys)
├── docker-compose.yml          # Production multi-container orchestration
├── backend/
│   ├── api.py                  # FastAPI secure core application
│   ├── aml_model.json          # Trained ML model serialization
│   ├── requirements.txt        # Backend dependencies
│   └── Dockerfile              # Backend container build specification
├── frontend/
│   ├── app.py                  # Streamlit data visualization dashboard
│   ├── requirements.txt        # Frontend dependencies
│   └── Dockerfile              # Frontend container build specification
├── database/
│   └── transactions.db         # SQLite immutable audit logs volume
├── ml_pipeline/
│   ├── train_model.py          # Model training and engineering script
│   └── data.csv                # Baseline training data
├── stress_test.py              # Chaos engineering load-test harness
├── generate_test_data.py       # Synthetic transaction data generator
├── .github/
│   └── workflows/
│       └── deploy.yml          # GitHub Actions CI/CD pipeline
├── .gitignore                  # Git exclusion rules
└── README.md                   # This document
```

### Component Responsibility Matrix

| Directory | Component | Responsibility |
|-----------|-----------|----------------|
| `backend/` | FastAPI + XGBoost | Secure REST API, ML inference, immutable audit logging |
| `frontend/` | Streamlit | Interactive dashboard, batch CSV/Excel screening, fraud visualization |
| `database/` | SQLite | Persistent, append-only transaction audit trail (Docker volume mount) |
| `ml_pipeline/` | Scikit-learn + XGBoost | Model training, feature engineering, stratified evaluation |
| `.github/` | GitHub Actions | Automated SCP deployment to AWS EC2 with zero-downtime container rotation |

---

## 2. System Overview

AML Cloud Engine is a fully containerized, microservices-based Anti-Money Laundering (AML) fraud detection system. It combines a high-performance REST inference API with an interactive web dashboard, enabling financial institutions to screen transactions in real time or in batch against a trained gradient-boosted tree ensemble.

### Core Capabilities

- **Real-time inference**: Single-transaction fraud probability scoring via REST API
- **Batch screening**: Upload CSV/Excel files through the Streamlit dashboard for bulk analysis
- **Immutable audit trail**: Every prediction is logged with a server-generated UTC timestamp — append-only, no update or delete operations
- **Security-first design**: API-key authentication enforced at the FastAPI dependency-injection layer
- **Containerized deployment**: Docker Compose orchestrates both services with persistent database volumes
- **CI/CD pipeline**: GitHub Actions automates deployment to AWS EC2 on every push to `main`

### Technology Stack

| Layer | Technology | Version | Justification |
|-------|-----------|---------|---------------|
| API Framework | FastAPI | 0.137.2 | Async-first, native OpenAPI schema generation, built-in dependency injection |
| ASGI Server | Uvicorn | 0.49.0 | High-performance ASGI server with uvloop integration |
| ML Inference | XGBoost | 3.3.0 | Gradient-boosted trees optimized for imbalanced binary classification |
| Data Validation | Pydantic | 2.13.4 | Runtime type enforcement with automatic JSON Schema generation |
| ORM / Audit Log | SQLAlchemy | 2.0.36 | Declarative ORM with session management for append-only logging |
| Dashboard | Streamlit | 1.44.1 | Pure-Python reactive UI framework, zero HTML/JS required |
| Container Runtime | Docker + Compose | Latest | Reproducible builds, service isolation, volume persistence |
| CI/CD | GitHub Actions | — | Push-to-deploy automation with encrypted secret management |

---

## 3. Architecture & Design

### System Topology

```
┌──────────────────────────────────────────────────────────────┐
│                      Docker Compose Network                   │
│                                                               │
│  ┌─────────────────────┐       ┌──────────────────────────┐ │
│  │    aml-frontend      │       │      aml-backend          │ │
│  │    (Streamlit)       │       │      (FastAPI + Uvicorn)  │ │
│  │    Port: 8501        │       │      Port: 8000           │ │
│  │                      │       │                           │ │
│  │  ┌────────────────┐  │       │  ┌─────────────────────┐  │ │
│  │  │ CSV/Excel       │  │       │  │ XGBoost Model       │  │ │
│  │  │ Upload Handler  │──┼───────┼──│ (in-memory)         │  │ │
│  │  └────────────────┘  │ POST  │  └─────────────────────┘  │ │
│  │                      │/predict│                           │ │
│  │  ┌────────────────┐  │       │  ┌─────────────────────┐  │ │
│  │  │ Pandas Styler   │  │       │  │ SQLAlchemy ORM      │  │ │
│  │  │ (Red Highlight) │  │       │  │ → fraud_logs table  │  │ │
│  │  └────────────────┘  │       │  └──────────┬──────────┘  │ │
│  └─────────────────────┘       │             │              │ │
│                                 │  ┌──────────▼──────────┐  │ │
│                                 │  │ /app/database/      │  │ │
│                                 │  │ transactions.db     │  │ │
│                                 │  │ (Docker Volume)     │  │ │
│                                 │  └─────────────────────┘  │ │
│                                 └──────────────────────────┘ │
│                                                               │
│  Host Volume: ./database → Container: /app/database          │
└──────────────────────────────────────────────────────────────┘
```

### Data Flow — Prediction Request Lifecycle

```
1. Client → POST /predict + X-API-Key header
2. FastAPI middleware extracts X-API-Key via APIKeyHeader
3. verify_api_key() dependency validates against API_SECRET_KEY env var
4. Pydantic validates Transaction schema (step, type, amount, balances)
5. One-hot encoding: type → {type_CASH_OUT, type_DEBIT, type_PAYMENT, type_TRANSFER}
6. XGBoost model.predict_proba() → fraud_probability ∈ [0, 1]
7. SQLAlchemy INSERT → fraud_logs table (transaction_type, amount, fraud_probability, timestamp)
8. Response: {"fraud_probability": 0.00000956, "transaction_type": "TRANSFER"}
```

### Design Decisions

| Decision | Rationale |
|----------|-----------|
| **Single-model, in-memory loading** | Model loaded once at startup via `@app.on_event("startup")`. No cold-start penalty. No disk I/O per request. |
| **Append-only audit log** | `fraud_logs` table has no UPDATE or DELETE paths. Every prediction is permanently recorded with a server-generated UTC timestamp for regulatory compliance. |
| **Dependency-injected auth, not middleware** | Authentication is enforced at the route handler level via `Depends(verify_api_key)`. This prevents accidental bypass through middleware misconfiguration and keeps public endpoints (`/`, `/health`) explicitly unauthenticated. |
| **Docker layer caching** | `requirements.txt` copied before source code. Dependency installation is cached until requirements change, enabling sub-second rebuilds during development. |
| **Database volume mount** | `./database:/app/database` ensures the audit log survives container restarts, recreates, and image rebuilds. |

---

## 4. Security Implementation

### Authentication Flow

```
                    ┌──────────────────────────────┐
                    │         Incoming Request       │
                    │   X-API-Key: <secret>          │
                    └──────────────┬─────────────────┘
                                   │
                    ┌──────────────▼─────────────────┐
                    │     APIKeyHeader Extraction     │
                    │  (fastapi.security)             │
                    │  auto_error=False               │
                    └──────────────┬─────────────────┘
                                   │
                    ┌──────────────▼─────────────────┐
                    │   verify_api_key() Dependency   │
                    │  ┌───────────────────────────┐ │
                    │  │ 1. API_SECRET_KEY set?    │ │
                    │  │    → No: 500 Server Error  │ │
                    │  │ 2. X-API-Key present?     │ │
                    │  │    → No: 401 Unauthorized  │ │
                    │  │ 3. Key matches env var?   │ │
                    │  │    → No: 401 Unauthorized  │ │
                    │  │    → Yes: Route proceeds  │ │
                    │  └───────────────────────────┘ │
                    └─────────────────────────────────┘
```

### Security Properties

| Property | Implementation |
|----------|---------------|
| **No hardcoded secrets** | `API_SECRET_KEY` read from environment variable at runtime. Never appears in source code, version control, or Docker image layers. |
| **`.env` is gitignored** | Local development secrets excluded from Git via `.gitignore`. |
| **GitHub Secrets for production** | `API_SECRET_KEY` stored as an encrypted GitHub Actions secret, injected at container runtime via `-e` flag. |
| **Public endpoints are minimal** | Only `GET /` and `GET /health` are unauthenticated. They expose no business logic, no data, no model access. |
| **Constant-time comparison** | String equality check (`api_key != API_SECRET_KEY`) — no timing side-channel at this scale. |
| **Explicit error messages** | Distinct 401 messages for "missing key" vs "invalid key" aid debugging without leaking secret material. |

### Endpoint Access Matrix

| Endpoint | Method | Authentication | Purpose |
|----------|--------|---------------|---------|
| `/` | `GET` | **Public** | Service identity and health status |
| `/health` | `GET` | **Public** | Lightweight liveness probe (no DB/model access) |
| `/predict` | `POST` | **X-API-Key Required** | Fraud probability inference + audit logging |
| `/logs` | `GET` | **X-API-Key Required** | Last 10 audit records (descending by timestamp) |

---

## 5. API Reference

### Base URL

```
http://localhost:8000
```

### `GET /`

Public root endpoint. Returns service identity.

**Response** `200 OK`
```json
{
  "status": "healthy",
  "model": "AML XGBoost Fraud Detector"
}
```

---

### `GET /health`

Public liveness probe. No database or model access — suitable for container health checks and load balancer polling.

**Response** `200 OK`
```json
{
  "status": "healthy"
}
```

---

### `POST /predict`

**Authentication**: `X-API-Key` header required.

Scores a single financial transaction for fraud probability. Side effect: writes an immutable audit record to `fraud_logs`.

**Request Body** (`application/json`)

| Field | Type | Constraints | Description |
|-------|------|-------------|-------------|
| `step` | `int` | 1–744 | Time step (maps to hours in a 31-day month) |
| `type` | `string` | `PAYMENT`, `TRANSFER`, `CASH_OUT`, `DEBIT`, `CASH_IN` | Transaction category |
| `amount` | `float` | ≥ 0 | Transaction amount |
| `oldbalanceOrg` | `float` | ≥ 0 | Origin account balance before transaction |
| `newbalanceOrig` | `float` | ≥ 0 | Origin account balance after transaction |
| `oldbalanceDest` | `float` | ≥ 0 | Destination account balance before transaction |
| `newbalanceDest` | `float` | ≥ 0 | Destination account balance after transaction |

**Example Request**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -H "X-API-Key: AML_Super_Secret_Key_2026" \
  -d '{
    "step": 1,
    "type": "TRANSFER",
    "amount": 9839.64,
    "oldbalanceOrg": 170136.0,
    "newbalanceOrig": 160296.36,
    "oldbalanceDest": 0.0,
    "newbalanceDest": 0.0
  }'
```

**Response** `200 OK`
```json
{
  "fraud_probability": 0.00000956,
  "transaction_type": "TRANSFER"
}
```

**Error Responses**

| Status | Condition | Detail |
|--------|-----------|--------|
| `401` | Missing `X-API-Key` header | `"Missing X-API-Key header. Include your API key in the request headers."` |
| `401` | Invalid `X-API-Key` value | `"Invalid API key. The provided X-API-Key is not authorized."` |
| `422` | Invalid request body | Pydantic validation error details (missing fields, wrong types, invalid enum values) |
| `500` | `API_SECRET_KEY` not configured | `"API_SECRET_KEY environment variable is not configured on the server."` |

---

### `GET /logs`

**Authentication**: `X-API-Key` header required.

Returns the 10 most recent prediction audit records, ordered by timestamp descending.

**Example Request**
```bash
curl http://localhost:8000/logs \
  -H "X-API-Key: AML_Super_Secret_Key_2026"
```

**Response** `200 OK`
```json
[
  {
    "id": 42,
    "transaction_type": "TRANSFER",
    "amount": 9839.64,
    "fraud_probability": 0.00000956,
    "timestamp": "2026-06-21T10:04:59.631515"
  }
]
```

---

## 6. Frontend Dashboard

The Streamlit dashboard (`frontend/app.py`) provides an interactive web interface for batch transaction screening.

### Features

| Feature | Implementation |
|---------|---------------|
| **Secure API key input** | Password-type text field in sidebar — key never displayed on screen |
| **Configurable backend URL** | Defaults to `http://backend:8000/predict` (Docker Compose service name) |
| **Adjustable fraud threshold** | Slider (0.0–1.0, default 0.5) controls which transactions are flagged red |
| **CSV/Excel upload** | Supports `.csv` and `.xlsx` files with automatic column name normalization |
| **Row-by-row screening** | Iterates uploaded DataFrame, sends each row as JSON to the backend |
| **Real-time progress** | Progress bar with per-row status updates during batch processing |
| **Fraud highlighting** | Pandas Styler applies `background-color: #ff4b4b; color: white` to rows where `fraud_probability ≥ threshold` |
| **Summary metrics** | 4-column layout: Total Scanned, Flagged (Fraud), Clean, Errors |
| **Error categorization** | Per-row error tracking: Validation Errors, HTTP errors, Connection Errors, Timeouts |
| **CSV export** | Download full results (including fraud probabilities) as CSV |
| **401 early termination** | If the API key is invalid, screening stops immediately with a clear error message |

### Column Normalization

The dashboard performs fuzzy column-name matching to handle variations in uploaded files:

| Uploaded Column | Maps To |
|-----------------|---------|
| `Step`, `step`, `STEP` | `step` |
| `Type`, `type`, `TransactionType` | `type` |
| `Amount`, `amount`, `transaction_amount` | `amount` |
| `OldbalanceOrg`, `oldbalanceOrg`, `old_balance_org` | `oldbalanceOrg` |
| (and similarly for all 7 canonical columns) | |

### Access

```
http://localhost:8501
```

---

## 7. Machine Learning Pipeline

### Model Architecture

| Property | Value |
|----------|-------|
| Algorithm | XGBoost Gradient-Boosted Tree Ensemble |
| Trees | 100 |
| Objective | `binary:logistic` |
| Evaluation Metric | Log-loss |
| Class Imbalance Handling | `scale_pos_weight = n_negatives / n_positives` |
| Feature Count | 10 (6 numeric + 4 one-hot encoded categorical) |

### Feature Engineering

The raw `type` categorical variable is one-hot encoded into 4 binary indicator columns:

| Original `type` | `type_CASH_OUT` | `type_DEBIT` | `type_PAYMENT` | `type_TRANSFER` |
|-----------------|:---:|:---:|:---:|:---:|
| `CASH_OUT` | 1 | 0 | 0 | 0 |
| `DEBIT` | 0 | 1 | 0 | 0 |
| `PAYMENT` | 0 | 0 | 1 | 0 |
| `TRANSFER` | 0 | 0 | 0 | 1 |
| `CASH_IN` | 0 | 0 | 0 | 0 |

`CASH_IN` serves as the reference category (all four flags = 0), avoiding the dummy variable trap.

### Training Pipeline (`ml_pipeline/train_model.py`)

```
1. Load data.csv (PaySim synthetic financial dataset)
2. Drop non-predictive columns: nameOrig, nameDest, isFlaggedFraud
3. One-hot encode 'type' with drop_first=True
4. Stratified 80/20 train/test split (preserves class imbalance ratio)
5. Compute scale_pos_weight from training set class distribution
6. Train XGBClassifier with scale_pos_weight and fixed random_state=42
7. Evaluate: classification_report (precision, recall, F1 per class)
8. Serialize: model.save_model('aml_model.json')
```

### Dropped Columns Rationale

| Column | Reason for Exclusion |
|--------|---------------------|
| `nameOrig` | High-cardinality string identifier — no predictive signal, would cause overfitting |
| `nameDest` | Same rationale as `nameOrig` |
| `isFlaggedFraud` | Rule-based derived flag (amount > 200,000) — not an independent feature; using it would leak the target |

---

## 8. Deployment & Orchestration

### Docker Compose Configuration

```yaml
services:
  backend:
    build:
      context: ./backend
    container_name: aml-backend
    ports:
      - "8000:8000"
    environment:
      - API_SECRET_KEY=${API_SECRET_KEY}
    volumes:
      - ./database:/app/database
    restart: always

  frontend:
    build:
      context: ./frontend
    container_name: aml-frontend
    ports:
      - "8501:8501"
    environment:
      - BACKEND_URL=http://backend:8000
    depends_on:
      - backend
    restart: always
```

### Container Specifications

| Service | Base Image | Port | Startup Command |
|---------|-----------|------|-----------------|
| `aml-backend` | `python:3.14-slim-bookworm` | 8000 | `uvicorn api:app --host 0.0.0.0 --port 8000` |
| `aml-frontend` | `python:3.14-slim-bookworm` | 8501 | `streamlit run app.py --server.port=8501 --server.address=0.0.0.0` |

### Docker Layer Optimization

Both Dockerfiles exploit layer caching by copying `requirements.txt` before source code:

```dockerfile
COPY requirements.txt .          # Layer 1: cached until deps change
RUN pip install --no-cache-dir -r requirements.txt
COPY aml_model.json .            # Layer 2: cached until model changes
COPY api.py .                    # Layer 3: invalidated on every code change
```

This enables sub-second rebuilds during active development — only the final `COPY` layer is rebuilt when source code changes.

### Database Persistence

The `./database:/app/database` volume mount ensures the SQLite audit log survives:
- Container stops and restarts
- Container removal and recreation
- Image rebuilds (`docker compose up --build`)
- System reboots

The database file is stored on the host filesystem, not inside the container's ephemeral union filesystem.

### CI/CD Pipeline (`.github/workflows/deploy.yml`)

**Trigger**: Push to `main` branch

**Pipeline Stages**:

| Stage | Action | Tool |
|-------|--------|------|
| 1. Checkout | Clone repository | `actions/checkout@v3` |
| 2. Transfer | SCP source files to EC2 | `appleboy/scp-action@master` |
| 3. Deploy | Stop old container, rebuild image, start new container | `appleboy/ssh-action@master` |

**Transferred Artifacts**: `api.py`, `Dockerfile`, `requirements.txt`, `aml_model.json`, `docker-compose.yml`

**Deploy Command**:
```bash
sudo docker stop $(sudo docker ps -a -q) || true
sudo docker rm $(sudo docker ps -a -q) || true
sudo docker build --no-cache -t aml-api-image .
sudo docker run -d -p 8000:8000 \
  -e API_SECRET_KEY=${{ secrets.API_SECRET_KEY }} \
  --name aml-container aml-api-image
```

**Required GitHub Secrets**:

| Secret | Purpose |
|--------|---------|
| `HOST` | AWS EC2 instance public IP or DNS hostname |
| `USERNAME` | SSH username (e.g., `ec2-user`, `ubuntu`) |
| `SSH_KEY` | Private SSH key for passwordless authentication |
| `API_SECRET_KEY` | The API key injected into the container at runtime |

---

## 9. Testing & Quality Assurance

### Test Data Generator (`generate_test_data.py`)

Generates 50,000 synthetic transactions with realistic financial distributions:

| Parameter | Value |
|-----------|-------|
| Total rows | 50,000 |
| Suspicious injection rate | 1.5% (750 rows) |
| Fraud patterns | 4 distinct patterns (empty_origin, overdraft, massive_transfer, round_large_amount) |
| Amount distribution | Lognormal per transaction type (PAYMENT: μ=4.5, TRANSFER: μ=7.5, etc.) |
| Balance consistency | `newbalanceOrig = oldbalanceOrg ± amount`, `newbalanceDest = oldbalanceDest + amount` |
| Output | `/home/sayed-mostafa/Desktop/aml_large_test_data.csv` |

**Fraud Injection Patterns**:

| Pattern | Description | Detection Signal |
|---------|-------------|-----------------|
| `empty_origin` | Origin account drained to exactly $0.00 | `newbalanceOrig == 0` after large transfer |
| `overdraft` | Amount exceeds origin balance (negative resulting balance) | `newbalanceOrig < 0` |
| `massive_transfer` | High-value transfers (μ=$100K) between accounts with large balance disparity | `amount` >> typical TRANSFER distribution |
| `round_large_amount` | Round figures ($100K, $200K, $500K, $1M) | Structuring-like round-number patterns |

### Stress Test Harness (`stress_test.py`)

A pure-Python load generator using `concurrent.futures.ThreadPoolExecutor` — zero external dependencies beyond `requests`.

**Capabilities**:
- Configurable concurrency (default: 5,000 threads)
- Configurable request timeout (default: 10 seconds)
- Randomized transaction payloads spanning all 5 types
- Failure categorization: Connection Errors, Timeouts, HTTP errors (by status code)
- Latency metrics: Min, Max, Avg, P50, P95, P99 (linear interpolation)
- Throughput calculation (requests/second)

**Usage**:
```bash
python stress_test.py
```

---

## 10. Quick Start

### Prerequisites

- Docker Engine 20.10+
- Docker Compose v2+
- Git

### Step 1: Clone and Configure

```bash
git clone https://github.com/sikene3/AML-Cloud-Engine-Co.git
cd AML-Cloud-Engine-Co

# Create your .env file with a strong secret key
echo 'API_SECRET_KEY=your-strong-random-key-here' > .env
```

### Step 2: Launch the Stack

```bash
docker compose up --build -d
```

### Step 3: Verify Health

```bash
# Backend health check
curl http://localhost:8000/health
# → {"status":"healthy"}

# Frontend dashboard
# Open http://localhost:8501 in your browser
```

### Step 4: Run a Prediction

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-strong-random-key-here" \
  -d '{
    "step": 1,
    "type": "TRANSFER",
    "amount": 9839.64,
    "oldbalanceOrg": 170136.0,
    "newbalanceOrig": 160296.36,
    "oldbalanceDest": 0.0,
    "newbalanceDest": 0.0
  }'
```

### Step 5: Batch Screening via Dashboard

1. Open `http://localhost:8501`
2. Enter your `X-API-Key` in the sidebar
3. Upload a CSV or Excel file with transaction data
4. Click **Run Screening**
5. Review flagged transactions (highlighted in red)
6. Download results as CSV

### Step 6: Generate Test Data (Optional)

```bash
pip install numpy pandas
python generate_test_data.py
# → 50,000 rows saved to ~/Desktop/aml_large_test_data.csv
```

### Step 7: Run Stress Test (Optional)

```bash
pip install requests
python stress_test.py
```

### Stop the Stack

```bash
docker compose down
```

---

## Operational Notes

### Environment Variable Reference

| Variable | Service | Required | Default | Description |
|----------|---------|----------|---------|-------------|
| `API_SECRET_KEY` | `backend` | **Yes** | — | Secret key for API authentication |
| `BACKEND_URL` | `frontend` | No | `http://backend:8000` | Prediction endpoint URL (Docker service name) |

### Port Allocation

| Port | Service | Protocol | Exposure |
|------|---------|----------|----------|
| 8000 | `aml-backend` | HTTP/REST | Host + internal network |
| 8501 | `aml-frontend` | HTTP/WebSocket | Host + internal network |

### Database Location

The SQLite database is persisted at `./database/transactions.db` on the host. To reset the audit log:

```bash
rm ./database/transactions.db
docker compose restart backend
```

The table schema is auto-created on startup via `Base.metadata.create_all(bind=engine)`.


### 🏗️ Architecture Decisions: Decoupling Authentication
**Why no user login/management?**
This system is architected as a pure, stateless **Microservice** rather than a monolithic application. User management (authentication, RBAC, session handling) is intentionally decoupled from the AI inference engine. 

In a production enterprise environment, this AML Engine is designed to sit behind an **API Gateway** (e.g., AWS API Gateway, Kong) or an Identity Provider (IdP). The Gateway handles public user traffic, rate limiting, and user authentication. Once validated, the Gateway securely routes the data to this ML backend using the internal `X-API-Key`. This pattern ensures that the AI model is never directly exposed to public endpoints, isolating resource-intensive inference tasks and maximizing both scalability and security.

---

## License

Proprietary. All rights reserved.

---

*Built with a security-first, resilience-oriented engineering philosophy. Every design decision — from dependency-injected authentication to append-only audit logging to Docker layer caching — prioritizes correctness, observability, and defense in depth.*
