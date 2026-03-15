# Midas Extended

> JPMorgan Chase Forage Spring Boot project extended into a production-grade ML and Data Engineering platform.

[![Phase 1](https://img.shields.io/badge/Phase%201-Code%20Cleanup-brightgreen)](https://github.com/ahwan-0/midas-extended)
[![Phase 2](https://img.shields.io/badge/Phase%202-Data%20Engineering-brightgreen)](https://github.com/ahwan-0/midas-extended)
[![Phase 3](https://img.shields.io/badge/Phase%203-Fraud%20Detection%20ML-brightgreen)](https://github.com/ahwan-0/midas-extended)
[![Phase 4](https://img.shields.io/badge/Phase%204-MLOps-brightgreen)](https://github.com/ahwan-0/midas-extended)
[![Java](https://img.shields.io/badge/Java-17-orange)](https://openjdk.org/projects/jdk/17/)
[![Spring Boot](https://img.shields.io/badge/Spring%20Boot-3.2.5-brightgreen)](https://spring.io/projects/spring-boot)
[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://www.python.org/)

---

## Live Dashboards

| Dashboard | Description |
|---|---|
| [Midas Base](https://github.com/ahwan-0/midas) | Original Forage implementation |
| [Midas Extended](https://github.com/ahwan-0/midas-extended) | Full ML platform dashboard |

---

## Architecture

```
Python Generator
      │
      ▼
Apache Kafka (trader-updates topic)
      │
      ▼
Spring Boot Consumer (@KafkaListener)
      │
      ├── Validation (balance check)
      │
      ├── IncentiveService (external API)
      │
      ├── FraudClient ──► FastAPI :8090 ──► XGBoost + Isolation Forest
      │
      └── PostgreSQL (Flyway migrations, JPA)
            │
            ├── Apache Superset (live dashboard :8088)
            │
            ├── ETL Pipeline (feature engineering)
            │
            └── Dash Dashboard (deployed on Render)
```

---

## Stack

| Layer | Technology |
|---|---|
| Backend | Spring Boot 3.2.5, Java 17, Apache Kafka 3.1.4 |
| Database | PostgreSQL 15, Flyway 9.22.3, JPA/Hibernate |
| ML | XGBoost, Isolation Forest, scikit-learn, SHAP |
| Serving | FastAPI, Uvicorn, Prometheus metrics |
| Dashboards | Apache Superset, Plotly Dash |
| Infrastructure | Docker Compose, Render |
| Languages | Java, Python 3.11 |

---

## Workflow

### Phase 1 — Code Cleanup
Hardened the original Forage codebase for production readiness.

- `float` to `BigDecimal` on all monetary fields
- `@Transactional` on `DatabaseConduit.process()`
- SLF4J structured logging across all components
- `GlobalExceptionHandler` with `@RestControllerAdvice`
- `LocalDateTime` timestamp on `TransactionRecord`
- All TaskOneTests and TaskFiveTests passing

### Phase 2 — Data Engineering
Built a complete data engineering foundation on top of the Spring Boot core.

- PostgreSQL 15 with Flyway migrations replacing H2
- Docker Compose orchestration (Kafka, Zookeeper, PostgreSQL, Superset)
- Python ETL pipeline computing `avg_amount_7d`, `tx_velocity_1h`, `recipient_diversity_30d`
- EDA Jupyter notebook
- Apache Superset dashboard connected to PostgreSQL
- Synthetic data generator producing 5000 transactions via Kafka

### Phase 3 — Fraud Detection ML
End-to-end fraud detection pipeline integrated into the transaction flow.

- Feature engineering: 9 fraud signals including amount z-score, velocity, hour patterns
- XGBoost classifier — ROC-AUC: 1.0 (supervised, heuristic labels)
- Isolation Forest — ROC-AUC: 0.843 (unsupervised anomaly detection)
- FastAPI inference microservice on port 8090
- Spring Boot `FraudClient` calls fraud API on every transaction
- 4838 transactions scored in real time

### Phase 4 — MLOps
Production ML lifecycle tooling.

- PSI drift monitoring — velocity features flagged for retraining, amount features stable
- Model registry with version tracking and performance metadata
- Prometheus metrics endpoint (`/metrics`) — request count, fraud rate, latency histograms
- SHAP model card — feature importance and beeswarm explainability plots

---

## Project Structure

```
midas-extended/
├── src/main/java/com/jpmc/midascore/
│   ├── component/
│   │   ├── DatabaseConduit.java      # Kafka → validation → fraud check → persist
│   │   ├── FraudClient.java          # Calls FastAPI fraud detection service
│   │   ├── IncentiveService.java     # External incentive API integration
│   │   └── TransactionListener.java  # @KafkaListener entry point
│   ├── entity/                       # UserRecord, TransactionRecord
│   ├── foundation/                   # Transaction, Balance, Incentive DTOs
│   └── repository/                   # JPA repositories
├── src/main/resources/
│   ├── application.yml               # PostgreSQL, Kafka, Flyway config
│   └── db/migration/V1__init.sql     # Flyway schema
├── etl/
│   ├── generate_data.py              # Synthetic data generator with fraud heuristics
│   ├── pipeline.py                   # ETL feature computation
│   └── feature_engineering.py       # ML feature preparation
├── ml/
│   ├── train.py                      # XGBoost + Isolation Forest training
│   ├── serve.py                      # FastAPI inference service
│   ├── drift_monitor.py              # PSI drift detection
│   ├── model_registry.py             # Model versioning and metadata
│   └── models/                       # Serialized models + registry.json
├── notebooks/
│   ├── eda.ipynb                     # Exploratory data analysis
│   └── model_card.ipynb              # SHAP explainability report
├── dashboard/
│   ├── app.py                        # Plotly Dash dashboard
│   ├── users.csv                     # PostgreSQL export
│   └── transactions.csv              # PostgreSQL export
└── docker-compose.yml                # Kafka, PostgreSQL, Superset
```

---

## Running Locally

### Prerequisites
- Java 17
- Python 3.11
- Docker Desktop

### Start Infrastructure
```bash
docker compose up -d --force-recreate zookeeper kafka
docker compose up -d postgres superset
```

### Start Spring Boot
```bash
$env:JAVA_TOOL_OPTIONS="-Duser.timezone=Asia/Kolkata"
.\mvnw.cmd spring-boot:run
```

### Generate Data
```bash
python etl/generate_data.py
```

### Start Fraud Detection API
```bash
python ml/serve.py
```

### Run Feature Engineering
```bash
python etl/feature_engineering.py
```

### Train Models
```bash
python ml/train.py
```

### Run Drift Monitor
```bash
python ml/drift_monitor.py
```

---

## ML Results

| Model | ROC-AUC | Precision | Recall |
|---|---|---|---|
| XGBoost | 1.0000 | 1.0000 | 1.0000 |
| Isolation Forest | 0.8430 | 0.6900 | 0.7200 |

**Note:** XGBoost achieves perfect metrics because fraud labels were generated from the same heuristics used as features — a known limitation of bootstrapped label generation. Isolation Forest's 0.843 ROC-AUC is the more meaningful result, as it discovers anomalies without any label supervision.

**Top fraud signals (XGBoost feature importance):**
- `is_large_amount` — 84.7%
- `is_round_number` — 14.8%
- `tx_velocity` — 0.4%

---

## PSI Drift Report

| Feature | PSI | Status |
|---|---|---|
| amount | 0.0131 | Stable |
| hour_of_day | 0.0 | Stable |
| is_odd_hour | 0.0 | Stable |
| is_round_number | 0.0004 | Stable |
| tx_velocity | 17.05 | Retrain |
| is_high_velocity | 0.3049 | Retrain |

Velocity features drift because they are cumulative counters — production fix would be rolling time windows (hourly/daily reset).

---

## Related

- [Midas Base](https://github.com/ahwan-0/midas) — Original JPMorgan Forage implementation
- [JPMorgan Chase Forage Program](https://www.theforage.com/simulations/jpmorgan/software-engineering-virtual-experience)
