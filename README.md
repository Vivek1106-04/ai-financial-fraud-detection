# Financial Fraud Detection System

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-337AB7?style=for-the-badge&logo=xgboost&logoColor=white)
![Apache Kafka](https://img.shields.io/badge/Kafka-231F20?style=for-the-badge&logo=apachekafka&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

</div>

## Overview

Enterprise-grade real-time fraud detection system using a 4-model ensemble approach (Random Forest, XGBoost, Neural Network, Autoencoder) with a logistic regression meta-model. The system processes financial transactions via REST API and Kafka streaming, achieving **97.98% ROC AUC** on validation data.

## Architecture

### High-Level System Design

```mermaid
flowchart TB
    subgraph Clients["Clients"]
        A["Mobile App"]
        B["Web App"]
        C["Backend Services"]
    end

    subgraph Gateway["API Gateway"]
        D["FastAPI Load Balancer"]
        E["JWT Authentication"]
        F["Rate Limiting"]
    end

    subgraph Core["Core Services"]
        G["Transaction API"]
        H["Ensemble Predictor"]
        I["Feature Engineering"]
    end

    subgraph ML["ML Pipeline"]
        J["Random Forest"]
        K["XGBoost"]
        L["Neural Network"]
        M["Autoencoder"]
        N["Meta-Model (Logistic Regression)"]
    end

    subgraph Data["Data Layer"]
        O["Kafka Producer"]
        P["Historical Store"]
        Q["Feature Store"]
    end

    A --> D
    B --> D
    C --> D
    D --> E
    E --> F
    F --> G
    G --> I
    I --> H
    H --> J
    H --> K
    H --> L
    H --> M
    J --> N
    K --> N
    L --> N
    M --> N
    G --> O
    O --> P
    P --> Q

    style D fill:#1e3a5f,color:#fff
    style H fill:#2563eb,color:#fff
    style N fill:#059669,color:#fff
```

### Prediction Flow

```mermaid
sequenceDiagram
    participant Client
    participant API as FastAPI
    participant Auth as JWT Auth
    participant FE as FeatureEngineering
    participant Ensemble as Ensemble Model
    participant Meta as Meta Model
    participant DB as Model Store

    Client->>API: POST /api/v1/predict
    API->>Auth: Validate JWT
    Auth-->>API: Token valid

    API->>FE: Transform features
    FE->>FE: Scale + Encode
    FE-->>API: Feature vector

    API->>Ensemble: Get base predictions
    Ensemble->>DB: Load models
    DB-->>Ensemble: RF, XGB, NN, AE

    par Base Models
        Ensemble->>Ensemble: RandomForest.predict()
        Ensemble->>Ensemble: XGBoost.predict()
        Ensemble->>Ensemble: NeuralNet.predict()
        Ensemble->>Ensemble: Autoencoder.anomaly_score()
    end

    Ensemble->>Meta: Combine [rf_prob, xgb_prob, nn_prob, ae_score]
    Meta->>Meta: LogisticRegression.predict()

    Meta-->>API: {fraud_probability, is_fraud, risk_level}
    API-->>Client: 200 OK + PredictionResponse
```

### Data Pipeline

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion"]
        A["Transaction Events"]
        B["Kafka Topic: transactions"]
    end

    subgraph Processing["Processing"]
        C["Kafka Consumer"]
        D["Feature Engineer"]
        E["Model Inference"]
    end

    subgraph Storage["Storage"]
        F["Feature Store"]
        G["Model Registry"]
        H["Prediction Logs"]
    end

    A -->|publish| B
    B -->|consume| C
    C -->|transform| D
    D -->|features| E
    D -->|cache| F
    E -->|load| G
    E -->|log| H
```

## Quick Start

### Prerequisites

| Requirement | Version | Notes |
|-------------|---------|-------|
| Python | 3.11+ | Required for TensorFlow 2.21+ |
| Docker | Latest | For containerized deployment |
| Kafka | 7.5.0 | Via Docker Compose |

### Option 1: Docker Compose (Recommended)

```bash
# Clone repository
git clone https://github.com/Vivek1106-04/ai-financial-fraud-detection.git
cd ai-financial-fraud-detection

# Start stack (Kafka + Zookeeper + API)
docker compose -f config/docker-compose.yml up -d

# Wait for services, then seed historical data
docker compose exec -T api python seed_kafka.py --n-samples 50000

# Train model
docker compose exec -T api python train_model.py --source csv

# Get JWT token
TOKEN=$(curl -s -X POST http://localhost:8000/api/v1/auth/token \
  -H "Content-Type: application/x-www-form-urlencoded" \
  -d "username=admin&password=admin_password" | jq -r '.access_token')

# Test prediction
curl -X POST http://localhost:8000/api/v1/predict \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_id": "TXN-001",
    "amount": 150.00,
    "merchant_id": "MERCH-456",
    "customer_id": "CUST-789",
    "timestamp": "2026-04-22T14:30:00Z",
    "payment_method": "credit_card"
  }'
```

### Option 2: Local Development

```bash
# Create virtual environment
python3.11 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r config/requirements.txt

# Install Kafka (macOS)
brew install kafka
brew services start kafka

# Seed historical data
KAFKA_BOOTSTRAP_SERVERS=localhost:9092 python seed_kafka.py --n-samples 50000

# Train model
python train_model.py --source csv

# Start API
SECRET_KEY=$(openssl rand -hex 32) \
KAFKA_BOOTSTRAP_SERVERS=localhost:9092 \
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

## API Reference

### Authentication

```
POST /api/v1/auth/token
Content-Type: application/x-www-form-urlencoded

username=admin&password=admin_password
```

**Response:**
```json
{
  "access_token": "eyJhbGciOiJIUzI1NiIs...",
  "token_type": "bearer"
}
```

### Prediction Endpoint

```
POST /api/v1/predict
Authorization: Bearer <JWT_TOKEN>
Content-Type: application/json

{
  "transaction_id": "TXN-2026-001",
  "amount": 15000.00,
  "merchant_id": "MERCH-456",
  "customer_id": "CUST-789",
  "timestamp": "2026-04-22T14:30:00Z",
  "payment_method": "credit_card"
}
```

**Response:**
```json
{
  "transaction_id": "TXN-2026-001",
  "fraud_probability": 0.87,
  "is_fraud": true,
  "risk_level": "high",
  "explanation": null,
  "processing_time_ms": 12.4
}
```

### Health Check

```
GET /api/v1/health
```

**Response:**
```json
{
  "status": "ok",
  "version": "1.0.0",
  "model_loaded": true,
  "timestamp": "2026-04-22T14:30:00Z"
}
```

## Model Architecture

### Ensemble Design

The ensemble combines four fundamentally different algorithms:

| Model | Type | Purpose |
|------|------|---------|
| **Random Forest** | Bagging | Captures non-linear feature interactions |
| **XGBoost** | Boosting | Sequential error correction |
| **Neural Network** | Deep Learning | Complex pattern recognition |
| **Autoencoder** | Anomaly Detection | Unsupervised outlier detection |
| **Meta-Model** | Logistic Regression | Weighted combination |

### Training Configuration

```python
# Feature engineering
- Temporal windows: 1, 3, 7, 14, 30 days (optional)
- Aggregations: mean, std, min, max, sum, count
- Numerical scaling: StandardScaler
- Categorical encoding: OneHotEncoder (optional)

# Model hyperparameters
RANDOM_FOREST = {
    'n_estimators': 100,
    'max_depth': 10,
    'min_samples_split': 5,
    'class_weight': 'balanced'
}

XGBOOST = {
    'n_estimators': 100,
    'max_depth': 6,
    'learning_rate': 0.1,
    'scale_pos_weight': 10
}

NEURAL_NETWORK = {
    'layers': [64, 32, 16],
    'activation': 'relu',
    'dropout': 0.3,
    'epochs': 50
}

AUTOENCODER = {
    'encoder_layers': [32, 16],
    'latent_dim': 8,
    'learning_rate': 0.001
}
```

## Performance

| Metric | Value | Conditions |
|--------|-------|------------|
| **ROC AUC** | 0.9798 | Ensemble vs individual models |
| **F1-Score** | 0.2467 | Fraud class (minority) |
| **Latency** | ~215ms | Single prediction (cold start) |
| **Throughput** | ~800 req/s | 4 uvicorn workers |

## Project Structure

```
ai-financial-fraud-detection/
├── config/
│   ├── docker-compose.yml      # Full stack (Kafka + API)
│   ├── requirements.txt       # Production dependencies
│   └── requirements-dev.txt
├── docker/
│   └── Dockerfile           # Python 3.11 production image
├── k8s/
│   ├── deployment.yaml     # K8s deployment
│   └── service.yaml
├── seed_kafka.py           # Generate & publish historical data
├── train_model.py          # Train ensemble from CSV/Kafka/Generate
├── src/
│   ├── api/
│   │   └── main.py        # FastAPI application
│   ├── config/
│   │   ├── api_config.py
│   │   └── model_config.py
│   ├── data/
│   │   ├── data_loader.py
│   │   ├── feature_engineering.py
│   │   └── streaming/
│   │       └── kafka_consumer.py
│   ├── models/
│   │   └── ensemble_model.py  # 4-model ensemble + meta
│   ├── monitoring/
│   │   └── model_monitoring.py
│   └── utils/
│       └── logger.py
├── tests/
│   ├── unit/
│   ├── integration/
│   └── performance/
├── models/                 # Trained model artifacts
│   ├── ensemble/         # Ensemble model files
│   └── feature_engineering/
└── data/
    └── processed/        # CSV transaction storage
```

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `SECRET_KEY` | JWT signing key | Required |
| `KAFKA_BOOTSTRAP_SERVERS` | Kafka brokers | `localhost:9092` |
| `MODEL_PATH` | Model directory | `models/ensemble` |
| `LOG_LEVEL` | Logging level | `INFO` |
| `API_PORT` | API port | `8000` |

## Troubleshooting

### Common Issues

**1. Kafka connection refused**
```bash
# Check Kafka is running
docker compose ps
# Restart Kafka
docker compose restart kafka
```

**2. Model not loaded**
```bash
# Verify model exists
ls -la models/ensemble/
# Retrain if needed
python train_model.py --source csv
```

**3. Container crashes on startup**
```bash
# Check logs
docker compose logs api
# Verify LOG_LEVEL is uppercase
```

## License

MIT License - See LICENSE file for details

## Authors

- Gangavarapu Vivek

## References

- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [TensorFlow Keras](https://keras.io/)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [Kafka Python](https://kafka-python.readthedocs.io/)
- [SHAP Explainability](https://shap.readthedocs.io/)
- [GitHub Repository](https://github.com/Vivek1106-04/ai-financial-fraud-detection)