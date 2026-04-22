```mermaid
graph TD
    A[CSV Data / Kafka] --> B[DataLoader]
    B --> C[FeatureEngineer]
    C --> D[FraudDetectionEnsemble]
    D --> E{Prediction}
    E --> F[API /predict]
    E --> G[Backtest CLI]
    D --> H[ModelMonitor]
    H --> I[Drift Alerts]
```

## System Flow

1. **Data Ingestion**: Transaction data loaded from CSV or Kafka
2. **Feature Engineering**: Extract temporal features, scale numerical values
3. **Ensemble Prediction**: 4 models (RF, XGB, NN, AE) + meta-model
4. **API Serving**: FastAPI endpoint for real-time predictions
5. **Monitoring**: Drift detection and alerting