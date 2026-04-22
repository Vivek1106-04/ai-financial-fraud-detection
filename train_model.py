#!/usr/bin/env python3
"""
Fraud Detection Model Training

Trains the ensemble model on transaction data from various sources:
- CSV file (default)
- Kafka topic
- Database

Usage:
    python train_model.py                    # Train from CSV (default)
    python train_model.py --source kafka     # Train from Kafka
    python train_model.py --source csv --path data/processed/transactions.csv
"""

import os
import sys
import pickle
import logging
import argparse

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

from src.data.feature_engineering import FeatureEngineer
from src.models.ensemble_model import FraudDetectionEnsemble
from src.data.data_loader import DataLoader
from src.data.streaming.kafka_consumer import TransactionConsumer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def generate_data(n_samples: int = 50000, fraud_ratio: float = 0.02, random_state: int = 42) -> pd.DataFrame:
    """Generate realistic transaction data for training."""
    np.random.seed(random_state)
    
    # Generate timestamps (spread over 90 days)
    base_date = pd.Timestamp('2024-01-01')
    timestamps = [base_date + pd.Timedelta(hours=np.random.randint(0, 90*24)) for _ in range(n_samples)]
    timestamps = sorted(timestamps)
    
    # Generate amounts (log-normal distribution)
    amounts = np.random.lognormal(mean=4.5, sigma=1.2, size=n_samples)
    amounts = np.clip(amounts, 1.0, 50000.0)
    
    # Categories with different fraud rates
    categories = ['grocery', 'electronics', 'restaurant', 'gas_station', 'online_shopping',
                 'travel', 'entertainment', 'healthcare', 'utility', 'retail']
    category = np.random.choice(categories, n_samples)
    
    # Generate fraud labels based on multiple factors
    labels = []
    for i in range(n_samples):
        amount = amounts[i]
        cat = category[i]
        
        # Higher fraud rates for certain categories and amounts
        fraud_rate = 0.02  # base rate
        if cat in ['electronics', 'online_shopping']:
            fraud_rate = 0.04
        if amount > 5000:
            fraud_rate *= 3
        elif amount > 2000:
            fraud_rate *= 2
        
        is_fraud = np.random.random() < fraud_rate
        labels.append(int(is_fraud))
    
    merchants = [f"MERCH-{np.random.randint(100, 500)}" for _ in range(n_samples)]
    customers = [f"CUST-{np.random.randint(1000, 5000)}" for _ in range(n_samples)]
    payment_methods = np.random.choice(['credit_card', 'debit_card', 'bank_transfer'], 
                                       size=n_samples, p=[0.5, 0.4, 0.1])
    
    data = pd.DataFrame({
        'transaction_id': [f"TXN-{i:08d}" for i in range(n_samples)],
        'timestamp': timestamps,
        'customer_id': customers,
        'merchant_id': merchants,
        'amount': amounts,
        'category': category,
        'payment_method': payment_methods,
        'is_fraud': labels
    })
    
    logger.info(f"Generated {n_samples} transactions ({sum(labels)} fraudulent, {sum(labels)/n_samples*100:.1f}%)")
    return data


def load_from_kafka(bootstrap_servers: str, topic: str = "transactions", n_samples: int = 50000) -> pd.DataFrame:
    """Load transaction data from Kafka."""
    print(f"Loading from Kafka topic '{topic}'...")
    
    consumer = TransactionConsumer(
        topic=topic,
        bootstrap_servers=bootstrap_servers,
        consumer_group='fraud-training-group'
    )
    
    try:
        consumer.connect()
        transactions = consumer.consume_batch(max_records=n_samples, timeout_ms=30000)
        
        if n_samples and len(transactions) > n_samples:
            transactions = transactions[:n_samples]
        
        df = pd.DataFrame(transactions)
        print(f"Loaded {len(df)} transactions from Kafka")
        return df
        
    except Exception as e:
        print(f"Error loading from Kafka: {e}")
        raise


def main():
    parser = argparse.ArgumentParser(description="Train fraud detection model")
    parser.add_argument("--source", choices=['csv', 'kafka', 'generate'], default='generate',
                      help="Data source (default: generate synthetic data)")
    parser.add_argument("--path", default="data/processed/transactions.csv",
                      help="Path to CSV file (for csv source)")
    parser.add_argument("--kafka-servers", default="localhost:9092",
                      help="Kafka bootstrap servers (for kafka source)")
    parser.add_argument("--kafka-topic", default="transactions",
                      help="Kafka topic (for kafka source)")
    parser.add_argument("--n-samples", type=int, default=50000,
                      help="Number of samples for training (for generate source)")
    parser.add_argument("--feature-windows", nargs='*', default=[],
                      help="Time window sizes for feature engineering (e.g., 1 3 7 14 30)")
    parser.add_argument("--aggregations", nargs='*', default=[],
                      help="Aggregation functions (e.g., mean std min max sum count)")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("FRAUD DETECTION MODEL TRAINING")
    print("=" * 60)

    os.makedirs("models/ensemble", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    # Load data based on source
    if args.source == 'generate':
        print(f"\n[1/5] Generating {args.n_samples} transaction data...")
        data = generate_data(n_samples=args.n_samples, random_state=42)
    elif args.source == 'csv':
        print(f"\n[1/5] Loading from CSV: {args.path}")
        data = pd.read_csv(args.path)
    elif args.source == 'kafka':
        print(f"\n[1/5] Loading from Kafka: {args.kafka_topic}")
        data = load_from_kafka(args.kafka_servers, args.kafka_topic, args.n_samples)
    
    # Save raw data
    data.to_csv("data/processed/transactions.csv", index=False)
    print(f"  -> Saved to data/processed/transactions.csv ({len(data)} transactions)")

    # Feature engineering config
    time_windows = [int(w) for w in args.feature_windows] if args.feature_windows else []
    aggs = args.aggregations if args.aggregations else []
    
    print(f"\n[2/5] Applying feature engineering...")
    print(f"  -> Time windows: {time_windows if time_windows else 'none'}")
    print(f"  -> Aggregations: {aggs if aggs else 'none'}")
    
    feature_engineer = FeatureEngineer(
        time_window_sizes=time_windows,
        aggregation_functions=aggs,
        categorical_encoding=None,  # Disable one-hot encoding for simplicity
        numerical_scaling='standard',
        feature_selection_threshold=0,
        random_state=42
    )

    # Prepare features - only numerical columns
    exclude_cols = ['transaction_id', 'timestamp', 'is_fraud', 'category', 'merchant_id', 'customer_id', 'location']
    feature_cols = [c for c in data.columns if c not in exclude_cols and data[c].dtype in ['int64', 'float64', 'int32', 'float32']]
    print(f"  -> Feature columns: {feature_cols}")
    X = data[feature_cols]
    y = data['is_fraud']

    split_idx = int(len(X) * 0.8)
    X_train, X_val = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_val = y.iloc[:split_idx], y.iloc[split_idx:]
    
    print(f"  -> Training samples: {len(X_train)}, Validation samples: {len(X_val)}")

    X_train_fe = feature_engineer.fit_transform(
        X_train, y_train,
        numerical_columns=['amount'] if 'amount' in X_train.columns else [],
        categorical_columns=[c for c in X_train.columns if X_train[c].dtype == 'object'],
        datetime_column='timestamp' if 'timestamp' in X_train.columns else None,
        customer_id_column='customer_id' if 'customer_id' in X_train.columns else None,
        merchant_id_column='merchant_id' if 'merchant_id' in X_train.columns else None
    )

    X_val_fe = feature_engineer.transform(X_val)
    print(f"  -> Features: {X_train_fe.shape[1]} per sample")

    print("\n[3/5] Saving feature engineering pipeline...")
    feature_engineer.save("models/feature_engineering")
    print(f"  -> Saved to models/feature_engineering/")

    print("\n[4/5] Training ensemble model...")
    ensemble = FraudDetectionEnsemble(
        models_dir="models/ensemble",
        random_state=42,
        use_calibration=False
    )

    metrics = ensemble.fit(
        X_train_fe, y_train,
        X_val_fe, y_val,
        fit_autoencoder_on_negatives_only=True
    )
    print(f"  -> Training metrics: ROC AUC = {metrics.get('roc_auc', 'N/A'):.4f}")

    print("\n[5/5] Saving ensemble model...")
    ensemble.save("models/ensemble")
    print(f"  -> Saved to models/ensemble/")

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"\nModel artifacts saved to: models/ensemble/")
    print("\nTo run the API:")
    print("  SECRET_KEY='change-me-generate-a-random-secret-key-here' ./venv/bin/uvicorn src.api.main:app --host 0.0.0.0 --port 8000")
    print("\nTo publish transactions to Kafka:")
    print("  python seed_kafka.py --n-samples 50000")


if __name__ == "__main__":
    main()