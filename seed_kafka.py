#!/usr/bin/env python3
"""
Seed Historical Transaction Data into Kafka

This script generates historical transaction data and publishes it to Kafka
for the fraud detection system to consume for training.
"""

import os
import sys
import json
import random
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from kafka import KafkaProducer
from kafka.errors import KafkaError

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data.data_loader import DataLoader


def generate_realistic_transactions(n_samples: int = 50000, fraud_ratio: float = 0.02, random_state: int = 42) -> pd.DataFrame:
    """
    Generate realistic transaction data for training.
    
    Creates transactions with realistic patterns:
    - Amounts following log-normal distribution
    - Various merchant categories
    - Time-based patterns (more activity during business hours)
    - Geographic distribution
    """
    np.random.seed(random_state)
    random.seed(random_state)
    
    # Date range for historical data (last 90 days)
    end_date = datetime.now()
    start_date = end_date - timedelta(days=90)
    
    # Generate timestamps with realistic distribution
    hour_probs = [0.02, 0.01, 0.01, 0.01, 0.01, 0.02,
                  0.05, 0.10, 0.15, 0.08, 0.06, 0.05,
                  0.06, 0.05, 0.05, 0.06, 0.05, 0.05,
                  0.05, 0.05, 0.04, 0.03, 0.02, 0.02]
    hour_probs = np.array(hour_probs) / sum(hour_probs)

    timestamps = []
    for _ in range(n_samples):
        # More transactions during business hours
        hour_weight = int(np.random.choice(range(24), p=hour_probs))
        days_offset = random.uniform(0, 90)
        ts = start_date + timedelta(days=days_offset, hours=hour_weight)
        timestamps.append(ts.isoformat())
    
    timestamps = sorted(timestamps)
    
    # Generate amounts (log-normal distribution for realism)
    amounts = np.random.lognormal(mean=4.5, sigma=1.2, size=n_samples)
    amounts = np.clip(amounts, 1.0, 50000.0)
    
    # Merchant categories with fraud rates
    categories = [
        ('grocery', 0.005),
        ('electronics', 0.03),
        ('restaurant', 0.01),
        ('gas_station', 0.015),
        ('online_shopping', 0.04),
        ('travel', 0.02),
        ('entertainment', 0.015),
        ('healthcare', 0.005),
        ('utility', 0.001),
        ('retail', 0.02),
    ]
    cat_names = [c[0] for c in categories]
    cat_fraud_rates = [c[1] for c in categories]
    
    merchant_ids = [f"MERCH-{random.randint(100, 999)}" for _ in range(n_samples)]
    customer_ids = [f"CUST-{random.randint(1000, 9999)}" for _ in range(n_samples)]
    payment_methods = random.choices(['credit_card', 'debit_card', 'bank_transfer'], weights=[50, 40, 10], k=n_samples)
    
    # Assign categories
    category_assignments = random.choices(cat_names, k=n_samples)
    
    # Generate labels based on amount and category fraud rates
    labels = []
    for i in range(n_samples):
        amount = amounts[i]
        category = category_assignments[i]
        cat_rate = dict(zip(cat_names, cat_fraud_rates))[category]
        
        # Higher fraud probability for high amounts
        if amount > 5000:
            fraud_prob = cat_rate * 3
        elif amount > 2000:
            fraud_prob = cat_rate * 2
        elif amount > 1000:
            fraud_prob = cat_rate * 1.5
        else:
            fraud_prob = cat_rate
        
        is_fraud = np.random.random() < fraud_prob
        labels.append(int(is_fraud))
    
    transaction_ids = [f"TXN-{i:08d}" for i in range(n_samples)]
    
    data = pd.DataFrame({
        'transaction_id': transaction_ids,
        'timestamp': timestamps,
        'customer_id': customer_ids,
        'merchant_id': merchant_ids,
        'amount': amounts,
        'category': category_assignments,
        'payment_method': payment_methods,
        'is_fraud': labels
    })
    
    print(f"Generated {n_samples} transactions ({sum(labels)} fraudulent, {sum(labels)/n_samples*100:.1f}%)")
    return data


def seed_kafka(
    bootstrap_servers: str = "localhost:9092",
    topic: str = "transactions",
    n_samples: int = 50000
):
    """
    Seed Kafka with historical transaction data.
    """
    print(f"Connecting to Kafka at {bootstrap_servers}...")
    
    try:
        producer = KafkaProducer(
            bootstrap_servers=bootstrap_servers,
            value_serializer=lambda v: json.dumps(v).encode('utf-8'),
            key_serializer=lambda k: k.encode('utf-8') if k else None,
            acks='all',
            retries=3
        )
    except KafkaError as e:
        print(f"Failed to connect to Kafka: {e}")
        return False
    
    print(f"Generating {n_samples} historical transactions...")
    data = generate_realistic_transactions(n_samples=n_samples)
    
    # Send transactions to Kafka
    print(f"Publishing to Kafka topic '{topic}'...")
    
    for idx, row in data.iterrows():
        transaction = {
            'transaction_id': row['transaction_id'],
            'timestamp': row['timestamp'],
            'customer_id': row['customer_id'],
            'merchant_id': row['merchant_id'],
            'amount': float(row['amount']),
            'category': row['category'],
            'payment_method': row['payment_method'],
            'is_fraud': int(row['is_fraud'])
        }
        
        try:
            future = producer.send(
                topic,
                key=row['transaction_id'],
                value=transaction
            )
            # Wait for each message to be sent
            future.get(timeout=10)
            
            if (idx + 1) % 5000 == 0:
                print(f"  Published {idx + 1}/{n_samples} transactions...")
                
        except KafkaError as e:
            print(f"Failed to send transaction {row['transaction_id']}: {e}")
    
    # Flush and close
    producer.flush()
    producer.close()
    
    print(f"Successfully published {n_samples} transactions to Kafka!")
    
    # Also save to CSV for training
    csv_path = "data/processed/transactions.csv"
    os.makedirs(os.path.dirname(csv_path) if os.path.dirname(csv_path) else "data/processed", exist_ok=True)
    data.to_csv(csv_path, index=False)
    print(f"Saved data to {csv_path}")
    
    return True


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Seed Kafka with historical transaction data")
    parser.add_argument("--bootstrap-servers", default="localhost:9092", help="Kafka bootstrap servers")
    parser.add_argument("--topic", default="transactions", help="Kafka topic")
    parser.add_argument("--n-samples", type=int, default=50000, help="Number of transactions to generate")
    
    args = parser.parse_args()
    
    success = seed_kafka(
        bootstrap_servers=args.bootstrap_servers,
        topic=args.topic,
        n_samples=args.n_samples
    )
    
    sys.exit(0 if success else 1)