from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.fraud_features import create_features, model_features

app = FastAPI(title='Fraud Detection Scoring API')
MODEL_PATH = PROJECT_ROOT / 'models' / 'fraud_model.joblib'
artifact = joblib.load(MODEL_PATH)
model = artifact['model']

class Transaction(BaseModel):
    transaction_time: str
    amount: float
    account_age_days: int
    device_age_days: int
    distance_from_home_km: float
    transactions_last_10min: int
    customer_avg_amount: float
    previous_fraud_count: int

@app.post('/score')
def score_fraud(tx: Transaction):
    df = pd.DataFrame([tx.model_dump()])
    df = create_features(df)
    probability = float(model.predict_proba(df[model_features()])[:, 1][0])
    if probability >= 0.80:
        decision = 'BLOCK'
    elif probability >= 0.45:
        decision = 'MANUAL_REVIEW'
    else:
        decision = 'APPROVE'
    return {'fraud_probability': probability, 'decision': decision}
