from pathlib import Path
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)
N = 120_000
PROJECT_ROOT = Path(__file__).resolve().parents[1]
out = PROJECT_ROOT / 'data'
out.mkdir(exist_ok=True)

customers = np.random.randint(10000, 25000, N)
base_date = datetime(2026, 1, 1)
times = [base_date + timedelta(minutes=int(x)) for x in np.random.randint(0, 60*24*90, N)]
amount = np.random.lognormal(mean=4.4, sigma=1.0, size=N).round(2)
account_age = np.random.randint(1, 3000, N)
device_age = np.random.randint(1, 1200, N)
distance = np.random.exponential(scale=80, size=N).round(2)
velocity = np.random.poisson(lam=1.2, size=N)
avg_amount = np.random.lognormal(mean=4.2, sigma=0.6, size=N).round(2)
prev_fraud = np.random.poisson(lam=0.05, size=N)

# Fraude sintética: combinamos sinais de risco e ruído.
hour = pd.Series(times).dt.hour.values
risk_score = (
    (amount / (avg_amount + 1) > 4).astype(int) * 0.25 +
    (device_age <= 7).astype(int) * 0.20 +
    (distance > 300).astype(int) * 0.20 +
    (velocity >= 5).astype(int) * 0.20 +
    np.isin(hour, [0,1,2,3,4,5,23]).astype(int) * 0.10 +
    (prev_fraud > 0).astype(int) * 0.25
)
prob = np.clip(0.015 + risk_score, 0, 0.92)
fraud = np.random.binomial(1, prob)

# Simular perdas financeiras: fraude aprovada costuma gerar perda igual ao valor.
df = pd.DataFrame({
    'transaction_id': range(1, N+1),
    'customer_id': customers,
    'transaction_time': times,
    'amount': amount,
    'account_age_days': account_age,
    'device_age_days': device_age,
    'distance_from_home_km': distance,
    'transactions_last_10min': velocity,
    'customer_avg_amount': avg_amount,
    'previous_fraud_count': prev_fraud,
    'fraud_flag': fraud
})
df.to_csv(out / 'transactions.csv', index=False)
print(f'Dataset salvo em {out / "transactions.csv"} com {len(df):,} linhas')
print(df['fraud_flag'].value_counts(normalize=True).rename('fraud_rate'))
