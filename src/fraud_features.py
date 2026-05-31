import pandas as pd
import numpy as np

RISKY_HOURS = set(list(range(0, 6)) + [23])


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """Cria variáveis comportamentais para detecção de fraude.

    As features foram pensadas para simular sinais utilizados em ambientes reais:
    - velocidade transacional;
    - valor acima do padrão do cliente;
    - uso de novo dispositivo;
    - horário de risco;
    - distância geográfica incomum;
    - histórico de fraude.
    """
    data = df.copy()
    data['transaction_time'] = pd.to_datetime(data['transaction_time'])
    data['hour'] = data['transaction_time'].dt.hour
    data['is_risky_hour'] = data['hour'].isin(RISKY_HOURS).astype(int)
    data['amount_to_avg_ratio'] = data['amount'] / (data['customer_avg_amount'] + 1)
    data['is_new_device'] = (data['device_age_days'] <= 7).astype(int)
    data['is_geo_anomaly'] = (data['distance_from_home_km'] > 300).astype(int)
    data['velocity_risk'] = np.where(data['transactions_last_10min'] >= 5, 1, 0)
    data['behavior_risk_score'] = (
        0.25 * data['is_risky_hour'] +
        0.25 * data['is_new_device'] +
        0.25 * data['is_geo_anomaly'] +
        0.25 * data['velocity_risk']
    )
    return data


def model_features():
    return [
        'amount', 'account_age_days', 'device_age_days', 'distance_from_home_km',
        'transactions_last_10min', 'customer_avg_amount', 'previous_fraud_count',
        'hour', 'is_risky_hour', 'amount_to_avg_ratio', 'is_new_device',
        'is_geo_anomaly', 'velocity_risk', 'behavior_risk_score'
    ]
