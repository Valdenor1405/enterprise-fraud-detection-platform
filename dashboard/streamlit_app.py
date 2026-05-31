import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

st.set_page_config(page_title='Fraud Detection Dashboard', layout='wide')
st.title('Enterprise Fraud Detection Dashboard')
st.caption('Monitoramento executivo de fraude transacional')

PROJECT_ROOT = Path(__file__).resolve().parents[1]
path = PROJECT_ROOT / 'data' / 'transactions.csv'
if not path.exists():
    st.warning('Execute primeiro: python src/generate_transactions.py')
    st.stop()

df = pd.read_csv(path)
df['transaction_time'] = pd.to_datetime(df['transaction_time'])
fraud = df[df['fraud_flag'] == 1]

c1, c2, c3, c4 = st.columns(4)
c1.metric('Transações', f'{len(df):,}')
c2.metric('Fraudes', f'{len(fraud):,}')
c3.metric('Taxa de fraude', f'{df.fraud_flag.mean()*100:.2f}%')
c4.metric('Valor em risco', f'R$ {fraud.amount.sum():,.2f}')

fig = px.histogram(df, x='amount', color='fraud_flag', nbins=80, title='Distribuição de valores por classe')
st.plotly_chart(fig, use_container_width=True)

hourly = df.groupby(df['transaction_time'].dt.hour)['fraud_flag'].mean().reset_index()
hourly.columns = ['hour', 'fraud_rate']
st.plotly_chart(px.line(hourly, x='hour', y='fraud_rate', title='Taxa de fraude por hora do dia'), use_container_width=True)
