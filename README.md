# Enterprise Fraud Detection Platform for Digital Banking

## Objetivo

Construir uma plataforma analítica de detecção de fraude transacional para bancos digitais e fintechs, utilizando Ciência de Dados, Machine Learning, métricas de negócio, API de score e dashboard executivo.

## Problema de negócio

Fraudadores exploram falhas de comportamento, roubo de credenciais, engenharia social, dispositivos comprometidos e contas laranja. O objetivo é identificar transações suspeitas antes que gerem prejuízo financeiro, sem bloquear indevidamente bons clientes.

## O que este projeto demonstra

- Entendimento do negócio de fraude bancária;
- Geração de dataset sintético realista;
- Análise exploratória orientada ao risco;
- Feature engineering comportamental;
- Modelagem preditiva;
- Avaliação com métricas técnicas e financeiras;
- API FastAPI para score de fraude;
- Dashboard Streamlit para acompanhamento;
- Model card e governança.

## Estrutura

```text
notebooks/01_fraud_detection_end_to_end.ipynb
src/generate_transactions.py
src/train_model.py
src/fraud_features.py
app/api.py
dashboard/streamlit_app.py
reports/model_card.md
docs/business_context.md
```

## Como executar

```bash
pip install -r requirements.txt
python src/generate_transactions.py
python src/train_model.py
uvicorn app.api:app --reload
streamlit run dashboard/streamlit_app.py
```


## Observação importante para executar no VS Code/Jupyter

Os notebooks foram preparados para localizar automaticamente a raiz do projeto. Você pode abrir o notebook pela pasta `notebooks/` ou pela raiz do repositório. Caso o dataset ainda não exista, ele será gerado automaticamente pelo script da pasta `src/`.
