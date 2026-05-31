# Model Card — Fraud Detection Model

## Finalidade
Modelo supervisionado para estimar probabilidade de fraude transacional.

## Uso previsto
Apoiar decisão antifraude em três saídas operacionais:

- `APPROVE`: baixo risco;
- `MANUAL_REVIEW`: risco intermediário;
- `BLOCK`: alto risco.

## Métricas recomendadas

- Recall de fraude: reduzir falsos negativos;
- Precision: reduzir falsos positivos e fricção no cliente;
- ROC-AUC: capacidade geral de separação;
- Custo evitado: impacto financeiro.

## Riscos

- Viés de dados históricos;
- Mudança de padrão dos fraudadores;
- Drift comportamental;
- Excesso de bloqueios indevidos.

## Governança

- Monitoramento semanal de performance;
- Retreinamento mensal ou por gatilho de drift;
- Auditoria de decisões críticas;
- Revisão humana em scores intermediários.
