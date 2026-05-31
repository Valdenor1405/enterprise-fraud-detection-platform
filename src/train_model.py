from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from fraud_features import create_features, model_features

PROJECT_ROOT = Path(__file__).resolve().parents[1]
(PROJECT_ROOT / 'models').mkdir(exist_ok=True)
DATA_PATH = PROJECT_ROOT / 'data' / 'transactions.csv'
if not DATA_PATH.exists():
    import subprocess, sys
    subprocess.run([sys.executable, str(PROJECT_ROOT / 'src' / 'generate_transactions.py')], check=True, cwd=PROJECT_ROOT)
df = pd.read_csv(DATA_PATH)
df = create_features(df)
X = df[model_features()]
y = df['fraud_flag']
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.25, random_state=42)

model = RandomForestClassifier(n_estimators=250, max_depth=10, class_weight='balanced', random_state=42, n_jobs=-1)
model.fit(X_train, y_train)
proba = model.predict_proba(X_test)[:, 1]
pred = (proba >= 0.45).astype(int)

print('ROC-AUC:', roc_auc_score(y_test, proba))
print(classification_report(y_test, pred))
print(confusion_matrix(y_test, pred))
joblib.dump({'model': model, 'features': model_features()}, PROJECT_ROOT / 'models' / 'fraud_model.joblib')
print('Modelo salvo em models/fraud_model.joblib')
