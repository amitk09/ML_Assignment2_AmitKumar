
"""
Model training script for ML Assignment 2
Dataset: UCI Breast Cancer Wisconsin (Diagnostic)
Split: 80/20 (random_state=42, stratify=y)
Saves: trained model as .joblib and prints metrics on test split
"""
import pandas as pd
from pathlib import Path
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, f1_score, matthews_corrcoef
import joblib
ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT/'model'

data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name='target')
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

from sklearn.linear_model import LogisticRegression
model = Pipeline([('scaler', StandardScaler()), ('clf', LogisticRegression(max_iter=1000))])
model.fit(X_train,y_train)
joblib.dump(model, MODEL_DIR/'logistic_regression.joblib')
proba = model.predict_proba(X_test)[:,1]
pred = model.predict(X_test)
print({'accuracy': accuracy_score(y_test,pred), 'auc': roc_auc_score(y_test,proba), 'precision': precision_score(y_test,pred), 'recall': recall_score(y_test,pred), 'f1': f1_score(y_test,pred), 'mcc': matthews_corrcoef(y_test,pred)})
