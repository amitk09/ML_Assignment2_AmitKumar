
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, f1_score, matthews_corrcoef, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

st.set_page_config(page_title="ML Assignment 2 – Breast Cancer", layout="wide")
st.title("Breast Cancer Diagnosis – Multi-Model Classification (UCI)")

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'data'
MODEL = ROOT/'model'

@st.cache_data
def load_full():
    return pd.read_csv(DATA/'breast_cancer_full.csv')

@st.cache_data
def load_sample():
    return pd.read_csv(DATA/'sample_test_with_target.csv')

@st.cache_resource
def load_model(name: str):
    files = {
        'Logistic Regression': 'logistic_regression.joblib',
        'Decision Tree': 'decision_tree.joblib',
        'kNN': 'knn.joblib',
        'Naive Bayes': 'naive_bayes.joblib',
        'Random Forest (Ensemble)': 'random_forest_ensemble.joblib',
        'XGBoost (Ensemble)': 'xgboost_ensemble.joblib',
    }
    p = MODEL / files[name]
    if not p.exists():
        st.error(f"Missing model file: {p.name}. Run the training scripts under model/ or deploy with prebuilt artifacts.")
        return None
    return joblib.load(p)

with st.sidebar:
    st.header('Configuration')
    choice = st.selectbox('Select model', [
        'Logistic Regression','Decision Tree','kNN','Naive Bayes','Random Forest (Ensemble)','XGBoost (Ensemble)'
    ])

st.subheader('1) Upload Test CSV (optional)')
upload = st.file_uploader('Upload CSV with the 30 feature columns. If you include a target column named "target", metrics will be computed.', type=['csv'])

if upload is not None:
    df = pd.read_csv(upload)
    source = 'Uploaded CSV'
else:
    df = load_sample() 
    source = 'Bundled sample_test_with_target.csv'

st.write(f"**Using data:** {source} — shape: {df.shape}")

full = load_full()
features = [c for c in full.columns if c!='target']
missing = sorted(set(features) - set(df.columns))
if missing:
    st.error(f"Missing required feature columns: {missing[:6]} ...")
    st.stop()

X = df[features]
y_true = df['target'] if 'target' in df.columns else None

model = load_model(choice)
if model is None:
    st.stop()

if hasattr(model,'predict_proba'):
    proba = model.predict_proba(X)[:,1]
elif hasattr(model,'decision_function'):
    from sklearn.preprocessing import MinMaxScaler
    proba = MinMaxScaler().fit_transform(model.decision_function(X).reshape(-1,1)).ravel()
else:
    proba = np.zeros(len(X))

pred = (proba>=0.5).astype(int)

st.subheader('2) Evaluation Metrics')
if y_true is not None:
    cols = st.columns(6)
    acc = accuracy_score(y_true,pred)
    auc = roc_auc_score(y_true,proba)
    prec = precision_score(y_true,pred)
    rec = recall_score(y_true,pred)
    f1 = f1_score(y_true,pred)
    mcc = matthews_corrcoef(y_true,pred)
    for c,(k,v) in zip(cols,[('Accuracy',acc),('AUC',auc),('Precision',prec),('Recall',rec),('F1',f1),('MCC',mcc)]):
        c.metric(k, f"{v:.4f}")
else:
    st.info('No target column found. Showing predictions only. Add a `target` column to compute metrics.')

st.subheader('3) Confusion Matrix & Classification Report')
if y_true is not None:
    cm = confusion_matrix(y_true,pred)
    fig, ax = plt.subplots(figsize=(4,3))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax,
                xticklabels=['malignant','benign'], yticklabels=['malignant','benign'])
    ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
    st.pyplot(fig)
    st.code(classification_report(y_true,pred,target_names=['malignant','benign']))

st.caption('Assignment coverage: CSV upload, model selection, metrics, confusion matrix/report.')
