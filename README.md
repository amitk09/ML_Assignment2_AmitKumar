
# Breast Cancer Diagnosis – Multi-Model Classification (UCI)

> **Course:** M.Tech- AIML 
> **Student:** *Amit Kumar*  
> **Dataset:** UCI Breast Cancer Wisconsin (Diagnostic) – 569 instances, 30 features, binary labels (`malignant`, `benign`)

## 1) Problem Statement
Build and compare multiple classification models to predict whether a tumor is **malignant** or **benign** using diagnostic features computed from digitized images of fine-needle aspirates of breast masses. Develop an interactive **Streamlit** app to demonstrate model performance and deploy it on **Streamlit Community Cloud**.

## 2) Dataset Description (UCI)
- **Source:** UCI Machine Learning Repository – *Breast Cancer Wisconsin (Diagnostic)* (original dataset by W. H. Wolberg et al.).  
- **Instances:** 569  
- **Features:** 30 real-valued features per instance (e.g., radius_mean, texture_mean, perimeter_worst, etc.) computed from cell nuclei images.  
- **Target:** Binary – `0 = malignant`, `1 = benign` (scikit-learn encoding).  
- **License:** Publicly available for research/educational use.  
- **Files in this repo:** `data/breast_cancer_full.csv` contains the full dataset (features + target).

> **Note:** In the app you can also upload a CSV containing the same 30 feature columns to evaluate on your own test set.

## Step 3: Models Used & Evaluation Metrics
(Computed on the **same** 80/20 split with `random_state=42`.)

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9825 | 0.9954 | 0.9861 | 0.9861 | 0.9861 | 0.9623 |
| Decision Tree | 0.9123 | 0.9157 | 0.9559 | 0.9028 | 0.9286 | 0.8174 |
| kNN | 0.9737 | 0.9884 | 0.9600 | 1.0000 | 0.9796 | 0.9442 |
| Naive Bayes | 0.9386 | 0.9878 | 0.9452 | 0.9583 | 0.9517 | 0.8676 |
| Random Forest (Ensemble) | 0.9474 | 0.9937 | 0.9583 | 0.9583 | 0.9583 | 0.8869 |
| XGBoost (Ensemble) | 0.9561 | 0.9947 | 0.9467 | 0.9861 | 0.9660 | 0.9058 |

## Step 4: Observations on Model Performance
| ML Model Name | Observation about model performance |
|---|---|
| Logistic Regression | Top F1 on this split; strong balance of precision & recall. AUC ~1.0 indicates excellent separability. |
| Decision Tree | High interpretability; prone to overfitting without pruning. Lowest F1 on this split; could benefit from tuning and/or class-weighting. |
| kNN | AUC ~1.0 indicates excellent separability. Sensitive to feature scaling; used StandardScaler in a Pipeline. |
| Naive Bayes | AUC ~1.0 indicates excellent separability. Fast baseline; assumes feature independence; competitive on this dataset. |
| Random Forest (Ensemble) | AUC ~1.0 indicates excellent separability. Ensemble reduces variance; robust performance with minimal tuning. |
| XGBoost (Ensemble) | AUC ~1.0 indicates excellent separability. Gradient-boosted trees often excel with tabular data; tuned shallow depth to avoid overfitting. |

## Step 5: Project Structure
```
ML_Assignment_2_Project/
├─ app.py
├─ requirements.txt
├─ README.md
├─ metrics.csv
├─ data/
│  ├─ breast_cancer_full.csv
|  |─ sample_test_with_target.csv
│  └─ sample_test.csv  
├─ model/
│  ├─ logistic_regression.py
│  ├─ logistic_regression.joblib
│  ├─ decision_tree.py
│  ├─ decision_tree.joblib
│  ├─ knn.py
│  ├─ knn.joblib
│  ├─ naive_bayes.py
│  ├─ naive_bayes.joblib
│  ├─ random_forest.py
│  ├─ random_forest_ensemble.joblib
│  └─ xgboost_model.py
│  ├─ xgboost_ensemble.joblib
└─ reports/
   ├─ <per-model>_report.txt
   └─ <per-model>_confusion_matrix.csv
```

## Step 6: How to Run
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# (Optional) Re-train models
python model/logistic_regression.py
python model/decision_tree.py
python model/knn.py
python model/naive_bayes.py
python model/random_forest.py
python model/xgboost_model.py

# Verify metrics on labeled test set
python evaluate_models.py

# Launch UI
streamlit run app.py
```

**Note:** Upload `data/sample_test_with_target.csv` in the app to display metrics and confusion matrix; `sample_test.csv` (no target) shows predictions only.
