# Predictive Maintenance – IML Coursework

Binary classification project that predicts machine failure (`target`) from sensor readings, built with scikit-learn pipelines and evaluated with group-aware cross-validation.

## Repository contents

| Path | Description |
|---|---|
| `Predictive_Maintenance/u321205.ipynb` | Main notebook: EDA, preprocessing pipelines, cross-validation, hyperparameter tuning, final model and submission |
| `Predictive_Maintenance/Dataset/train.csv` | Training data: 3,600 rows, 27 columns (including `target`) |
| `Predictive_Maintenance/Dataset/test.csv` | Test data: 2,400 rows, 26 columns (no `target`) |
| `Predictive_Maintenance/Final_submission.csv` | Final predictions (`sample_id`, `prediction` = predicted probability of failure) |

## Data

- **Features:** 23 numerical sensor features (`x1`–`x23`) and 1 categorical feature (`machine_type`: e.g. turbine, pump, conveyor, compressor)
- **Identifiers:** `sample_id` (row id) and `group` (production facility)
- **Target:** binary `target`, moderately imbalanced (62.28% / 37.72%)
- **Missing values:** about 4–6% per feature
- **Outliers:** the IQR rule flags about 1.11–3.69% of values per numerical feature
- **Facilities:** the training set covers 18 facilities and the test set 12 *different* facilities, with no overlap

## Methodology

Because the test set comes from facilities the model has never seen, all models are evaluated with **5-fold `GroupKFold`** on `group`, so that no facility appears in both the training and validation folds. The metric is **ROC-AUC**.

### Pipelines compared

| Pipeline | Preprocessing | Model | Mean CV ROC-AUC | Std |
|---|---|---|---|---|
| P1 | Median imputation + One-Hot | Gaussian Naive Bayes (baseline) | 0.6514 | 0.0174 |
| P2 | Median imputation + StandardScaler + One-Hot | Logistic Regression | 0.6848 | 0.0152 |
| P3 | Median imputation + RobustScaler + One-Hot | Logistic Regression | 0.6848 | 0.0152 |

Categorical features use most-frequent imputation followed by `OneHotEncoder(handle_unknown="ignore")`. P3 tests whether a scaler that resists outliers helps; it performs almost exactly like P2.

### Hyperparameter tuning

`GridSearchCV` (same `GroupKFold`) over P2 and P3:

- `C`: `[0.001, 0.01, 0.1, 1, 10]`
- `class_weight`: `[None, "balanced"]`

| Model | Best params | Best CV ROC-AUC |
|---|---|---|
| LogReg + StandardScaler | `C=10`, `class_weight=None` | **0.68480** |
| LogReg + RobustScaler | `C=10`, `class_weight=None` | 0.68479 |

### Final model

Logistic Regression (`C=10`, `class_weight=None`, `max_iter=1000`) with median imputation + `StandardScaler` for the numerical features and most-frequent imputation + One-Hot for `machine_type`. The model is trained on the full training set, and its predicted probabilities for the test set are saved to `Final_submission.csv`.

## How to run

```bash
pip install pandas numpy scikit-learn jupyter
cd Predictive_Maintenance
jupyter notebook u321205.ipynb
```

The notebook reads the data from `Dataset/train.csv` and `Dataset/test.csv` (relative paths), so run it from inside the `Predictive_Maintenance/` folder.
