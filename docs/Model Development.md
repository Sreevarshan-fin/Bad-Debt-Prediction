## Model Development

The data was split into training, validation and test sets. To handle the class imbalance, **SMOTE-Tomek was applied to the training data only**. The validation and test sets were left unchanged, so the evaluation reflects the real 92/8 class distribution.

Three models were built: **Random Forest, XGBoost and CatBoost**. For each one, the classification threshold was chosen on the validation set, and the final performance was measured on the test set.

The five most influential features were `RISK_SCORE`, `SCORE_CR22`, `NO_ADDRESS_AT_MONTHS`, `OPEN_ACCT_CR22` and `CLOSED_ACCT_CR22`.

---

## Model Evaluation

### Model Comparison

| Model | Bad Debt Recall | Threshold | ROC-AUC | Precision |
|---|---:|---:|---:|---:|
| **Random Forest** | **81.39%** | **0.26** | **0.7377** | **12.04%** |
| XGBoost | 74.49% | 0.10 | 0.6892 | 11.40% |
| CatBoost | 85.08% | 0.09 | 0.7208 | 11.51% |

### Selected Model: Random Forest

- **Against XGBoost:** Random Forest had higher Bad Debt recall (81.39% vs 74.49%) and higher ROC-AUC (0.7377 vs 0.6892). It found more real Bad Debt cases and separated the two classes better.
- **Against CatBoost:** CatBoost had the highest recall (85.08%), but Random Forest had a higher ROC-AUC (0.7377 vs 0.7208). CatBoost also showed a larger gap between training and validation performance, which points to possible overfitting.
- **Overall:** Random Forest gave the best balance between catching Bad Debt cases, separating the two classes and generalising to unseen data.

### Final Test Results (Random Forest, threshold 0.26)

| Metric | Value |
|---|---:|
| Bad Debt Recall | 81.39% |
| Precision | 12.04% |
| F1-score | 20.98% |
| ROC-AUC | 0.7377 |
| PR-AUC | 0.2620 |

Precision is low because Bad Debt is only about 8% of customers and the threshold was set to favour recall. In practice, the model flags many customers who would have paid, but it catches most of those who would not. This is why the output is best used as a **risk level** (limits, shorter terms, advance payment) and not as an automatic rejection.

<div align="center">
  <img src="zassets/RF_Confusion_Matrix.png" alt="Random Forest Final Test Confusion Matrix" width="750">
</div>

<p align="center">
  <em>Figure: Random Forest final test confusion matrix and business interpretation.</em>
</p>

---

## Experiment Tracking with MLflow

MLflow was used to track and compare all model runs, so every result can be reproduced.

- **Parameters logged:** model type, hyperparameters, SMOTE-Tomek settings and the selected threshold.
- **Metrics logged:** Bad Debt recall, precision, F1-score, ROC-AUC and PR-AUC on the validation and test sets.
- **Artifacts logged:** confusion matrix, feature importance plot and the trained model.
- **Model registry:** the selected Random Forest model was registered as the final version.

<!-- Add your MLflow run names, experiment name and screenshot here, for example:
<img src="zassets/mlflow_runs.png" alt="MLflow experiment runs" width="750">
-->
