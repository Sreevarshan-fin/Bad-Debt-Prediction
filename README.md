<p align="center">
  <img src="zassets/title.png" alt="Bad Debt Prediction" width="900">
</p>

---

<p align="center">
<img src="https://img.shields.io/badge/Python-306998?style=flat-square&logo=python&logoColor=white" />
<img src="https://img.shields.io/badge/NumPy-4D77CF?style=flat-square&logo=numpy&logoColor=white" />
<img src="https://img.shields.io/badge/Pandas-4F5B93?style=flat-square&logo=pandas&logoColor=white" />
<img src="https://img.shields.io/badge/scikit--learn-5B6FA6?style=flat-square&logo=scikit-learn&logoColor=white" />
<img src="https://img.shields.io/badge/DVC-6B5CA5?style=flat-square&logo=dvc&logoColor=white" />
<img src="https://img.shields.io/badge/MLflow-4B78A8?style=flat-square&logo=mlflow&logoColor=white" />
<img src="https://img.shields.io/badge/FastAPI-3A8F8F?style=flat-square&logo=fastapi&logoColor=white" />
<img src="https://img.shields.io/badge/PSI%20%2F%20CSI-6666A8?style=flat-square&logoColor=white" />
<img src="https://img.shields.io/badge/Explainable%20AI%20(XAI)-8A5FBF?style=flat-square&logoColor=white" />
<img src="https://img.shields.io/badge/Docker-367FA9?style=flat-square&logo=docker&logoColor=white" />
<img src="https://img.shields.io/badge/AWS%20SageMaker-B8792E?style=flat-square&logo=amazonaws&logoColor=white" />
<img src="https://img.shields.io/badge/AWS-232F3E?style=flat-square&logo=amazonaws&logoColor=white" />
<img src="https://img.shields.io/badge/DagsHub-222222?style=flat-square&logo=dagshub&logoColor=white" />
</p>

------

### [Problem Statement](docs/1.Problem-Statement.md)

The business sometimes sells to customers who later default, causing bad debts, lost revenue and cash flow problems, because there is no system to check a customer's payment risk before the sale. This project will build a machine learning model that uses historical customer and transaction data to predict likely defaults in advance, helping the business decide whether to approve, limit or reject a sale and improve profitability.

---
<p align="center">
  <img src="zassets/Ml architecture.drawio.png" alt="ML Architecture" width="70%">
</p>

---

## Dataset Description

The raw dataset comprises **110,000 observations** and **99 variables**. Data was consolidated from four sources into a single **Credit Risk Master Table**:

- Customer details
- Loan details
- Credit bureau details
- Payment histories

----
### Solution 

A machine learning project that predicts bad debt before a sale is made, using customer, loan, credit bureau and payment history data.

1. [**Data Profiling:**](docs/2.Data-Profiling.md) Merged four sources (110,000 rows, 99 variables) into one Credit Risk Master Table.
   Removed duplicates and unmatched IDs and cleaned types, text and codes, leaving 91,849 rows.
   
2. [**Exploratory Data Analysis:**](docs/3.Exploratory-Data-Analysis.md) Found a 92/8 Good/Bad Debt imbalance and chose CR22 bureau features over CR21.
   Retained genuine outliers and grouped features into Credit Risk, Payment Behaviour, Credit Exposure and Customer Profile.
   
3. [**Model Development:**](docs/4.Model-Development.md) Applied SMOTE-Tomek to the training data only and compared Random Forest, XGBoost and CatBoost.
   Selected Random Forest (81.39% Bad Debt recall, ROC-AUC 0.7377) for its business-relevant drivers, tracked with MLflow.

4. [**Deployment:**](docs/5.Deployment.md) The Random Forest model is served through a FastAPI backend and a Streamlit front end, packaged as a Docker image, pushed to AWS ECR and run on AWS ECS.
    The best model and cleaned data are stored in AWS, and users get risk predictions one at a time or in batches through the app.



#### MLflow Experiment Tracking and Model Registry

Every experiment for Random Forest, XGBoost and CatBoost was logged in MLflow, including its parameters, classification threshold and test metrics. All three models are also registered in the MLflow Model Registry, each with its own version, so any model can be traced back or reloaded later.

**Registered Models**

<div align="center">
  <img src="zassets/registered_table.png" alt="MLflow Registered Models" width="100%">
</div>

<p align="center">
  <em>Figure: MLflow Model Registry showing the three registered models and their versions.</em>
</p>




