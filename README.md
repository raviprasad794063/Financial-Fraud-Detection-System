# Financial Fraud Detection & Risk Analytics

A production-style, end-to-end fraud analytics platform built with Python, SQL, machine learning, risk scoring, automated visual analytics, Power BI exports, and an optional Streamlit dashboard.

This project is designed as a GitHub portfolio case study: it demonstrates data engineering, feature engineering, supervised fraud modeling, anomaly detection, explainability hooks, SQL reporting, and dashboard-ready analytics in one cohesive workflow.

## Project Highlights

- Load financial transactions from CSV or generate synthetic sample data.
- Clean missing values, normalize types, remove duplicates, and prepare model-ready data.
- Engineer fraud-focused behavioral features such as transaction velocity, customer spending profile, country risk, device frequency, failed logins, and account age.
- Train and compare Logistic Regression, Random Forest, optional XGBoost, Isolation Forest, and Local Outlier Factor.
- Evaluate models with accuracy, precision, recall, F1, ROC-AUC, and confusion matrices.
- Generate 0-100 fraud risk scores with Low, Medium, High, and Critical risk bands.
- Export visual analytics to `outputs/figures/`.
- Create a SQLite analytics database with `Customers`, `Transactions`, and `FraudPredictions`.
- Generate Power BI-ready CSV datasets.
- Provide a Streamlit dashboard with filters, search, charts, model performance, and SQL reports.

## Tech Stack

- Python
- Pandas, NumPy
- Scikit-learn
- XGBoost, optional
- SHAP, optional
- Matplotlib, Seaborn, Plotly
- SQLite, PostgreSQL-ready SQL patterns
- Streamlit
- Power BI dataset exports
- Pytest

## Repository Structure

```text
Financial-Fraud-Detection/
|-- data/
|-- dashboard/
|-- docs/
|-- models/
|-- notebooks/
|-- outputs/
|   |-- figures/
|   `-- powerbi/
|-- sql/
|   |-- queries.sql
|   `-- schema.sql
|-- src/
|   |-- data_ingestion.py
|   |-- preprocessing.py
|   |-- feature_engineering.py
|   |-- train.py
|   |-- evaluate.py
|   |-- predict.py
|   |-- risk_score.py
|   |-- database.py
|   |-- powerbi.py
|   `-- visualization.py
|-- tests/
|-- app.py
|-- config.py
|-- requirements.txt
`-- README.md
```

## Dataset

The default sample file is:

```text
data/sample_transactions.csv
```

Required columns:

```text
transaction_id, customer_id, transaction_date, amount, merchant, category,
country, device_type, failed_login_count, account_age_days
```

Optional columns:

```text
is_foreign_transaction, is_fraud
```

If the CSV is missing, the pipeline can generate synthetic transaction data for demo and testing purposes.

## Feature Engineering

The platform creates features including:

- Transaction hour
- Day of week
- Weekend transaction flag
- Amount bucket
- Log amount
- Average spending per user
- Time since previous transaction
- Merchant frequency
- Transaction velocity over 24 hours
- Country risk
- Device frequency
- Failed login count
- Account age
- Amount-to-customer-average ratio

## Installation

Create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

## Run The Pipeline

From the project root:

```powershell
python -m src.main
```

The pipeline will train models, evaluate them, score transactions, generate charts, create the SQLite database, and export Power BI datasets.

## Run The Dashboard

After running the pipeline:

```powershell
streamlit run app.py
```

If Streamlit is not on PATH:

```powershell
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, usually:

```text
http://localhost:8501
```

## Run Tests

```powershell
python -m pytest
```

## Generated Outputs

After a successful run, the project creates:

```text
outputs/final_scored_transactions.csv
outputs/model_metrics.csv
outputs/fraud_detection.sqlite
outputs/feature_importance.csv
outputs/figures/
outputs/powerbi/
models/
```

These generated files are ignored by Git so the repository stays lightweight.

## SQL Reports

Reusable SQL reports are available in `sql/queries.sql`:

- Highest risk customers
- Monthly fraud count
- Top risky merchants
- Country statistics
- Customer transaction history

## Power BI

Import these generated files from `outputs/powerbi/`:

- `fraud_summary.csv`
- `country_risk.csv`
- `merchant_risk.csv`
- `daily_transactions.csv`
- `monthly_trends.csv`
- `customer_risk.csv`

Suggested visuals:

- KPI cards for transaction count, fraud count, total amount, and average risk score.
- Country risk bar chart or map.
- Merchant risk ranking.
- Daily and monthly fraud trend lines.
- Customer risk table with slicers for country, merchant, category, and risk band.

## Model Performance

Model metrics are saved to:

```text
outputs/model_metrics.csv
```

Confusion matrices are saved to:

```text
outputs/figures/
```

The exact scores depend on the dataset used. On the included small synthetic sample, several models can score perfectly because the fraud patterns are intentionally clear for demonstration.

## Dashboard Screenshots

Add screenshots here after running the Streamlit app:

```text
docs/screenshots/
```

Recommended screenshots:

- Home overview
- EDA page
- Risk Analytics page
- Model Performance page
- SQL Reports page

## Future Improvements

- Add PostgreSQL ingestion and scheduled batch scoring.
- Add model drift monitoring.
- Add analyst feedback labels and retraining loops.
- Add MLflow or another model registry.
- Add CI with automated tests and linting.
- Deploy the Streamlit app to a cloud platform.

## License

This project is intended for educational and portfolio use. Add a license file before publishing if you want to define reuse terms.
