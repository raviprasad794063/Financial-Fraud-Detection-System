# Power BI Dashboard Guide

Run the pipeline with:

```bash
python -m src.main
```

Import the generated CSV tables from `outputs/powerbi/`:

- `fraud_summary.csv`
- `country_risk.csv`
- `merchant_risk.csv`
- `daily_transactions.csv`
- `monthly_trends.csv`
- `customer_risk.csv`

Recommended visuals:

- Cards for total transactions, predicted fraud, confirmed fraud, total amount, and average risk.
- Map or bar chart for country risk.
- Bar chart for top risky merchants.
- Line chart for daily transactions and monthly fraud trends.
- Customer table sorted by maximum risk score.
- Slicers for risk band, country, merchant, category, and date.
