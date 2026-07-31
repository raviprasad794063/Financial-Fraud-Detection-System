import pandas as pd

from src.data_ingestion import generate_synthetic_transactions, load_transaction_data


def test_load_transaction_data_reads_csv(tmp_path):
    sample_csv = tmp_path / "transactions.csv"
    sample_csv.write_text(
        "transaction_id,customer_id,transaction_date,amount,merchant,category,country,device_type,failed_login_count,account_age_days,is_fraud\n"
        "1,1001,2026-05-01,250.00,ShopMart,retail,US,web,0,365,0\n",
        encoding="utf-8",
    )

    df = load_transaction_data(str(sample_csv))

    assert isinstance(df, pd.DataFrame)
    assert df.shape[0] == 1
    assert df["transaction_id"].iloc[0] == 1


def test_generate_synthetic_transactions_creates_labeled_data(tmp_path):
    path = tmp_path / "synthetic.csv"
    df = generate_synthetic_transactions(path, n_rows=100, random_state=7)

    assert path.exists()
    assert {"transaction_id", "customer_id", "amount", "is_fraud"}.issubset(df.columns)
    assert len(df) == 100
