-- SQLite schema for the fraud detection and risk analytics platform.

DROP TABLE IF EXISTS FraudPredictions;
DROP TABLE IF EXISTS Transactions;
DROP TABLE IF EXISTS Customers;

CREATE TABLE Customers (
    customer_id TEXT PRIMARY KEY,
    first_seen TEXT,
    last_seen TEXT,
    total_spend REAL,
    transaction_count INTEGER,
    avg_risk_score REAL,
    max_risk_score REAL,
    fraud_count INTEGER,
    account_age_days REAL
);

CREATE TABLE Transactions (
    transaction_id INTEGER PRIMARY KEY,
    customer_id TEXT NOT NULL,
    transaction_date TEXT NOT NULL,
    amount REAL NOT NULL,
    merchant TEXT,
    category TEXT,
    country TEXT,
    device_type TEXT,
    failed_login_count REAL,
    account_age_days REAL,
    is_foreign_transaction INTEGER,
    is_fraud INTEGER,
    FOREIGN KEY (customer_id) REFERENCES Customers(customer_id)
);

CREATE TABLE FraudPredictions (
    transaction_id INTEGER PRIMARY KEY,
    fraud_probability REAL,
    risk_score REAL,
    risk_band TEXT,
    fraud_prediction INTEGER,
    FOREIGN KEY (transaction_id) REFERENCES Transactions(transaction_id)
);
