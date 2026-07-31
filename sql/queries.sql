-- Reusable SQLite reports for fraud analytics.

-- Highest risk customers
SELECT
    customer_id,
    transaction_count,
    total_spend,
    avg_risk_score,
    max_risk_score,
    fraud_count
FROM Customers
ORDER BY max_risk_score DESC, avg_risk_score DESC
LIMIT 25;

-- Monthly fraud count
SELECT
    substr(t.transaction_date, 1, 7) AS month,
    COUNT(*) AS transactions,
    SUM(fp.fraud_prediction) AS predicted_fraud_count,
    SUM(t.is_fraud) AS confirmed_fraud_count,
    AVG(fp.risk_score) AS average_risk_score
FROM Transactions t
JOIN FraudPredictions fp ON fp.transaction_id = t.transaction_id
GROUP BY month
ORDER BY month;

-- Top risky merchants
SELECT
    t.merchant,
    COUNT(*) AS transactions,
    SUM(fp.fraud_prediction) AS predicted_fraud_count,
    AVG(fp.risk_score) AS average_risk_score,
    MAX(fp.risk_score) AS max_risk_score
FROM Transactions t
JOIN FraudPredictions fp ON fp.transaction_id = t.transaction_id
GROUP BY t.merchant
ORDER BY average_risk_score DESC
LIMIT 20;

-- Country statistics
SELECT
    t.country,
    COUNT(*) AS transactions,
    SUM(fp.fraud_prediction) AS predicted_fraud_count,
    SUM(t.is_fraud) AS confirmed_fraud_count,
    SUM(t.amount) AS total_amount,
    AVG(fp.risk_score) AS average_risk_score
FROM Transactions t
JOIN FraudPredictions fp ON fp.transaction_id = t.transaction_id
GROUP BY t.country
ORDER BY average_risk_score DESC;

-- Customer transaction history
SELECT
    t.transaction_id,
    t.customer_id,
    t.transaction_date,
    t.amount,
    t.merchant,
    t.category,
    t.country,
    fp.risk_score,
    fp.risk_band,
    fp.fraud_prediction
FROM Transactions t
JOIN FraudPredictions fp ON fp.transaction_id = t.transaction_id
WHERE t.customer_id = :customer_id
ORDER BY t.transaction_date DESC;
