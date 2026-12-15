-- SQLite / PostgreSQL compatible. Load data/policies.csv as `policies`, data/claims.csv as `claims`.

-- 1. Portfolio loss ratio
SELECT SUM(earned_premium) AS earned_premium,
       SUM(incurred_loss)  AS incurred_loss,
       ROUND(100.0 * SUM(incurred_loss) / SUM(earned_premium), 2) AS loss_ratio_pct
FROM policies;

-- 2. Loss ratio, frequency & severity by vehicle type
SELECT vehicle_type,
       COUNT(*) AS policies,
       ROUND(1.0 * SUM(claim_count) / SUM(exposure), 3) AS frequency,
       ROUND(1.0 * SUM(incurred_loss) / NULLIF(SUM(claim_count), 0), 0) AS severity,
       ROUND(100.0 * SUM(incurred_loss) / SUM(earned_premium), 1) AS loss_ratio_pct
FROM policies GROUP BY vehicle_type ORDER BY loss_ratio_pct DESC;

-- 3. Unprofitable segments (region x vehicle) with enough volume
SELECT region, vehicle_type, COUNT(*) AS policies,
       ROUND(100.0 * SUM(incurred_loss) / SUM(earned_premium), 1) AS loss_ratio_pct
FROM policies
GROUP BY region, vehicle_type
HAVING COUNT(*) >= 200 AND SUM(incurred_loss) > SUM(earned_premium)
ORDER BY loss_ratio_pct DESC;

-- 4. Repeat claimants: does prior history predict loss?
SELECT prior_claims, COUNT(*) AS policies,
       ROUND(100.0 * SUM(incurred_loss) / SUM(earned_premium), 1) AS loss_ratio_pct
FROM policies GROUP BY prior_claims ORDER BY prior_claims;

-- 5. Fraud-flagged claims: share and average size
SELECT fraud_flag, COUNT(*) AS claims, ROUND(AVG(claim_amount), 0) AS avg_amount,
       ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM claims), 2) AS pct_of_claims
FROM claims GROUP BY fraud_flag;

-- 6. Top 20 largest claims with policy context
SELECT c.claim_id, c.claim_amount, c.fraud_flag, p.vehicle_type, p.region, p.sum_insured
FROM claims c JOIN policies p USING (policy_id)
ORDER BY c.claim_amount DESC LIMIT 20;

-- 7. Monthly claim trend
SELECT SUBSTR(claim_date, 1, 7) AS month, COUNT(*) AS claims, SUM(claim_amount) AS amount
FROM claims GROUP BY 1 ORDER BY 1;
