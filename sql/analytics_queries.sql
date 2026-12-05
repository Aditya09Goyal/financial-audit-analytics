-- =====================================================================
-- Financial Transaction Risk & Audit Analytics - SQL queries (SQLite)
-- Tables: transactions, vendors, departments   (data is SYNTHETIC, INR)
-- Each query starts with "-- name: <query_name>" so Python can run it by name.
-- =====================================================================


-- name: kpi_summary
-- Q1. Headline KPIs. Median uses ROW_NUMBER() because SQLite has no MEDIAN().
WITH ordered AS (
    SELECT Amount,
           ROW_NUMBER() OVER (ORDER BY Amount) AS rn,
           COUNT(*)     OVER ()                AS n
    FROM transactions
)
SELECT
    (SELECT COUNT(*)              FROM transactions) AS total_transactions,
    (SELECT ROUND(SUM(Amount), 2) FROM transactions) AS total_value_inr,
    (SELECT ROUND(AVG(Amount), 2) FROM transactions) AS average_amount_inr,
    (SELECT ROUND(AVG(Amount), 2) FROM ordered
      WHERE rn IN ((n + 1) / 2, (n + 2) / 2))        AS median_amount_inr;


-- name: monthly_trend
-- Q2. Monthly spend with month-over-month change using the LAG() window function.
WITH monthly AS (
    SELECT Month,
           COUNT(*)    AS transactions,
           SUM(Amount) AS total_spend
    FROM transactions
    GROUP BY Month
)
SELECT Month,
       transactions,
       ROUND(total_spend, 2) AS total_spend,
       ROUND(total_spend - LAG(total_spend) OVER (ORDER BY Month), 2) AS mom_change,
       ROUND(100.0 * (total_spend - LAG(total_spend) OVER (ORDER BY Month))
             / LAG(total_spend) OVER (ORDER BY Month), 1)              AS mom_change_pct
FROM monthly
ORDER BY Month;


-- name: department_budget
-- Q3. Department spend vs annual budget (JOIN with the departments master table).
SELECT d.Department,
       d.Cost_Center,
       COUNT(t.Transaction_ID)                          AS transactions,
       ROUND(SUM(t.Amount), 2)                          AS total_spend,
       d.Annual_Budget,
       ROUND(100.0 * SUM(t.Amount) / d.Annual_Budget, 1) AS budget_used_pct
FROM departments d
LEFT JOIN transactions t ON t.Department = d.Department
GROUP BY d.Department, d.Cost_Center, d.Annual_Budget
ORDER BY total_spend DESC;


-- name: top_vendors
-- Q4. Top 10 vendors by value with RANK() and vendor master details (JOIN).
WITH vendor_spend AS (
    SELECT Vendor_ID,
           COUNT(*)    AS transactions,
           SUM(Amount) AS total_spend
    FROM transactions
    GROUP BY Vendor_ID
)
SELECT RANK() OVER (ORDER BY vs.total_spend DESC) AS spend_rank,
       v.Vendor_ID,
       v.Vendor_Name,
       v.Primary_Category,
       v.City,
       vs.transactions,
       ROUND(vs.total_spend, 2) AS total_spend
FROM vendor_spend vs
JOIN vendors v ON v.Vendor_ID = vs.Vendor_ID
ORDER BY spend_rank
LIMIT 10;


-- name: category_distribution
-- Q5. Expense category share of total spend using SUM() OVER () as a window total.
SELECT Expense_Category,
       COUNT(*)                                            AS transactions,
       ROUND(SUM(Amount), 2)                               AS total_spend,
       ROUND(100.0 * SUM(Amount) / SUM(SUM(Amount)) OVER (), 2) AS pct_of_total
FROM transactions
GROUP BY Expense_Category
ORDER BY total_spend DESC;


-- name: payment_method_distribution
-- Q6. Payment method mix by count and value.
SELECT Payment_Method,
       COUNT(*)                                          AS transactions,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS pct_of_count,
       ROUND(SUM(Amount), 2)                             AS total_value,
       ROUND(AVG(Amount), 2)                             AS avg_value
FROM transactions
GROUP BY Payment_Method
ORDER BY total_value DESC;


-- name: approval_summary
-- Q7. Approved vs unapproved transactions, split by the INR 50,000 approval threshold.
SELECT CASE WHEN Amount > 50000 THEN 'Above 50,000 (approval required)'
            ELSE 'Up to 50,000' END              AS amount_band,
       Approval_Status,
       COUNT(*)                                  AS transactions,
       ROUND(SUM(Amount), 2)                     AS total_value,
       SUM(CASE WHEN Payment_Status = 'Paid' THEN 1 ELSE 0 END) AS paid_transactions
FROM transactions
GROUP BY amount_band, Approval_Status
ORDER BY amount_band, transactions DESC;


-- name: duplicate_invoice_candidates
-- Q8. Possible duplicate payments: same vendor + invoice + amount paid more than once (HAVING).
SELECT t.Vendor_ID,
       v.Vendor_Name,
       t.Invoice_ID,
       t.Amount,
       COUNT(*)                         AS times_paid,
       GROUP_CONCAT(t.Transaction_ID)   AS transaction_ids,
       MIN(t.Date)                      AS first_payment,
       MAX(t.Date)                      AS last_payment,
       ROUND(t.Amount * (COUNT(*) - 1), 2) AS potential_overpayment
FROM transactions t
JOIN vendors v ON v.Vendor_ID = t.Vendor_ID
WHERE t.Payment_Status = 'Paid'
GROUP BY t.Vendor_ID, v.Vendor_Name, t.Invoice_ID, t.Amount
HAVING COUNT(*) > 1
ORDER BY potential_overpayment DESC;


-- name: high_value_without_approval
-- Q9. Paid transactions above INR 50,000 that were not approved (control breach).
SELECT t.Transaction_ID, t.Date, t.Time, v.Vendor_Name, t.Department,
       t.Amount, t.Approval_Status, t.Payment_Status
FROM transactions t
JOIN vendors v ON v.Vendor_ID = t.Vendor_ID
WHERE t.Amount > 50000
  AND t.Payment_Status = 'Paid'
  AND t.Approval_Status <> 'Approved'
ORDER BY t.Amount DESC;


-- name: vendor_monthly_activity_spikes
-- Q10. Vendor-months with payment counts far above that vendor's own monthly average
--      (CTE + AVG() OVER (PARTITION BY ...) + filter).
WITH vendor_month AS (
    SELECT Vendor_ID, Month, COUNT(*) AS payments
    FROM transactions
    GROUP BY Vendor_ID, Month
),
with_avg AS (
    SELECT Vendor_ID, Month, payments,
           AVG(payments) OVER (PARTITION BY Vendor_ID) AS avg_monthly_payments
    FROM vendor_month
)
SELECT w.Vendor_ID, v.Vendor_Name, w.Month, w.payments,
       ROUND(w.avg_monthly_payments, 1)               AS avg_monthly_payments,
       ROUND(w.payments / w.avg_monthly_payments, 1)  AS times_normal
FROM with_avg w
JOIN vendors v ON v.Vendor_ID = w.Vendor_ID
WHERE w.payments >= 3 * w.avg_monthly_payments AND w.payments >= 8
ORDER BY times_normal DESC;


-- name: department_running_total
-- Q11. Cumulative (running) spend per department through the year.
WITH dept_month AS (
    SELECT Department, Month, SUM(Amount) AS spend
    FROM transactions
    GROUP BY Department, Month
)
SELECT Department, Month,
       ROUND(spend, 2) AS monthly_spend,
       ROUND(SUM(spend) OVER (PARTITION BY Department ORDER BY Month), 2) AS cumulative_spend
FROM dept_month
ORDER BY Department, Month;


-- name: off_hours_by_department
-- Q12. Weekend / after-hours activity by department (HAVING keeps only departments with any).
SELECT Department,
       COUNT(*)                                                   AS total_transactions,
       SUM(CASE WHEN Is_Weekend = 1 THEN 1 ELSE 0 END)            AS weekend_txns,
       SUM(CASE WHEN Hour < 8 OR Hour >= 20 THEN 1 ELSE 0 END)    AS after_hours_txns,
       ROUND(100.0 * SUM(CASE WHEN Is_Weekend = 1 OR Hour < 8 OR Hour >= 20 THEN 1 ELSE 0 END)
             / COUNT(*), 2)                                       AS off_hours_pct
FROM transactions
GROUP BY Department
HAVING SUM(CASE WHEN Is_Weekend = 1 OR Hour < 8 OR Hour >= 20 THEN 1 ELSE 0 END) > 0
ORDER BY off_hours_pct DESC;
