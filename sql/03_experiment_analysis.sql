-- Phase 3: A/B 实验效果评估 SQL 独立复算
-- 数据源：data/processed/hillstrom.db 中的 hillstrom 表（全量 64,000 行，ITT 口径）
-- 用法：sqlite3 data/processed/hillstrom.db < sql/03_experiment_analysis.sql
-- Python 对账：src/experiment.py 直接执行下方 QUERY:GROUP_METRICS 块并与 Pandas 结果逐项比对

-- QUERY:GROUP_METRICS
WITH g AS (
    SELECT segment,
           COUNT(*)                                   AS n,
           SUM(visit)                                 AS visits,
           SUM(conversion)                            AS conversions,
           SUM(spend)                                 AS total_spend,
           AVG(visit)                                 AS visit_rate,
           AVG(conversion)                            AS conversion_rate,
           AVG(CAST(visit AS REAL))                   AS visit_rate_chk,
           AVG(CASE WHEN visit = 1 THEN CAST(conversion AS REAL) END) AS visit_to_purchase_rate,
           AVG(spend)                                 AS rpu,
           AVG(CASE WHEN spend > 0 THEN spend END)     AS arppu,
           SUM(spend * spend)                         AS spend_sq_sum,
           SUM(CASE WHEN spend = 499 THEN 1 ELSE 0 END) AS n_499,
           SUM(CASE WHEN spend = 499 THEN spend ELSE 0 END) AS spend_499
    FROM hillstrom
    GROUP BY segment
)
SELECT segment, n, visits, conversions,
       ROUND(total_spend, 2)                          AS total_spend,
       ROUND(visit_rate, 6)                           AS visit_rate,
       ROUND(conversion_rate, 6)                      AS conversion_rate,
       ROUND(visit_to_purchase_rate, 6)               AS visit_to_purchase_rate,
       ROUND(rpu, 6)                                  AS rpu,
       ROUND(arppu, 6)                                AS arppu,
       ROUND(rpu, 6)                                  AS spend_mean,
       ROUND(SQRT(MAX(spend_sq_sum - total_spend * total_spend / n, 0) / (n - 1)), 6) AS spend_std,
       ROUND(SQRT(MAX(spend_sq_sum - total_spend * total_spend / n, 0) / (n - 1)) / SQRT(n), 8) AS spend_se,
       n_499, ROUND(spend_499, 2)                     AS spend_499
FROM g
ORDER BY CASE segment WHEN 'No E-Mail' THEN 1 WHEN 'Mens E-Mail' THEN 2 WHEN 'Womens E-Mail' THEN 3 END;
-- END:GROUP_METRICS

-- 查询 2：三组 RPU 差异的 SQL 交叉复算（Mens-Control / Womens-Control / Mens-Womens）
-- QUERY:PAIRWISE_RPU
WITH g AS (
    SELECT segment, COUNT(*) AS n, SUM(spend) AS s, SUM(spend * spend) AS ss, AVG(spend) AS rpu,
           (SUM(spend * spend) - SUM(spend) * SUM(spend) / COUNT(*)) / (COUNT(*) - 1) AS var_spend
    FROM hillstrom GROUP BY segment
)
SELECT t.segment || ' - ' || c.segment AS comparison,
       ROUND(t.rpu - c.rpu, 6) AS rpu_diff,
       ROUND(SQRT(t.var_spend / t.n + c.var_spend / c.n), 8) AS rpu_se,
       ROUND((t.rpu - c.rpu) / NULLIF(c.rpu, 0), 6) AS rpu_rel_lift
FROM g t CROSS JOIN g c
WHERE (t.segment, c.segment) IN (
    ('Mens E-Mail', 'No E-Mail'),
    ('Womens E-Mail', 'No E-Mail'),
    ('Mens E-Mail', 'Womens E-Mail')
);
-- END:PAIRWISE_RPU

-- 查询 3：实验前协变量组均值（供 CUPED 对账参考）
-- QUERY:COVARIATE_MEANS
SELECT segment, ROUND(AVG(history), 4) AS avg_history, ROUND(AVG(recency), 4) AS avg_recency
FROM hillstrom GROUP BY segment
ORDER BY segment;
-- END:COVARIATE_MEANS
