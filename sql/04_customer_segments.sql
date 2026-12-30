-- Phase 4: 开发集分群诊断与异质性检验的 SQL 对照查询
-- 数据纪律：仅使用已锁定开发集（split_indices.split='dev'），row_id 与 hillstrom.rowid-1 对应
-- 分群切点来自开发集顺序统计量：history 五分位 50.49 / 115.76 / 211.38 / 382.11（right=True，相同金额同组）
-- 表名 split_indices 由 src/heterogeneity.py 从 data/processed/split_indices.csv 幂等写入（不重新划分）

-- QUERY:DEV_INTEGRITY
SELECT
    COUNT(*) AS dev_n,
    SUM(h.conversion) AS dev_conversions,
    SUM(h.visit) AS dev_visits,
    ROUND(SUM(h.spend), 2) AS dev_revenue,
    SUM(CASE WHEN h.segment = 'No E-Mail' THEN 1 ELSE 0 END) AS n_control,
    SUM(CASE WHEN h.segment = 'Mens E-Mail' THEN 1 ELSE 0 END) AS n_mens,
    SUM(CASE WHEN h.segment = 'Womens E-Mail' THEN 1 ELSE 0 END) AS n_womens
FROM hillstrom h
JOIN split_indices s ON h.rowid = s.row_id + 1
WHERE s.split = 'dev';
-- END:DEV_INTEGRITY

-- QUERY:QUINTILE_CUTS
-- 用窗口函数在开发集上复算五分位切点（与 Python 口径对照）
SELECT
    ROUND(MAX(CASE WHEN rn = CAST(0.2 * n AS INTEGER) THEN history END), 3) AS q20,
    ROUND(MAX(CASE WHEN rn = CAST(0.4 * n AS INTEGER) THEN history END), 3) AS q40,
    ROUND(MAX(CASE WHEN rn = CAST(0.6 * n AS INTEGER) THEN history END), 3) AS q60,
    ROUND(MAX(CASE WHEN rn = CAST(0.8 * n AS INTEGER) THEN history END), 3) AS q80
FROM (
    SELECT h.history,
           ROW_NUMBER() OVER (ORDER BY h.history, h.rowid) AS rn,
           COUNT(*) OVER () AS n
    FROM hillstrom h
    JOIN split_indices s ON h.rowid = s.row_id + 1
    WHERE s.split = 'dev'
);
-- END:QUINTILE_CUTS

-- QUERY:SUBGROUP_PROFILES
WITH dev AS (
    SELECT h.*,
           CASE WHEN h.mens = 1 AND h.womens = 0 THEN 'Mens Only'
                WHEN h.mens = 0 AND h.womens = 1 THEN 'Womens Only'
                WHEN h.mens = 1 AND h.womens = 1 THEN 'Both' ELSE 'Neither' END AS product_preference,
           CASE WHEN h.history <= 50.49 THEN 'Q1'
                WHEN h.history <= 115.76 THEN 'Q2'
                WHEN h.history <= 211.38 THEN 'Q3'
                WHEN h.history <= 382.11 THEN 'Q4' ELSE 'Q5' END AS history_quintile,
           CASE WHEN h.recency BETWEEN 1 AND 3 THEN '1-3月'
                WHEN h.recency BETWEEN 4 AND 6 THEN '4-6月'
                WHEN h.recency BETWEEN 7 AND 9 THEN '7-9月' ELSE '10-12月' END AS recency_band,
           CASE WHEN ROUND(h.history, 2) = 29.99 THEN '29.99特殊客群' ELSE '其他消费客群' END AS is_29_99,
           CASE WHEN h.newbie = 1 THEN '新客' ELSE '老客' END AS newbie_label,
           h.channel AS channel,
           h.zip_code AS zip_code
    FROM hillstrom h
    JOIN split_indices s ON h.rowid = s.row_id + 1
    WHERE s.split = 'dev'
),
agg AS (
    SELECT 'product_preference' AS dimension, product_preference AS subgroup, segment,
           COUNT(*) n, SUM(visit) visits, SUM(conversion) conversions,
           AVG(visit) visit_rate, AVG(conversion) conversion_rate,
           AVG(spend) rpu, AVG(CASE WHEN spend > 0 THEN spend END) arppu, AVG(history) history_mean
    FROM dev GROUP BY product_preference, segment
    UNION ALL
    SELECT 'history_quintile', history_quintile, segment,
           COUNT(*), SUM(visit), SUM(conversion), AVG(visit), AVG(conversion),
           AVG(spend), AVG(CASE WHEN spend > 0 THEN spend END), AVG(history)
    FROM dev GROUP BY history_quintile, segment
    UNION ALL
    SELECT 'recency_band', recency_band, segment,
           COUNT(*), SUM(visit), SUM(conversion), AVG(visit), AVG(conversion),
           AVG(spend), AVG(CASE WHEN spend > 0 THEN spend END), AVG(history)
    FROM dev GROUP BY recency_band, segment
    UNION ALL
    SELECT 'is_29_99', is_29_99, segment,
           COUNT(*), SUM(visit), SUM(conversion), AVG(visit), AVG(conversion),
           AVG(spend), AVG(CASE WHEN spend > 0 THEN spend END), AVG(history)
    FROM dev GROUP BY is_29_99, segment
    UNION ALL
    SELECT 'newbie', newbie_label, segment,
           COUNT(*), SUM(visit), SUM(conversion), AVG(visit), AVG(conversion),
           AVG(spend), AVG(CASE WHEN spend > 0 THEN spend END), AVG(history)
    FROM dev GROUP BY newbie_label, segment
    UNION ALL
    SELECT 'channel', channel, segment,
           COUNT(*), SUM(visit), SUM(conversion), AVG(visit), AVG(conversion),
           AVG(spend), AVG(CASE WHEN spend > 0 THEN spend END), AVG(history)
    FROM dev GROUP BY channel, segment
    UNION ALL
    SELECT 'zip_code', zip_code, segment,
           COUNT(*), SUM(visit), SUM(conversion), AVG(visit), AVG(conversion),
           AVG(spend), AVG(CASE WHEN spend > 0 THEN spend END), AVG(history)
    FROM dev GROUP BY zip_code, segment
)
SELECT dimension, subgroup, segment, n, visits, conversions,
       ROUND(visit_rate, 8) visit_rate, ROUND(conversion_rate, 8) conversion_rate,
       ROUND(rpu, 8) rpu, ROUND(arppu, 8) arppu, ROUND(history_mean, 8) history_mean
FROM agg
ORDER BY dimension, subgroup, segment;
-- END:SUBGROUP_PROFILES

-- QUERY:PREFERENCE_MATCHING
-- Mens-Womens 的组内差异（Visit/Conversion 用非合并 Wald SE；RPU 用 Welch SE），用于与回归线性对比对账
WITH dev AS (
    SELECT h.*,
           CASE WHEN h.mens = 1 AND h.womens = 0 THEN 'Mens Only'
                WHEN h.mens = 0 AND h.womens = 1 THEN 'Womens Only'
                WHEN h.mens = 1 AND h.womens = 1 THEN 'Both' ELSE 'Neither' END AS product_preference
    FROM hillstrom h
    JOIN split_indices s ON h.rowid = s.row_id + 1
    WHERE s.split = 'dev'
),
g AS (
    SELECT product_preference, segment,
           COUNT(*) n, AVG(visit) visit_rate, AVG(conversion) conversion_rate,
           AVG(spend) rpu,
           (SUM(visit * visit) - SUM(visit) * SUM(visit) / COUNT(*)) / (COUNT(*) - 1) var_visit,
           (SUM(conversion * conversion) - SUM(conversion) * SUM(conversion) / COUNT(*)) / (COUNT(*) - 1) var_conversion,
           (SUM(spend * spend) - SUM(spend) * SUM(spend) / COUNT(*)) / (COUNT(*) - 1) var_spend
    FROM dev GROUP BY product_preference, segment
)
SELECT
    m.product_preference AS subgroup,
    ROUND(m.visit_rate - w.visit_rate, 6) AS ate_visit,
    ROUND(SQRT(m.var_visit / m.n + w.var_visit / w.n), 6) AS se_visit,
    ROUND(m.conversion_rate - w.conversion_rate, 6) AS ate_conversion,
    ROUND(SQRT(m.var_conversion / m.n + w.var_conversion / w.n), 6) AS se_conversion,
    ROUND(m.rpu - w.rpu, 6) AS ate_rpu,
    ROUND(SQRT(m.var_spend / m.n + w.var_spend / w.n), 6) AS se_rpu
FROM g m JOIN g w
  ON m.product_preference = w.product_preference
 AND m.segment = 'Mens E-Mail' AND w.segment = 'Womens E-Mail'
ORDER BY m.product_preference;
-- END:PREFERENCE_MATCHING
