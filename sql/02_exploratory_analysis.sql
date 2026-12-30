-- Phase 2: 探索性数据分析 SQL（SQLite）
-- 展示层统一将原始拼写 'Surburban' 规范为 'Suburban'，raw 字段不变。

-- 模块1：历史消费金额分位数与 29.99 聚集点
SELECT '01_history_overview' AS block,
       COUNT(*) AS n, MIN(history) AS min_h, MAX(history) AS max_h,
       ROUND(AVG(history), 2) AS mean_h,
       ROUND(SUM(CASE WHEN history = 29.99 THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 4) AS pct_29_99
FROM hillstrom;

SELECT '01_top20_history' AS block, history, COUNT(*) AS n
FROM hillstrom GROUP BY history ORDER BY n DESC LIMIT 20;

-- 模块2：recency 分组与历史消费、新老客结构
SELECT '02_recency_band' AS block,
       CASE WHEN recency BETWEEN 1 AND 3 THEN '1-3月(近期)'
            WHEN recency BETWEEN 4 AND 6 THEN '4-6月(中期)'
            WHEN recency BETWEEN 7 AND 9 THEN '7-9月(较久)'
            ELSE '10-12月(长期)' END AS recency_band,
       COUNT(*) AS n,
       ROUND(AVG(history), 2) AS avg_history,
       ROUND(AVG(newbie), 4) AS newbie_rate
FROM hillstrom GROUP BY recency_band ORDER BY recency_band;

-- 模块3：商品购买偏好（数据中无 Neither，不虚构）
SELECT '03_product_preference' AS block,
       CASE WHEN mens = 1 AND womens = 0 THEN 'Mens Only'
            WHEN mens = 0 AND womens = 1 THEN 'Womens Only'
            WHEN mens = 1 AND womens = 1 THEN 'Both'
            ELSE 'Neither' END AS product_preference,
       COUNT(*) AS n, ROUND(AVG(history), 2) AS avg_history,
       ROUND(AVG(recency), 2) AS avg_recency,
       ROUND(AVG(newbie), 4) AS newbie_rate
FROM hillstrom GROUP BY product_preference ORDER BY n DESC;

-- 模块4：渠道与地域（展示层规范）
SELECT '04_channel' AS block, channel, COUNT(*) AS n,
       ROUND(AVG(history), 2) AS avg_history, ROUND(AVG(newbie), 4) AS newbie_rate
FROM hillstrom GROUP BY channel ORDER BY n DESC;

SELECT '04_region_display' AS block,
       CASE zip_code WHEN 'Surburban' THEN 'Suburban' ELSE zip_code END AS zip_display,
       COUNT(*) AS n, ROUND(AVG(history), 2) AS avg_history,
       ROUND(AVG(newbie), 4) AS newbie_rate
FROM hillstrom GROUP BY zip_display ORDER BY n DESC;

-- 模块5：总体行为漏斗（含对照组）
SELECT '05_funnel' AS block,
       COUNT(*) AS n_randomized,
       SUM(visit) AS n_visit,
       SUM(conversion) AS n_purchase,
       SUM(CASE WHEN spend > 0 THEN 1 ELSE 0 END) AS n_spend,
       ROUND(AVG(visit), 6) AS visit_rate,
       ROUND(AVG(conversion), 6) AS conversion_rate,
       ROUND(1.0 * SUM(conversion) / SUM(visit), 6) AS visit_to_purchase,
       ROUND(AVG(spend), 6) AS rpu
FROM hillstrom;

-- 模块6：结果变量零值集中度与 499 上限检查
SELECT '06_spend_diagnostics' AS block,
       ROUND(AVG(CASE WHEN spend = 0 THEN 1.0 ELSE 0 END) * 100, 4) AS zero_pct,
       SUM(CASE WHEN spend > 0 THEN 1 ELSE 0 END) AS n_positive,
       ROUND(AVG(CASE WHEN spend > 0 THEN spend END), 4) AS arppu,
       SUM(CASE WHEN spend = 499 THEN 1 ELSE 0 END) AS n_499
FROM hillstrom;
