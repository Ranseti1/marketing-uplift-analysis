-- Phase 5 预置视图：实验前用户分群画像（仅使用处理前特征，避免泄漏）
DROP VIEW IF EXISTS v_customer_segments;
CREATE VIEW v_customer_segments AS
SELECT
    CASE WHEN history < 100 THEN '1) $0 - $100'
         WHEN history < 200 THEN '2) $100 - $200'
         WHEN history < 350 THEN '3) $200 - $350'
         WHEN history < 500 THEN '4) $350 - $500'
         WHEN history < 750 THEN '5) $500 - $750'
         WHEN history < 1000 THEN '6) $750 - $1,000'
         ELSE '7) $1,000 +' END AS history_calc_band,
    history_segment,
    CASE WHEN newbie = 1 THEN 'Newbie' ELSE 'Existing' END AS lifecycle,
    CASE WHEN mens = 1 AND womens = 1 THEN 'Both'
         WHEN mens = 1 THEN 'Mens only'
         WHEN womens = 1 THEN 'Womens only'
         ELSE 'Neither' END AS category_pref,
    zip_code,
    channel,
    COUNT(*) AS n,
    AVG(recency) AS avg_recency,
    AVG(history) AS avg_history
FROM hillstrom
GROUP BY 1, 2, 3, 4, 5, 6;
