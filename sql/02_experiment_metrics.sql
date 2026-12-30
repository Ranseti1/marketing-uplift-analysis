-- Phase 4 预置视图：按组结果指标（ITT 口径，按原始随机分组）
-- 注意：本文件仅定义视图，不在 Phase 1 执行 ATE 显著性检验。

DROP VIEW IF EXISTS v_segment_metrics;
CREATE VIEW v_segment_metrics AS
SELECT
    segment,
    COUNT(*) AS n,
    SUM(visit) AS visit_users,
    AVG(visit) AS visit_rate,
    SUM(conversion) AS conversion_users,
    AVG(conversion) AS conversion_rate,
    SUM(spend) AS total_spend,
    AVG(spend) AS rpu,
    AVG(CASE WHEN spend > 0 THEN spend END) AS avg_spend_if_buy
FROM hillstrom
GROUP BY segment;

-- 与对照组的两两差异（均值差 = ATE 估计值；置信区间与检验见 src/experiment.py）
DROP VIEW IF EXISTS v_pairwise_vs_control;
CREATE VIEW v_pairwise_vs_control AS
SELECT
    t.segment AS treatment,
    c.segment AS control,
    t.visit_rate - c.visit_rate AS visit_ate,
    t.conversion_rate - c.conversion_rate AS conversion_ate,
    t.rpu - c.rpu AS rpu_ate
FROM v_segment_metrics t
CROSS JOIN v_segment_metrics c
WHERE c.segment = 'No E-Mail' AND t.segment <> 'No E-Mail';
