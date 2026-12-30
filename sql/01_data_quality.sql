-- Phase 1: Hillstrom 数据质量检查 SQL（SQLite）
-- 用法: sqlite3 data/processed/hillstrom.db < sql/01_data_quality.sql

-- 1. 规模与缺失
SELECT '01_row_count' AS check_name, COUNT(*) AS n_rows, COUNT(DISTINCT rowid) AS n_rows_distinct
FROM hillstrom;

SELECT '02_missing' AS check_name,
       SUM(CASE WHEN recency IS NULL THEN 1 ELSE 0 END) AS recency_null,
       SUM(CASE WHEN history_segment IS NULL THEN 1 ELSE 0 END) AS history_segment_null,
       SUM(CASE WHEN history IS NULL THEN 1 ELSE 0 END) AS history_null,
       SUM(CASE WHEN mens IS NULL THEN 1 ELSE 0 END) AS mens_null,
       SUM(CASE WHEN womens IS NULL THEN 1 ELSE 0 END) AS womens_null,
       SUM(CASE WHEN zip_code IS NULL THEN 1 ELSE 0 END) AS zip_code_null,
       SUM(CASE WHEN newbie IS NULL THEN 1 ELSE 0 END) AS newbie_null,
       SUM(CASE WHEN channel IS NULL THEN 1 ELSE 0 END) AS channel_null,
       SUM(CASE WHEN segment IS NULL THEN 1 ELSE 0 END) AS segment_null,
       SUM(CASE WHEN visit IS NULL THEN 1 ELSE 0 END) AS visit_null,
       SUM(CASE WHEN conversion IS NULL THEN 1 ELSE 0 END) AS conversion_null,
       SUM(CASE WHEN spend IS NULL THEN 1 ELSE 0 END) AS spend_null
FROM hillstrom;

-- 2. 完全重复行（额外重复行数）
SELECT '03_duplicates' AS check_name,
       COUNT(*) - COUNT(DISTINCT
         recency || '|' || history_segment || '|' || history || '|' || mens || '|' ||
         womens || '|' || zip_code || '|' || newbie || '|' || channel || '|' ||
         segment || '|' || visit || '|' || conversion || '|' || spend
       ) AS extra_duplicate_rows
FROM hillstrom;

-- 3. 二元变量合法性
SELECT '04_binary_validity' AS check_name,
       SUM(CASE WHEN mens NOT IN (0,1) THEN 1 ELSE 0 END) AS mens_bad,
       SUM(CASE WHEN womens NOT IN (0,1) THEN 1 ELSE 0 END) AS womens_bad,
       SUM(CASE WHEN newbie NOT IN (0,1) THEN 1 ELSE 0 END) AS newbie_bad,
       SUM(CASE WHEN visit NOT IN (0,1) THEN 1 ELSE 0 END) AS visit_bad,
       SUM(CASE WHEN conversion NOT IN (0,1) THEN 1 ELSE 0 END) AS conversion_bad
FROM hillstrom;

-- 4. 分类取值分布
SELECT '05_segment' AS check_name, segment, COUNT(*) AS n
FROM hillstrom GROUP BY segment ORDER BY n DESC;

SELECT '05_channel' AS check_name, channel, COUNT(*) AS n
FROM hillstrom GROUP BY channel ORDER BY n DESC;

SELECT '05_zip_code' AS check_name, zip_code, COUNT(*) AS n
FROM hillstrom GROUP BY zip_code ORDER BY n DESC;

SELECT '05_history_segment' AS check_name, history_segment, COUNT(*) AS n
FROM hillstrom GROUP BY history_segment ORDER BY history_segment;

-- 5. 结果变量逻辑一致性
SELECT '07_logic_consistency' AS check_name,
       SUM(CASE WHEN conversion = 1 AND spend <= 0 THEN 1 ELSE 0 END) AS conv_no_spend,
       SUM(CASE WHEN conversion = 0 AND spend > 0 THEN 1 ELSE 0 END) AS spend_no_conv,
       SUM(CASE WHEN visit = 0 AND conversion = 1 THEN 1 ELSE 0 END) AS conv_no_visit
FROM hillstrom;

-- 6. SRM 输入：各组实际样本量与期望样本量
SELECT '08_srm' AS check_name, segment, COUNT(*) AS observed,
       ROUND(CAST(COUNT(*) AS REAL) / (SELECT COUNT(*) FROM hillstrom) * 3, 4) AS expected_ratio
FROM hillstrom GROUP BY segment ORDER BY segment;

-- 7. 描述性结果概览（Phase 1 仅核对量级，不做 ATE 显著性推断）
SELECT segment,
       COUNT(*) AS n,
       ROUND(AVG(visit), 6) AS visit_rate,
       ROUND(AVG(conversion), 6) AS conversion_rate,
       ROUND(AVG(spend), 6) AS rpu,
       ROUND(AVG(CASE WHEN spend > 0 THEN spend END), 4) AS avg_spend_if_buy,
       MAX(spend) AS max_spend
FROM hillstrom
GROUP BY segment
ORDER BY segment;
