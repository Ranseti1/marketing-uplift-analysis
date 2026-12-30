# Hillstrom｜With a 20% Contact Budget, Who Should Receive the Email?

**If the budget only covers 20% of customers, can a complex machine-learning model beat a simple historical-spend ranking?**

Based on Kevin Hillstrom / MineThatData's randomized email experiment (64,000 customers), this project compares 7 customer-selection strategies and evaluates their incremental revenue and potential profit on an independent 12,800-person holdout set.

Ranking by historical spend yields an estimated **+$0.403** per customer versus random targeting at the same budget (exact +$0.4025, 95% CI [+$0.108, +$0.697], Holm p=0.0447). None of the three uplift-model-driven strategies outperforms this simple rule.

**What +$0.403 means in business terms**: it is the average revenue difference per **candidate customer**, with 12,800 candidates as the denominator (not only the 2,560 recipients). That corresponds to roughly **+$5,153** in total sample revenue difference, or about **+$2,013 per 1,000 sends**. All three are offline estimates relative to same-budget random targeting, not realized revenue.

The result gives the marketing team a low-cost, explainable baseline worth validating online before investing in personalized models.

`A/B Testing` `Causal Inference` `Uplift Modeling` `Policy Evaluation`

[One-page Executive Summary (PDF)](portfolio/executive_summary.pdf) · [Full Decision Report (PDF)](portfolio/marketing_decision_report.pdf) · [Business Case Study](portfolio/business_case_study.md) · [中文说明](README.md)

![Seven strategies under a 20% budget](assets/portfolio/fig03_budget_comparison.png)

*Fixed 2,560 sends; error bars are paired DR 95% intervals (not absolute revenue intervals). Holm adjustment applies to six secondary comparisons; B4-C vs B1 belongs to a separate primary comparison.*

---

## 01 Did the Email Campaign Create Incremental Revenue?

Using the 64,000-customer randomized three-arm experiment to separate organic purchases from campaign-driven revenue (full-sample experiment, 9 Holm-adjusted comparisons):

| Campaign arm | Incremental revenue per customer vs no email | 95% CI | Holm p |
|---|---:|---:|---:|
| No email | Baseline | — | — |
| Mens E-Mail | **+$0.770** | [+$0.485, +$1.055] | 5.82e-07 |
| Womens E-Mail | **+$0.424** | [+$0.169, +$0.680] | 0.00226 |

The revenue lift is driven mainly by higher purchase conversion (+0.681pp for Mens E-Mail), not by average order value.

![Average campaign effects with confidence intervals](assets/portfolio/fig02_average_effect.png)

## 02 Which Customers Are Worth Contacting?

> A customer who would have bought anyway may generate no incremental revenue even if they purchase after receiving an email.

On a 51,200-person development set, the project builds three families of selection rules, frozen and evaluated once on an independent 12,800-person holdout set (only 115 purchases): natural purchase propensity (B2), post-Mens-email purchase probability (B3), historical spend ranking (B1), and three personalized uplift-model strategies (B4-A/B/C). B4-A is a partially regularized revenue-uplift model, B4-B a Two-Part revenue model, B4-C a separate-arm linear T-Learner.

Uplift Modeling estimates the individual *incremental* effect of contact rather than the probability of purchase; under this sample size and noise level, cross-seed prediction stability is not the same as true individual uplift accuracy.

## 03 Is a Complex Model Worth Investing In?

Under a 20% contact budget (fixed 2,560 sends) on the independent holdout set:

- **Historical-spend ranking (B1)** yields a paired DR revenue difference of **+$0.4025** vs same-budget random targeting (B0) (95% CI [+$0.108, +$0.697], Holm p=0.0447), a secondary comparison against random targeting.
- **All three uplift-model strategies (B4-A/B/C) fall below B1** relative to B0, with 95% CIs crossing zero; B4-C is significantly worse than B1 at −$0.5340 (Holm p=0.0080).
- The holdout contains only **115 purchases**, so confidence intervals for all strategy differences are wide and estimates remain uncertain.

**Budget tiers (exploratory, not pre-specified optimization)**: historical-spend ranking beats same-budget random targeting by **+$0.215 / +$0.403 / +$0.453 / +$0.316** per candidate at 10% / 20% / 30% / 50% budgets; marginal revenue per additional send falls from **+$2.62** to **+$2.35, +$0.98, −$0.22**, turning negative beyond 30% with intervals crossing zero. The linear T-Learner trails historical-spend ranking in all four tiers (−$0.247 / −$0.534 / −$0.660 / −$0.404). See the [budget scenario chart](assets/portfolio/fig04_budget_scenarios.png).

**Decision implication:** Validate historical-spend ranking first and treat it as the business baseline that future uplift models must beat. These results only show that uplift models did not outperform this rule within the frozen models and sample at hand, not that complex models are universally inferior.

## 04 Can 80% Fewer Emails Preserve Revenue?

In the 12,800-person holdout, the 20% budget strategy sends to 2,560 customers, avoiding **10,240 emails** (80%) versus full send.

Under **scenario assumptions** of 40% gross margin and $0.05 per email (not observed business costs), B1's estimated incremental contribution profit is $0.1887 per customer versus $0.1385 for full Mens send (P1), a difference of +$0.0502 with an asymptotic 95% CI [−$0.1802, +$0.2806] crossing zero. The Bootstrap 95% CI for B1 vs P1 revenue difference also crosses zero — **revenue non-inferiority or equivalence is not established**. At current point estimates, the affordable non-negative fixed investment for an additional complex model is $0, i.e. expected gains do not yet cover extra model maintenance.

## 05 Next-Round Experiment Design

The next step is not another ranking model, but confirming under adequate power whether low-reach targeting can replace full send:

- **Randomization & frozen eligibility**: randomize at the real business `customer_id` level, stratify only on pre-experiment variables, and recompute the frozen B1 list in a new pre-experiment historical window rather than reusing old lists or scores.
- **Primary estimator**: parallel-group ITT difference in incremental contribution profit per customer; DR / regression adjustment serves only for precision and robustness. Sample size is planned from independent arm variances and a business-agreed minimum meaningful profit difference.
- **Pre-registered decision rules**: business and finance sign off on marginal send cost `c`, gross margin `g` and the non-inferiority margin before launch, registering one-sided α=0.025 with the corresponding 97.5% confidence lower bound; margins cannot be adjusted after seeing results.
- **Guardrail metrics**: unsubscribe rate, complaint rate, open rate, long-term repurchase and customer lifetime value must be instrumented in the next round, with pre-registered safety stopping or scale-down rules. See [Next Experiment Proposal](docs/next_experiment_proposal.md).

## Data Quality & Research Limitations

- **Sample and balance**: 7,634 of 64,000 rows (11.93%) belong to repeated profiles. With no unique customer identifier, the main analysis retains all rows and reports deduplication sensitivity (dropping 6,562 additional rows would inflate overall conversion by 11.42%). The sample-ratio test returned p=0.9037 and the maximum absolute standardized difference across 54 balance checks was 0.0169.
- **Inference boundary**: +$0.770 / +$0.424 come from the full randomized experiment; +$0.4025 is an offline paired DR strategy comparison on the 12,800-person holdout (secondary comparison), not a new parallel-group causal estimate; revenue equivalence and profit gains remain unproven.
- **Costs and profit**: 40% margin and $0.05 send cost are scenario assumptions; the dataset contains no unsubscribe, complaint, actual send-cost, margin or long-term customer-value fields, so actual business ROI cannot be derived.
- **Reproduction scope**: the public repository supports independent fast verification tests; a clean end-to-end rebuild of all 84 research tests has not been independently verified in the public edition (see reproduction below).

<details>
<summary>Statistical Methods & Robustness Checks</summary>

- **Full-sample ATE**: Welch t-test on revenue per user (RPU), 9 comparisons with Holm adjustment; conversion and visit rates reported separately, with CUPED and high-spend sensitivity analyses (see `reports/phase3_experiment_report.md`, `reports/phase3_cuped_results.csv`).
- **Heterogeneity & modeling**: treatment heterogeneity by historical spend, recency, product preference and channel. The 51,200-person development set is used to train and select baseline models (natural purchase probability, post-Mens-email purchase probability), partially regularized revenue-uplift model, Two-Part revenue model and separate-arm linear T-Learner.
- **Policy evaluation**: frozen one-shot evaluation on the 12,800-person holdout (115 purchases), primary DR model M4-P_A_spend, paired DR policy differences with 5,000 stratified bootstraps. B1 vs B0 Bootstrap 95% CI is [+$0.1314, +$0.7001]; B1 vs P1 revenue difference is +$0.0256 (Bootstrap 95% CI [−$0.4253, +$0.4902]). Cross-seed prediction stability (`tau_pearson_mean`) is explicitly distinguished from true individual uplift accuracy.
- **Marginal returns & break-even**: along historical-spend expansion, marginal revenue per send is $0.9794 (20%→30%), −$0.2167 (30%→50%) and −$0.1603 (50%→100%) — not strictly monotone, with wide uncertainty at high coverage. P1 break-even marginal send cost is $0.1885 (asymptotic 95% CI [−$0.0789, +$0.4559], crossing zero).

</details>

<details>
<summary>Technical Verification, Tests & Dependencies</summary>

Fast verification (no raw data, SQLite or large prediction files):

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -m "unit or portfolio"
```

GitHub Actions (`.github/workflows/ci.yml`) runs `pytest -m "unit or portfolio"` on every push and pull request.

Tests are layered by responsibility: 21 unit tests and 24 portfolio-consistency tests, totaling **45 recommended fast tests**; the full research suite has 84 tests and requires the complete reproduction below. Verified on Windows + Python 3.12: `pytest -m "unit or portfolio"` → **45 passed, 39 deselected**. All 84 tests pass in the complete local research repository; a clean end-to-end rebuild of all 84 tests has not been independently verified in the public edition. Test outputs go to temporary directories and never overwrite committed results.

Dependencies derived from an actual import scan:

- `requirements.txt`: pandas, numpy, scipy, matplotlib, seaborn, statsmodels, scikit-learn, pyarrow, joblib, ipython, nbformat, nbclient, ipykernel.
- `requirements-dev.txt`: adds pytest, pymupdf, python-pptx, pillow, reportlab.
- `requirements-portfolio.txt`: adds `pywin32; sys_platform == "win32"`. `src/convert_pptx_to_pdf.py` is an **optional Windows-only** PowerPoint-to-PDF helper; it is not part of the core analysis or test pipeline, and the finished PDFs are already committed. Linux / macOS users do not need it.

</details>

<details>
<summary>Key Documents & Result Tables</summary>

- [Final Metrics Registry](reports/final_metrics_registry.csv) (single source of truth and traceability for every public number) · [Data Dictionary](docs/data_dictionary.md) · [Metric Definitions](docs/metric_definition.md) · [Analysis Plan](docs/analysis_plan.md)
- [Decision Log](docs/decision_log.md) · [Phase 6 Validation Plan](docs/phase6_validation_plan.md) · [Phase 7 Profit Plan](docs/phase7_profit_plan.md) · [Key Methodological Lessons](docs/methodological_lessons.md)
- [A/B Experiment Report](reports/phase3_experiment_report.md) · [Holdout Validation Report](reports/phase6_validation_report.md) · [Profit & Budget Report](reports/phase7_profit_report.md)

</details>

---

## Reproduce

Run in a separate copy as scripts can rewrite reports. Fast verification (45 tests) is in "Technical Verification" above; the full research pipeline below is recommended on Python 3.12:

```bash
pip install -r requirements-portfolio.txt   # core + test/doc dependencies; pywin32 is Windows-only

# 1. Download and verify official data (MD5: a68a81291f53a14f4e29002629803ba3), extract and write SQLite
python src/load_data.py
python src/audit.py
python src/phase1_1_supplement.py           # generate dev/holdout split indices

# 2. Run stages in order (or inspect the 8 executed notebooks with embedded outputs)
python src/eda.py                           # Phase 2 exploratory analysis
python src/experiment.py                    # Phase 3 randomized experiment & ATE
python src/heterogeneity.py                 # Phase 4 treatment heterogeneity
python src/cross_validation.py              # Phase 5A cross-validation
python src/baseline_models.py
python src/phase5a_1_corrections.py
python src/uplift_models.py                 # Phase 5B uplift modeling
python src/two_part_model.py
python src/run_phase5b.py
python src/phase6_refit.py                  # Phase 6 holdout refit & frozen predictions
python src/phase6_predict.py
python src/phase6_validation.py
python src/profit_analysis.py               # Phase 7 profit & budget analysis
python src/budget_marginal_analysis.py
python src/build_final_metrics_registry.py  # Phase 8 metrics registry & portfolio deliverables
python src/build_portfolio_figures.py
python src/build_budget_scenario_figure.py  # budget scenario chart from frozen result tables
python src/build_executive_summary.py       # requires a CJK font; auto-detected, override via HILLSTROM_FONT_REGULAR / HILLSTROM_FONT_BOLD
python src/build_decision_report.py

# 3. Run all 84 tests after full reproduction
python -m pytest -m "unit or portfolio or integration"
```

> Split indices are generated locally. Exact frozen-file checks may differ across environments due to serialization.

## Repository Layout

```text
├── portfolio/            One-page summary, 10-page report PDF/PPTX, case study
├── assets/               Fig1–Fig47 + 6 portfolio figures (PNG 180dpi + SVG)
├── notebooks/            8 executed notebooks with real outputs and embedded charts
├── reports/              Stage reports, aggregate CSV/JSON, final metrics registry
├── src/                  Analysis and reporting scripts (see docs/code_structure.md for role index and main path)
├── tests/                84 layered tests (pytest.ini)
├── sql/                  6 data-quality and analysis SQL files
├── docs/                 Data dictionary, metric definitions, plans, decision log, lessons, code structure guide
├── data/                 Split configuration only
├── requirements*.txt     Core / dev / full portfolio dependency tiers
└── LICENSE               MIT (original analysis, modeling and test code)
```

## Data License & Public Boundary

- The Hillstrom dataset comes from the [scikit-uplift official release](https://github.com/maks-sh/scikit-uplift-data/releases/tag/hillstrom-v1); original challenge: [MineThatData](https://blog.minethatdata.com/2008/03/). Raw customer data, SQLite database and row-level predictions/actions are governed by the original data terms and are not redistributed here.
- See [Public File Manifest](docs/public_file_manifest.md) and [Data License Notes](docs/data_license_notes.md).
- © 2026 Ranseti1. [MIT](LICENSE) covers original analysis, modeling and test code only; third-party data and portfolio figures/text are excluded.
