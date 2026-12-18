# Income Protection ERC Proxy – v2 Revised Recalibration

This folder continues the previous ERC proxy recalibration (`Income_Protection_ERC_Proxy_Databricks_Final.py` and its `outputs/` folder). The previous outputs are not changed.

## Files

| File | Purpose |
|---|---|
| `Income_Protection_ERC_Proxy_v2_Revised_Recalibration.py` | **Primary deliverable.** A self-contained Databricks notebook in source format. Upload it to the data-lake folder that holds the recalibration inputs and choose *Run all*. |
| `Income_Protection_ERC_Proxy_v2_Revised_Recalibration.ipynb` | The same notebook in Jupyter format for review, generated from the `.py`, without outputs. |
| `reference_run/` | **Local only, not committed** (see `.gitignore`). It holds the executed notebook and all outputs from the reference run on the supplied `ERC Recalibration.zip`. It contains actual capital figures and fitted results, so it is kept out of this public repository. |

## How to run (Databricks)

1. Put the `.py` file in the same folder as `ERC_Fit_Data_RP_Recalibrated.csv`, `ERC_Fit_Data_NLP_Recalibrated.csv`, `ERC_Run_Mapping.csv` and `ERC_Recalibration_Data_Validation.xlsx`. The folder can be a Workspace folder, a Unity Catalog Volume, `dbfs:/` or `abfss://`.
2. *Run all.* The input folder is inferred from the notebook's location. To override it, use the `ERC_INPUT_DIR` environment variable, the `input_dir` widget, or `INPUT_DIR_OVERRIDE` in Section 0.
3. Outputs go to a new sub-folder, `outputs_v2_revised_recalibration/`: 37 CSV tables, 21 charts, a summary workbook, a live-formula Excel calculator, the model file and metadata. The previous `outputs/` folder is only read, for comparison.
4. Run time is about 5–10 minutes. It needs `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `openpyxl` and `joblib`, all standard on Databricks Runtime.

## Summary of the review

**Kept from the previous work.** The data load and checks, the `log(VaR)` target, the seven `ln(1+x)` cashflow drivers, the rating factors, and the 75/25 holdout by pricing run.

**Corrected.**
1. *Validation.* One of the previous 4 folds held out both training STIP1 runs, which penalised the regression models. The primary validation is now leave-one-pricing-run-out, with model-point-grouped CV and the untouched holdout as independent checks.
2. *Random Forest.* Its in-sample WAPE (2.5%) is less than half its independent WAPE (5.6%). The previous calibration factors and the "before" fit were computed from those in-sample predictions. On unseen model points it is less accurate than the recommended model. It responds to inputs as a step function, and with about 265,000 tree nodes it cannot be reproduced in Excel.
3. *Calibration identifier and grain.* Factors are by `ERC_Run`, never by the shared pricing `Run`. They are set for every projection year and calculated separately for each term cohort.

**Recommended model.** E2, the Spline-Interaction Ridge: restricted cubic splines, driver products, rating factors and rating-factor × driver slopes. That is 176 terms plus an intercept, evaluated in Excel as one `SUMPRODUCT`. Independent WAPE:

| Validation | E2 | Previous Spline Ridge (E) | Random Forest (benchmark) |
|---|---|---|---|
| Leave-one-pricing-run-out | 7.0% | 12.6% | 5.6% |
| Unseen model points | 8.3% | 14.9% | 10.6% |
| Untouched holdout runs | 6.3% | 11.3% | 5.7% |

Term, Term Remaining and projection year are not predictors. One pooled RP + NLP model predicts better than separate models. The RP-only fields help a separate RP model but add nothing to the pooled model. They are not used, and NLP values are never set to zero.

**Calibration.** The factor for group *g* is `C_g = Σ Weight·Actual / Σ Weight·Proxy`, calculated for each `ERC_Run × Year × Term cohort` (2,400 factors). Every one of the 1,280 `ERC_Run × Year` aggregates reconciles exactly (maximum difference about 1e-14).
- With `ERC_Run × Year` factors alone, the small term-10 cohort (entry age 55) is pushed further from its own capital. The term-cohort split removes this.
- On model points the model never saw, the recommended factors halve the scenario-year error (2.9% → 1.2%) and improve model-point WAPE (8.44% → 8.04%). The structure is therefore genuine, not overfitting.

**Cross-subsidy.** Offsetting error, as a percentage of capital, before → after calibration:

| Level | Before | After |
|---|---|---|
| Between scenarios | 1.2% | 0 |
| Between Guaranteed and Reviewable | 0.5% | 0 |
| Between projection years | 0.9% | 0 |
| Between term cohorts | 0.75% | 0 |

Gross model-point error falls from 5.1% to 4.0% of capital. Model-point WAPE falls from 6.3% to 5.7%. No business segment is mis-stated by more than 0.25% in aggregate.

**Verification.**
- An independent re-implementation from the exported specification tables reproduces all 57,600 predictions (maximum relative difference 2e-14).
- The Excel calculator, recalculated by LibreOffice, reproduces Python to 3e-14 on 576 sample rows, including the factor lookup.
- The notebook stops if any scenario-year does not reconcile.

## Open items for sign-off

- Confirm with the owner of the ERC aggregation that the reported scenario capital is `Σ Weight × VaR`. If it is not, set `AGGREGATION_BASIS = None` and re-run.
- Review the 27 factors outside 0.85–1.15. Most are in the end-of-term years of the Level / NRA scenarios.
- There is a residual within-scenario sex pattern in the Level / STIP2 and Level / NRA scenarios (female over-stated, male under-stated). It is a raw-model limitation present before calibration and is a candidate for the next refinement.
- The proxy captures the joint effect of the drivers. Do not use it to attribute capital to a single driver moved in isolation.
- The exploratory notebook and earlier reports were not in the supplied package. Continuity with them is based on the structure described in the previous recalibration script.

---

# v3 – accuracy at model-point-year (projection) level

`Income_Protection_ERC_Proxy_v3_Row_Level_Proxy.py` (Databricks source; `.ipynb` is the output-free copy) targets the accuracy of each individual projection rather than aggregates. Outputs go to `outputs_v3_row_level_proxy/`.

**Finding.** The v2 model (E2) reconciles aggregates but is only ~6% accurate per projection (mean absolute % error; ~55% of rows within ±5%). Its error is systematic (year-to-year error correlation 0.83; Guaranteed/Reviewable 0.85), and none of the unused cashflow columns improves it, so the cause is functional form, not missing inputs.

**Model.** E2 regression backbone plus the average of three small `tanh` networks (2×32 units) fitted to E2's residual. Deterministic (fixed seeds, frozen weights) and reproducible in Excel with `LN`, `TANH`, `SUMPRODUCT`, `EXP`. Selected by a pre-stated rule (beat E2 on mean, median and tail in all three tests; no worse worst fold; minimise worst-case MAPE), not by lowest WAPE.

| Mean / median / P95 error per projection | E2 | Selected |
|---|---|---|
| Unseen pricing runs (LORO, 12 runs) | 5.9% / 4.4% / 16.3% | 2.4% / 1.7% / 6.7% |
| Unseen model points | 6.5% / 4.7% / 18.5% | 3.6% / 2.6% / 10.2% |
| Untouched holdout runs | 6.1% / 4.5% / 17.1% | 3.2% / 2.2% / 9.6% |

Calibration (`ERC_Run × Year × Term`) improves aggregates but, applied to unseen model points, makes individual projections worse (row MAPE 3.6% → 4.3%); use the raw prediction for projection-level work. The Excel calculator reproduces Python to 3e-14 (LibreOffice recalculation, 576 rows). Executed outputs are kept local in the git-ignored `reference_run/`.

---

# v4 – earlier method versus an improved proxy

`Income_Protection_ERC_Proxy_v4_Earlier_Method_vs_Improved.py` (and output-free `.ipynb`) re-fits the models of the earlier `01/02/03` notebooks (unweighted, log-linear in cashflow drivers, policy-level 75/25 split stratified by deferred period, seed 42, EOY sums at risk), then a ladder of improvements (all drivers, interactions, rating factors, splines and factor slopes, neural-network correction). Deferred Period and Benefit Period are **not** predictors anywhere; they only split the results, for all business, Guaranteed, Reviewable, RP and NLP. Five error measures (MAPE, median APE, WAPE, within ±5%, PV VaR MAPE), each explained before use.

| Mean error per projection | Best earlier model (E3) | Selected (N5) |
|---|---|---|
| Test A – unseen model points | 16.4% | 1.2% |
| Test B – unseen pricing runs | 17.8% | 6.7% |

The target is `ln(1+VaR)` (Section 3.0 explains why not VaR or `ln(VaR)`). Test A is the best case; Test B is the guide for a genuinely new product configuration. No calibration in this version. Executed outputs stay local in the git-ignored `reference_run/`.

---

# v5 – a short stepwise formula plus boosted trees

`Income_Protection_ERC_Proxy_v5_Stepwise_Plus_Boosted_Trees.py` (and output-free `.ipynb`) is written as a self-contained first-run notebook. Outputs go to `outputs_stepwise_plus_boosted_trees/`.

- **Part 1:** 5 terms + intercept chosen by forward stepwise selection from the 7 cashflow drivers and their 28 products (the bend of the error curve; about 80% of the achievable improvement from 14% of the terms).
- **Part 2:** gradient-boosted trees (200 trees, learning rate 0.1) on the Part 1 residual, using the drivers and rating factors. Every tree is a set of `IF` rules, exported to Excel. Depths 1–6 are compared on both tests; the depth of the final model is set in one cell (`CHOSEN_TREE_DEPTH`, Section 6.3). `None` uses the recommended depth.
- Target `ln(1+VaR)`; Section 3.1 explains why not `ln(VaR)`, with the direct comparison in Sections 5.4 and 7.5 (`ln(VaR)` is marginally more accurate; `ln(1+VaR)` is kept for robustness to zero capital and consistency with the drivers).
- Section 9: ten repeats of fit-on-80% / test-on-20% (by policy, stratified by deferred period) of the whole final-model fit: mean error 3.2% (3.0–3.6%), 79.9% within ±5% (77–82%).
- No `Weight`, no RP-only fields, no Deferred Period or Benefit Period as predictors; no structural-checks section.

| Mean error per projection | Best earlier model (E3) | Part 1 alone | Part 1 + trees (depth 6) |
|---|---|---|---|
| Test A – unseen model points | 16.4% | 13.4% | 3.2% |
| Test B – unseen pricing runs (a benefit period held out) | 17.8% | 16.6% | 9.8% |

The Excel calculator (192 rows, live nested `IF` per tree) reproduces Python to about 1e-14 under LibreOffice recalculation. Executed outputs stay local in the git-ignored `reference_run/`.

# v6 – shape inside each run, rescaled errors and cross-subsidy

`Income_Protection_ERC_Proxy_v6_Within_Run_Shape_and_Cross_Subsidy.py` (and output-free `.ipynb`) keeps the v5 final model unchanged (Part 1 + trees, depth 6, same settings and seed) and adds the tests that match how the proxy is used: a multiplier per `ERC_Run` on the PV of VaR is set outside the model, so only the shape inside a run matters. Outputs go to `outputs_v6_within_run_shape/`.

- Section 1.4: each `ERC_Run` is one combination of contract type, premium segment, benefit type and benefit period; the same 72-model-point grid in every run; entry age and term are one-to-one.
- Section 2: deferred period explains the two humps (Chart 1); Chart 3a shows relative capital inside each run by factor level, and Chart 3b by each year of term remaining within each term cohort (one attribute per column or row, each line the average over the runs in one group); Charts 3c.1–3c.5 draw VaR per unit of benefit over the remaining term with all levels of one rating factor on the same chart (log scale, one panel per benefit period × benefit type × contract type, RP and NLP added together), and show that the gaps between levels differ mainly by benefit period; Charts 4a and 4b test proxies for deferred period in the Reviewable discount and the discount by run attribute.
- Section 4.4: test (i) errors after rescaling each run to its PV of VaR; test (ii) cross-subsidy ratio by run and by each within-run factor level, including term remaining bands within each term cohort (29 levels × 32 runs = 928 cells). Tolerance 5% per run × level cell, flagged only if also beyond 2 standard errors. Held-out data only: 5-fold CV by policy and Test B.
- Section 7.6: final model 55 of 928 cells flagged on known runs (at most 1.1% of a run's PV of VaR moved; most are final-year cells with little capital), 240 on Test B (at most 3.6%), in blocks by benefit period.
- Section 7.7: alternatives built beside the final model. Separate models by contract type, benefit type or premium segment, and a Guaranteed model + Reviewable discount, give no clear gain. Adding six scale-free driver ratios to the tree inputs cuts flagged cells to 28 and 162 (NRA worse on Test B) and is recommended as the next final model, subject to its Excel calculator.

# v7 – split into exploratory analysis and model training

The v6 notebook is split into two notebooks. v6 is kept unchanged.

- `IP_ERC_Proxy_v7_1_Exploratory_Analysis` (.py / .ipynb)
  - Data checks; level of capital and its drivers (Charts 1–3).
  - Shape of each rating factor inside a run: VaR per unit of benefit by term remaining, all levels on one chart (Charts 4.1–4.5).
  - Guaranteed against Reviewable (Charts 5–6), RP against NLP (Chart 7), check against the earlier work (Charts 8–9), summary.
  - Removed from v6: Charts 3a, 3b, 4a and 6, and the relativity spread-over-runs table.
  - Run time: under a minute. Outputs go to `outputs_v7_exploratory_analysis`.
- `IP_ERC_Proxy_v7_2_Model_Training` (.py / .ipynb)
  - Starts from the choice of `ln(1 + VaR)`, then inputs, tests, Part 1, Part 2, results, pricing tests, alternatives, Excel replication and the repeated 80/20 check.
  - Same model, settings and seed as v6. Outputs go to `outputs_v7_model_training`.
  - Not yet run in this form; its commentary quotes the v6 results, which use the same code.

# v8 – model training: regression with at most 12 coefficients

`IP_ERC_Proxy_v8_Model_Training` (.py / .ipynb). v7 is kept unchanged.

- Tests on unseen model points only: whole model points held out in all 32 runs (5 folds, 5 repeats).
- Three measures: PV-weighted row error (headline), PV of VaR per scenario path, and row error by duration band (years 1–5, 6–10, 11–25, 26–40).
- Model 1 (numeric only) and Model 2 (numeric plus RP/NLP, NRA against non-NRA, term remaining and their products), each built term by term up to 12 coefficients. A coefficient must gain at least 0.25 points on the headline measure; terms with unstable signs are dropped.
- Benchmarks: the earlier E3 formula and, for reference only, the v6 formula plus trees.
- No Excel calculator in this version. Run time: a few minutes.

# v9 – model training: regression, no trees, no fixed coefficient cap

`IP_ERC_Proxy_v9_Model_Training` (.py / .ipynb). v8 is kept unchanged.

- Same tests as v8: unseen model points only, three measures.
- Model 1: numeric fields and their products. Model 2: adds product flags (RP/NLP, NRA, Guaranteed/Reviewable, Escalating/Level, sex, smoker, occupation, entry age), term remaining, and their products with each other and with the cashflow fields (160 candidates).
- Terms added one at a time up to a 40-coefficient search limit. Stop when two coefficients in a row each gain less than 0.25 points.
- Then a sign check (same sign in at least 23 of 25 refits) and a backward check (each term must be worth at least 0.05 points on unseen model points).
- A drop-input test shows what each categorical input is worth in Model 2.
- Benchmark: the earlier E3 formula. No decision trees anywhere. No Excel calculator. Run time: about 5 to 10 minutes.

# v10 – model training: v9 plus a direct check on products of factors

`IP_ERC_Proxy_v10_Model_Training` (.py / .ipynb). v9 is kept unchanged.

- Same models, settings and results as v9.
- New Section 6.2: products of factors (for example Reviewable × term remaining, NRA × term remaining, Reviewable × NRA) and three-way products (factor × term remaining × cashflow field) are added to Model 2 one at a time and measured on unseen model points.
- None reaches the 0.25-point bar; NRA × term remaining is the closest. Run time: about 7 to 12 minutes.

# v11 – model fitting, restructured in four steps

`IP_ERC_Proxy_v11_Model_Fitting` (.py / .ipynb). v10 is kept unchanged.

- Step 1: pre-recalibration model, ln(VaR) on ln(PV Commuted Claims) and ln(PV Claims), refitted on the updated data and tested on unseen model points.
- Step 2: stepwise selection, numeric only (Model 1) and numeric, categorical and products (Model 2).
- Step 3: selecting the model: 0.25-point rule, sign and backward checks, value of each input, products of factors, comparison with the pre-recalibration model.
- Step 4: the selected model in detail: actual against modelled VaR by projection year for each rating factor, PV of VaR by rating factor and by ERC scenario, over- or under-statement by year, years 1–5 by rating factor, largest path errors, error by segment.
- Run time: about 8 to 12 minutes. Outputs go to `outputs_v11_model_fitting`.

# v12 – model fitting without policyholder factors

`IP_ERC_Proxy_v12_Model_Fitting` (.py / .ipynb). v11 is kept unchanged.

- Entry age, sex, smoker status and occupation class removed as inputs; shown only as reporting cuts in Step 4.
- NLP, NRA, Reviewable and Level × term remaining always included in Model 2.
- Product flag × term remaining × cashflow field added to the stepwise candidates (114 in all).
- Selected model: Model 2, 17 coefficients.

# v13 – checks on the final model

`IP_ERC_Proxy_v13_Model_Fitting` (.py / .ipynb). v12 is kept unchanged.

- Steps 1–4 as v12.
- Step 5 (Section 8): cross-validation of the final model with its terms fixed (fitting data against unseen model points, 5 repeats), and the single model against models split by Reviewable/Guaranteed, NLP/RP and 2 × 2, each segment model with the same terms and its own coefficients.
- Outputs go to `outputs_v13_model_fitting`.
