# Databricks notebook source
# MAGIC %md
# MAGIC # Income Protection ERC Proxy – Revised Recalibration, Goodness of Fit and Cross-Subsidisation Review
# MAGIC
# MAGIC **Version:** v2 (revised recalibration). This notebook continues the *Income Protection ERC Proxy Fitting* exploratory work and the subsequent recalibration notebook (`Income_Protection_ERC_Proxy_Databricks_Final.py`). It keeps the same narrative order:
# MAGIC
# MAGIC **Data → Exploration of VaR relationships → Feature engineering → Modelling (training/testing split, individual model specifications, model comparison) → Final model**
# MAGIC
# MAGIC and then adds the parts that the recalibration exercise needs:
# MAGIC
# MAGIC **RP versus NLP → Goodness of fit before calibration → Aggregation basis and calibration grain → Independent `ERC_Run × Year` calibration (split by term cohort) → Goodness of fit after calibration and cross-subsidisation → Excel specification → Executive summary**
# MAGIC
# MAGIC **Primary objective.** Each of the 32 independent ERC scenarios (`ERC_Run`: 16 Guaranteed and 16 Reviewable, sharing 16 pricing runs) must reproduce its own actual aggregate stochastic capital, separately for each projection year. An over-prediction in one scenario must not offset an under-prediction in another, and the reconciliation must not be bought at the cost of unreasonable model-point predictions.
# MAGIC
# MAGIC ### How to run
# MAGIC
# MAGIC 1. Upload this file to the same data-lake folder as the existing inputs (`ERC_Fit_Data_RP_Recalibrated.csv`, `ERC_Fit_Data_NLP_Recalibrated.csv`, `ERC_Run_Mapping.csv`, `ERC_Recalibration_Data_Validation.xlsx`). In a Databricks Workspace folder it imports as a notebook; in a Unity Catalog Volume it can be run as a Python script task.
# MAGIC 2. *Run all.* The input folder is inferred from the notebook/script location. Override it, if needed, with the `ERC_INPUT_DIR` environment variable, the `input_dir` notebook widget, or `INPUT_DIR_OVERRIDE` in Section 0. `abfss://`, `dbfs:/`, `/Volumes/...`, `/Workspace/...` and `/dbfs/...` locations are supported.
# MAGIC 3. All outputs are written to a **new** sub-folder, `outputs_v2_revised_recalibration/` (charts in `charts/`). The previous `outputs/` folder is read (for comparison only) and never modified.
# MAGIC 4. Expected run time on a small single-node cluster: roughly 5–10 minutes (dominated by the Random Forest benchmark). Required libraries: `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `openpyxl`, `joblib` – all standard on Databricks Runtime ML and Databricks Runtime 13+.
# MAGIC
# MAGIC ### Reading this notebook
# MAGIC
# MAGIC Each chart or key table is preceded by a short note (**why / question / what to look for**) and followed by an **interpretation**. Interpretations quote the figures from the reference run (14 December 2026, input files as supplied in `ERC Recalibration.zip`); the live figures are printed by the code immediately above them. Two kinds of accuracy are kept strictly apart throughout:
# MAGIC
# MAGIC - **Independent predictive accuracy** – predictions for a pricing run or model point that the model never saw when it was fitted. This is what the proxy can genuinely do.
# MAGIC - **Post-calibration accuracy** – predictions after multiplying by factors that were calculated *from the actual stochastic capital*. Aggregate reconciliation is then exact by construction and is not evidence of predictive skill; what matters is how the calibration redistributes capital between model points.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Executive summary
# MAGIC
# MAGIC **What was done.** The previous recalibration was reviewed step by step, and the parts that were adequate were kept: data load, schema and mapping checks, the log-VaR target, the seven `ln(1+x)` cashflow drivers, the rating factors, and the 75/25 holdout by pricing run. Four parts were redone: the validation design, the model selection, the calibration design and the goodness-of-fit reporting. The calibration was rebuilt so that each of the 32 ERC scenarios reconciles **independently, for every projection year**.
# MAGIC
# MAGIC **Key findings and corrections to the previous work**
# MAGIC
# MAGIC 1. **Validation was unfair to the regression models.** In the previous 4-fold split, one fold held out both training STIP1 runs, so the ridges never saw STIP1 in that fold. The revised primary validation is leave-one-pricing-run-out (LORO), with model-point-grouped CV and the untouched holdout as independent checks.
# MAGIC 2. **The Random Forest's apparent advantage was overstated.** Its in-sample WAPE (2.5%) is less than half of its independent WAPE (5.6%). The previous calibration factors and "before" fit were computed from these in-sample predictions. On unseen model points the Forest is *less* accurate than the recommended model (WAPE 10.6% against 8.3%, bias −4.2%). Its response to a change in benefit amount is a step function, and it has about 265,000 tree nodes, so it cannot be reproduced in Excel.
# MAGIC 3. **Recommended model: E2 – Spline-Interaction Ridge.** It uses restricted cubic splines on the seven drivers, pairwise driver products, the rating factors, and rating-factor × driver slopes: 176 terms plus an intercept, evaluated in Excel as one `SUMPRODUCT`. Independent WAPE is 7.0% on LORO, 8.3% on unseen model points and 6.3% on the holdout. That is roughly half the error of the previous Spline Ridge (12.6% / 14.9% / 11.3%), and within 1.4 / −2.2 / 0.6 percentage points of the Forest. Term, term remaining and projection year are not predictors.
# MAGIC 4. **One pooled RP + NLP model is better than separate models.** It predicts the holdout runs better for every specification and both segments; separate models are unstable when fitted on only 6 runs. The RP-only fields do help a *separate* RP model, but add nothing to the pooled model. They are not used, and NLP values are never imputed as zero.
# MAGIC 5. **Calibration must be by `ERC_Run × Year`, with factors split by term cohort.**
# MAGIC    - Pricing-run factors leave the paired Guaranteed and Reviewable scenarios mis-stated in opposite directions (G/R offset 1.0% of capital).
# MAGIC    - Scenario-only factors leave individual years out by up to 27% and double the year offset.
# MAGIC    - `ERC_Run × Year` factors reconcile all 1,280 scenario-years exactly. However, they push the small term-10 cohort (entry age 55) further from its own capital: the offset between term cohorts rises from 0.75% to 1.66% of capital.
# MAGIC    - Calculating the factor separately for each term cohort within the scenario-year (2,400 factors) keeps every scenario-year exact and removes that offset. Term is used only as a calibration group, never as a predictor.
# MAGIC    - On unseen model points these factors halve the scenario-year error (2.9% → 1.2%). They bring the number of scenarios whose term-10 cohort is out by more than 5% from 15 (`ERC_Run × Year`) to 0, and improve model-point WAPE (8.44% → 8.04%). The structure is therefore genuine.
# MAGIC 6. **Cross-subsidisation is eliminated at every level the calibration controls.** Offsets fall to zero between scenarios (from 1.2% of capital), between G and R (from 0.5%), between projection years (from 0.9%) and between term cohorts (from 0.75%). Gross model-point error falls from 5.1% to 4.0% of capital (weighted). Model-point WAPE improves from 6.26% to 5.70%, and no business segment is left mis-stated by more than 0.25% in aggregate.
# MAGIC 7. **The `Weight` basis matters.** Weighted and unweighted factors differ by more than 1% for about 70% of scenario-years. The production default is `Σ Weight × VaR`; the unweighted factors are exported as an alternative.
# MAGIC
# MAGIC **Open items for sign-off**
# MAGIC
# MAGIC - Confirm with the owner of the ERC aggregation that the reported scenario capital is `Σ Weight × VaR` (Section 6.1). If it is not, set `AGGREGATION_BASIS = None` and re-run.
# MAGIC - Review the 27 factors outside 0.85–1.15 (Section 6.4). Most are at the end of term of the Level / NRA scenarios (Run01, Run05, Run17, Run21), for both the term-40 and term-25 cohorts. Some are in the term-10 cohort of several Reviewable scenarios. They reflect raw-model weaknesses that the factors correct exactly.
# MAGIC - Residual within-scenario sex pattern: female business is over-stated by about 7–8% and male business under-stated by about 4% in the Level / STIP2 scenarios, and about −3% / +4.5% in Level / NRA (Section 7.4). It is a raw-model limitation present before calibration. A Sex × benefit-period term helps only marginally and is a candidate for the next refinement.
# MAGIC - The proxy captures the *joint* effect of the cashflow drivers. It should not be used to attribute capital to a single driver moved in isolation (Section 4.7).
# MAGIC - The exploratory notebook and earlier reports were not part of the supplied package. Continuity with them is based on the structure described in the previous recalibration script.
# MAGIC
# MAGIC The live table of the same figures is produced by this run in Section 10.2 (`00_executive_summary.csv`).

# COMMAND ----------

# MAGIC %md
# MAGIC ## 0. Configuration and helpers
# MAGIC
# MAGIC All decisions that a reviewer may want to change are set here and printed. In particular:
# MAGIC
# MAGIC - `RUN_COL = "ERC_Run"` is the calibration identifier. The pricing `Run` is **never** used for calibration because it is shared by a Guaranteed and a Reviewable scenario.
# MAGIC - `AGGREGATION_BASIS = "Weight"`: aggregate capital for an ERC scenario-year is `Σ Weight × VaR` (the portfolio-mix basis). Section 6.1 sets out the evidence for this and quantifies the alternative (unweighted) basis, which is also exported. Set to `None` to switch the production basis to unweighted.
# MAGIC - `Term`, `Year`, `Term Remaining` and attained age are **not** predictors; they are used only for exploration, diagnostics and calibration grouping. Entry `Age` is a predictor.

# COMMAND ----------

# 0.1 Imports and configuration
import os
import io
import json
import shutil
import tempfile
import warnings
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, LeaveOneGroupOut
from sklearn.metrics import r2_score
import sklearn
import joblib

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 60)
pd.set_option("display.float_format", lambda v: f"{v:,.4f}")

# ---- Locations --------------------------------------------------------------
INPUT_DIR_OVERRIDE = None          # e.g. "/Volumes/catalog/schema/erc/ERC Recalibration"
OUTPUT_SUBFOLDER = "outputs_v2_revised_recalibration"
PREVIOUS_OUTPUT_SUBFOLDER = "outputs"   # read-only, used for the "previous versus revised" comparison

RP_FILE = "ERC_Fit_Data_RP_Recalibrated.csv"
NLP_FILE = "ERC_Fit_Data_NLP_Recalibrated.csv"
MAPPING_FILE = "ERC_Run_Mapping.csv"
VALIDATION_FILE = "ERC_Recalibration_Data_Validation.xlsx"
SCORING_FILE = None                # optional new batch to score with the frozen model and factors

# ---- Identifiers and target ---------------------------------------------------
TARGET_COL = "var_stochastic"
RUN_COL = "ERC_Run"                # independent ERC scenario = calibration identifier
PRICING_RUN_COL = "Run"            # shared by Guaranteed/Reviewable: validation grouping only
YEAR_COL = "Year"
MP_COL = "MP_ID"
WEIGHT_COL = "Weight"
TERM_COL = "Term"                  # policy-term cohort: calibration grouping only, never a predictor

# ---- Calibration ------------------------------------------------------------
AGGREGATION_BASIS = "Weight"       # "Weight" (recommended, see 6.1) or None (unweighted)
CALIBRATION_GRAIN = [RUN_COL, YEAR_COL, TERM_COL]   # ERC_Run × Year, split by term cohort (Section 6.2–6.3);
                                                   # every ERC_Run × Year still reconciles exactly. [RUN_COL, YEAR_COL]
                                                   # is the minimum grain that removes scenario and year cross-subsidy.
FACTOR_REVIEW_RANGE = (0.85, 1.15) # factors outside this range are flagged for actuarial review

# ---- Validation ---------------------------------------------------------------
TEST_SIZE = 0.25                   # same 25% pricing-run holdout as the previous notebook
RANDOM_STATE = 42
MODEL_POINT_CV_FOLDS = 6           # 72 model points -> 12 per fold

# ---- Models -------------------------------------------------------------------
RIDGE_ALPHA = 1.0                  # simple ridge candidates (A-E); insensitive in 0.3-8
SPLINE_KNOTS = 5                   # restricted cubic spline knots (Harrell percentiles)
E2_ALPHA_GRID = [0.3, 1.0, 3.0]    # tuned on training runs only
E2_KNOT_GRID = [4, 5, 6]
RF_PARAMS = dict(n_estimators=60, max_depth=14, min_samples_leaf=8, max_features=0.8)   # as previous notebook
GB_PARAMS = dict(n_estimators=60, learning_rate=0.04, max_depth=2, min_samples_leaf=20,
                 loss="huber", max_features=0.8)                                          # as previous notebook

# Reference (baseline) level of each rating factor for the varying-slope terms in model E2.
REFERENCE_LEVELS = {
    "Contract_Type": "Guaranteed", "Premium Segment": "NLP", "Benefit Type": "Level",
    "Benefit Period": "STIP2", "DefPeriod": "13", "Age": "40", "OccClass": "1",
    "Sex": "F", "Smoker": "N",
}

# ---- Chart palette (validated categorical slots; diverging blue <-> grey <-> red) ----
C_BEFORE, C_AFTER = "#257de0", "#f47230"      # raw proxy / calibrated proxy
C_RP, C_NLP = "#00b894", "#6a4ce2"            # premium segments
C_GUAR, C_REV = "#257de0", "#f47230"          # contract types
C_GREY = "#8c8c8c"
DIVERGING = LinearSegmentedColormap.from_list("under_over", ["#0f4a96", "#6aabf1", "#efefef", "#f08a8b", "#b3191a"])
plt.rcParams.update({
    "figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 11, "axes.labelsize": 10, "legend.frameon": False,
})

print("pandas", pd.__version__, "| numpy", np.__version__, "| scikit-learn", sklearn.__version__,
      "| matplotlib", matplotlib.__version__)


# COMMAND ----------

# 0.2 File-system helpers (Workspace, Volumes, DBFS FUSE and cloud URIs) and display helpers

_URI_PREFIXES = ("abfss://", "abfs://", "wasbs://", "s3://", "s3a://", "gs://", "dbfs:/")


def _dbutils():
    try:
        return dbutils  # noqa: F821  (defined in Databricks)
    except NameError:
        try:
            from pyspark.dbutils import DBUtils
            from pyspark.sql import SparkSession
            return DBUtils(SparkSession.builder.getOrCreate())
        except Exception:
            return None


def infer_input_dir():
    """Locate the folder holding this notebook/script and the input files."""
    if INPUT_DIR_OVERRIDE:
        return str(INPUT_DIR_OVERRIDE)
    if os.environ.get("ERC_INPUT_DIR"):
        return os.environ["ERC_INPUT_DIR"]
    du = _dbutils()
    if du is not None:
        try:
            du.widgets.text("input_dir", "")
            value = du.widgets.get("input_dir").strip()
            if value:
                return value
        except Exception:
            pass
        try:
            nb_path = du.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
            if not nb_path.startswith("/Workspace"):
                nb_path = "/Workspace" + nb_path
            return str(Path(nb_path).parent)
        except Exception:
            pass
    try:
        return str(Path(__file__).resolve().parent)
    except NameError:
        return os.getcwd()


def is_uri(path):
    return str(path).startswith(_URI_PREFIXES)


def join_path(folder, name):
    folder = str(folder).rstrip("/")
    return f"{folder}/{name}"


def fuse_path(path):
    """dbfs:/x -> /dbfs/x when the FUSE mount is available."""
    path = str(path)
    if path.startswith("dbfs:/") and os.path.isdir("/dbfs"):
        return "/dbfs/" + path[len("dbfs:/"):].lstrip("/")
    return path


_STAGING = Path(tempfile.mkdtemp(prefix="erc_v2_"))


def local_copy_for_read(path):
    """Return a local path that pandas can open; copies cloud URIs to local disk."""
    path = fuse_path(path)
    if not is_uri(path):
        return path
    du = _dbutils()
    if du is None:
        raise RuntimeError(f"Cannot read {path}: dbutils is not available outside Databricks.")
    local = _STAGING / ("in_" + Path(path).name)
    du.fs.cp(path, "file:" + str(local))
    return str(local)


def exists(path):
    path = fuse_path(path)
    if not is_uri(path):
        return os.path.exists(path)
    du = _dbutils()
    try:
        du.fs.ls(path)
        return True
    except Exception:
        return False


def _publish(local_file, rel_name):
    """Copy a locally written file to OUTPUT_DIR when OUTPUT_DIR is a cloud URI."""
    if is_uri(OUTPUT_DIR):
        _dbutils().fs.cp("file:" + str(local_file), join_path(OUTPUT_DIR, rel_name))


def out_path(rel_name):
    """Path to write an output file. Cloud URIs are staged locally then published."""
    if is_uri(OUTPUT_DIR):
        p = _STAGING / "out" / rel_name
    else:
        p = Path(fuse_path(OUTPUT_DIR)) / rel_name
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


OUTPUT_FILES = []


def save_csv(frame, name):
    p = out_path(f"{name}.csv")
    frame.to_csv(p, index=False)
    _publish(p, f"{name}.csv")
    OUTPUT_FILES.append(f"{name}.csv")


CHART_COUNTER = [0]


def save_chart(fig, slug):
    """Show the chart inline (notebook) and save it as PNG in charts/."""
    CHART_COUNTER[0] += 1
    rel = f"charts/{CHART_COUNTER[0]:02d}_{slug}.png"
    p = out_path(rel)
    fig.savefig(p, dpi=150, bbox_inches="tight")
    _publish(p, rel)
    OUTPUT_FILES.append(rel)
    try:
        plt.show()
    finally:
        plt.close(fig)


def show(frame, title=None, n=None, floatfmt=None):
    """Display a table in Databricks/Jupyter, or print it when run as a script."""
    if title:
        print(f"\n### {title}")
    view = frame if n is None else frame.head(n)
    try:
        from IPython import get_ipython
        if get_ipython() is not None:
            from IPython.display import display as _ipy_display
            _ipy_display(view)
            return
    except Exception:
        pass
    print(view.to_string(index=False))


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


INPUT_DIR = infer_input_dir()
OUTPUT_DIR = os.environ.get("ERC_OUTPUT_DIR", join_path(INPUT_DIR, OUTPUT_SUBFOLDER))
PREVIOUS_OUTPUT_DIR = join_path(INPUT_DIR, PREVIOUS_OUTPUT_SUBFOLDER)
if not is_uri(OUTPUT_DIR):
    Path(fuse_path(OUTPUT_DIR)).mkdir(parents=True, exist_ok=True)
if os.path.abspath(fuse_path(OUTPUT_DIR)) == os.path.abspath(fuse_path(PREVIOUS_OUTPUT_DIR)):
    raise ValueError("The revised output folder must differ from the previous outputs folder.")

print("Input folder :", INPUT_DIR)
print("Output folder:", OUTPUT_DIR, "(new; previous outputs are not modified)")
print("Calibration identifier:", RUN_COL, "| grain:", CALIBRATION_GRAIN, "| aggregation basis:",
      AGGREGATION_BASIS or "unweighted")


# COMMAND ----------

# MAGIC %md
# MAGIC # 1. Data
# MAGIC
# MAGIC ## 1.1 Loading the recalibration datasets
# MAGIC
# MAGIC The RP and NLP fitting files are stacked into one table. The RP file has three additional columns (`Premium scalar`, `commuted_claims`, `pv_commuted_claims`); in the stacked table these are left **missing** (not zero) for NLP rows. Section 1.4 explains why they are absent for NLP.

# COMMAND ----------

# 1.1 Load inputs
paths = {k: join_path(INPUT_DIR, v) for k, v in
         {"rp": RP_FILE, "nlp": NLP_FILE, "mapping": MAPPING_FILE, "validation": VALIDATION_FILE}.items()}
for key, p in paths.items():
    if not exists(p):
        raise FileNotFoundError(f"Missing input '{key}': {p}. Check INPUT_DIR (Section 0).")

rp = pd.read_csv(local_copy_for_read(paths["rp"]), low_memory=False)
nlp = pd.read_csv(local_copy_for_read(paths["nlp"]), low_memory=False)
run_mapping = pd.read_csv(local_copy_for_read(paths["mapping"]), low_memory=False)
validation_xlsx = pd.ExcelFile(local_copy_for_read(paths["validation"]))
validation_sheets = {s: pd.read_excel(validation_xlsx, sheet_name=s) for s in validation_xlsx.sheet_names}

RP_ONLY_FIELDS = sorted(set(rp.columns) - set(nlp.columns))
rp["_Input_Dataset"] = "RP"
nlp["_Input_Dataset"] = "NLP"
data = pd.concat([rp, nlp], ignore_index=True, sort=False)

print(f"RP rows {len(rp):,} | NLP rows {len(nlp):,} | combined {len(data):,}")
print("Columns only in the RP file:", RP_ONLY_FIELDS)
print("Validation workbook sheets:", list(validation_sheets))


# COMMAND ----------

# MAGIC %md
# MAGIC ## 1.2 Identifiers, schema and run-mapping validation
# MAGIC
# MAGIC These gates are carried over from the previous notebook unchanged, because they were correct: `ERC_Run` is the unique ERC scenario, `Run` is the pricing run shared by a Guaranteed/Reviewable pair, and every scenario must agree with `ERC_Run_Mapping.csv`. Any failure stops the notebook before modelling.

# COMMAND ----------

# 1.2 Schema and mapping checks
required_cols = [
    "Run", "ERC_Run", "Contract_Type", "Benefit Period", "MP_ID", "Age", "Term", "Sex", "Smoker",
    "OccClass", "DefPeriod", "Premium Type", "Benefit Type", "Year", "Weight", "Count",
    "PV Premiums", "PV Claims", "PV Commuted Claims", "Annual Sum at Risk Active Lives BOY",
    "Annual Sum at Risk Sick Lives BOY", "Movement: Active Sick", "Movement: Sick Recovery", TARGET_COL,
]
missing_cols = sorted(set(required_cols) - set(data.columns))
if missing_cols:
    raise ValueError(f"Fitting data is missing columns: {missing_cols}")

for frame in (data, run_mapping):
    for c in ("Run", "ERC_Run"):
        frame[c] = frame[c].astype(str).str.strip()
data[MP_COL] = data[MP_COL].astype(str).str.strip()
numeric_inputs = ["Age", "Term", "OccClass", "DefPeriod", "Year", "Weight", "Count", "PV Premiums", "PV Claims",
                  "PV Commuted Claims", "Annual Sum at Risk Active Lives BOY", "Annual Sum at Risk Sick Lives BOY",
                  "Movement: Active Sick", "Movement: Sick Recovery", TARGET_COL] + RP_ONLY_FIELDS
for c in numeric_inputs:
    data[c] = pd.to_numeric(data[c], errors="coerce")

rp_types = set(data.loc[data["_Input_Dataset"].eq("RP"), "Premium Type"].astype(str))
nlp_types = set(data.loc[data["_Input_Dataset"].eq("NLP"), "Premium Type"].astype(str))
if rp_types != {"Risk Premium"} or nlp_types != {"Level Premium"}:
    raise ValueError(f"Unexpected Premium Type values: RP {rp_types}, NLP {nlp_types}")
data["Premium Segment"] = np.where(data["Premium Type"].eq("Risk Premium"), "RP", "NLP")

if run_mapping["ERC_Run"].duplicated().any():
    raise ValueError("ERC_Run duplicated in the mapping file.")
if run_mapping["ERC_Run"].nunique() != 32 or run_mapping["Run"].nunique() != 16:
    raise ValueError("Expected 32 ERC scenarios on 16 pricing runs.")

mapping_rows = []
for _, m in run_mapping.iterrows():
    s = data.loc[data["ERC_Run"].eq(m["ERC_Run"])]
    one = lambda col, val: s[col].astype(str).nunique() == 1 and s[col].astype(str).iloc[0] == str(val)
    mapping_rows.append({
        "ERC_Run": m["ERC_Run"], "Run": m["Run"], "Contract_Type": m["Contract_Type"],
        "Premium_Code": m["Premium_Code"], "Benefit Type": m["Benefit Type"], "Benefit Period": m["Benefit Period"],
        "Rows": len(s), "Model_Points": s[MP_COL].nunique(),
        "Run_match": len(s) > 0 and one("Run", m["Run"]),
        "Contract_match": len(s) > 0 and one("Contract_Type", m["Contract_Type"]),
        "Premium_match": len(s) > 0 and one("Premium Type", m["Premium Type"]),
        "Benefit_Type_match": len(s) > 0 and one("Benefit Type", m["Benefit Type"]),
        "Benefit_Period_match": len(s) > 0 and one("Benefit Period", m["Benefit Period"]),
    })
mapping_validation = pd.DataFrame(mapping_rows)
check_cols = [c for c in mapping_validation if c.endswith("_match")]
if not mapping_validation[check_cols].all().all():
    show(mapping_validation)
    raise ValueError("Run mapping validation failed.")

key_cols = [RUN_COL, MP_COL, YEAR_COL]
if data.duplicated(key_cols).any():
    raise ValueError("Duplicate ERC_Run / MP_ID / Year keys.")
if data[TARGET_COL].isna().any() or (data[TARGET_COL] <= 0).any():
    raise ValueError("var_stochastic must be present and strictly positive (log-scale model).")
data["Term Remaining"] = data["Term"] - data[YEAR_COL] + 1       # diagnostic only
if (data["Term Remaining"] < 1).any():
    raise ValueError("Rows beyond the policy term found.")

print("All schema, key and mapping checks passed.")
print(f"{data[RUN_COL].nunique()} ERC scenarios | {data[PRICING_RUN_COL].nunique()} pricing runs | "
      f"{data[MP_COL].nunique()} model points | years {int(data[YEAR_COL].min())}-{int(data[YEAR_COL].max())}")
show(mapping_validation, "Mapping validation (first 8 scenarios)", n=8)


# COMMAND ----------

# MAGIC %md
# MAGIC ## 1.3 Data quality and scenario coverage
# MAGIC
# MAGIC **Why:** before any modelling we confirm that each scenario contains the same model-point grid and that the number of model points in force changes over the projection in a known way. This matters for calibration: a scenario-year factor in a late projection year is estimated from fewer model points.
# MAGIC
# MAGIC **What to look for:** 1,800 rows and 72 model points per scenario; 72 model points in years 1–10, 48 in years 11–25 (term-10 policies have expired) and 24 in years 26–40 (only term-40 policies remain).

# COMMAND ----------

# 1.3 Data quality and coverage
data_quality = pd.DataFrame([{
    "Dataset": lab, "Rows": len(f), "ERC_Runs": f["ERC_Run"].nunique(), "Pricing_Runs": f["Run"].nunique(),
    "Model_Points": f[MP_COL].nunique(), "Projection_Years": f[YEAR_COL].nunique(),
    "Missing_target": int(f[TARGET_COL].isna().sum()), "Duplicate_rows": int(f.duplicated().sum()),
} for lab, f in [("RP", data[data["_Input_Dataset"].eq("RP")]), ("NLP", data[data["_Input_Dataset"].eq("NLP")]),
                 ("Combined", data)]])

scenario_year_counts = (data.groupby([RUN_COL, YEAR_COL]).agg(Model_Points=(MP_COL, "nunique")).reset_index())
coverage = (scenario_year_counts.groupby(YEAR_COL)["Model_Points"].agg(["min", "max"]).reset_index())
coverage_bands = pd.DataFrame([
    {"Projection years": "1-10", "Model points per scenario-year":
        f"{coverage.loc[coverage[YEAR_COL].between(1, 10), 'min'].min()}-{coverage.loc[coverage[YEAR_COL].between(1, 10), 'max'].max()}"},
    {"Projection years": "11-25", "Model points per scenario-year":
        f"{coverage.loc[coverage[YEAR_COL].between(11, 25), 'min'].min()}-{coverage.loc[coverage[YEAR_COL].between(11, 25), 'max'].max()}"},
    {"Projection years": "26-40", "Model points per scenario-year":
        f"{coverage.loc[coverage[YEAR_COL].between(26, 40), 'min'].min()}-{coverage.loc[coverage[YEAR_COL].between(26, 40), 'max'].max()}"},
])
risk_factor_profile = pd.DataFrame([
    {"Field": c, "Values": ", ".join(sorted(data[c].astype(str).unique()))}
    for c in ["Contract_Type", "Premium Segment", "Benefit Type", "Benefit Period", "ClaimBenefitPeriod",
              "DefPeriod", "Age", "Term", "OccClass", "Sex", "Smoker", "Lapse Basis", "NRA"] if c in data
])
negative_inputs = pd.DataFrame([{"Field": c, "Negative_rows": int((data[c] < 0).sum()), "Zero_rows": int((data[c] == 0).sum())}
                                for c in ["PV Commuted Claims", "PV Claims", "PV Premiums",
                                          "Annual Sum at Risk Active Lives BOY", "Annual Sum at Risk Sick Lives BOY",
                                          "Movement: Active Sick", "Movement: Sick Recovery"]])
show(data_quality, "Data quality")
show(coverage_bands, "Model points per scenario-year")
show(risk_factor_profile, "Risk-factor values")
show(negative_inputs, "Negative / zero values in model inputs")


# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** No missing targets, duplicates or negative inputs. 768 rows have zero PV Commuted Claims and PV Premiums: these are the final policy year of 52-week deferred contracts, where no new claim can be paid within the term. They are genuine and kept; the zero is retained through `ln(1 + x)`. `ClaimBenefitPeriod`, `Lapse Basis` and `NRA` take a single value and therefore cannot be predictors.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1.4 Structural checks that drive the modelling and calibration design
# MAGIC
# MAGIC Three checks that were not made in the previous notebook, but which turn out to matter:
# MAGIC
# MAGIC 1. **Guaranteed versus Reviewable inputs.** Do the paired scenarios on a pricing run differ in their inputs, or only in the target?
# MAGIC 2. **RP-only fields.** What are `Premium scalar`, `commuted_claims` and `pv_commuted_claims`, and do they carry information that the common fields do not?
# MAGIC 3. **`Weight`.** What does it represent, and is it constant over projection years and between paired scenarios?

# COMMAND ----------

# 1.4 Structural checks
input_cols = [c for c in data.columns if c not in
              {"ERC_Run", "Contract_Type", TARGET_COL, "_Input_Dataset", "Term Remaining"}]
g_side = data[data["Contract_Type"].eq("Guaranteed")].set_index(["Run", MP_COL, YEAR_COL]).sort_index()
r_side = data[data["Contract_Type"].eq("Reviewable")].set_index(["Run", MP_COL, YEAR_COL]).sort_index()
if not g_side.index.equals(r_side.index):
    raise ValueError("Guaranteed and Reviewable scenarios do not share the same model-point/year grid.")
gr_diff_cols = []
for c in input_cols:
    if c in ("Run", MP_COL, YEAR_COL):
        continue
    a, b = g_side[c], r_side[c]
    if pd.api.types.is_numeric_dtype(a):
        same = np.allclose(a.fillna(-999).to_numpy(float), b.fillna(-999).to_numpy(float), rtol=1e-12, atol=1e-12)
    else:
        same = (a.astype(str).to_numpy() == b.astype(str).to_numpy()).all()
    if not same:
        gr_diff_cols.append(c)
gr_ratio = (r_side[TARGET_COL] / g_side[TARGET_COL])
gr_check = pd.DataFrame([{
    "Input columns compared": len(input_cols) - 3,
    "Input columns that differ between G and R": ", ".join(gr_diff_cols) if gr_diff_cols else "none",
    "VaR ratio R/G: mean": gr_ratio.mean(), "min": gr_ratio.min(), "max": gr_ratio.max(),
}])
show(gr_check, "Guaranteed versus Reviewable: inputs and target")

rp_rows = data[data["Premium Segment"].eq("RP")]
rel = lambda a, b: float((np.abs(a - b) / np.maximum(np.abs(a), 1e-9)).max())
rp_identities = pd.DataFrame([
    {"Identity tested (RP rows)": "Written Premium = Premium scalar × commuted_claims",
     "Max relative difference": rel(rp_rows["Written Premium"], rp_rows["Premium scalar"] * rp_rows["commuted_claims"])},
    {"Identity tested (RP rows)": "PV Premiums = Premium scalar × pv_commuted_claims",
     "Max relative difference": rel(rp_rows["PV Premiums"], rp_rows["Premium scalar"] * rp_rows["pv_commuted_claims"])},
    {"Identity tested (RP rows)": "pv_commuted_claims ≈ PV Commuted Claims (correlation of logs)",
     "Max relative difference": float(1 - np.corrcoef(np.log1p(rp_rows["pv_commuted_claims"]),
                                                      np.log1p(rp_rows["PV Commuted Claims"]))[0, 1])},
    {"Identity tested (RP rows)": "Premium scalar constant over projection years within ERC_Run × MP",
     "Max relative difference": float(rp_rows.groupby([RUN_COL, MP_COL])["Premium scalar"].nunique().max() - 1)},
])
nlp_rp_fields_missing = data.loc[data["Premium Segment"].eq("NLP"), RP_ONLY_FIELDS].isna().all().all()
show(rp_identities, "RP-only fields: tested identities (differences of ~1e-15 are rounding)")
print("RP-only fields are entirely missing (not zero) on NLP rows:", bool(nlp_rp_fields_missing))

mp_level = data.drop_duplicates([RUN_COL, MP_COL])
weight_profile = pd.DataFrame([{
    "Weight constant over projection years": bool(data.groupby([RUN_COL, MP_COL])[WEIGHT_COL].nunique().max() == 1),
    "Weight identical for paired G/R scenarios": WEIGHT_COL not in gr_diff_cols,
    "Corr(Weight, Count)": float(np.corrcoef(mp_level[WEIGHT_COL], mp_level["Count"])[0, 1]),
    "Max/min Weight within a scenario": float(mp_level.groupby(RUN_COL)[WEIGHT_COL].agg(lambda s: s.max() / s.min()).max()),
    "Weight equals WeightPreAdj": bool(np.allclose(data[WEIGHT_COL], data["WeightPreAdj"])) if "WeightPreAdj" in data else None,
}])
weight_share_dp = (mp_level[mp_level[RUN_COL].eq(mp_level[RUN_COL].iloc[0])]
                   .groupby("DefPeriod")[WEIGHT_COL].sum().pipe(lambda s: s / s.sum()).rename("Share of scenario weight").reset_index())
show(weight_profile, "Weight profile")
show(weight_share_dp, "Share of total Weight by deferred period (one scenario; same pattern in all)")


# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation – what these checks change.**
# MAGIC
# MAGIC 1. **Guaranteed and Reviewable scenarios have identical inputs.** Every cashflow, exposure and rating field is the same for the paired scenarios on a pricing run; only `var_stochastic` differs (Reviewable capital is on average about 9% lower, but the ratio ranges from about 0.63 to 1.01). The *only* way a proxy can tell the two apart is through `Contract_Type` and its interactions. A model with only a `Contract_Type` main effect applies one constant G/R ratio, so any variation around it is pushed into the calibration and, if the calibration were by pricing `Run`, would offset between the two scenarios. This is the mechanism by which cross-subsidisation between Guaranteed and Reviewable scenarios arises, and it is why calibration must be by `ERC_Run`. It also confirms that validation must hold out a pricing run's two scenarios **together**: otherwise the model would see identical inputs with a near-identical target in training.
# MAGIC 2. **The RP-only fields are the RP premium-rating mechanism.** For RP business the annual premium is set as `Premium scalar × commuted_claims` (expected commuted cost of new claims × a per-model-point loading), and `PV Premiums = Premium scalar × pv_commuted_claims` exactly. NLP premiums are level and are not built this way, so the fields have no meaning for NLP: they are *not applicable*, not zero, and must not be filled with zero. For RP they are largely, but not entirely, redundant: `pv_commuted_claims` is practically identical to `PV Commuted Claims`, and `Premium scalar` is the ratio of two fields every model already uses. On the model's log scale, however, the scalar is a distinct piece of information, the RP premium loading. Section 4.9 tests whether that information improves the prediction.
# MAGIC 3. **`Weight` is a model-point portfolio-mix weight.** It is Count-based, constant over projection years, identical for paired G/R scenarios, and very uneven (a range of almost 300× within a scenario; deferred-period-13 model points carry about 65% of a scenario's weight). Whether the scenario aggregate is weighted therefore changes the calibration materially – see Section 6.1.

# COMMAND ----------

# MAGIC %md
# MAGIC # 2. Exploration of VaR relationships
# MAGIC
# MAGIC The exploratory notebook established that `log(VaR)` is a sensible modelling scale and that present values of commuted claims and claims are the dominant drivers. The charts below re-confirm this on the recalibration data and add three views that bear directly on the recalibration (Guaranteed/Reviewable ratio, RP versus NLP, and run-off). `Year`, `Term` and `Term Remaining` appear here only as diagnostics.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 1 – Distribution of log(VaR)
# MAGIC
# MAGIC **Why / question:** is VaR heavily skewed, and does a log scale give a regular distribution suitable for a log-linear (multiplicative) model?
# MAGIC **Look for:** a roughly unimodal log distribution; long tails or separate humps would indicate segments that need their own effects.

# COMMAND ----------

eda = data.copy()
eda["log_VaR"] = np.log(eda[TARGET_COL])
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
axes[0].hist(eda[TARGET_COL], bins=80, color=C_BEFORE)
axes[0].set(title="VaR (capital scale)", xlabel="var_stochastic", ylabel="Rows")
axes[1].hist(eda["log_VaR"], bins=60, color=C_BEFORE)
axes[1].set(title="log(VaR)", xlabel="log(var_stochastic)", ylabel="Rows")
fig.suptitle("Chart 1 – Distribution of stochastic VaR", y=1.02)
save_chart(fig, "var_distribution")
print(eda[TARGET_COL].describe().to_string())

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** On the capital scale VaR is extremely right-skewed (median about 200, maximum above 13,000). On the log scale it is broad but regular. This supports, as before, modelling `log(VaR)` and treating effects as multiplicative. It also means that a few large model points dominate any £-weighted error measure such as WAPE, whereas the median absolute percentage error describes the typical model point; both are reported throughout.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 2 – log(VaR) against the main cashflow drivers
# MAGIC
# MAGIC **Why / question:** how strongly does VaR follow the present values of commuted claims, claims in payment and premiums, and is the relationship straight on the log–log scale?
# MAGIC **Look for:** tight bands (strong driver), curvature (needs splines), and separate RP/NLP bands (needs premium-segment effects).

# COMMAND ----------

sample = eda.sample(n=min(8000, len(eda)), random_state=RANDOM_STATE)
drivers = [("PV Commuted Claims", "log(1 + PV Commuted Claims)"), ("PV Claims", "log(1 + PV Claims)"),
           ("PV Premiums", "log(1 + PV Premiums)")]
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
for ax, (col, lab) in zip(axes, drivers):
    for seg, colr in (("RP", C_RP), ("NLP", C_NLP)):
        s = sample[sample["Premium Segment"].eq(seg)]
        ax.scatter(np.log1p(s[col].clip(lower=0)), s["log_VaR"], s=5, alpha=0.25, color=colr, label=seg)
    ax.set(xlabel=lab, title=col)
axes[0].set_ylabel("log(VaR)")
axes[0].legend(markerscale=3)
fig.suptitle("Chart 2 – log(VaR) against the main cashflow drivers (8,000-row sample)", y=1.02)
save_chart(fig, "drivers_scatter")
driver_corr = pd.DataFrame([{"Driver": c, "Correlation with log(VaR)":
                             np.corrcoef(np.log1p(eda[c].clip(lower=0)), eda["log_VaR"])[0, 1]}
                            for c, _ in drivers + [("Annual Sum at Risk Sick Lives BOY", ""),
                                                   ("Movement: Active Sick", ""), ("Movement: Sick Recovery", "")]])
show(driver_corr, "Correlation of log(1 + driver) with log(VaR)")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** All three present values are strongly related to log(VaR) (correlations about 0.93–0.94) but the bands are curved and fan out, and RP and NLP form visibly different bands against PV Premiums. A straight-line model on one or two drivers (models A and B) therefore cannot be adequate; the model needs curvature (splines) and the ability for the slope to differ between segments. The zero-PV points at the left edge are the final-year deferred-52 rows noted in Section 1.3.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 3 – log(VaR) by business segment
# MAGIC
# MAGIC **Why / question:** do contract, premium and benefit design shift the level of capital, and by how much relative to the spread within a segment?
# MAGIC **Look for:** differences in medians (main effects) and differences in spread (effects that vary with the drivers).

# COMMAND ----------

seg_cols = ["Premium Segment", "Contract_Type", "Benefit Type", "Benefit Period", "DefPeriod"]
fig, axes = plt.subplots(1, len(seg_cols), figsize=(17, 4.2), sharey=True)
for ax, c in zip(axes, seg_cols):
    levels = sorted(eda[c].astype(str).unique(), key=lambda v: (len(v), v))
    ax.boxplot([eda.loc[eda[c].astype(str).eq(l), "log_VaR"] for l in levels], showfliers=False,
               medianprops=dict(color=C_AFTER, linewidth=2))
    ax.set_xticks(range(1, len(levels) + 1))
    ax.set_xticklabels(levels, rotation=20)
    ax.set_title(c)
axes[0].set_ylabel("log(VaR)")
fig.suptitle("Chart 3 – log(VaR) by business segment (boxes = interquartile range)", y=1.02)
save_chart(fig, "segments_boxplot")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** Deferred period and benefit period shift the level of capital clearly; premium segment and contract type shift it much less than the spread within each segment. Most of the variation is therefore explained by the cashflow drivers, and the segments act mainly by *modifying* how capital responds to those drivers. That is the justification for the varying-slope (rating factor × driver) terms in model E2.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 4 – Reviewable-to-Guaranteed capital ratio (diagnostic)
# MAGIC
# MAGIC **Why / question:** Section 1.4 showed that paired G/R scenarios have identical inputs. Is the ratio of their capital constant (so a single `Contract_Type` effect would do), or does it vary systematically?
# MAGIC **Look for:** whether the ratio moves with deferred period and with the time left to expiry. `Term Remaining` is used here only to *describe* the pattern; it is not a model input.

# COMMAND ----------

ratio_df = gr_ratio.rename("R_over_G").reset_index().merge(
    g_side.reset_index()[["Run", MP_COL, YEAR_COL, "DefPeriod", "Term", "Premium Segment"]],
    on=["Run", MP_COL, YEAR_COL])
ratio_df["Term Remaining"] = ratio_df["Term"] - ratio_df[YEAR_COL] + 1
tr_bands = [0, 1, 2, 3, 5, 10, 15, 20, 30, 40]
ratio_df["TR band"] = pd.cut(ratio_df["Term Remaining"], tr_bands)
ratio_summary = (ratio_df.groupby(["DefPeriod", "TR band"], observed=True)["R_over_G"].median().unstack("DefPeriod"))
fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
for dp, colr in zip(sorted(ratio_df["DefPeriod"].unique()), ["#257de0", "#f47230", "#00b894"]):
    axes[0].plot(range(len(ratio_summary)), ratio_summary[dp], marker="o", lw=2, color=colr, label=f"DefPeriod {dp}")
axes[0].set_xticks(range(len(ratio_summary)))
axes[0].set_xticklabels([str(b) for b in ratio_summary.index], rotation=30)
axes[0].set(xlabel="Term remaining band (years) – diagnostic only", ylabel="Median VaR ratio R / G",
            title="R/G ratio by time to expiry and deferred period")
axes[0].legend()
axes[1].hist(ratio_df["R_over_G"], bins=60, color=C_GREY)
axes[1].axvline(ratio_df["R_over_G"].mean(), color=C_AFTER, lw=2, label=f"mean {ratio_df['R_over_G'].mean():.3f}")
axes[1].set(xlabel="VaR ratio R / G (same pricing run, model point, year)", ylabel="Rows",
            title="Spread of the R/G ratio")
axes[1].legend()
fig.suptitle("Chart 4 – Reviewable versus Guaranteed capital on identical inputs", y=1.02)
save_chart(fig, "reviewable_guaranteed_ratio")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** The Reviewable discount is not constant. It is largest for 1-week deferred business and for long outstanding terms (more future premium reviews in which the insurer can respond to adverse experience) and disappears in the final policy year (ratio = 1). A proxy with a single Contract_Type multiplier would systematically overstate Reviewable capital early in the projection and understate it late (and the reverse for Guaranteed). Because PV Premiums and PV Commuted Claims shrink as the term runs off, letting the Contract_Type effect vary with these drivers captures this pattern **without** using Term or Year as predictors. Whatever the proxy still misses here is what the `ERC_Run × Year` calibration has to absorb – separately for G and R.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 5 – RP versus NLP capital for otherwise identical business
# MAGIC
# MAGIC **Why / question:** are RP and NLP so different that they need separate models, or is NLP capital a smooth transformation of RP capital for the same product, model point and year?
# MAGIC **Look for:** points tightly around a line (a common model with segment adjustments will work) versus a cloud with no structure (separate models).

# COMMAND ----------

pair_keys = ["Contract_Type", "Benefit Type", "Benefit Period", MP_COL, YEAR_COL]
rp_nlp = (data[data["Premium Segment"].eq("RP")][pair_keys + [TARGET_COL, "DefPeriod"]]
          .merge(data[data["Premium Segment"].eq("NLP")][pair_keys + [TARGET_COL]], on=pair_keys, suffixes=("_RP", "_NLP")))
rp_nlp["NLP_over_RP"] = rp_nlp[f"{TARGET_COL}_NLP"] / rp_nlp[f"{TARGET_COL}_RP"]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].scatter(rp_nlp[f"{TARGET_COL}_RP"], rp_nlp[f"{TARGET_COL}_NLP"], s=4, alpha=0.2, color=C_NLP)
lim = [rp_nlp[[f"{TARGET_COL}_RP", f"{TARGET_COL}_NLP"]].min().min(), rp_nlp[[f"{TARGET_COL}_RP", f"{TARGET_COL}_NLP"]].max().max()]
axes[0].plot(lim, lim, ls="--", color=C_GREY, lw=1.5)
axes[0].set(xscale="log", yscale="log", xlabel="RP VaR", ylabel="NLP VaR", title="Matched RP and NLP model-point-years")
for dp, colr in zip(sorted(rp_nlp["DefPeriod"].unique()), ["#257de0", "#f47230", "#00b894"]):
    axes[1].hist(rp_nlp.loc[rp_nlp["DefPeriod"].eq(dp), "NLP_over_RP"], bins=60, alpha=0.6, color=colr, label=f"DefPeriod {dp}")
axes[1].set(xlabel="NLP VaR / RP VaR", ylabel="Rows", title="Ratio by deferred period")
axes[1].legend()
fig.suptitle("Chart 5 – RP versus NLP capital on matched contract, benefit, model point and year", y=1.02)
save_chart(fig, "rp_vs_nlp")
print(rp_nlp["NLP_over_RP"].describe().to_string())

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** RP and NLP capital for the same model point and year lie close to the 45° line. The NLP/RP ratio is centred near 1 with a spread that depends on deferred period. The two premium structures change the *level and slope* of the capital relationship, not its basic shape. This points towards one pooled model with premium-segment main effects and segment-specific slopes, rather than two separate models fitted on half the data each. Section 4.9 tests this formally.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 6 – Run-off by projection year (diagnostic only)
# MAGIC
# MAGIC **Why / question:** how does aggregate capital, and the population behind it, change over the projection? This shapes the calibration: each projection year is a separate valuation date with a different model-point mix.
# MAGIC **Look for:** steps where policy cohorts expire (after years 10 and 25), which change the mix behind each scenario-year aggregate.

# COMMAND ----------

runoff = (data.assign(wVaR=data[TARGET_COL] * data[WEIGHT_COL])
          .groupby([YEAR_COL, "Contract_Type"]).agg(Weighted_VaR=("wVaR", "sum"), Unweighted_VaR=(TARGET_COL, "sum"),
                                                   Model_points=(MP_COL, "nunique")).reset_index())
fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
for ct, colr in (("Guaranteed", C_GUAR), ("Reviewable", C_REV)):
    s = runoff[runoff["Contract_Type"].eq(ct)]
    axes[0].plot(s[YEAR_COL], s["Weighted_VaR"], lw=2, color=colr, label=ct)
    axes[1].plot(s[YEAR_COL], s["Unweighted_VaR"], lw=2, color=colr, label=ct)
s = runoff[runoff["Contract_Type"].eq("Guaranteed")]
axes[2].step(s[YEAR_COL], s["Model_points"], where="mid", lw=2, color=C_GREY)
axes[0].set(title="Σ Weight × VaR (all scenarios)", xlabel="Projection year", ylabel="Aggregate VaR")
axes[1].set(title="Σ VaR, unweighted (all scenarios)", xlabel="Projection year")
axes[2].set(title="Model points in force per scenario", xlabel="Projection year", ylabel="Model points")
axes[0].legend()
fig.suptitle("Chart 6 – Run-off of aggregate capital by projection year (diagnostic, not a predictor)", y=1.02)
save_chart(fig, "runoff")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** Aggregate capital runs off smoothly within each cohort window and steps down when the term-10 and term-25 cohorts expire. The weighted and unweighted aggregates have different shapes because the weights are very uneven. The same projection year therefore represents a different mix of model points at different durations, which is why `Year` is not used as a regression slope. Instead, any year-specific error is corrected by the `ERC_Run × Year` calibration, which treats every scenario-year as its own valuation.

# COMMAND ----------

# MAGIC %md
# MAGIC # 3. Feature engineering
# MAGIC
# MAGIC **Continuous drivers (unchanged from the previous notebook).** Seven cashflow/exposure measures enter as `z = ln(1 + max(x, 0))`, which keeps genuine zeros:
# MAGIC
# MAGIC | Feature | Source field |
# MAGIC |---|---|
# MAGIC | `ln_PV_Commuted` | PV Commuted Claims |
# MAGIC | `ln_PV_Claims` | PV Claims |
# MAGIC | `ln_PV_Premiums` | PV Premiums |
# MAGIC | `ln_SAR_Active` | Annual Sum at Risk Active Lives BOY |
# MAGIC | `ln_SAR_Sick` | Annual Sum at Risk Sick Lives BOY |
# MAGIC | `ln_Active_Sick_Move` | Movement: Active Sick |
# MAGIC | `ln_Sick_Recovery` | Movement: Sick Recovery |
# MAGIC
# MAGIC **Rating factors (categorical):** Contract_Type, Premium Segment, Benefit Type, Benefit Period, DefPeriod, entry Age, OccClass, Sex, Smoker. Single-valued fields (ClaimBenefitPeriod, Lapse Basis, NRA) are dropped automatically.
# MAGIC
# MAGIC **Excluded from every model:** Term, Year, Term Remaining, attained age, and the RP-only fields (not defined for NLP; redundant for RP – Section 1.4). `Weight` and `Count` are aggregation quantities, not risk drivers, and are also excluded.
# MAGIC
# MAGIC **Spline basis – changed for Excel.** The previous Spline Ridge used scikit-learn B-splines, which require a recursive (de Boor) evaluation that is awkward to reproduce in Excel. This revision uses the mathematically equivalent family of **restricted (natural) cubic splines** written in truncated-power form. With knots `t1 < … < tK` (at the 5th, 27.5th, 50th, 72.5th and 95th percentiles of the fitting data for K = 5), each driver `z` gets basis terms, for j = 1..K−2:
# MAGIC
# MAGIC `s_j(z) = [ (z−t_j)+³ − (z−t_{K−1})+³ (t_K−t_j)/(t_K−t_{K−1}) + (z−t_K)+³ (t_{K−1}−t_j)/(t_K−t_{K−1}) ] / (t_K−t_1)²`
# MAGIC
# MAGIC where `(u)+ = MAX(u, 0)`. Each term is one Excel formula. The curve is cubic between knots and **linear beyond the outer knots**, so it extrapolates gently rather than explosively.
# MAGIC
# MAGIC **Ridge fitting.** All ridge-family candidates (A–E2) are fitted on an explicit design matrix. Columns are standardised for the penalty, and the coefficients are then converted back to the unstandardised terms. The final linear predictor is simply `intercept + Σ coefficient × term`, which is a single `SUMPRODUCT` in Excel.

# COMMAND ----------

# 3.1 Feature construction and the transparent ridge engine
LOG1P_FEATURES = {
    "ln_PV_Commuted": "PV Commuted Claims",
    "ln_PV_Claims": "PV Claims",
    "ln_PV_Premiums": "PV Premiums",
    "ln_SAR_Active": "Annual Sum at Risk Active Lives BOY",
    "ln_SAR_Sick": "Annual Sum at Risk Sick Lives BOY",
    "ln_Active_Sick_Move": "Movement: Active Sick",
    "ln_Sick_Recovery": "Movement: Sick Recovery",
}
NUMERIC_FEATURES = list(LOG1P_FEATURES)
CATEGORICAL_CANDIDATES = ["Contract_Type", "Premium Segment", "Benefit Type", "Benefit Period", "DefPeriod",
                          "Age", "OccClass", "Sex", "Smoker", "ClaimBenefitPeriod"]
EXCLUDED_PREDICTORS = ["Term", "Year", "Term Remaining", "Attained Age", "Weight", "Count"] + RP_ONLY_FIELDS


def make_features(frame):
    x = frame.copy()
    for out_col, src in LOG1P_FEATURES.items():
        x[out_col] = np.log1p(pd.to_numeric(x[src], errors="coerce").clip(lower=0))
    if "Premium Segment" not in x:
        x["Premium Segment"] = np.where(x["Premium Type"].astype(str).eq("Risk Premium"), "RP", "NLP")
    for c in CATEGORICAL_CANDIDATES:
        if c in x:
            x[c] = x[c].astype(str).str.strip()
    return x


model_data = make_features(data)
CATEGORICAL_FEATURES = [c for c in CATEGORICAL_CANDIDATES if c in model_data and model_data[c].nunique() > 1]
assert not set(EXCLUDED_PREDICTORS) & set(NUMERIC_FEATURES + CATEGORICAL_FEATURES)
for c, ref in REFERENCE_LEVELS.items():
    if c in CATEGORICAL_FEATURES and ref not in set(model_data[c]):
        raise ValueError(f"Reference level {ref} not found for {c}")

HARRELL_PERCENTILES = {3: [10, 50, 90], 4: [5, 35, 65, 95], 5: [5, 27.5, 50, 72.5, 95],
                       6: [5, 23, 41, 59, 77, 95], 7: [2.5, 18.33, 34.17, 50, 65.83, 81.67, 97.5]}


def rcs_term(z, knots, j):
    """Restricted cubic spline basis term j (0-based) for knots t (Harrell parameterisation)."""
    t = knots
    K = len(t)
    pos = lambda u: np.maximum(u, 0.0) ** 3
    return (pos(z - t[j]) - pos(z - t[K - 2]) * (t[K - 1] - t[j]) / (t[K - 1] - t[K - 2])
            + pos(z - t[K - 1]) * (t[K - 2] - t[j]) / (t[K - 1] - t[K - 2])) / (t[K - 1] - t[0]) ** 2


class TransparentRidge:
    """Ridge regression on log(VaR) with an explicit, exportable term table.

    Terms: linear drivers; restricted-cubic-spline terms; optional pairwise products of drivers;
    one-hot rating factors; optional varying slopes (indicator of a non-reference level × driver);
    optional extra linear-only columns (used in Section 4.9 to test segment-specific fields).
    """
    kind = "ridge"

    def __init__(self, numeric, categorical, spline_vars=(), n_knots=5, poly=False, slope_factors=(), alpha=1.0,
                 extra_linear=()):
        self.numeric, self.categorical = list(numeric), list(categorical)
        self.spline_vars, self.n_knots, self.poly = list(spline_vars), n_knots, poly
        self.slope_factors, self.alpha = list(slope_factors), alpha
        self.extra_linear = list(extra_linear)

    def _build_terms(self, df):
        terms = []
        self.knots_ = {}
        for v in self.numeric:
            terms.append({"Type": "linear", "Var1": v})
            if v in self.spline_vars:
                k = np.unique(np.percentile(df[v].to_numpy(float), HARRELL_PERCENTILES[self.n_knots]))
                self.knots_[v] = k
                terms += [{"Type": "rcs", "Var1": v, "Knot_j": j + 1} for j in range(len(k) - 2)]
        if self.poly:
            for i, a in enumerate(self.numeric):
                for b in self.numeric[i:]:
                    terms.append({"Type": "product", "Var1": a, "Var2": b})
        self.levels_ = {c: sorted(df[c].astype(str).unique(), key=lambda s: (len(s), s)) for c in self.categorical}
        for c in self.categorical:
            terms += [{"Type": "indicator", "Var1": c, "Level": l} for l in self.levels_[c]]
        for c in self.slope_factors:
            for l in self.levels_[c]:
                if l == REFERENCE_LEVELS.get(c):
                    continue
                terms += [{"Type": "indicator_x_driver", "Var1": c, "Level": l, "Var2": v} for v in self.numeric]
        terms += [{"Type": "linear", "Var1": v} for v in self.extra_linear]
        return terms

    def _term_values(self, df, t):
        if t["Type"] == "linear":
            return df[t["Var1"]].to_numpy(float)
        if t["Type"] == "rcs":
            return rcs_term(df[t["Var1"]].to_numpy(float), self.knots_[t["Var1"]], t["Knot_j"] - 1)
        if t["Type"] == "product":
            return df[t["Var1"]].to_numpy(float) * df[t["Var2"]].to_numpy(float)
        ind = (df[t["Var1"]].astype(str).to_numpy() == t["Level"]).astype(float)
        if t["Type"] == "indicator":
            return ind
        return ind * df[t["Var2"]].to_numpy(float)

    def design(self, df):
        return np.column_stack([self._term_values(df, t) for t in self.terms_])

    def fit(self, df, y_log, sample_weight=None):
        self.terms_ = self._build_terms(df)
        X = self.design(df)
        self.mu_, self.sd_ = X.mean(0), X.std(0)
        self.sd_[self.sd_ == 0] = 1.0
        r = Ridge(alpha=self.alpha).fit((X - self.mu_) / self.sd_, y_log, sample_weight=sample_weight)
        self.coef_ = r.coef_ / self.sd_
        self.intercept_ = float(r.intercept_ - np.sum(r.coef_ * self.mu_ / self.sd_))
        return self

    def predict_log(self, df):
        return self.intercept_ + self.design(df) @ self.coef_

    def n_parameters(self):
        return len(self.terms_) + 1

    @staticmethod
    def term_name(t):
        if t["Type"] == "linear":
            return t["Var1"]
        if t["Type"] == "rcs":
            return f"rcs{t['Knot_j']}({t['Var1']})"
        if t["Type"] == "product":
            return f"{t['Var1']} × {t['Var2']}"
        if t["Type"] == "indicator":
            return f"[{t['Var1']} = {t['Level']}]"
        return f"[{t['Var1']} = {t['Level']}] × {t['Var2']}"

    def term_table(self):
        rows = [{"Term_No": 0, "Term": "Intercept", "Type": "intercept", "Var1": "", "Var2": "", "Level": "",
                 "Knot_j": np.nan, "Coefficient": self.intercept_}]
        for i, (t, b) in enumerate(zip(self.terms_, self.coef_), start=1):
            rows.append({"Term_No": i, "Term": self.term_name(t), "Type": t["Type"], "Var1": t.get("Var1", ""),
                         "Var2": t.get("Var2", ""), "Level": t.get("Level", ""), "Knot_j": t.get("Knot_j", np.nan),
                         "Coefficient": float(b)})
        return pd.DataFrame(rows)


def make_ohe():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


class TreeModel:
    """Random Forest / Gradient Boosting benchmark on the same drivers and one-hot rating factors."""
    kind = "tree"

    def __init__(self, estimator, numeric, categorical):
        self.estimator, self.numeric, self.categorical = estimator, list(numeric), list(categorical)

    def _X(self, df, fit=False):
        if fit:
            self.enc_ = make_ohe().fit(df[self.categorical].astype(str))
        return np.hstack([df[self.numeric].to_numpy(float), self.enc_.transform(df[self.categorical].astype(str))])

    def fit(self, df, y_log, sample_weight=None):
        self.estimator.fit(self._X(df, fit=True), y_log)
        return self

    def predict_log(self, df):
        return self.estimator.predict(self._X(df))

    def n_parameters(self):
        trees = (self.estimator.estimators_ if isinstance(self.estimator, RandomForestRegressor)
                 else [t[0] for t in self.estimator.estimators_])
        return int(sum(t.tree_.node_count for t in trees))

    def n_leaves(self):
        trees = (self.estimator.estimators_ if isinstance(self.estimator, RandomForestRegressor)
                 else [t[0] for t in self.estimator.estimators_])
        return int(sum(t.tree_.n_leaves for t in trees))


def fit_metrics(actual, predicted):
    a, p = np.asarray(actual, float), np.asarray(predicted, float)
    e = p - a
    ape = np.abs(e) / np.maximum(np.abs(a), 1e-12)
    return {"Rows": len(a), "WAPE": np.abs(e).sum() / a.sum(), "Bias_Pct": e.sum() / a.sum(),
            "MAE": np.abs(e).mean(), "RMSE": float(np.sqrt(np.mean(e ** 2))), "MdAPE": float(np.median(ape)),
            "P95_APE": float(np.quantile(ape, 0.95)), "R2": float(r2_score(a, p))}


def fit_and_predict(make_model, fit_df, pred_df):
    """Fit on log(VaR); retransform with a Duan smearing factor from the fitting rows only."""
    y = np.log(fit_df[TARGET_COL].to_numpy(float))
    m = make_model().fit(fit_df, y)
    smear = float(np.mean(np.exp(np.clip(y - m.predict_log(fit_df), -20, 20))))
    pred_log = m.predict_log(pred_df)
    return np.exp(np.clip(pred_log, -30, 30)) * smear, pred_log, smear, m


def cross_validate(make_model, df, folds, label=""):
    oof = np.full(len(df), np.nan)
    oof_log = np.full(len(df), np.nan)
    fold_id = np.full(len(df), -1)
    for k, (fit_idx, val_idx) in enumerate(folds, start=1):
        p, pl, _, _ = fit_and_predict(make_model, df.iloc[fit_idx], df.iloc[val_idx])
        oof[val_idx], oof_log[val_idx], fold_id[val_idx] = p, pl, k
    if np.isnan(oof).any():
        raise RuntimeError(f"Incomplete out-of-fold predictions for {label}")
    return oof, oof_log, fold_id


print("Numeric drivers:", NUMERIC_FEATURES)
print("Rating factors:", CATEGORICAL_FEATURES)
print("Excluded from all models:", EXCLUDED_PREDICTORS)

# COMMAND ----------

# MAGIC %md
# MAGIC # 4. Modelling
# MAGIC
# MAGIC ## 4.1 Training and testing split
# MAGIC
# MAGIC The same 75%/25% split **by pricing run** as the previous notebook is reproduced (`GroupShuffleSplit`, seed 42). Both scenarios on a held-out pricing run are held out together, because their inputs are identical (Section 1.4). The four held-out pricing runs are never used for fitting, smearing, tuning or model selection.

# COMMAND ----------

# 4.1 Grouped train / test split (identical to the previous notebook)
splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
train_idx, test_idx = next(splitter.split(model_data, groups=model_data[PRICING_RUN_COL]))
train_data = model_data.iloc[train_idx].reset_index(drop=True)
test_data = model_data.iloc[test_idx].reset_index(drop=True)
assert not set(train_data[PRICING_RUN_COL]) & set(test_data[PRICING_RUN_COL])
TEST_RUNS = sorted(test_data[PRICING_RUN_COL].unique())
for c in ["Premium Segment", "Benefit Type", "Benefit Period", "Contract_Type", "DefPeriod"]:
    missing_levels = set(test_data[c]) - set(train_data[c])
    if missing_levels:
        raise ValueError(f"Holdout contains {c} levels absent from training: {missing_levels}")
split_summary = pd.DataFrame([
    {"Dataset": n, "Rows": len(f), "Pricing_Runs": f[PRICING_RUN_COL].nunique(), "ERC_Scenarios": f[RUN_COL].nunique(),
     "Pricing runs (premium / benefit type / benefit period)": "; ".join(
         f"{r} ({g['Premium Segment'].iloc[0]}/{g['Benefit Type'].iloc[0]}/{g['Benefit Period'].iloc[0]})"
         for r, g in f.groupby(PRICING_RUN_COL)) if n == "Final test" else f"{f[PRICING_RUN_COL].nunique()} runs"}
    for n, f in [("Train", train_data), ("Final test", test_data)]])
show(split_summary, "Training / final test split")


# COMMAND ----------

# MAGIC %md
# MAGIC ## 4.2 Validation design – correction to the previous grouped cross-validation
# MAGIC
# MAGIC **Why:** model selection is only as good as the validation folds behind it. The 16 pricing runs are a full factorial of premium segment × benefit type × benefit period, so each pricing run is a unique *product configuration*. Holding out a pricing run tests whether the proxy can predict a product configuration it has not seen, using what it learned from the other configurations.
# MAGIC
# MAGIC **Question:** did the previous 4-fold `GroupKFold` leave every benefit period represented in every fitting fold?
# MAGIC
# MAGIC **What to look for:** any fold in which a rating-factor level is entirely absent from the fitting data. In that fold a regression model cannot estimate that level's effect, so the fold measures extrapolation to a configuration that will never arise in production (all four benefit periods are always in the fitted data). Tree models are less exposed because they lean on the cashflow drivers, so such a fold biases the comparison in their favour.

# COMMAND ----------

# 4.2 Review of the previous 4-fold design versus leave-one-pricing-run-out (LORO)
prev_folds = list(GroupKFold(n_splits=4).split(train_data, groups=train_data[PRICING_RUN_COL]))
fold_review = []
for k, (f_idx, v_idx) in enumerate(prev_folds, start=1):
    fit_part, val_part = train_data.iloc[f_idx], train_data.iloc[v_idx]
    absent = {c: sorted(set(val_part[c]) - set(fit_part[c])) for c in ["Premium Segment", "Benefit Type", "Benefit Period"]}
    fold_review.append({"Previous fold": k, "Held-out pricing runs": ", ".join(sorted(val_part[PRICING_RUN_COL].unique())),
                        "Levels absent from fitting data": "; ".join(f"{c}: {v}" for c, v in absent.items() if v) or "none"})
fold_review = pd.DataFrame(fold_review)
prev_fold_metrics_path = join_path(PREVIOUS_OUTPUT_DIR, "primary_fold_metrics.csv")
if exists(prev_fold_metrics_path):
    prev_fm = pd.read_csv(local_copy_for_read(prev_fold_metrics_path))
    prev_pivot = prev_fm.pivot(index="Fold", columns="Model", values="WAPE")
    fold_review = fold_review.merge(prev_pivot.add_prefix("Prev WAPE ").reset_index().rename(columns={"Fold": "Previous fold"}),
                                    on="Previous fold", how="left")
show(fold_review, "Previous 4-fold GroupKFold folds (training runs only)")

LORO_FOLDS = list(LeaveOneGroupOut().split(train_data, groups=train_data[PRICING_RUN_COL]))
for f_idx, v_idx in LORO_FOLDS:
    for c in ["Premium Segment", "Benefit Type", "Benefit Period"]:
        assert set(train_data.iloc[v_idx][c]) <= set(train_data.iloc[f_idx][c])
print(f"Revised primary validation: leave-one-pricing-run-out, {len(LORO_FOLDS)} folds; "
      "every fitting fold contains every rating-factor level.")


# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation and decision.** In the previous design both training STIP1 pricing runs (Run010 and Run014) fell in the same fold, so for that fold the regression models had never seen a STIP1 policy. That fold has by far the highest WAPE for the additive, interaction and spline ridges, and it inflated their overall CV error relative to the Random Forest. The revised primary validation is **leave-one-pricing-run-out (LORO)**: each of the 12 training pricing runs is predicted by a model fitted on the other 11, and every fitting fold contains every level of every rating factor. LORO is deterministic (no arbitrary fold assignment) and still holds out each Guaranteed/Reviewable pair together. The untouched 4-run holdout (Section 4.6) and the model-point-grouped validation (Section 4.5) remain as independent checks.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4.3 Individual model specifications
# MAGIC
# MAGIC | Model | Specification | Why it is in the comparison |
# MAGIC |---|---|---|
# MAGIC | **A** Single PV | log(VaR) on ln(1+PV Commuted Claims) | Baseline from the exploratory notebook |
# MAGIC | **B** Two PV | + ln(1+PV Claims) | Baseline from the exploratory notebook |
# MAGIC | **C** Enhanced additive ridge | 7 drivers (linear) + rating factors | Simplest full model |
# MAGIC | **D** Interaction ridge | C + all pairwise products/squares of the 7 drivers | Previous "Interaction Ridge" |
# MAGIC | **E** Spline ridge | C + restricted cubic splines of the 7 drivers | Previous "Spline Ridge" (Excel-friendly basis) |
# MAGIC | **E2** Spline-interaction ridge | E + pairwise driver products + **varying slopes**: each non-reference rating-factor level × each driver | Combines D and E; lets the capital response to the drivers differ by contract type, premium segment, benefit design, deferred period and underwriting class – the effects identified in Charts 3–5 |
# MAGIC | **F** Random Forest | 60 trees, depth 14, as previous notebook | Previously selected model; non-linear benchmark |
# MAGIC | **G** Gradient Boosting | as previous notebook | Benchmark only |
# MAGIC
# MAGIC All ridge models predict log(VaR). Every model uses the same drivers and rating factors and none uses Term/Year. E2's two settings (number of spline knots and ridge penalty) are chosen below by LORO on the **training runs only**; the holdout plays no part.

# COMMAND ----------

# 4.3 Model registry and E2 tuning on training runs only
ALL_CATS = CATEGORICAL_FEATURES


def spec_E2(alpha, knots):
    return lambda: TransparentRidge(NUMERIC_FEATURES, ALL_CATS, spline_vars=NUMERIC_FEATURES, n_knots=knots,
                                    poly=True, slope_factors=ALL_CATS, alpha=alpha)


e2_tuning = []
for kn in E2_KNOT_GRID:
    for al in E2_ALPHA_GRID:
        p, _, _ = cross_validate(spec_E2(al, kn), train_data, LORO_FOLDS)
        m = fit_metrics(train_data[TARGET_COL], p)
        e2_tuning.append({"Knots": kn, "Alpha": al, "LORO_WAPE": m["WAPE"], "LORO_MdAPE": m["MdAPE"], "LORO_P95_APE": m["P95_APE"]})
e2_tuning = pd.DataFrame(e2_tuning).sort_values("LORO_WAPE").reset_index(drop=True)
E2_ALPHA, E2_KNOTS = float(e2_tuning.loc[0, "Alpha"]), int(e2_tuning.loc[0, "Knots"])
show(e2_tuning, "E2 tuning grid (leave-one-pricing-run-out on training runs)")
print(f"Selected E2 settings: knots={E2_KNOTS}, alpha={E2_ALPHA}")

MODEL_SPECS = {
    "A_Single_PV_Commuted": dict(make=lambda: TransparentRidge(["ln_PV_Commuted"], [], alpha=RIDGE_ALPHA),
                                 excel="Low", family="Regression"),
    "B_Two_PV_Measures": dict(make=lambda: TransparentRidge(["ln_PV_Commuted", "ln_PV_Claims"], [], alpha=RIDGE_ALPHA),
                              excel="Low", family="Regression"),
    "C_Enhanced_Additive_Ridge": dict(make=lambda: TransparentRidge(NUMERIC_FEATURES, ALL_CATS, alpha=RIDGE_ALPHA),
                                      excel="Low", family="Regression"),
    "D_Interaction_Ridge": dict(make=lambda: TransparentRidge(NUMERIC_FEATURES, ALL_CATS, poly=True, alpha=RIDGE_ALPHA),
                                excel="Low-moderate", family="Regression"),
    "E_Spline_Ridge": dict(make=lambda: TransparentRidge(NUMERIC_FEATURES, ALL_CATS, spline_vars=NUMERIC_FEATURES,
                                                         n_knots=SPLINE_KNOTS, alpha=RIDGE_ALPHA),
                           excel="Moderate", family="Regression"),
    "E2_Spline_Interaction_Ridge": dict(make=spec_E2(E2_ALPHA, E2_KNOTS), excel="Moderate (one SUMPRODUCT)",
                                        family="Regression"),
    "F_Random_Forest": dict(make=lambda: TreeModel(RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1, **RF_PARAMS),
                                                   NUMERIC_FEATURES, ALL_CATS), excel="Very high (tree rules)", family="Tree"),
    "G_Gradient_Boosting": dict(make=lambda: TreeModel(GradientBoostingRegressor(random_state=RANDOM_STATE, **GB_PARAMS),
                                                       NUMERIC_FEATURES, ALL_CATS), excel="High (tree rules)", family="Tree"),
}
MODEL_ORDER = list(MODEL_SPECS)
FINALISTS = ["D_Interaction_Ridge", "E_Spline_Ridge", "E2_Spline_Interaction_Ridge", "F_Random_Forest"]

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** E2 is not sensitive to its settings: across the grid, LORO WAPE varies by well under one percentage point. The chosen setting is the best on training runs only and is used unchanged everywhere below.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4.4 Primary validation – leave one pricing run out (training runs)
# MAGIC
# MAGIC **Why / question:** how accurately does each candidate predict a product configuration (pricing run, both contract types) it has not seen? This is the primary selection evidence.
# MAGIC **Look for:** overall WAPE (£-weighted error), MdAPE (typical model point), the 95th percentile error (worst model points), bias, and the *spread* of WAPE across the 12 held-out runs (stability). No calibration is applied in this section.

# COMMAND ----------

# 4.4 LORO validation for all candidates
primary_rows, run_level_rows = [], []
primary_oof = {}
for name in MODEL_ORDER:
    p, pl, fid = cross_validate(MODEL_SPECS[name]["make"], train_data, LORO_FOLDS, name)
    primary_oof[name] = p
    m = fit_metrics(train_data[TARGET_COL], p)
    by_run = (pd.DataFrame({"Run": train_data[PRICING_RUN_COL], "a": train_data[TARGET_COL], "e": np.abs(p - train_data[TARGET_COL])})
              .groupby("Run").sum())
    by_run["WAPE"] = by_run["e"] / by_run["a"]
    for r, w in by_run["WAPE"].items():
        run_level_rows.append({"Model": name, "Held-out pricing run": r, "WAPE": w})
    primary_rows.append({"Model": name, **{f"LORO_{k}": v for k, v in m.items() if k != "Rows"},
                         "Run_WAPE_Max": by_run["WAPE"].max(), "Run_WAPE_Std": by_run["WAPE"].std(ddof=1)})
    print(f"{name:32s} LORO WAPE {m['WAPE']:.4f}  MdAPE {m['MdAPE']:.4f}  bias {m['Bias_Pct']:+.4f}")
primary_summary = pd.DataFrame(primary_rows)
run_level_wape = pd.DataFrame(run_level_rows)
show(primary_summary, "Primary validation: leave-one-pricing-run-out on the 12 training runs")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 7 – WAPE of each held-out pricing run, by candidate
# MAGIC
# MAGIC **Why / question:** an average can hide one product configuration that a model predicts badly. Which models are *consistently* accurate across configurations?
# MAGIC **Look for:** a low and tight column of points. A model with a good average but one outlying run is less dependable.

# COMMAND ----------

fig, ax = plt.subplots(figsize=(12, 4.5))
for i, name in enumerate(MODEL_ORDER):
    s = run_level_wape[run_level_wape["Model"].eq(name)]
    colr = C_AFTER if name == "E2_Spline_Interaction_Ridge" else (C_RP if name == "F_Random_Forest" else C_BEFORE)
    ax.scatter(np.full(len(s), i) + np.linspace(-0.15, 0.15, len(s)), s["WAPE"] * 100, s=28, color=colr, alpha=0.85)
    ax.hlines(primary_summary.loc[primary_summary["Model"].eq(name), "LORO_WAPE"] * 100, i - 0.3, i + 0.3, color="#191919", lw=2)
ax.set_xticks(range(len(MODEL_ORDER)))
ax.set_xticklabels([n.split("_")[0] for n in MODEL_ORDER])
ax.set(ylabel="WAPE of held-out pricing run (%)", xlabel="Model (black bar = overall LORO WAPE)",
       title="Chart 7 – Leave-one-pricing-run-out WAPE by held-out run")
save_chart(fig, "loro_wape_by_run")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** With honest folds, the regression models improve materially relative to the previous 4-fold results, and the ranking within the regression family is clear: splines help (E against C), driver interactions help (D against C), and combining them with varying slopes (E2) roughly halves the error of the additive model. The Random Forest remains the most accurate model at predicting an unseen product configuration, and E2 is the closest regression model to it. Single-driver baselines A and B and the under-tuned Gradient Boosting are not competitive and are not considered further.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4.5 Secondary validation – unseen model points
# MAGIC
# MAGIC **Why / question:** in production the proxy is applied within the 32 known ERC scenarios, typically to model points (or model-point mixes) that were not in the fitting grid. The relevant question is therefore also: how well does the model predict **model points it has not seen**, within configurations it has seen? The 72 model points are split into 6 groups and each group is predicted from a model fitted on the other 60 model points (all scenarios and years of a model point are held out together).
# MAGIC **Look for:** whether the ranking from Section 4.4 holds.

# COMMAND ----------

MP_FOLDS_TRAIN = list(GroupKFold(n_splits=MODEL_POINT_CV_FOLDS).split(train_data, groups=train_data[MP_COL]))
mp_rows = []
mp_oof = {}
for name in ["C_Enhanced_Additive_Ridge"] + FINALISTS:
    p, _, _ = cross_validate(MODEL_SPECS[name]["make"], train_data, MP_FOLDS_TRAIN, name)
    mp_oof[name] = p
    mp_rows.append({"Model": name, **{f"MPCV_{k}": v for k, v in fit_metrics(train_data[TARGET_COL], p).items() if k != "Rows"}})
mp_summary = pd.DataFrame(mp_rows)
show(mp_summary, "Secondary validation: model-point-grouped CV (training runs)")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** For unseen model points E2 is **more accurate than the Random Forest** in £ terms: WAPE 8.3% against 10.6%, and bias +1.0% against −4.2%. The Forest keeps a slightly lower median error (4.6% against 4.9%). So the Forest's advantage in Section 4.4 is specific to extrapolating to unseen product configurations; for the production use (new model points within known scenarios) E2 is equivalent or better.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4.6 Final independent test – the untouched 25% holdout
# MAGIC
# MAGIC Each candidate is refitted on all 12 training runs and scored on the 4 held-out pricing runs (8 ERC scenarios). This is an independent confirmation, not another tuning step.

# COMMAND ----------

holdout_rows = []
holdout_pred = {}
fitted_on_train = {}
for name in MODEL_ORDER:
    p, _, smear, m = fit_and_predict(MODEL_SPECS[name]["make"], train_data, test_data)
    holdout_pred[name], fitted_on_train[name] = p, m
    holdout_rows.append({"Model": name, **{f"Holdout_{k}": v for k, v in fit_metrics(test_data[TARGET_COL], p).items() if k != "Rows"},
                         "Smearing": smear})
holdout_summary = pd.DataFrame(holdout_rows)
show(holdout_summary, f"Final holdout test (pricing runs {', '.join(TEST_RUNS)})")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** The holdout confirms the LORO ranking. The Random Forest (5.7%) and E2 (6.3%) are the two best models. E2 is within about 0.6 percentage points of WAPE of the Forest on these runs, and well ahead of the Interaction Ridge (D, 9.9%) and the Spline Ridge (E, 11.3%).

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4.7 Random Forest: overfitting, stability and practicality
# MAGIC
# MAGIC The previous notebook selected the Random Forest. Three questions decide whether it should remain the production model:
# MAGIC
# MAGIC 1. **Overfitting:** how far is its in-sample fit from its independent accuracy?
# MAGIC 2. **Stability:** does the prediction respond smoothly and sensibly when an input changes slightly?
# MAGIC 3. **Excel practicality:** can it be implemented and independently verified in Excel formulas?

# COMMAND ----------

# 4.7a In-sample versus independent accuracy
overfit_rows = []
for name in ["D_Interaction_Ridge", "E_Spline_Ridge", "E2_Spline_Interaction_Ridge", "F_Random_Forest"]:
    m = fitted_on_train[name]
    y_tr = np.log(train_data[TARGET_COL].to_numpy(float))
    smear = float(np.mean(np.exp(y_tr - m.predict_log(train_data))))
    ins = fit_metrics(train_data[TARGET_COL], np.exp(m.predict_log(train_data)) * smear)
    overfit_rows.append({
        "Model": name, "In-sample WAPE": ins["WAPE"],
        "LORO WAPE": primary_summary.set_index("Model").loc[name, "LORO_WAPE"],
        "Model-point CV WAPE": mp_summary.set_index("Model").loc[name, "MPCV_WAPE"],
        "Holdout WAPE": holdout_summary.set_index("Model").loc[name, "Holdout_WAPE"],
        "Ratio LORO / in-sample": primary_summary.set_index("Model").loc[name, "LORO_WAPE"] / ins["WAPE"],
        "Fitted parameters / tree nodes": m.n_parameters(),
        "Leaves (trees)": m.n_leaves() if hasattr(m, "n_leaves") else np.nan,
    })
overfit_table = pd.DataFrame(overfit_rows)
show(overfit_table, "Overfitting and size assessment (models fitted on the 12 training runs)")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 8 – Response of predicted capital to a change in benefit amount
# MAGIC
# MAGIC **Why / question:** an actuary using the proxy expects capital to move smoothly and roughly proportionately when the size of the business changes. Does each model do that?
# MAGIC **Look for:** smooth curves close to the grey dashed line (capital proportional to benefit amount). Flat sections followed by jumps mean the prediction ignores the change within a range and then moves abruptly. That is undesirable for pricing, sensitivity and attribution work.
# MAGIC
# MAGIC *Construction:* three representative holdout model-point-years (one per deferred period, Guaranteed, year 5). All seven monetary inputs (PV Commuted Claims, PV Claims, PV Premiums, both sums at risk and both movements) are scaled together from −20% to +20%, with the rating factors fixed. This is what a change in benefit amount does to the inputs.
# MAGIC
# MAGIC *Why not move one driver at a time?* The drivers move together in the data. For example, ln PV Commuted Claims and ln PV Premiums have a correlation of about 0.97. A model can therefore only learn their **joint** effect. The split of that effect between individual drivers is not identified, so "one driver up, everything else fixed" is a combination the data never contains. Joint scaling is the meaningful stability test. The corresponding limitation is recorded: the proxy should not be used to attribute capital to a single cashflow driver in isolation.

# COMMAND ----------

MONETARY_INPUTS = list(LOG1P_FEATURES.values())
RESPONSE_MODELS = (("E2_Spline_Interaction_Ridge", C_AFTER), ("D_Interaction_Ridge", C_GREY), ("F_Random_Forest", C_BEFORE))
base_rows = (test_data[test_data["Contract_Type"].eq("Guaranteed") & test_data[YEAR_COL].eq(5)]
             .groupby("DefPeriod").head(1).reset_index(drop=True))
scales = np.linspace(0.8, 1.2, 81)
fig, axes = plt.subplots(1, len(base_rows), figsize=(15, 4.2), sharey=True)
response_curve_rows = []
for ax, (_, row) in zip(axes, base_rows.iterrows()):
    grid = pd.DataFrame([row] * len(scales)).reset_index(drop=True)
    for c in MONETARY_INPUTS:
        grid[c] = row[c] * scales
    grid = make_features(grid)
    ax.plot((scales - 1) * 100, (scales - 1) * 100, ls="--", lw=1, color="#bdbdbd", label="Proportional")
    for name, colr in RESPONSE_MODELS:
        lp = fitted_on_train[name].predict_log(grid)
        rel_pred = np.exp(lp - lp[40])
        ax.plot((scales - 1) * 100, (rel_pred - 1) * 100, lw=2, color=colr, label=name.split("_")[0])
        response_curve_rows.append({"Model": name, "DefPeriod": row["DefPeriod"],
                                    "Flat steps (of 80)": int(np.sum(np.abs(np.diff(lp)) < 1e-12)),
                                    "Change for +10% benefit": float(rel_pred[60] - 1),
                                    "Change for −10% benefit": float(rel_pred[20] - 1)})
    ax.set(title=f"{row[RUN_COL]} MP {row[MP_COL]} DP {row['DefPeriod']}", xlabel="Change in all monetary inputs (%)")
axes[0].set_ylabel("Change in predicted capital (%)")
axes[0].legend()
fig.suptitle("Chart 8 – Response of predicted capital to a change in benefit amount", y=1.02)
save_chart(fig, "response_curves")
show(pd.DataFrame(response_curve_rows), "Response curves for the three illustrated model points")


def capital_elasticity(model, frame, cols, factor=1.10):
    """d ln(predicted capital) / d ln(input) for a 10% increase in the listed inputs."""
    up = frame.copy()
    for c in cols:
        up[c] = up[c] * factor
    return (model.predict_log(make_features(up)) - model.predict_log(frame)) / np.log(factor)


resp_rows = []
for name, _ in RESPONSE_MODELS:
    ej = capital_elasticity(fitted_on_train[name], test_data, MONETARY_INPUTS)
    e1 = capital_elasticity(fitted_on_train[name], test_data, ["PV Commuted Claims"])
    resp_rows.append({"Model": name,
                      "Joint elasticity – median": float(np.median(ej)),
                      "Joint elasticity – 5th pct": float(np.percentile(ej, 5)),
                      "Joint elasticity – 95th pct": float(np.percentile(ej, 95)),
                      "Share of rows with joint elasticity outside 0.5–1.5": float(np.mean((ej < 0.5) | (ej > 1.5))),
                      "Share of rows not moving at all": float(np.mean(np.abs(ej) < 1e-9)),
                      "PV Commuted Claims alone – median (not identified)": float(np.median(e1)),
                      "PV Commuted Claims alone – share negative (not identified)": float(np.mean(e1 < 0))})
response_table = pd.DataFrame(resp_rows)
show(response_table, "Elasticity of predicted capital to benefit amount – all holdout model-point-years")
print("Correlation of ln PV Commuted Claims and ln PV Premiums:",
      round(float(np.corrcoef(model_data["ln_PV_Commuted"], model_data["ln_PV_Premiums"])[0, 1]), 3))

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.**
# MAGIC
# MAGIC - **Overfitting.** The Forest's in-sample WAPE (about 2.5%) is less than half of its independent WAPE (5.6% LORO), a ratio of about 2.2. For the regression models the ratio is 1.07–1.15. So the Forest's in-sample fit flatters it. This matters directly for calibration. In the previous notebook, the calibration factors and the "before/after" results were computed from the Forest's *in-sample* predictions. The factors therefore looked close to 1 and the "before" fit looked very good, but neither reflected the proxy's real predictive accuracy. The Forest's *independent* accuracy across pricing runs is still genuinely good. The problem lies in how the previous diagnostics were presented, not in a broken model.
# MAGIC - **Stability.** When the benefit amount changes, E2 and D move capital almost proportionately: E2's median elasticity is about 1.07, with 90% of holdout rows between about 0.93 and 1.21. The Forest's response is a step function: flat across wide ranges, then a jump. Its elasticity ranges from about 0.25 to 1.6 (19% of holdout rows fall outside 0.5–1.5, against none for E2), so for some model points a 10% larger benefit adds almost no capital, and for others it adds 16%. The single-driver columns illustrate the identification problem. Moving PV Commuted Claims alone gives E2 a negative median response, but that combination of inputs does not occur in the data (correlation 0.97 with PV Premiums), so the result has no actuarial meaning. It is not evidence of a wrong sign.
# MAGIC - **Practicality.** The Forest has about 265,000 tree nodes (about 133,000 leaves). It is deterministic, but reproducing and independently verifying it in Excel is not realistic. E2 has 176 terms plus an intercept and is a single `SUMPRODUCT` of transparent terms.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4.8 Spline Ridge versus Interaction Ridge
# MAGIC
# MAGIC **Question:** the previous work offered a Spline Ridge (E) and an Interaction Ridge (D) as the interpretable alternatives. Which offers the better balance, and is combining them justified?
# MAGIC
# MAGIC The table below sets the three regression finalists side by side on all three validations and on size.

# COMMAND ----------

ridge_compare = (primary_summary[["Model", "LORO_WAPE", "LORO_MdAPE", "LORO_P95_APE", "Run_WAPE_Std"]]
                 .merge(mp_summary[["Model", "MPCV_WAPE", "MPCV_MdAPE"]], on="Model")
                 .merge(holdout_summary[["Model", "Holdout_WAPE", "Holdout_MdAPE"]], on="Model"))
ridge_compare = ridge_compare[ridge_compare["Model"].isin(["D_Interaction_Ridge", "E_Spline_Ridge", "E2_Spline_Interaction_Ridge"])]
ridge_compare["Parameters"] = [fitted_on_train[m].n_parameters() for m in ridge_compare["Model"]]
show(ridge_compare, "Regression finalists")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** On its own, the Spline Ridge (E) is slightly *less* accurate than the Interaction Ridge (D): curvature in each driver separately is not enough, because the drivers act jointly (for example the premium offset depends on the level of claims cost). The combined Spline-Interaction Ridge (E2) is clearly better than both on every validation and every error measure. Its extra terms are all of the same simple types (spline terms, products of two drivers, and indicator × driver), so the Excel complexity grows in size but not in kind.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4.9 RP versus NLP: one pooled model or separate models?
# MAGIC
# MAGIC **Why / question:** RP and NLP premiums are structurally different (Section 1.4 and Chart 5). Is a pooled model with premium-segment effects sufficient, or do separate models predict better?
# MAGIC
# MAGIC The comparison uses the same validation approach as above:
# MAGIC - **Holdout:** fit on the training runs, score the 2 RP and 2 NLP holdout runs. Separate models are fitted only on their own segment's training runs.
# MAGIC - **LORO within segment:** with separate models each segment has only 6 training runs, so this also shows how fragile a model fitted on half the data becomes.
# MAGIC - **RP-specific fields:** `Premium scalar`, `commuted_claims` and `pv_commuted_claims` exist only for RP. They are tested in two ways: (i) added to a separate RP model; (ii) added to the pooled model as RP-only terms `[Premium Segment = RP] × ln(1 + field)`. In (ii) the term is switched off for NLP because the field does not exist for NLP. NLP values are **not** set to zero and the stand-alone fields stay missing for NLP, so no NLP prediction depends on an imputed value.

# COMMAND ----------

# 4.9 Pooled versus separate premium-segment models
SEG_CATS = [c for c in ALL_CATS if c != "Premium Segment"]
RP_EXTRA = {"ln_Premium_Scalar": "Premium scalar", "ln_commuted_claims": "commuted_claims", "ln_pv_commuted_claims": "pv_commuted_claims"}


def separate_spec(name, numeric=NUMERIC_FEATURES):
    if name == "D_Interaction_Ridge":
        return lambda: TransparentRidge(numeric, SEG_CATS, poly=True, alpha=RIDGE_ALPHA)
    if name == "E_Spline_Ridge":
        return lambda: TransparentRidge(numeric, SEG_CATS, spline_vars=NUMERIC_FEATURES, n_knots=SPLINE_KNOTS, alpha=RIDGE_ALPHA)
    return lambda: TransparentRidge(numeric, SEG_CATS, spline_vars=NUMERIC_FEATURES, n_knots=E2_KNOTS, poly=True,
                                    slope_factors=SEG_CATS, alpha=E2_ALPHA)


pool_rows = []
for name in ["D_Interaction_Ridge", "E_Spline_Ridge", "E2_Spline_Interaction_Ridge"]:
    for seg in ["RP", "NLP"]:
        tr_s = train_data[train_data["Premium Segment"].eq(seg)].reset_index(drop=True)
        te_mask = test_data["Premium Segment"].eq(seg).to_numpy()
        te_s = test_data[te_mask].reset_index(drop=True)
        sep_hold, _, _, _ = fit_and_predict(separate_spec(name), tr_s, te_s)
        tr_mask = train_data["Premium Segment"].eq(seg).to_numpy()
        seg_folds = list(LeaveOneGroupOut().split(tr_s, groups=tr_s[PRICING_RUN_COL]))
        sep_loro, _, _ = cross_validate(separate_spec(name), tr_s, seg_folds)
        pool_rows.append({"Model": name, "Segment": seg,
                          "Holdout WAPE – pooled": fit_metrics(te_s[TARGET_COL], holdout_pred[name][te_mask])["WAPE"],
                          "Holdout WAPE – separate": fit_metrics(te_s[TARGET_COL], sep_hold)["WAPE"],
                          "Holdout MdAPE – pooled": fit_metrics(te_s[TARGET_COL], holdout_pred[name][te_mask])["MdAPE"],
                          "Holdout MdAPE – separate": fit_metrics(te_s[TARGET_COL], sep_hold)["MdAPE"],
                          "LORO WAPE – pooled": fit_metrics(tr_s[TARGET_COL], primary_oof[name][tr_mask])["WAPE"],
                          "LORO WAPE – separate": fit_metrics(tr_s[TARGET_COL], sep_loro)["WAPE"]})
pooled_vs_separate = pd.DataFrame(pool_rows)
show(pooled_vs_separate, "Pooled versus separate RP / NLP models")

def add_rp_fields(frame):
    """RP-only fields on the log1p scale. For NLP the source fields are missing (they do not exist for NLP),
    so the stand-alone columns stay missing, and the pooled-model columns are the product
    [Premium Segment = RP] × field, which is zero for NLP *because the term does not apply*, not because
    NLP's value is assumed to be zero."""
    out = frame.copy()
    is_rp = out["Premium Segment"].eq("RP").to_numpy()
    for out_c, src in RP_EXTRA.items():
        out[out_c] = np.where(is_rp, np.log1p(out[src].clip(lower=0)), np.nan)
        out["RPx_" + out_c] = np.where(is_rp, out[out_c], 0.0)
    return out


RPX_TERMS = ["RPx_" + c for c in RP_EXTRA]
train_rp_fields, test_rp_fields = add_rp_fields(train_data), add_rp_fields(test_data)
assert train_rp_fields.loc[train_rp_fields["Premium Segment"].eq("RP"), list(RP_EXTRA)].notna().all().all()
tr_rp = train_rp_fields[train_rp_fields["Premium Segment"].eq("RP")].reset_index(drop=True)
te_rp = test_rp_fields[test_rp_fields["Premium Segment"].eq("RP")].reset_index(drop=True)
rp_loro_folds = list(LeaveOneGroupOut().split(tr_rp, groups=tr_rp[PRICING_RUN_COL]))
rp_tr_mask = train_data["Premium Segment"].eq("RP").to_numpy()
rp_te_mask = test_data["Premium Segment"].eq("RP").to_numpy()
make_pooled_rpx = lambda: TransparentRidge(NUMERIC_FEATURES, ALL_CATS, spline_vars=NUMERIC_FEATURES, n_knots=E2_KNOTS,
                                           poly=True, slope_factors=ALL_CATS, alpha=E2_ALPHA, extra_linear=RPX_TERMS)


def rp_field_row(label, fitted_on, loro_rp, hold_rp, loro_all=None, hold_all=None):
    row = {"Specification": label, "Fitted on": fitted_on,
           "LORO WAPE – RP rows": fit_metrics(tr_rp[TARGET_COL], loro_rp)["WAPE"],
           "Holdout WAPE – RP rows": fit_metrics(te_rp[TARGET_COL], hold_rp)["WAPE"],
           "Holdout MdAPE – RP rows": fit_metrics(te_rp[TARGET_COL], hold_rp)["MdAPE"],
           "LORO WAPE – all rows": np.nan, "Holdout WAPE – all rows": np.nan}
    if loro_all is not None:
        row["LORO WAPE – all rows"] = fit_metrics(train_data[TARGET_COL], loro_all)["WAPE"]
        row["Holdout WAPE – all rows"] = fit_metrics(test_data[TARGET_COL], hold_all)["WAPE"]
    return row


rp_field_rows = []
for label, nums in [("Separate RP E2 – common drivers only", NUMERIC_FEATURES),
                    ("Separate RP E2 + RP-specific fields", NUMERIC_FEATURES + list(RP_EXTRA))]:
    mk = separate_spec("E2_Spline_Interaction_Ridge", nums)
    hold, _, _, _ = fit_and_predict(mk, tr_rp, te_rp)
    loro, _, _ = cross_validate(mk, tr_rp, rp_loro_folds, label)
    rp_field_rows.append(rp_field_row(label, "6 RP training runs", loro, hold))
e2 = "E2_Spline_Interaction_Ridge"
rp_field_rows.append(rp_field_row("Pooled E2 (recommended) – common drivers only", "12 training runs (RP + NLP)",
                                  primary_oof[e2][rp_tr_mask], holdout_pred[e2][rp_te_mask],
                                  primary_oof[e2], holdout_pred[e2]))
rpx_loro, _, _ = cross_validate(make_pooled_rpx, train_rp_fields, LORO_FOLDS, "pooled E2 + RP terms")
rpx_hold, _, _, _ = fit_and_predict(make_pooled_rpx, train_rp_fields, test_rp_fields)
rp_field_rows.append(rp_field_row("Pooled E2 + [RP] × RP-specific fields", "12 training runs (RP + NLP)",
                                  rpx_loro[rp_tr_mask], rpx_hold[rp_te_mask], rpx_loro, rpx_hold))
rp_field_test = pd.DataFrame(rp_field_rows)
show(rp_field_test, "Do the RP-specific fields add predictive value? (LORO on training runs; holdout runs)")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 9 – Holdout WAPE: pooled versus separate premium-segment models
# MAGIC
# MAGIC **Why / question:** shows, for each regression finalist and segment, whether fitting RP and NLP separately would have predicted the unseen pricing runs better.
# MAGIC **Look for:** orange bars (separate) consistently below blue (pooled) would justify separate models.

# COMMAND ----------

fig, ax = plt.subplots(figsize=(11, 4.3))
labels = [f"{r.Model.split('_')[0]} – {r.Segment}" for r in pooled_vs_separate.itertuples()]
x = np.arange(len(labels))
ax.bar(x - 0.2, pooled_vs_separate["Holdout WAPE – pooled"] * 100, 0.38, color=C_BEFORE, label="Pooled RP + NLP model")
ax.bar(x + 0.2, pooled_vs_separate["Holdout WAPE – separate"] * 100, 0.38, color=C_AFTER, label="Separate model per segment")
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set(ylabel="Holdout WAPE (%)", title="Chart 9 – Pooled versus separate RP / NLP models (holdout pricing runs)")
ax.legend()
save_chart(fig, "pooled_vs_separate")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation and recommendation – pooled model.**
# MAGIC
# MAGIC - **Pooled versus separate.** For every specification and both segments, the pooled model predicts the holdout runs better than separate models. For E2: RP 6.4% against 7.5%, and NLP 6.1% against 7.5%. Under LORO the separate models become unstable; separate E2 for RP reaches 45% WAPE. With only 6 training runs per segment, a benefit period is sometimes represented by a single run, so a separate model must extrapolate. The pooled E2 already gives RP and NLP their own level *and* their own slope on every driver (premium segment × driver terms). It therefore captures the genuine structural difference while borrowing strength across segments for everything the two have in common.
# MAGIC - **RP-specific fields.** These fields do carry information for RP. Added to a *separate* RP model, they improve its holdout WAPE from about 7.5% to about 5.8%, mainly by giving it the premium loading. The same separate model, however, is unstable under LORO: 21% WAPE with the fields and 45% without, against 7.0% for the pooled model. Added to the *pooled* model as RP-only terms, they bring no improvement on either validation. On RP rows, LORO WAPE goes from 7.0% to 7.3% and holdout WAPE from 6.4% to 6.5%. The pooled model's segment-specific slopes already capture what the fields add. So the fields' value is real but is already available, more robustly, from the pooled structure.
# MAGIC - **No zero imputation.** No specification here, and none in production, fills NLP's missing RP fields with zero. In the pooled test, the RP-only terms simply do not apply to NLP rows.
# MAGIC
# MAGIC **Recommendation:** one pooled model with premium-segment main effects and segment-specific slopes, without the RP-specific fields. If a future recalibration adds more RP pricing runs (so that a separate RP model can be validated robustly), a separate RP model using the premium scalar is the natural option to revisit.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4.10 Model comparison and selection
# MAGIC
# MAGIC **Selection rule (revised).** The previous rule ("simplest model within 2% of the best CV WAPE") picked the Random Forest because no other model was within 2%. That rule ignored two requirements that are now explicit: the production model must be reproducible and verifiable with Excel formulas, and it must respond smoothly to its inputs. The revised rule is:
# MAGIC
# MAGIC 1. **Eligible:** closed-form, deterministic models that can be written as Excel formulas (the regression family A–E2).
# MAGIC 2. **Choose** the eligible model with the lowest primary (LORO) WAPE, provided the model-point-grouped CV and the holdout confirm it is the best eligible model. Where two eligible models are within 2% (relative) of each other, choose the simpler.
# MAGIC 3. **Benchmark:** report the gap to the Random Forest on all three validations, so the cost of the Excel requirement is visible.

# COMMAND ----------

model_comparison = (primary_summary.merge(mp_summary, on="Model", how="left").merge(holdout_summary, on="Model", how="left"))
model_comparison["Family"] = model_comparison["Model"].map(lambda m: MODEL_SPECS[m]["family"])
model_comparison["Excel_implementation"] = model_comparison["Model"].map(lambda m: MODEL_SPECS[m]["excel"])
model_comparison["Parameters_or_nodes"] = model_comparison["Model"].map(lambda m: fitted_on_train[m].n_parameters())
model_comparison["Excel_eligible"] = model_comparison["Family"].eq("Regression")

eligible = model_comparison[model_comparison["Excel_eligible"]].sort_values("LORO_WAPE").reset_index(drop=True)
best_eligible = eligible.iloc[0]
near = eligible[eligible["LORO_WAPE"] <= best_eligible["LORO_WAPE"] * 1.02].sort_values("Parameters_or_nodes")
SELECTED_MODEL_NAME = str(near.iloc[0]["Model"])
sel = model_comparison.set_index("Model").loc[SELECTED_MODEL_NAME]
eligible_with_mp = eligible.dropna(subset=["MPCV_WAPE"])
confirm_mp = SELECTED_MODEL_NAME == eligible_with_mp.sort_values("MPCV_WAPE").iloc[0]["Model"]
confirm_hold = SELECTED_MODEL_NAME == eligible.sort_values("Holdout_WAPE").iloc[0]["Model"]
rf = model_comparison.set_index("Model").loc["F_Random_Forest"]
selection_summary = pd.DataFrame([{
    "Selected model": SELECTED_MODEL_NAME,
    "LORO WAPE": sel["LORO_WAPE"], "Model-point CV WAPE": sel["MPCV_WAPE"], "Holdout WAPE": sel["Holdout_WAPE"],
    "Confirmed best eligible on model-point CV": confirm_mp, "Confirmed best eligible on holdout": confirm_hold,
    "Gap to RF – LORO (pp)": 100 * (sel["LORO_WAPE"] - rf["LORO_WAPE"]),
    "Gap to RF – model-point CV (pp)": 100 * (sel["MPCV_WAPE"] - rf["MPCV_WAPE"]),
    "Gap to RF – holdout (pp)": 100 * (sel["Holdout_WAPE"] - rf["Holdout_WAPE"]),
    "Parameters": int(sel["Parameters_or_nodes"]), "RF tree nodes": int(rf["Parameters_or_nodes"]),
}])
show(model_comparison[["Model", "Family", "LORO_WAPE", "LORO_MdAPE", "LORO_P95_APE", "LORO_Bias_Pct", "Run_WAPE_Std",
                       "MPCV_WAPE", "MPCV_MdAPE", "Holdout_WAPE", "Holdout_MdAPE", "Holdout_Bias_Pct",
                       "Parameters_or_nodes", "Excel_implementation"]], "Model comparison")
show(selection_summary, "Selection decision")

prev_comp_path = join_path(PREVIOUS_OUTPUT_DIR, "model_comparison.csv")
previous_vs_revised = pd.DataFrame()
if exists(prev_comp_path):
    prev = pd.read_csv(local_copy_for_read(prev_comp_path))[["Model", "CV_WAPE", "Final_Test_WAPE"]]
    previous_vs_revised = (model_comparison[["Model", "LORO_WAPE", "MPCV_WAPE", "Holdout_WAPE"]]
                           .merge(prev.rename(columns={"CV_WAPE": "Previous 4-fold CV WAPE",
                                                       "Final_Test_WAPE": "Previous holdout WAPE"}), on="Model", how="left"))
    show(previous_vs_revised, "Previous versus revised validation results")

# COMMAND ----------

# MAGIC %md
# MAGIC **Decision.** **E2 – Spline-Interaction Ridge – is recommended**. It is the most accurate Excel-implementable model on all three validations (pricing-run LORO, unseen model points, and the untouched holdout). It roughly halves the error of the previous Spline Ridge, is more accurate than the Random Forest for unseen model points (8.3% against 10.6%), and responds smoothly and almost proportionately to its inputs. The cost of the Excel requirement is about 1.4 percentage points of WAPE when predicting an *entirely unseen pricing run* (LORO 7.0% against 5.6%) and about 0.6 points on the untouched holdout (6.3% against 5.7%), a situation that does not arise in production because all 32 scenarios are in the fitting data and are calibrated. The Random Forest is retained as a benchmark only.
# MAGIC
# MAGIC *Note on the previous figures:* the previous Spline/Interaction Ridge results were penalised by the STIP1 fold (Section 4.2). The previous Spline Ridge also used a B-spline basis; the revised E uses the Excel-friendly restricted cubic basis, so its figures are not identical.

# COMMAND ----------

# MAGIC %md
# MAGIC # 5. Final model
# MAGIC
# MAGIC ## 5.1 Refit on all 32 scenarios and independent predictions for every scenario
# MAGIC
# MAGIC The selected model is refitted on all 16 pricing runs (all 32 ERC scenarios). This is the **production raw proxy**. Two sets of predictions are carried through the rest of the notebook:
# MAGIC
# MAGIC | Name | How it is produced | What it measures |
# MAGIC |---|---|---|
# MAGIC | **Independent raw proxy** | Leave-one-pricing-run-out over all 16 pricing runs: each scenario pair is predicted by a model that never saw it | Genuine predictive accuracy, for *every* ERC scenario |
# MAGIC | **Production raw proxy** | Final model fitted on all data | What the calibration is applied to in production (partly in-sample) |
# MAGIC
# MAGIC The retransformation (Duan smearing) factor for the production model is estimated from the independent (out-of-fold) residuals, so it is not flattered by the in-sample fit.

# COMMAND ----------

# 5.1 Final fit, full-data LORO and smearing
make_selected = MODEL_SPECS[SELECTED_MODEL_NAME]["make"]
y_all = np.log(model_data[TARGET_COL].to_numpy(float))
FULL_LORO_FOLDS = list(LeaveOneGroupOut().split(model_data, groups=model_data[PRICING_RUN_COL]))
indep_raw, indep_log, _ = cross_validate(make_selected, model_data, FULL_LORO_FOLDS, SELECTED_MODEL_NAME)

final_model = make_selected().fit(model_data, y_all)
final_log = final_model.predict_log(model_data)
DUAN_SMEARING_FACTOR = float(np.mean(np.exp(np.clip(y_all - indep_log, -20, 20))))

meta_cols = [RUN_COL, PRICING_RUN_COL, MP_COL, YEAR_COL, "Contract_Type", "Premium Segment", "Benefit Type",
             "Benefit Period", "DefPeriod", "Age", "OccClass", "Sex", "Smoker", "Term", "Term Remaining",
             WEIGHT_COL, "Count", TARGET_COL]
fit = model_data[meta_cols].copy()
fit["Indep_Raw"] = indep_raw
fit["Prod_Log_Prediction"] = final_log
fit["Prod_Raw"] = np.exp(np.clip(final_log, -30, 30)) * DUAN_SMEARING_FACTOR
fit["BT x BP"] = fit["Benefit Type"] + " / " + fit["Benefit Period"]
fit["Year band"] = pd.cut(fit[YEAR_COL], [0, 1, 5, 10, 25, 40], labels=["1", "2-5", "6-10", "11-25", "26-40"]).astype(str)
fit["Term"] = fit["Term"].astype(int).astype(str)
fit["Unit"] = 1.0
BASIS_COL = WEIGHT_COL if AGGREGATION_BASIS else "Unit"
ALT_BASIS_COL = "Unit" if AGGREGATION_BASIS else WEIGHT_COL
BASIS_LABEL = "weighted (Σ Weight × VaR)" if AGGREGATION_BASIS else "unweighted (Σ VaR)"
ALT_BASIS_LABEL = "unweighted (Σ VaR)" if AGGREGATION_BASIS else "weighted (Σ Weight × VaR)"

print(f"Final model: {SELECTED_MODEL_NAME} | parameters {final_model.n_parameters()} | Duan smearing {DUAN_SMEARING_FACTOR:.6f}")


# COMMAND ----------

# 5.1b Goodness-of-fit helper functions used before and after calibration
def agg_error(df, pred_col, by, basis_col):
    """Aggregate actual and predicted capital on the given basis, by group."""
    t = df.assign(_a=df[TARGET_COL] * df[basis_col], _p=df[pred_col] * df[basis_col])
    g = t.groupby(by, observed=True)[["_a", "_p"]].sum() if by else t[["_a", "_p"]].sum().to_frame().T
    g = g.rename(columns={"_a": "Actual", "_p": "Predicted"})
    g["Error"] = g["Predicted"] - g["Actual"]
    g["Error_Pct"] = g["Error"] / g["Actual"]
    return g


def overall_gof(df, preds, basis_col=None):
    basis_col = basis_col or BASIS_COL
    rows = []
    for label, (col, independent) in preds.items():
        m = fit_metrics(df[TARGET_COL], df[col])
        scen = agg_error(df, col, [RUN_COL], basis_col)["Error_Pct"]
        sy = agg_error(df, col, [RUN_COL, YEAR_COL], basis_col)["Error_Pct"]
        rows.append({"Prediction": label, "Independent of actuals?": independent,
                     "MP WAPE": m["WAPE"], "MP RMSE": m["RMSE"], "MP MAE": m["MAE"], "MP Bias %": m["Bias_Pct"],
                     "MP MdAPE": m["MdAPE"], "MP P95 APE": m["P95_APE"], "R2": m["R2"],
                     "Portfolio agg. error %": float(agg_error(df, col, None, basis_col)["Error_Pct"].iloc[0]),
                     "Scenario |error| mean": scen.abs().mean(), "Scenario |error| max": scen.abs().max(),
                     "Scenario-year |error| mean": sy.abs().mean(), "Scenario-year |error| max": sy.abs().max()})
    return pd.DataFrame(rows)


def segment_gof(df, cut, preds, basis_col=None):
    basis_col = basis_col or BASIS_COL
    out = None
    for label, col in preds.items():
        g = agg_error(df, col, [cut], basis_col)[["Actual", "Error_Pct"]].rename(columns={"Error_Pct": f"Agg error % – {label}"})
        e = (df[col] - df[TARGET_COL])
        mp = (pd.DataFrame({cut: df[cut], "ae": e.abs(), "a": df[TARGET_COL], "ape": e.abs() / df[TARGET_COL], "over": e > 0})
              .groupby(cut, observed=True).agg(ae=("ae", "sum"), a=("a", "sum"), md=("ape", "median"), over=("over", "mean")))
        g[f"MP WAPE – {label}"] = mp["ae"] / mp["a"]
        g[f"MP MdAPE – {label}"] = mp["md"]
        g[f"Share over-predicted – {label}"] = mp["over"]
        if out is None:
            out = g.rename(columns={"Actual": f"Actual ({'weighted' if basis_col == WEIGHT_COL else 'unweighted'})"})
        else:
            out = out.join(g.drop(columns=["Actual"]))
    out.insert(0, "Rows", df.groupby(cut, observed=True).size())
    out = out.reset_index().rename(columns={cut: "Segment"})
    out.insert(0, "Cut", cut)
    return out


SEGMENT_CUTS = [RUN_COL, "Premium Segment", "Contract_Type", "Benefit Type", "Benefit Period", "BT x BP", "DefPeriod",
                "Age", "OccClass", "Sex", "Smoker", "Term", "Year band"]


# COMMAND ----------

# MAGIC %md
# MAGIC ## 5.2 Goodness of fit **before** calibration
# MAGIC
# MAGIC **Why / question:** before any calibration, how accurately does the raw proxy reproduce the stochastic capital, and *where* does it over- or under-predict? Any systematic pattern here is what the calibration will have to correct, and possibly redistribute.
# MAGIC
# MAGIC Overall metrics are model-point level (unweighted) and aggregate (on the production basis, `Σ Weight × VaR`). The *independent* row is the honest measure; the *production* row is the starting point for the calibration.

# COMMAND ----------

gof_before = overall_gof(fit, {"Independent raw proxy (LORO)": ("Indep_Raw", "Yes"),
                               "Production raw proxy (all data)": ("Prod_Raw", "Partly (in-sample)")})
show(gof_before, "Overall goodness of fit before calibration")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 10 – Actual versus raw proxy capital
# MAGIC
# MAGIC **Why / question:** do predictions follow the 45° line across the whole range of capital, for both the independent and the production proxy?
# MAGIC **Look for:** systematic bending away from the line at the low or high end (a missing non-linearity), and the vertical spread (model-point precision). Log axes let small and large model points be read together.

# COMMAND ----------

fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharex=True, sharey=True)
lo, hi = fit[TARGET_COL].min() * 0.8, fit[TARGET_COL].max() * 1.25
for ax, (col, title) in zip(axes, [("Indep_Raw", "Independent raw proxy (LORO)"), ("Prod_Raw", "Production raw proxy (all data)")]):
    for seg, colr in (("RP", C_RP), ("NLP", C_NLP)):
        s = fit[fit["Premium Segment"].eq(seg)]
        ax.scatter(s[TARGET_COL], s[col], s=3, alpha=0.18, color=colr, label=seg)
    ax.plot([lo, hi], [lo, hi], ls="--", color="#191919", lw=1.2)
    ax.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi), xlabel="Actual stochastic VaR", title=title)
axes[0].set_ylabel("Raw proxy VaR")
axes[0].legend(markerscale=4)
fig.suptitle(f"Chart 10 – Actual versus raw proxy ({SELECTED_MODEL_NAME}), before calibration", y=1.02)
save_chart(fig, "actual_vs_predicted_before")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** Both views sit tightly around the 45° line from the smallest (under 10) to the largest (over 10,000) model points, with no bending at either end. The independent cloud is only slightly wider than the production cloud, which confirms that the selected model is not materially overfitted.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 11 – Residual distribution and residuals against predicted capital
# MAGIC
# MAGIC **Why / question:** are model-point errors centred on zero and of similar *relative* size across small and large model points?
# MAGIC **Look for:** a symmetric, centred histogram; no trend or funnel in the residual-versus-predicted plot. A trend would mean systematic over- or under-prediction for small or large policies, which the scenario-level calibration could not fix.

# COMMAND ----------

fit["PctErr_Indep_Raw"] = fit["Indep_Raw"] / fit[TARGET_COL] - 1
fit["PctErr_Prod_Raw"] = fit["Prod_Raw"] / fit[TARGET_COL] - 1
fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
bins = np.linspace(-0.5, 0.5, 81)
axes[0].hist(fit["PctErr_Indep_Raw"].clip(-0.5, 0.5), bins=bins, color=C_BEFORE, alpha=0.65, label="Independent raw")
axes[0].hist(fit["PctErr_Prod_Raw"].clip(-0.5, 0.5), bins=bins, color=C_GREY, alpha=0.55, label="Production raw")
axes[0].set(xlabel="Model-point % error (predicted / actual − 1), clipped at ±50%", ylabel="Rows", title="Residual distribution")
axes[0].legend()
fit["_pred_decile"] = pd.qcut(fit["Indep_Raw"], 20, labels=False)
dec = fit.groupby("_pred_decile").agg(pred=("Indep_Raw", "median"), med=("PctErr_Indep_Raw", "median"),
                                      q10=("PctErr_Indep_Raw", lambda s: s.quantile(0.1)),
                                      q90=("PctErr_Indep_Raw", lambda s: s.quantile(0.9)))
axes[1].fill_between(dec["pred"], dec["q10"] * 100, dec["q90"] * 100, color=C_BEFORE, alpha=0.2, label="10th–90th percentile")
axes[1].plot(dec["pred"], dec["med"] * 100, color=C_BEFORE, lw=2, marker="o", ms=4, label="Median")
axes[1].axhline(0, color="#191919", lw=1)
axes[1].set(xscale="log", xlabel="Independent raw proxy VaR (20 size bands)", ylabel="% error",
            title="Independent % error by size of prediction")
axes[1].legend()
fig.suptitle("Chart 11 – Model-point residuals before calibration", y=1.02)
save_chart(fig, "residuals_before")
fit.drop(columns="_pred_decile", inplace=True)

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** Residuals are centred on zero with most model points within about ±10%. The median error is flat across the size range: there is no tendency to over-predict small or under-predict large model points. The 10th–90th percentile band is widest for the smallest predictions, which are mostly final-year or near-expiry rows with very little capital (they carry negligible weight in any aggregate).

# COMMAND ----------

# MAGIC %md
# MAGIC ### Before-calibration performance by ERC scenario and business segment
# MAGIC
# MAGIC **Why / question:** which scenarios and segments does the raw proxy over- or under-predict, and is the pattern systematic? These are the potential sources of cross-subsidisation.
# MAGIC **What the columns mean:** *Agg error %* = (Σ predicted − Σ actual) / Σ actual on the production (weighted) basis; *MP WAPE* and *MP MdAPE* = model-point level accuracy; *Share over-predicted* = proportion of model-point-years where the proxy exceeds the actual (≈50% means no systematic direction).

# COMMAND ----------

seg_before = pd.concat([segment_gof(fit, c, {"Independent raw": "Indep_Raw", "Production raw": "Prod_Raw"})
                        for c in SEGMENT_CUTS], ignore_index=True)
show(seg_before[seg_before["Cut"].eq(RUN_COL)], "Before calibration – by ERC scenario")
show(seg_before[~seg_before["Cut"].eq(RUN_COL)], "Before calibration – by business segment")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 12 – Aggregate error by business segment before calibration
# MAGIC
# MAGIC **Why / question:** a compact view of the table above. Which segments carry systematic error before calibration?
# MAGIC **Look for:** bars clearly away from zero, and segments where the independent (blue) and production (grey) proxies disagree in sign.

# COMMAND ----------

chart_cuts = ["Premium Segment", "Contract_Type", "Benefit Type", "Benefit Period", "DefPeriod", "Age",
              "OccClass", "Sex", "Smoker", "Year band"]
fig, axes = plt.subplots(2, 5, figsize=(18, 6.5), sharex=True)
for ax, c in zip(axes.ravel(), chart_cuts):
    s = seg_before[seg_before["Cut"].eq(c)].reset_index(drop=True)
    y = np.arange(len(s))
    ax.barh(y + 0.2, s["Agg error % – Independent raw"] * 100, 0.38, color=C_BEFORE, label="Independent raw")
    ax.barh(y - 0.2, s["Agg error % – Production raw"] * 100, 0.38, color=C_GREY, label="Production raw")
    ax.set_yticks(y)
    ax.set_yticklabels(s["Segment"].astype(str))
    ax.axvline(0, color="#191919", lw=1)
    ax.set_title(c)
for ax in axes[1]:
    ax.set_xlabel("Aggregate error (%)")
axes[0, 0].legend(fontsize=8)
fig.suptitle(f"Chart 12 – Aggregate error by segment before calibration ({BASIS_LABEL})", y=1.01)
fig.tight_layout()
save_chart(fig, "segment_error_before")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** Before calibration the segment-level aggregate errors are small (mostly within ±2–3%), and the independent and production proxies agree in direction. By ERC scenario the errors are larger and of both signs (see the table, and Chart 15 below): some scenarios are over-predicted and others under-predicted. Added together across scenarios these errors largely cancel, which is exactly the cross-subsidisation the recalibration must remove. The year-band view also shows a projection-year pattern: the proxy is weakest in the first projection year (model-point WAPE about 8%). Individual late years of some scenarios are out by much more than any segment total suggests, up to about 25–28% in the final years of the Level NRA scenarios. A single factor per scenario would not correct this.

# COMMAND ----------

# MAGIC %md
# MAGIC # 6. Calibration design
# MAGIC
# MAGIC The calibration is a deterministic multiplicative factor for group `g`:
# MAGIC
# MAGIC `C_g = Σ_{i∈g} w_i · ActualVaR_i / Σ_{i∈g} w_i · RawProxyVaR_i`,  `CalibratedVaR_i = RawProxyVaR_i × C_g`
# MAGIC
# MAGIC Three design questions are settled here with evidence rather than assumption:
# MAGIC
# MAGIC 1. **Aggregation basis** – should `w_i` be `Weight` or 1?
# MAGIC 2. **Calibration grain** – one factor per `ERC_Run`, or per `ERC_Run × Year`? Should each scenario-year be split further by term cohort? (And why not per pricing `Run`?)
# MAGIC 3. **Does the calibration generalise?** Do factors estimated on some model points improve predictions for *other* model points, or do they only force the fitted totals to agree?

# COMMAND ----------

# 6.0 Calibration functions
GRAINS = {
    "None (raw proxy)": None,
    "Global (one factor)": [],
    "Pricing Run": [PRICING_RUN_COL],
    "Pricing Run × Year": [PRICING_RUN_COL, YEAR_COL],
    "ERC_Run": [RUN_COL],
    "ERC_Run × Year": [RUN_COL, YEAR_COL],
    "ERC_Run × Year × Term cohort (recommended)": [RUN_COL, YEAR_COL, TERM_COL],
}
GRAIN_SY_LABEL = "ERC_Run × Year"
GRAIN_REC_LABEL = "ERC_Run × Year × Term cohort (recommended)"


def calibration_table(df, pred_col, grain, basis_col):
    t = df.assign(_a=df[TARGET_COL] * df[basis_col], _p=df[pred_col] * df[basis_col], _one=1)
    if not grain:
        t["_all"] = "All"
        grain = ["_all"]
    g = t.groupby(grain, observed=True).agg(Actual_Aggregate=("_a", "sum"), Raw_Proxy_Aggregate=("_p", "sum"),
                                           Model_Points=(MP_COL, "nunique"), Rows=("_one", "sum")).reset_index()
    if (g["Actual_Aggregate"] <= 0).any() or (g["Raw_Proxy_Aggregate"] <= 0).any():
        raise ValueError("Multiplicative calibration requires positive aggregates in every group.")
    g["Calibration_Factor"] = g["Actual_Aggregate"] / g["Raw_Proxy_Aggregate"]
    return g


def apply_calibration(df, pred_col, grain, basis_col, factor_source=None):
    """Return calibrated predictions; factors from factor_source (default: df itself)."""
    if grain is None:
        return df[pred_col].to_numpy(float)
    src = df if factor_source is None else factor_source
    tab = calibration_table(src, pred_col, grain, basis_col)
    if not grain:
        return df[pred_col].to_numpy(float) * float(tab["Calibration_Factor"].iloc[0])
    f = df[grain].merge(tab[grain + ["Calibration_Factor"]], on=grain, how="left")["Calibration_Factor"]
    return df[pred_col].to_numpy(float) * f.fillna(1.0).to_numpy(float)


def offset_measure(df, pred_col, parent, child, basis_col):
    """Error that cancels between children within each parent, as % of total actual capital.

    offset = Σ_parents [ Σ_children |error_child| − |Σ_children error_child| ]. Zero means no offsetting
    (no cross-subsidy) between the children; it is the amount of mis-statement hidden by netting.
    """
    t = df.assign(_e=(df[pred_col] - df[TARGET_COL]) * df[basis_col], _a=df[TARGET_COL] * df[basis_col])
    by = (parent or []) + child
    ch = t.groupby(by, observed=True)["_e"].sum().reset_index()
    if parent:
        par = ch.groupby(parent, observed=True)["_e"].agg(gross=lambda s: s.abs().sum(), net=lambda s: abs(s.sum()))
    else:
        par = pd.DataFrame({"gross": [ch["_e"].abs().sum()], "net": [abs(ch["_e"].sum())]})
    return float((par["gross"] - par["net"]).sum() / t["_a"].sum())


def error_decomposition(df, pred_col, parent, child, basis_col):
    """Gross, net and offsetting error at one level, each as % of total actual capital.

    Gross  = Σ_children |error_child|            (all mis-statement visible at the child level)
    Net    = Σ_parents |Σ_children error_child|  (mis-statement still visible after netting within each parent)
    Offset = Gross − Net                          (mis-statement hidden by netting: cross-subsidy between children)
    """
    t = df.assign(_e=(df[pred_col] - df[TARGET_COL]) * df[basis_col], _a=df[TARGET_COL] * df[basis_col])
    ch = t.groupby((parent or []) + child, observed=True)["_e"].sum()
    gross = ch.abs().sum()
    net = ch.groupby(level=list(range(len(parent)))).sum().abs().sum() if parent else abs(ch.sum())
    tot = t["_a"].sum()
    return {"Gross": float(gross / tot), "Net": float(net / tot), "Offset": float((gross - net) / tot)}


# COMMAND ----------

# MAGIC %md
# MAGIC ## 6.1 Aggregation basis – should `Weight` be part of it?
# MAGIC
# MAGIC **Why / question:** the scenario aggregate that each `ERC_Run` must reproduce has to be defined before it can be reconciled. `var_stochastic` is a per-policy value for each model point. `Weight` is the model-point mix weight supplied with the ERC results. If the official aggregate is `Σ Weight × VaR` but the factors are calculated unweighted (or the reverse), the scenario will not reconcile on the basis that is actually reported.
# MAGIC
# MAGIC **What to look for:** (i) how different the two factor sets are; (ii) how far out each basis is left when the *other* basis is used for calibration.

# COMMAND ----------

# 6.1 Weighted versus unweighted calibration
F_w = calibration_table(fit, "Prod_Raw", [RUN_COL, YEAR_COL], WEIGHT_COL)
F_u = calibration_table(fit, "Prod_Raw", [RUN_COL, YEAR_COL], "Unit")
basis_cmp = F_w[[RUN_COL, YEAR_COL, "Calibration_Factor"]].rename(columns={"Calibration_Factor": "Factor_weighted"}).merge(
    F_u[[RUN_COL, YEAR_COL, "Calibration_Factor"]].rename(columns={"Calibration_Factor": "Factor_unweighted"}), on=[RUN_COL, YEAR_COL])
basis_cmp["Ratio_w_to_u"] = basis_cmp["Factor_weighted"] / basis_cmp["Factor_unweighted"]

fit["_cal_w"] = apply_calibration(fit, "Prod_Raw", [RUN_COL, YEAR_COL], WEIGHT_COL)
fit["_cal_u"] = apply_calibration(fit, "Prod_Raw", [RUN_COL, YEAR_COL], "Unit")
basis_rows = []
for lab, col in [("Calibrated on weighted basis", "_cal_w"), ("Calibrated on unweighted basis", "_cal_u")]:
    for blab, bcol in [("weighted", WEIGHT_COL), ("unweighted", "Unit")]:
        sy = agg_error(fit, col, [RUN_COL, YEAR_COL], bcol)["Error_Pct"]
        sc = agg_error(fit, col, [RUN_COL], bcol)["Error_Pct"]
        basis_rows.append({"Calibration": lab, "Reconciliation measured on": blab,
                           "Scenario |error| max": sc.abs().max(), "Scenario-year |error| mean": sy.abs().mean(),
                           "Scenario-year |error| max": sy.abs().max()})
basis_consequence = pd.DataFrame(basis_rows)
basis_summary = pd.DataFrame([{
    "Factor ratio weighted/unweighted: min": basis_cmp["Ratio_w_to_u"].min(),
    "median": basis_cmp["Ratio_w_to_u"].median(), "max": basis_cmp["Ratio_w_to_u"].max(),
    "Share of scenario-years differing by >1%": float((basis_cmp["Ratio_w_to_u"] - 1).abs().gt(0.01).mean()),
}])
basis_evidence = pd.DataFrame([
    {"Evidence": "Weight is supplied by the ERC model alongside each model point's results (Weight = WeightPreAdj; WeightPreAdjZero all 0)", "Implication": "It is the ERC model's own aggregation weight, not an analysis artefact"},
    {"Evidence": "Weight is constant over projection years and identical for paired G/R scenarios", "Implication": "It is a business-mix weight; run-off is already inside the per-policy VaR"},
    {"Evidence": "Weight is Count-based and spans a range of almost 300× within a scenario", "Implication": "An unweighted sum treats a cell with 0.3 policies like one with 118 policies – the unweighted total represents the model-point grid, not the business"},
    {"Evidence": "Calibrating on one basis leaves material errors on the other (table below)", "Implication": "The choice is not cosmetic; it must match the basis on which ERC capital is reported"},
])
show(basis_evidence, "Evidence on the role of Weight")
show(basis_summary, "Weighted versus unweighted ERC_Run × Year factors")
show(basis_consequence, "Consequence of calibrating on one basis and reporting on the other")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 13 – Weighted versus unweighted calibration factors
# MAGIC
# MAGIC **Why / question:** would it matter which basis is used? Each point is one `ERC_Run × Year` factor.
# MAGIC **Look for:** points on the 45° line (basis immaterial) versus a spread around it (basis matters, particularly in some projection years).

# COMMAND ----------

fig, ax = plt.subplots(figsize=(6.5, 5.5))
band = pd.cut(basis_cmp[YEAR_COL], [0, 1, 10, 25, 40], labels=["Year 1", "2-10", "11-25", "26-40"])
for (lab, colr) in zip(["Year 1", "2-10", "11-25", "26-40"], ["#257de0", "#f47230", "#00b894", "#6a4ce2"]):
    s = basis_cmp[band.eq(lab)]
    ax.scatter(s["Factor_unweighted"], s["Factor_weighted"], s=14, alpha=0.7, color=colr, label=lab)
lims = [basis_cmp[["Factor_weighted", "Factor_unweighted"]].min().min() - 0.01, basis_cmp[["Factor_weighted", "Factor_unweighted"]].max().max() + 0.01]
ax.plot(lims, lims, ls="--", color="#191919", lw=1)
ax.set(xlim=lims, ylim=lims, xlabel="Unweighted factor", ylabel="Weighted factor",
       title="Chart 13 – ERC_Run × Year factors on the two bases")
ax.legend(title="Projection year")
save_chart(fig, "weighted_vs_unweighted_factors")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation and recommendation.** The two bases give materially different factors for many scenario-years. About 70% of scenario-years have factors that differ by more than 1% between the bases, and the ratio ranges from 0.94 to 1.17. Calibrating on one basis leaves the other basis out by about 2% per scenario-year on average, by 15–17% in the worst year and by up to about 4% on a scenario total. Weighting is therefore a real decision, not a detail. The evidence points to `Weight` being the ERC model's portfolio aggregation weight, and an unweighted total has no business meaning (it is the capital of one policy in every grid cell). **Recommendation: reconcile on `Σ Weight × VaR` (the production default in this notebook).** This should be confirmed with the owner of the ERC aggregation; if the reported aggregate turns out to be unweighted, set `AGGREGATION_BASIS = None` and re-run. The unweighted factor table is exported alongside the weighted one for that purpose. *Caveat:* both bases add model-point VaRs, i.e. they assume no diversification between model points, consistent with the per-model-point stochastic results supplied.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6.2 Calibration grain – ERC_Run, ERC_Run × Year, term cohort, or pricing Run?
# MAGIC
# MAGIC **Why / question:** each candidate grain is applied to both the independent and the production raw proxy, and the remaining errors are measured at every level at which cross-subsidisation could hide.
# MAGIC
# MAGIC **What the columns mean:**
# MAGIC - *Scenario |error|*: error of each ERC scenario's total over all years.
# MAGIC - *Scenario-year |error|*: error of each ERC scenario in each projection year – the quantity that must reconcile.
# MAGIC - *G/R offset*: capital mis-stated in a Guaranteed scenario and cancelled by an opposite error in its Reviewable partner, as a % of total capital.
# MAGIC - *Year offset*: mis-statement cancelling between projection years within a scenario.
# MAGIC - *Term-cohort offset*: mis-statement cancelling between the term-10, term-25 and term-40 cohorts inside a scenario-year. The model-point grid has three policy-term cohorts: entry age 55 with term 10, entry age 40 with term 25, and entry age 25 with term 40. All three are in force in years 1–10, two in years 11–25 and one in years 26–40. Term is not a predictor, but it may define calibration groups. Splitting a scenario-year factor by cohort keeps every `ERC_Run × Year` reconciled exactly, because the cohorts partition the scenario-year.

# COMMAND ----------

grain_rows = []
for raw_col, raw_lab in [("Indep_Raw", "Independent raw"), ("Prod_Raw", "Production raw")]:
    for gname, grain in GRAINS.items():
        col = f"_g_{raw_col}"
        fit[col] = apply_calibration(fit, raw_col, grain, BASIS_COL)
        sc = agg_error(fit, col, [RUN_COL], BASIS_COL)["Error_Pct"]
        sy = agg_error(fit, col, [RUN_COL, YEAR_COL], BASIS_COL)["Error_Pct"]
        m = fit_metrics(fit[TARGET_COL], fit[col])
        grain_rows.append({"Raw proxy": raw_lab, "Calibration grain": gname,
                           "Scenario |error| mean": sc.abs().mean(), "Scenario |error| max": sc.abs().max(),
                           "Scenario-year |error| mean": sy.abs().mean(), "Scenario-year |error| max": sy.abs().max(),
                           "G/R offset % of capital": offset_measure(fit, col, [PRICING_RUN_COL], [RUN_COL], BASIS_COL),
                           "Year offset % of capital": offset_measure(fit, col, [RUN_COL], [YEAR_COL], BASIS_COL),
                           "Term-cohort offset % of capital": offset_measure(fit, col, [RUN_COL, YEAR_COL], [TERM_COL], BASIS_COL),
                           "Scenario × term-cohort |error| mean": agg_error(fit, col, [RUN_COL, TERM_COL], BASIS_COL)["Error_Pct"].abs().mean(),
                           "MP WAPE": m["WAPE"], "MP MdAPE": m["MdAPE"]})
        fit.drop(columns=col, inplace=True)
grain_comparison = pd.DataFrame(grain_rows)
show(grain_comparison, f"Calibration grain comparison (aggregation basis: {BASIS_LABEL})")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.**
# MAGIC
# MAGIC - **Pricing `Run` (with or without Year) is the wrong identifier.** Guaranteed and Reviewable scenarios share inputs, so a pricing-run factor fixes the *pair's* total but leaves each scenario mis-stated in opposite directions. The G/R offset doubles (0.5% → 1.0% of capital), and scenario errors of up to about 2.4% remain. This is cross-subsidisation by construction.
# MAGIC - **`ERC_Run` alone is not enough.** It reconciles each scenario's all-years total, but individual projection years remain out by up to about 27%. The year offset actually *increases*, from 0.9% to 1.8% of capital: once the scenario total is forced to the actual, the year errors must cancel exactly within it. Each projection year is a separate valuation date, so this is cross-subsidisation between years.
# MAGIC - **`ERC_Run × Year` removes both, but moves the problem inside the scenario-year.** Every scenario-year reconciles exactly, so the G/R and year offsets are zero, and model-point WAPE improves (6.26% → 6.15%). However, the offset between term cohorts inside a scenario-year *doubles* (0.75% → 1.66% of capital). The single scenario-year factor is driven by the larger cohorts. Where the small term-10 cohort (entry age 55, about 5% of capital) has an error of the opposite sign, the factor pushes it further from its own actual.
# MAGIC - **Splitting by term cohort removes that as well.** `ERC_Run × Year × Term cohort` keeps every scenario and scenario-year exact, sets the term-cohort offset to zero, and improves model-point WAPE further (6.15% → 5.70%; MdAPE 3.47% → 3.36%). The independent proxy behaves the same way (6.70% → 6.17%).
# MAGIC
# MAGIC **Recommendation:** reconcile by `ERC_Run × Year` (the required reconciliation) and calculate the factors separately for each term cohort within it. Section 6.3 tests whether the cohort split is genuine structure or overfitting.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6.3 Does the calibration generalise? (independent test on unseen model points)
# MAGIC
# MAGIC **Why / question:** factors calculated from actual capital always reconcile the data they were calculated on, so that alone proves nothing. The real test is whether a factor learned from *some* model points improves predictions for *other* model points in the same scenario-year. If it does, the factor captures a genuine scenario-year effect rather than noise. This matters most for the late projection years, where a factor rests on only 24 model points.
# MAGIC
# MAGIC **Construction:** the 72 model points are split into 6 groups. For each group, the model is fitted on the other 60 model points (all 32 scenarios). Factors are computed from those 60 model points' predictions and actuals, then applied to the 12 held-out model points. Nothing about the held-out model points is used.

# COMMAND ----------

MP_FOLDS_ALL = list(GroupKFold(n_splits=MODEL_POINT_CV_FOLDS).split(model_data, groups=model_data[MP_COL]))
cal_test_grains = {k: v for k, v in GRAINS.items() if k != "Global (one factor)"}
cal_test_pred = {(b, g): np.zeros(len(fit)) for b in (WEIGHT_COL, "Unit") for g in cal_test_grains}
for fit_idx, val_idx in MP_FOLDS_ALL:
    p_val, _, smear, m = fit_and_predict(make_selected, model_data.iloc[fit_idx], model_data.iloc[val_idx])
    tr_part = fit.iloc[fit_idx].copy()
    tr_part["_p"] = np.exp(m.predict_log(model_data.iloc[fit_idx])) * smear
    va_part = fit.iloc[val_idx].copy()
    va_part["_p"] = p_val
    for b in (WEIGHT_COL, "Unit"):
        for gname, grain in cal_test_grains.items():
            cal_test_pred[(b, gname)][val_idx] = apply_calibration(va_part, "_p", grain, b, factor_source=tr_part)
cal_test_rows = []
for (b, gname), p in cal_test_pred.items():
    tmp = fit[[RUN_COL, YEAR_COL, PRICING_RUN_COL, MP_COL, TERM_COL, TARGET_COL, WEIGHT_COL, "Unit"]].copy()
    tmp["_p"] = p
    m = fit_metrics(tmp[TARGET_COL], p)
    sy = agg_error(tmp, "_p", [RUN_COL, YEAR_COL], b)["Error_Pct"]
    sc = agg_error(tmp, "_p", [RUN_COL], b)["Error_Pct"]
    st = agg_error(tmp, "_p", [RUN_COL, TERM_COL], b)["Error_Pct"]
    t10 = st.xs("10", level=TERM_COL).abs()
    cal_test_rows.append({"Basis": "weighted" if b == WEIGHT_COL else "unweighted", "Factors applied to held-out model points": gname,
                          "MP WAPE": m["WAPE"], "MP MdAPE": m["MdAPE"], "MP P95 APE": m["P95_APE"],
                          "Scenario |error| mean": sc.abs().mean(), "Scenario-year |error| mean": sy.abs().mean(),
                          "Scenario-year |error| 95th pct": sy.abs().quantile(0.95),
                          "Scenario × term-cohort |error| mean": st.abs().mean(),
                          "Term-10 cohort: scenarios with |error| > 5%": int((t10 > 0.05).sum())})
calibration_generalisation = pd.DataFrame(cal_test_rows)
fit["MPCV_Raw"] = cal_test_pred[(BASIS_COL, "None (raw proxy)")]
fit["MPCV_Cal"] = cal_test_pred[(BASIS_COL, GRAIN_REC_LABEL)]
fit["MPCV_Cal_ScenarioYear"] = cal_test_pred[(BASIS_COL, GRAIN_SY_LABEL)]
show(calibration_generalisation, "Independent calibration test – held-out model points (aggregates of held-out model points only)")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** Applied to model points it never saw, both scenario-year grains reduce the scenario-year aggregate error by more than half: from 2.9% to 1.3% (`ERC_Run × Year`) or 1.2% (with the term-cohort split) on average, and from 7.5% to about 3.8% at the 95th percentile. The two grains differ inside the scenario-year:
# MAGIC
# MAGIC - With `ERC_Run × Year` factors, the unseen term-10 cohort is out by more than 5% in 15 of the 32 scenarios, *more* than the 10 for the raw proxy. The factor imports the larger cohorts' correction into the small cohort.
# MAGIC - With the term-cohort split, no scenario's term-10 cohort is out by more than 5%. The mean scenario × cohort error falls from about 3.0% to 1.0%, and model-point WAPE improves from 8.44% (raw) to 8.04%, against 8.38% for `ERC_Run × Year`.
# MAGIC - A scenario-only factor gives no improvement at scenario-year level (2.93%). Pricing-run × year factors are worse than either `ERC_Run × Year` grain (1.78%) and increase the term-10 problem (17 scenarios).
# MAGIC - The conclusions are the same on the unweighted basis.
# MAGIC
# MAGIC This is the clearest evidence that (a) both the year dimension and the cohort dimension of the factor are real structure, not noise, even though each cohort-year factor rests on 24 model points, and (b) the recommended calibration improves, rather than degrades, individual model-point predictions.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6.4 Final calibration factors – `ERC_Run × Year × Term cohort`
# MAGIC
# MAGIC The production factors are calculated from the production raw proxy and the actual stochastic capital on the recommended basis. Each scenario has 3 cohorts in years 1–10, 2 in years 11–25 and 1 in years 26–40, giving 32 × 75 = 2,400 factors. They reconcile the 1,280 scenario-years exactly. Factors on the alternative basis are exported alongside.

# COMMAND ----------

calibration_factors = calibration_table(fit, "Prod_Raw", CALIBRATION_GRAIN, BASIS_COL)
alt = calibration_table(fit, "Prod_Raw", CALIBRATION_GRAIN, ALT_BASIS_COL)
calibration_factors = calibration_factors.merge(
    alt[CALIBRATION_GRAIN + ["Calibration_Factor"]].rename(columns={"Calibration_Factor": "Calibration_Factor_Alternative_Basis"}),
    on=CALIBRATION_GRAIN)
calibration_factors = run_mapping[["ERC_Run", "Run", "Contract_Type", "Premium_Code", "Benefit Type", "Benefit Period"]].merge(
    calibration_factors, on=RUN_COL)
calibration_factors["Basis"] = BASIS_LABEL
calibration_factors["Lookup_Key"] = calibration_factors[CALIBRATION_GRAIN].astype(str).agg("|".join, axis=1)
calibration_factors["Review_Flag"] = ~calibration_factors["Calibration_Factor"].between(*FACTOR_REVIEW_RANGE)
fit["Calibration_Factor"] = fit[CALIBRATION_GRAIN].merge(calibration_factors[CALIBRATION_GRAIN + ["Calibration_Factor"]],
                                                         on=CALIBRATION_GRAIN, how="left")["Calibration_Factor"].to_numpy()
if fit["Calibration_Factor"].isna().any():
    raise AssertionError("Some rows have no calibration factor.")
fit["Prod_Cal"] = fit["Prod_Raw"] * fit["Calibration_Factor"]
fit["Prod_Cal_AltBasis"] = fit["Prod_Raw"] * fit[CALIBRATION_GRAIN].merge(
    calibration_factors[CALIBRATION_GRAIN + ["Calibration_Factor_Alternative_Basis"]], on=CALIBRATION_GRAIN,
    how="left")["Calibration_Factor_Alternative_Basis"].to_numpy()
fit["Indep_Cal"] = apply_calibration(fit, "Indep_Raw", CALIBRATION_GRAIN, BASIS_COL)
fit["Prod_Cal_ScenarioOnly"] = apply_calibration(fit, "Prod_Raw", [RUN_COL], BASIS_COL)
fit["Prod_Cal_ScenarioYear"] = apply_calibration(fit, "Prod_Raw", [RUN_COL, YEAR_COL], BASIS_COL)
fit["Prod_Cal_PricingRunYear"] = apply_calibration(fit, "Prod_Raw", [PRICING_RUN_COL, YEAR_COL], BASIS_COL)
fit.drop(columns=["_cal_w", "_cal_u"], inplace=True)

factor_summary = pd.DataFrame([{
    "Factors": len(calibration_factors), "Min": calibration_factors["Calibration_Factor"].min(),
    "5th pct": calibration_factors["Calibration_Factor"].quantile(0.05), "Median": calibration_factors["Calibration_Factor"].median(),
    "95th pct": calibration_factors["Calibration_Factor"].quantile(0.95), "Max": calibration_factors["Calibration_Factor"].max(),
    f"Outside {FACTOR_REVIEW_RANGE}": int(calibration_factors["Review_Flag"].sum()),
}])
show(factor_summary, "Production calibration factors")
show(calibration_factors[calibration_factors["Review_Flag"]][CALIBRATION_GRAIN + ["Model_Points", "Calibration_Factor",
                                                              "Calibration_Factor_Alternative_Basis"]],
     "Factors outside the review range")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 14 – Calibration factor by ERC scenario, projection year and term cohort
# MAGIC
# MAGIC **Why / question:** do the factors look actuarially sensible – close to 1, smooth across years, and with no scenario needing a large correction?
# MAGIC **Look for:** colour near white (factor ≈ 1); bands across a scenario (a level correction); vertical stripes at particular years (a projection-year effect common to all scenarios); isolated dark cells (one-off corrections worth reviewing). One panel per term cohort; a cohort's panel is blank after it expires.

# COMMAND ----------

cohorts = sorted(calibration_factors[TERM_COL].unique(), key=lambda t: -int(t))
dev = float(np.nanmax(np.abs(calibration_factors["Calibration_Factor"].to_numpy() - 1)))
fig, axes = plt.subplots(1, len(cohorts), figsize=(17, 8), sharey=True)
for ax, coh in zip(np.atleast_1d(axes), cohorts):
    F_grid = (calibration_factors[calibration_factors[TERM_COL].eq(coh)]
              .pivot(index=RUN_COL, columns=YEAR_COL, values="Calibration_Factor")
              .reindex(index=sorted(calibration_factors[RUN_COL].unique()), columns=range(1, 41)))
    im = ax.imshow(F_grid.to_numpy(), aspect="auto", cmap=DIVERGING, norm=TwoSlopeNorm(vcenter=1.0, vmin=1 - dev, vmax=1 + dev))
    ax.set_xticks(range(0, 40, 5))
    ax.set_xticklabels(range(1, 41, 5))
    ax.set(xlabel="Projection year", title=f"Term-{coh} cohort")
    ax.grid(False)
    for x in (9.5, 24.5):
        ax.axvline(x, color="#191919", lw=0.8, ls=":")
ax0 = np.atleast_1d(axes)[0]
ax0.set_yticks(range(len(F_grid.index)))
ax0.set_yticklabels([f"{r} ({c[0]}/{p})" for r, c, p in zip(F_grid.index,
                     run_mapping.set_index(RUN_COL).loc[F_grid.index, "Contract_Type"],
                     run_mapping.set_index(RUN_COL).loc[F_grid.index, "Premium_Code"])], fontsize=7)
fig.suptitle(f"Chart 14 – Calibration factors by ERC scenario, projection year and term cohort ({BASIS_LABEL}); blue < 1 < red; blank = cohort expired", y=1.01)
fig.colorbar(im, ax=list(np.atleast_1d(axes)), label="Calibration factor", fraction=0.025)
save_chart(fig, "calibration_factor_heatmap")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** Most factors lie within a few per cent of 1 (5th–95th percentile 0.93–1.08; median 1.000) and move smoothly from year to year. The 27 factors outside 0.85–1.15 follow three clear patterns, each the same for the Guaranteed and Reviewable scenario of a pricing run. That points to raw-model weaknesses, not noise:
# MAGIC
# MAGIC 1. **End of term of long Level benefits (Level / NRA scenarios Run01, Run05, Run17, Run21).** The proxy under-states the last years before expiry by about 15–20% and over-states the final year by about 20–25%, for both the term-40 cohort (years 37–40) and the term-25 cohort (years 24–25). Capital here is small and run-off is steep.
# MAGIC 2. **Term-10 cohort in some Reviewable scenarios** (years 1 and 9; Run17, Run18, Run20, Run22, Run26, Run30): factors of about 1.15–1.20.
# MAGIC 3. **One term-40 factor in year 1 of Run30** (1.20).
# MAGIC
# MAGIC The factors correct all of these exactly, and Section 6.3 shows that such factors generalise to unseen model points. **Recommendation:** review the flagged factors before sign-off, and treat the end-of-term behaviour of Level NRA business as the first target for the next model refinement.

# COMMAND ----------

# MAGIC %md
# MAGIC # 7. Goodness of fit after calibration and cross-subsidisation
# MAGIC
# MAGIC ## 7.1 Overall before-and-after comparison
# MAGIC
# MAGIC **Why / question:** how much does the overall fit improve, and which improvement is genuine?
# MAGIC
# MAGIC Read the column *Independent of actuals?* carefully:
# MAGIC - **Yes** rows are genuine out-of-sample measures. Rows F0 and F apply factors estimated from *other* model points to held-out model points (Section 6.3).
# MAGIC - Rows D0 and F0 show the `ERC_Run × Year` factors without the term-cohort split, for comparison.
# MAGIC - **No** rows use factors calculated from the same actual capital they are compared with. Their aggregate errors are zero by construction; only their *model-point* columns (WAPE, MdAPE, P95) are informative, because they show how the calibration redistributes capital between model points.

# COMMAND ----------

gof_all = overall_gof(fit, {
    "A. Independent raw proxy (LORO)": ("Indep_Raw", "Yes"),
    "B. Independent proxy + recommended calibration": ("Indep_Cal", "No – factors from actuals"),
    "C. Production raw proxy": ("Prod_Raw", "Partly (in-sample)"),
    "D0. Production, ERC_Run × Year factors only": ("Prod_Cal_ScenarioYear", "No – factors from actuals"),
    "D. Production calibrated proxy (deliverable)": ("Prod_Cal", "No – factors from actuals"),
    "E. Held-out model points, raw": ("MPCV_Raw", "Yes"),
    "F0. Held-out model points, ERC_Run × Year factors from other model points": ("MPCV_Cal_ScenarioYear", "Yes"),
    "F. Held-out model points, recommended factors from other model points": ("MPCV_Cal", "Yes"),
})
show(gof_all, f"Goodness of fit before and after calibration (aggregates on {BASIS_LABEL} basis)")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.**
# MAGIC
# MAGIC - **Aggregate reconciliation:** after calibration every ERC scenario and every scenario-year reconciles exactly (rows B, D0 and D). Before calibration, scenario totals were out by up to 4.5–4.7% and individual scenario-years by up to 24–28%.
# MAGIC - **Model-point fit:** calibration also *improves* model-point accuracy. Production WAPE goes from 6.26% raw to 6.15% with `ERC_Run × Year` factors and 5.70% with the term-cohort split; RMSE, MdAPE and the 95th-percentile error improve with it. The independent proxy shows the same pattern (6.84% → 6.17%). The calibration has not been bought by distorting individual model points.
# MAGIC - **Genuine improvement:** rows E → F0 → F are fully independent. Factors learned on other model points cut the scenario-year error of unseen model points by more than half (2.9% → 1.2%), and the recommended factors improve their model-point WAPE from 8.44% to 8.04%.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7.2 Do individual ERC scenarios now reconcile independently?
# MAGIC
# MAGIC ### Chart 15 – Aggregate error of each ERC scenario before and after calibration
# MAGIC
# MAGIC **Why / question:** this is the central cross-subsidisation chart. Before calibration, does the proxy over-predict some scenarios and under-predict others? If so, a calibration at portfolio or pricing-run level would let those errors offset each other. After `ERC_Run × Year` calibration, is every scenario individually at zero?
# MAGIC **Look for:** blue/grey bars of both signs (over- and under-predicted scenarios, i.e. potential cross-subsidy). The portfolio total (printed below the chart) is much smaller than the scenario errors because they cancel. Orange bars at zero mean independent reconciliation.

# COMMAND ----------

scen = (agg_error(fit, "Indep_Raw", [RUN_COL], BASIS_COL)[["Actual", "Error_Pct"]].rename(columns={"Error_Pct": "Indep_Raw"})
        .join(agg_error(fit, "Prod_Raw", [RUN_COL], BASIS_COL)["Error_Pct"].rename("Prod_Raw"))
        .join(agg_error(fit, "Prod_Cal", [RUN_COL], BASIS_COL)["Error_Pct"].rename("Prod_Cal")).reset_index())
scen = scen.merge(run_mapping[[RUN_COL, "Contract_Type", "Premium_Code", "Benefit Type", "Benefit Period"]], on=RUN_COL)
fig, ax = plt.subplots(figsize=(16, 5))
x = np.arange(len(scen))
ax.bar(x - 0.27, scen["Indep_Raw"] * 100, 0.27, color=C_BEFORE, label="Before – independent raw proxy")
ax.bar(x, scen["Prod_Raw"] * 100, 0.27, color=C_GREY, label="Before – production raw proxy")
ax.plot(x + 0.27, scen["Prod_Cal"] * 100, ls="none", marker="o", ms=6, color=C_AFTER,
        label="After – recommended calibration (all exactly 0)")
ax.axhline(0, color="#191919", lw=1)
ax.axvline(15.5, color="#191919", lw=0.8, ls=":")
ax.text(11.5, ax.get_ylim()[1] * 0.92, "Guaranteed", ha="center")
ax.text(23.5, ax.get_ylim()[1] * 0.92, "Reviewable", ha="center")
ax.set_xticks(x)
ax.set_xticklabels([f"{r} {p}/{bt[0]}/{bp}" for r, p, bt, bp in zip(scen[RUN_COL], scen["Premium_Code"], scen["Benefit Type"], scen["Benefit Period"])],
                   fontsize=7, rotation=90)
ax.set(ylabel="Aggregate error, all years (%)", title=f"Chart 15 – Scenario aggregate error before and after calibration ({BASIS_LABEL})")
ax.legend(loc="upper left", fontsize=8)
save_chart(fig, "scenario_error_before_after")
inter_scenario = pd.DataFrame([{
    "Prediction": lab, "Portfolio net error %": float(agg_error(fit, col, None, BASIS_COL)["Error_Pct"].iloc[0]),
    "Mean |scenario error| %": float(scen[col].abs().mean()),
    "Scenarios over-predicted": int((scen[col] > 1e-9).sum()), "Scenarios under-predicted": int((scen[col] < -1e-9).sum()),
    "Offset between scenarios (% of capital)": offset_measure(fit, col, None, [RUN_COL], BASIS_COL),
} for lab, col in [("Before – independent raw", "Indep_Raw"), ("Before – production raw", "Prod_Raw"),
                   ("After – production calibrated", "Prod_Cal")]])
show(inter_scenario, "Offsetting of errors between ERC scenarios")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** Before calibration the production proxy over-predicts 16 scenarios and under-predicts 16, with errors up to 4.5%. The portfolio net error (−0.03%) is a small fraction of the average scenario error (1.4%), so a portfolio-level reconciliation would look acceptable while individual scenarios were materially mis-stated. That difference ("offset between scenarios") is the size of the cross-subsidy. After calibration every one of the 32 scenarios reconciles to its own actual capital (orange markers on the zero line) and the offset is zero. Cross-subsidisation between ERC scenarios has been eliminated.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 16 – Guaranteed versus Reviewable errors on the same pricing run
# MAGIC
# MAGIC **Why / question:** the most likely place for hidden cross-subsidy is between the two scenarios that share a pricing run (identical inputs). What would happen if the calibration were done by pricing `Run` instead of `ERC_Run`?
# MAGIC **Look for:** in the left panel, points away from the origin (both scenarios in error); in the middle panel (pricing-run calibration), points on the anti-diagonal: the pair total reconciles but the Guaranteed scenario is over-stated and the Reviewable under-stated, or vice versa. That is cross-subsidy. The right panel shows the recommended calibration with every pair at the origin.

# COMMAND ----------

pair = {}
for col in ["Prod_Raw", "Prod_Cal_PricingRunYear", "Prod_Cal"]:
    e = agg_error(fit, col, [RUN_COL], BASIS_COL)["Error_Pct"].rename("e").reset_index().merge(run_mapping[[RUN_COL, "Run", "Contract_Type"]], on=RUN_COL)
    pair[col] = e.pivot(index="Run", columns="Contract_Type", values="e")
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharex=True, sharey=True)
lim = max(float(np.nanmax(np.abs(pair[c].to_numpy()))) for c in pair) * 100 * 1.15
for ax, (col, title) in zip(axes, [("Prod_Raw", "Raw proxy"), ("Prod_Cal_PricingRunYear", "Calibrated by pricing Run × Year (not recommended)"),
                                    ("Prod_Cal", "Calibrated by ERC_Run × Year × term cohort (recommended)")]):
    p = pair[col] * 100
    ax.scatter(p["Guaranteed"], p["Reviewable"], s=40, color=C_AFTER if col == "Prod_Cal" else C_BEFORE)
    for r, row in p.iterrows():
        ax.annotate(r.replace("Run0", "").replace("Run", ""), (row["Guaranteed"], row["Reviewable"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.axhline(0, color="#191919", lw=0.8)
    ax.axvline(0, color="#191919", lw=0.8)
    ax.plot([-lim, lim], [lim, -lim], ls=":", color=C_GREY, lw=1)
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), xlabel="Guaranteed scenario error (%)", title=title)
axes[0].set_ylabel("Reviewable scenario error (%)")
fig.suptitle("Chart 16 – Scenario errors of each Guaranteed / Reviewable pair (labels = pricing run)", y=1.02)
save_chart(fig, "guaranteed_reviewable_pairs")
gr_offset = pd.DataFrame([{"Calibration": lab, "G/R offset (% of capital)": offset_measure(fit, col, [PRICING_RUN_COL], [RUN_COL], BASIS_COL),
                           "Max |scenario error|": float(np.nanmax(np.abs(pair[col].to_numpy())))}
                          for lab, col in [("Raw proxy", "Prod_Raw"), ("Pricing Run × Year", "Prod_Cal_PricingRunYear"),
                                           ("ERC_Run × Year × term cohort (recommended)", "Prod_Cal")]])
show(gr_offset, "Guaranteed / Reviewable offsetting")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** Calibrating by pricing run moves every pair onto the anti-diagonal: the pair reconciles in total, but the Guaranteed and Reviewable scenarios are mis-stated in opposite directions, by up to about 2.4% each. The G/R offset doubles from 0.5% to 1.0% of capital. This is precisely the cross-subsidy the recalibration is meant to prevent, and it confirms that the shared pricing `Run` must not be the calibration identifier. With `ERC_Run × Year` factors every pair sits at the origin.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 17 – Scenario-year errors: raw, scenario-only calibration, and scenario × year calibration
# MAGIC
# MAGIC **Why / question:** should each ERC scenario be reconciled across all its model points and years together, or separately for each projection year?
# MAGIC **Look for:** in the middle panel (one factor per scenario), red and blue cells *within the same row*. Some years would be over-stated and others under-stated, cancelling within the scenario: cross-subsidy between valuation dates. The right panel should be uniformly neutral.

# COMMAND ----------

heat = {c: agg_error(fit, c, [RUN_COL, YEAR_COL], BASIS_COL)["Error_Pct"].unstack(YEAR_COL) * 100
        for c in ["Prod_Raw", "Prod_Cal_ScenarioOnly", "Prod_Cal"]}
vmax = float(np.nanpercentile(np.abs(heat["Prod_Raw"].to_numpy()), 98))
fig, axes = plt.subplots(1, 3, figsize=(18, 7.5), sharey=True)
for ax, (col, title) in zip(axes, [("Prod_Raw", "Raw proxy"), ("Prod_Cal_ScenarioOnly", "One factor per ERC_Run"),
                                    ("Prod_Cal", "ERC_Run × Year × term cohort factors (recommended)")]):
    im = ax.imshow(heat[col].to_numpy(), aspect="auto", cmap=DIVERGING, vmin=-vmax, vmax=vmax)
    ax.set(title=title, xlabel="Projection year")
    ax.set_xticks(range(0, 40, 5))
    ax.set_xticklabels(range(1, 41, 5))
    ax.grid(False)
axes[0].set_yticks(range(len(heat["Prod_Raw"].index)))
axes[0].set_yticklabels(heat["Prod_Raw"].index, fontsize=7)
fig.colorbar(im, ax=axes, label="Scenario-year aggregate error (%) – blue under, red over", shrink=0.8)
fig.suptitle("Chart 17 – Scenario-year aggregate error under three calibration choices", y=0.98)
save_chart(fig, "scenario_year_error_heatmaps")
year_offset = pd.DataFrame([{"Calibration": lab,
                             "Year offset within scenarios (% of capital)": offset_measure(fit, col, [RUN_COL], [YEAR_COL], BASIS_COL),
                             "Mean |scenario-year error| %": float(np.nanmean(np.abs(heat[col].to_numpy()))),
                             "Max |scenario-year error| %": float(np.nanmax(np.abs(heat[col].to_numpy())))}
                            for lab, col in [("Raw proxy", "Prod_Raw"), ("ERC_Run only", "Prod_Cal_ScenarioOnly"),
                                             ("ERC_Run × Year × term cohort (recommended)", "Prod_Cal")]])
show(year_offset, "Offsetting of errors between projection years")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** A single factor per scenario shifts each row up or down but leaves the year-to-year pattern intact. The year offset actually grows (0.9% → 1.8% of capital), because the scenario total is now forced to the actual. The early years and the late, thinly populated years keep errors of opposite sign that cancel within the scenario total. Only the `ERC_Run × Year` factors bring every cell to zero. Because each projection year is a separate capital valuation, **reconciliation must be by `ERC_Run × Year`**, and Section 6.3 showed that these year-level factors generalise to unseen model points.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7.3 How does calibration change individual model-point predictions?
# MAGIC
# MAGIC ### Chart 18 – Size of the calibration adjustment and model-point errors before and after
# MAGIC
# MAGIC **Why / question:** a calibration that reconciles totals by making large changes to model points would be suspect. How big are the adjustments, and do they move model-point predictions towards or away from their own actual capital?
# MAGIC **Look for:** adjustments concentrated within a few per cent; an after-calibration error distribution that is no wider (ideally narrower) than before.

# COMMAND ----------

fit["PctErr_Prod_Cal"] = fit["Prod_Cal"] / fit[TARGET_COL] - 1
fit["PctErr_Indep_Cal"] = fit["Indep_Cal"] / fit[TARGET_COL] - 1
fit["Adjustment_Pct"] = fit["Calibration_Factor"] - 1
fit["Abs_Err_Change"] = (fit["Prod_Cal"] - fit[TARGET_COL]).abs() - (fit["Prod_Raw"] - fit[TARGET_COL]).abs()
fig, axes = plt.subplots(1, 3, figsize=(17, 4.4))
axes[0].hist(fit["Adjustment_Pct"] * 100, bins=60, color=C_GREY)
axes[0].set(xlabel="Calibration adjustment to model-point prediction (%)", ylabel="Model-point-years", title="Size of adjustment")
bins = np.linspace(-0.4, 0.4, 81)
for ax, (b, a, ttl) in zip(axes[1:], [("PctErr_Prod_Raw", "PctErr_Prod_Cal", "Production proxy"),
                                       ("PctErr_Indep_Raw", "PctErr_Indep_Cal", "Independent proxy")]):
    ax.hist(fit[b].clip(-0.4, 0.4), bins=bins, color=C_BEFORE, alpha=0.6, label="Before calibration")
    ax.hist(fit[a].clip(-0.4, 0.4), bins=bins, color=C_AFTER, alpha=0.55, label="After calibration")
    ax.axvline(0, color="#191919", lw=1)
    ax.set(xlabel="Model-point % error (clipped ±40%)", title=f"{ttl}: model-point errors")
    ax.legend(fontsize=8)
fig.suptitle("Chart 18 – Effect of calibration on individual model points", y=1.02)
save_chart(fig, "model_point_adjustments")
mp_change = pd.DataFrame([{
    "Median |adjustment|": fit["Adjustment_Pct"].abs().median(),
    "Share |adjustment| > 2%": float(fit["Adjustment_Pct"].abs().gt(0.02).mean()),
    "Share |adjustment| > 5%": float(fit["Adjustment_Pct"].abs().gt(0.05).mean()),
    "Share |adjustment| > 10%": float(fit["Adjustment_Pct"].abs().gt(0.10).mean()),
    "Share of model-point-years moved closer to actual": float((fit["Abs_Err_Change"] < 0).mean()),
    "Share moved further from actual": float((fit["Abs_Err_Change"] > 0).mean()),
    "Share with |error| > 10% before": float(fit["PctErr_Prod_Raw"].abs().gt(0.10).mean()),
    "Share with |error| > 10% after": float(fit["PctErr_Prod_Cal"].abs().gt(0.10).mean()),
}])
show(mp_change, "Model-point effect of calibration (production proxy)")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** Most adjustments are moderate: the median is 2.4%, 21% of model-point-years move by more than 5%, and 4% by more than 10%. The largest are in the flagged end-of-term years and in the term-10 cohort (Section 6.4). Slightly more model-point-years move towards their own actual than away from it (52% against 48%), and the share with more than 10% error falls from 12.7% to 10.6%. The after-calibration error distribution is narrower. A multiplicative factor cannot, by design, change the *relative* errors between model points in the same scenario-year and cohort. Those within-group differences are assessed in Sections 7.4 and 7.5.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 19 – Model-point errors within each ERC scenario, before and after
# MAGIC
# MAGIC **Why / question:** within each scenario, are model-point over- and under-predictions reasonable and centred? Calibration re-centres each scenario-year but should not widen the spread.
# MAGIC **Look for:** blue (before) and orange (after) boxes of similar height; orange boxes centred on zero.

# COMMAND ----------

q = (fit.groupby(RUN_COL)[["PctErr_Prod_Raw", "PctErr_Prod_Cal"]]
     .quantile([0.05, 0.25, 0.5, 0.75, 0.95]).unstack(level=-1))
fig, ax = plt.subplots(figsize=(16, 4.8))
xs = np.arange(len(q))
for off, col, colr, lab in [(-0.18, "PctErr_Prod_Raw", C_BEFORE, "Before"), (0.18, "PctErr_Prod_Cal", C_AFTER, "After")]:
    ax.vlines(xs + off, q[(col, 0.05)] * 100, q[(col, 0.95)] * 100, color=colr, lw=1)
    ax.bar(xs + off, (q[(col, 0.75)] - q[(col, 0.25)]) * 100, 0.3, bottom=q[(col, 0.25)] * 100, color=colr, alpha=0.75, label=f"{lab} (box 25–75%, line 5–95%)")
    ax.scatter(xs + off, q[(col, 0.5)] * 100, color="#191919", s=8, zorder=3)
ax.axhline(0, color="#191919", lw=1)
ax.set_xticks(xs)
ax.set_xticklabels(q.index, rotation=90, fontsize=7)
ax.set(ylabel="Model-point % error", title="Chart 19 – Distribution of model-point errors within each ERC scenario (production proxy)")
ax.legend(fontsize=8)
save_chart(fig, "within_scenario_mp_errors")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** Within almost every scenario, the middle half of model-point errors lies within about ±5% before and after calibration, and the 5–95% range is similar or narrower after. Medians stay close to zero. The exceptions are the Level STIP2 scenarios (Run03, Run07, Run19, Run23), whose median moves to about +1–2%. This is linked to the female/male pattern discussed under Chart 21, which the calibration factor cannot separate. No scenario's spread becomes disproportionate after calibration.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7.4 Do particular segments become systematically over- or under-predicted after calibration?
# MAGIC
# MAGIC **Why / question:** reconciling each scenario-year exactly can still leave capital transferred *between segments inside* the scenario-year. For example, 1-week deferred model points could be over-stated and 52-week ones under-stated by the same amount. This is the remaining, within-scenario form of cross-subsidy. It cannot be removed by a scenario-year factor; it can only be kept small by a good raw model.

# COMMAND ----------

seg_after = pd.concat([segment_gof(fit, c, {"Production raw": "Prod_Raw", "Production calibrated": "Prod_Cal",
                                           "Independent calibrated": "Indep_Cal"}) for c in SEGMENT_CUTS], ignore_index=True)
show(seg_after[seg_after["Cut"].eq(RUN_COL)], "After calibration – by ERC scenario")
show(seg_after[~seg_after["Cut"].eq(RUN_COL)], "After calibration – by business segment")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 20 – Aggregate error by business segment, before and after calibration
# MAGIC
# MAGIC **Why / question:** does calibration reduce segment-level errors, or does it push error from one segment into another?
# MAGIC **Look for:** orange bars (after) shorter than blue (before). Segments whose error grows after calibration would indicate a transfer of capital between segments.

# COMMAND ----------

fig, axes = plt.subplots(2, 5, figsize=(18, 6.5), sharex=True)
for ax, c in zip(axes.ravel(), chart_cuts):
    s = seg_after[seg_after["Cut"].eq(c)].reset_index(drop=True)
    y = np.arange(len(s))
    ax.barh(y + 0.2, s["Agg error % – Production raw"] * 100, 0.38, color=C_BEFORE, label="Before")
    ax.barh(y - 0.2, s["Agg error % – Production calibrated"] * 100, 0.38, color=C_AFTER, label="After")
    ax.set_yticks(y)
    ax.set_yticklabels(s["Segment"].astype(str))
    ax.axvline(0, color="#191919", lw=1)
    ax.set_title(c)
for ax in axes[1]:
    ax.set_xlabel("Aggregate error (%)")
axes[0, 0].legend(fontsize=8)
fig.suptitle(f"Chart 20 – Segment aggregate error before and after calibration ({BASIS_LABEL}, production proxy)", y=1.01)
fig.tight_layout()
save_chart(fig, "segment_error_before_after")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** Segments that cut *across* scenarios are reconciled exactly after calibration, because they are unions of scenario-year-cohort groups. These are premium segment, contract type, benefit type and period, projection-year band, and age/term. Segments that cut *within* a scenario-year-cohort keep small residual aggregate errors, all within ±0.25% after calibration: deferred period, occupation, sex and smoker. Model-point WAPE improves for every segment and every scenario except projection years 11–25, where it is unchanged (5.3%). For example, age 55 / term 10 improves from 8.9% to 6.6%, and Level / STIP2 from 6.8% to 6.5%. No business segment becomes systematically mis-stated as a result of the calibration.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 21 – Remaining within-scenario segment errors after calibration
# MAGIC
# MAGIC **Why / question:** after calibration each scenario reconciles, but are some rating segments consistently over-stated *inside* every scenario, funded by others? This is the finest level of cross-subsidy that can be measured.
# MAGIC **Look for:** a whole column consistently red or blue (a systematic transfer for that segment across all scenarios) versus a pale, mixed pattern (no systematic transfer).

# COMMAND ----------

within_cols = []
for c in ["DefPeriod", "Age", "OccClass", "Sex", "Smoker"]:
    e = agg_error(fit, "Prod_Cal", [RUN_COL, c], BASIS_COL)["Error_Pct"].unstack(c)
    e.columns = [f"{c}={v}" for v in e.columns]
    within_cols.append(e)
within = pd.concat(within_cols, axis=1) * 100
vm = float(np.nanmax(np.abs(within.to_numpy())))
fig, ax = plt.subplots(figsize=(11, 8))
im = ax.imshow(within.to_numpy(), aspect="auto", cmap=DIVERGING, vmin=-vm, vmax=vm)
ax.set_xticks(range(within.shape[1]))
ax.set_xticklabels(within.columns, rotation=45, ha="right")
ax.set_yticks(range(within.shape[0]))
ax.set_yticklabels(within.index, fontsize=7)
ax.grid(False)
for i in range(within.shape[0]):
    for j in range(within.shape[1]):
        ax.text(j, i, f"{within.iat[i, j]:.1f}", ha="center", va="center", fontsize=5.5, color="#191919")
fig.colorbar(im, ax=ax, label="Aggregate error after calibration (%)")
ax.set_title("Chart 21 – Within-scenario segment error after calibration (all years, production proxy)")
save_chart(fig, "within_scenario_segment_error")

# Within-scenario error of each term cohort (all years) under each calibration choice
cohort_rows = []
for lab, col in [("Production raw", "Prod_Raw"), ("Production, ERC_Run × Year factors", "Prod_Cal_ScenarioYear"),
                 ("Production, recommended factors", "Prod_Cal"), ("Unseen MPs, raw", "MPCV_Raw"),
                 ("Unseen MPs, ERC_Run × Year factors", "MPCV_Cal_ScenarioYear"), ("Unseen MPs, recommended factors", "MPCV_Cal")]:
    e = agg_error(fit, col, [RUN_COL, TERM_COL], BASIS_COL)["Error_Pct"].unstack(TERM_COL)
    row = {"Prediction": lab}
    for coh in sorted(e.columns, key=int):
        row[f"Term {coh}: mean |error|"] = float(e[coh].abs().mean())
        row[f"Term {coh}: scenarios > 5%"] = int((e[coh].abs() > 0.05).sum())
    cohort_rows.append(row)
term_cohort_check = pd.DataFrame(cohort_rows)
show(term_cohort_check, "Within-scenario error of each term cohort (all years; 32 scenarios)")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.**
# MAGIC
# MAGIC - **Age columns are exactly zero.** In this model-point grid, entry age and term cohort are aliased (age 25 ↔ term 40, age 40 ↔ term 25, age 55 ↔ term 10), so the term-cohort factors also reconcile each age group inside every scenario. With `ERC_Run × Year` factors alone, the age-55 column was out by up to ±10% in a third of the scenarios (Section 7.4 table).
# MAGIC - **Deferred period, occupation and smoker** show small, mixed residuals: mostly within ±3%, with no column uniformly one colour.
# MAGIC - **Sex is the one remaining systematic pattern.** In the four Level / STIP2 scenarios (Run03, Run07, Run19, Run23), female business is over-stated by about 7–8% and male business under-stated by about 4%. In the Level / NRA scenarios (Run01, Run05), the pattern is about −3% / +4.5%. It is identical across G/R and RP/NLP and is present before calibration, so it is a raw-model limitation, not a calibration effect. Adding Sex × benefit-period (and Sex × deferred-period) indicators to the model was tested. It improved LORO WAPE slightly (7.0% → 6.6%) but only reduced the within-scenario sex error from 2.9% to about 2.4–2.7%, so it is not a fix. It is recorded as an open item rather than solved by calibrating on a rating factor that the model itself should explain.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7.5 Cross-subsidisation summary – every level
# MAGIC
# MAGIC **Why:** one table that answers "has cross-subsidisation been eliminated?" at each level, from the whole book down to individual model points.
# MAGIC
# MAGIC For each level the error of the *child* groups (for example the 32 scenarios) is compared with the error of their *parent* group (for example the whole book). Three measures are reported, each as % of total capital on the production aggregation basis:
# MAGIC
# MAGIC - **Gross** – the sum of absolute child errors: all mis-statement visible at the child level.
# MAGIC - **Net** – the sum of absolute parent errors after the children are netted.
# MAGIC - **Offset = Gross − Net** – mis-statement hidden by netting. This is the cross-subsidy: over-statement in one child paying for under-statement in another.
# MAGIC
# MAGIC **How to read it.** For the levels that calibration controls (scenarios, G/R pairs, projection years), success means **Gross = 0** after calibration. Then every child reconciles on its own, and nothing is left to offset. For the levels *inside* a scenario-year (deferred periods, model points), calibration cannot remove the relative error between model points, because one factor scales every model point in the group. There, the right test is that **Gross** does not increase. Net falls to zero by construction once the scenario-year total is forced to the actual, so all remaining error is then labelled "offset". That is an arithmetic consequence of reconciling the total, not a new cross-subsidy.

# COMMAND ----------

levels = [
    ("1. Between ERC scenarios (whole book)", None, [RUN_COL]),
    ("2. Between Guaranteed and Reviewable on the same pricing run", [PRICING_RUN_COL], [RUN_COL]),
    ("3. Between projection years within an ERC scenario", [RUN_COL], [RUN_COL, YEAR_COL]),
    ("4. Between term cohorts within an ERC scenario-year", [RUN_COL, YEAR_COL], [RUN_COL, YEAR_COL, TERM_COL]),
    ("5. Between deferred periods within an ERC scenario-year", [RUN_COL, YEAR_COL], [RUN_COL, YEAR_COL, "DefPeriod"]),
    ("6. Between model points within an ERC scenario-year", [RUN_COL, YEAR_COL], [RUN_COL, YEAR_COL, MP_COL]),
]
CS_PREDICTIONS = [("Before – independent raw", "Indep_Raw"), ("Before – production raw", "Prod_Raw"),
                  ("After – ERC_Run × Year only", "Prod_Cal_ScenarioYear"),
                  ("After – independent + calibration", "Indep_Cal"), ("After – production calibrated", "Prod_Cal")]
cs_rows = []
for lab, parent, child in levels:
    child_only = [c for c in child if c not in (parent or [])]
    for plab, col in CS_PREDICTIONS:
        d = error_decomposition(fit, col, parent, child_only, BASIS_COL)
        assert abs(d["Offset"] - offset_measure(fit, col, parent, child_only, BASIS_COL)) < 1e-12
        cs_rows.append({"Level": lab, "Prediction": plab, **d})
cross_subsidy_long = pd.DataFrame(cs_rows)
cross_subsidy_summary = cross_subsidy_long.pivot(index="Level", columns="Prediction", values=["Gross", "Net", "Offset"])
cross_subsidy_summary.columns = [f"{m} – {p}" for m, p in cross_subsidy_summary.columns]
cross_subsidy_summary = cross_subsidy_summary.reset_index()
cs_view = cross_subsidy_summary[["Level"] + [f"{m} – {p}" for m in ("Gross", "Net", "Offset")
                                             for p in ("Before – production raw", "After – ERC_Run × Year only",
                                                       "After – production calibrated")]]
show(cs_view, "Gross, net and offsetting error by level – production proxy (% of total capital)")
show(cross_subsidy_summary[["Level"] + [f"{m} – {p}" for m in ("Gross", "Offset")
                                        for p in ("Before – independent raw", "After – independent + calibration")]],
     "Same decomposition – independent proxy")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.**
# MAGIC
# MAGIC - **Levels 1–3 (between scenarios, between G and R, between years).** Before calibration, the raw proxy hides about 1.2% of capital in offsetting errors between scenarios and about 0.9% between years within a scenario. The sum of absolute scenario-year errors is about 2.1% of capital. After calibration, gross, net and offset are all exactly zero, for both the production and the independent proxy. **Each ERC scenario, and each year of it, now carries exactly its own capital. Cross-subsidisation at these levels is eliminated.**
# MAGIC - **Level 4 (between term cohorts).** With `ERC_Run × Year` factors alone, the offset between cohorts *rises* from 0.75% to 1.66% of capital: the scenario-year factor moves the small term-10 cohort further from its actual. The recommended term-cohort split brings it to exactly zero.
# MAGIC - **Levels 5–6 (inside a scenario-year-cohort).** Gross model-point error falls from 5.1% to 4.6% (`ERC_Run × Year`) and to 4.0% (recommended) of capital (weighted). Calibration removes the part of the error that is common to a whole group. What remains is the relative error between model points in the same group: the precision of the raw model, which no group factor can change. Once each group's net error is forced to zero, all the remainder is labelled "offset", which is why the offset at these levels rises even though gross error falls. Within-group over- and under-prediction of individual model points is inevitable for any proxy. Sections 7.3–7.4 show that it is centred on zero, and the only systematic residual is the sex pattern noted under Chart 21.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7.6 Independent reconciliation for every ERC scenario and projection year
# MAGIC
# MAGIC The full 1,280-row table is exported (`scenario_year_reconciliation.csv`). The notebook also checks that every one of the 2,400 scenario-year-cohort groups reconciles. The summary below shows, for each of the 32 scenarios, the largest scenario-year difference after calibration and the range of its factors. The notebook stops if any scenario-year does not reconcile.

# COMMAND ----------

recon = (agg_error(fit, "Prod_Raw", [RUN_COL, YEAR_COL], BASIS_COL)
         .rename(columns={"Actual": "Actual_Aggregate", "Predicted": "Raw_Proxy_Aggregate", "Error": "Error_Before", "Error_Pct": "Error_Pct_Before"})
         .join(agg_error(fit, "Prod_Cal", [RUN_COL, YEAR_COL], BASIS_COL)[["Predicted", "Error", "Error_Pct"]]
               .rename(columns={"Predicted": "Calibrated_Proxy_Aggregate", "Error": "Error_After", "Error_Pct": "Error_Pct_After"}))
         .join(agg_error(fit, "Indep_Raw", [RUN_COL, YEAR_COL], BASIS_COL)["Error_Pct"].rename("Error_Pct_Independent_Raw"))
         .reset_index()
         .merge(calibration_factors.groupby([RUN_COL, YEAR_COL]).agg(
                    Factor_Min=("Calibration_Factor", "min"), Factor_Max=("Calibration_Factor", "max"),
                    Term_Cohorts=("Calibration_Factor", "size"), Model_Points=("Model_Points", "sum")).reset_index(),
                on=[RUN_COL, YEAR_COL]))
recon["Effective_Scenario_Year_Factor"] = recon["Calibrated_Proxy_Aggregate"] / recon["Raw_Proxy_Aggregate"]
recon["Reconciles"] = np.isclose(recon["Calibrated_Proxy_Aggregate"], recon["Actual_Aggregate"], rtol=1e-10, atol=1e-10)
MAX_ABS_RECON = float(recon["Error_After"].abs().max())
if not recon["Reconciles"].all():
    raise AssertionError(f"Scenario-year reconciliation failed; max abs difference {MAX_ABS_RECON}")
grain_recon = agg_error(fit, "Prod_Cal", CALIBRATION_GRAIN, BASIS_COL)
if not np.allclose(grain_recon["Predicted"], grain_recon["Actual"], rtol=1e-10, atol=1e-10):
    raise AssertionError("Calibration-grain groups do not reconcile.")
alt_recon = agg_error(fit, "Prod_Cal_AltBasis", [RUN_COL, YEAR_COL], ALT_BASIS_COL)
if not np.allclose(alt_recon["Predicted"], alt_recon["Actual"], rtol=1e-10, atol=1e-10):
    raise AssertionError("Alternative-basis factors do not reconcile on their own basis.")
recon_by_scenario = (recon.groupby(RUN_COL).agg(Years=(YEAR_COL, "nunique"), Actual_All_Years=("Actual_Aggregate", "sum"),
                                                Error_Pct_Before_All_Years=("Error_Before", "sum"),
                                                Max_Abs_ScenarioYear_Error_Pct_Before=("Error_Pct_Before", lambda s: s.abs().max()),
                                                Max_Abs_Difference_After=("Error_After", lambda s: s.abs().max()),
                                                Factor_Min=("Factor_Min", "min"), Factor_Max=("Factor_Max", "max"),
                                                All_Years_Reconcile=("Reconciles", "all")).reset_index())
recon_by_scenario["Error_Pct_Before_All_Years"] /= recon_by_scenario["Actual_All_Years"]
recon_by_scenario = run_mapping[[RUN_COL, "Run", "Contract_Type", "Premium_Code", "Benefit Type", "Benefit Period"]].merge(recon_by_scenario, on=RUN_COL)
show(recon_by_scenario, "Independent reconciliation by ERC scenario (production calibrated proxy)")
print(f"All {len(recon)} ERC_Run × Year groups (and all {len(grain_recon)} calibration-grain groups) reconcile; "
      f"maximum absolute difference {MAX_ABS_RECON:.3e}.")

# COMMAND ----------

# MAGIC %md
# MAGIC # 8. Final model specification for Excel implementation
# MAGIC
# MAGIC ## 8.1 Mathematical specification
# MAGIC
# MAGIC For model point *i* in ERC scenario *r* and projection year *t*:
# MAGIC
# MAGIC 1. **Drivers.** For each of the seven source fields `x_k`: `z_k = LN(1 + MAX(x_k, 0))`.
# MAGIC 2. **Terms** (listed one per row, in order, in sheet `Coefficients`; `Type` says how to compute each):
# MAGIC    - `linear`: `z_k`
# MAGIC    - `rcs` (j = 1..K−2): `s_j(z_k) = [MAX(z−t_j,0)³ − MAX(z−t_{K−1},0)³·(t_K−t_j)/(t_K−t_{K−1}) + MAX(z−t_K,0)³·(t_{K−1}−t_j)/(t_K−t_{K−1})] / (t_K−t_1)²`, knots `t_1..t_K` per driver in sheet `Knots`
# MAGIC    - `product`: `z_a × z_b`
# MAGIC    - `indicator`: `1` if rating factor = level, else `0`
# MAGIC    - `indicator_x_driver`: `[rating factor = level] × z_k`
# MAGIC 3. **Linear predictor:** `η = β_0 + Σ_m β_m · term_m` (one `SUMPRODUCT`).
# MAGIC 4. **Raw proxy capital:** `RawVaR = EXP(η) × S`, where `S` is the Duan smearing factor (sheet `Parameters`).
# MAGIC 5. **Calibrated proxy capital:** `CalVaR = RawVaR × C_{r,t,c}`, with `C_{r,t,c}` looked up by `ERC_Run`, `Year` and term cohort `Term` in sheet `Factors`, e.g. `SUMIFS(Factors!Factor, Factors!ERC_Run, r, Factors!Year, t, Factors!Term, c)`.
# MAGIC 6. **Scenario aggregate:** `Σ_i Weight_i × CalVaR_i` over the model points of scenario *r* in year *t* (and of each term cohort within it) equals the actual stochastic aggregate exactly (on the fitting data).
# MAGIC
# MAGIC Every quantity is a closed-form, deterministic formula. No random elements, iterations or tree rules are involved. Term, Year and Term Remaining enter **only** through the factor lookup key, never through the regression.

# COMMAND ----------

# 8.2 Export the specification and verify it independently of the fitted Python object
excel_terms = final_model.term_table()
excel_terms["Source_Field_Var1"] = excel_terms["Var1"].map(LOG1P_FEATURES).fillna("")
excel_terms["Source_Field_Var2"] = excel_terms["Var2"].map(LOG1P_FEATURES).fillna("")
knots_table = pd.DataFrame([{"Driver": v, "Source_Field": LOG1P_FEATURES[v], **{f"t{j + 1}": float(t) for j, t in enumerate(k)}}
                            for v, k in final_model.knots_.items()])
excel_parameters = pd.DataFrame([
    {"Parameter": "Model", "Value": SELECTED_MODEL_NAME},
    {"Parameter": "Intercept (beta_0)", "Value": final_model.intercept_},
    {"Parameter": "Duan smearing factor (S)", "Value": DUAN_SMEARING_FACTOR},
    {"Parameter": "Ridge alpha", "Value": E2_ALPHA},
    {"Parameter": "Spline knots per driver", "Value": E2_KNOTS},
    {"Parameter": "Number of terms (excluding intercept)", "Value": len(excel_terms) - 1},
    {"Parameter": "Calibration grain", "Value": " x ".join(CALIBRATION_GRAIN)},
    {"Parameter": "Aggregation basis", "Value": BASIS_LABEL},
    {"Parameter": "Driver transform", "Value": "z = LN(1 + MAX(x, 0))"},
])


def score_from_specification(frame, terms, knots, smear):
    """Re-implement the proxy from the exported tables only (no use of the fitted model object)."""
    z = {v: np.log1p(pd.to_numeric(frame[src], errors="coerce").clip(lower=0).to_numpy(float)) for v, src in LOG1P_FEATURES.items()}
    kn = {r["Driver"]: np.array([r[c] for c in knots.columns if c.startswith("t") and pd.notna(r[c])]) for _, r in knots.iterrows()}
    eta = np.zeros(len(frame))
    for _, t in terms.iterrows():
        if t["Type"] == "intercept":
            v = np.ones(len(frame))
        elif t["Type"] == "linear":
            v = z[t["Var1"]]
        elif t["Type"] == "rcs":
            v = rcs_term(z[t["Var1"]], kn[t["Var1"]], int(t["Knot_j"]) - 1)
        elif t["Type"] == "product":
            v = z[t["Var1"]] * z[t["Var2"]]
        elif t["Type"] == "indicator":
            v = (frame[t["Var1"]].astype(str).str.strip().to_numpy() == str(t["Level"])).astype(float)
        else:
            v = (frame[t["Var1"]].astype(str).str.strip().to_numpy() == str(t["Level"])).astype(float) * z[t["Var2"]]
        eta += t["Coefficient"] * v
    return np.exp(eta) * smear


spec_check = score_from_specification(model_data, excel_terms, knots_table, DUAN_SMEARING_FACTOR)
SPEC_MAX_REL_DIFF = float(np.max(np.abs(spec_check / fit["Prod_Raw"].to_numpy() - 1)))
if SPEC_MAX_REL_DIFF > 1e-9:
    raise AssertionError(f"Exported specification does not reproduce the model (max rel diff {SPEC_MAX_REL_DIFF:.2e}).")
print(f"Independent re-implementation from the exported tables reproduces all {len(fit):,} raw predictions; "
      f"max relative difference {SPEC_MAX_REL_DIFF:.2e}.")
show(excel_parameters, "Model parameters")
show(knots_table, "Spline knots")
show(excel_terms.reindex(excel_terms["Coefficient"].abs().sort_values(ascending=False).index).head(15),
     "Largest coefficients (full list exported)")


# COMMAND ----------

# MAGIC %md
# MAGIC ## 8.3 Excel calculator workbook with live formulas
# MAGIC
# MAGIC `ERC_v2_Excel_Calculator.xlsx` implements steps 1–5 above **as Excel formulas** for a stratified sample of model-point-years (every ERC scenario, years across all three cohort windows). Coefficients sit in a row above the term columns, so each term is a visible, auditable column. The sheet also holds the Python predictions and a difference column. When the workbook is opened in Excel (which recalculates on open), the `Check` column should show differences of the order of 1e-12. Extend it to the full book by copying the formula rows down.

# COMMAND ----------

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter


def build_excel_calculator(path, sample, terms, knots, factors):
    _L = get_column_letter
    n_inputs = len(LOG1P_FEATURES) + len(CATEGORICAL_FEATURES)
    wb = Workbook()
    ws_readme = wb.active
    ws_readme.title = "README"
    lines = [
        "Income Protection ERC proxy – Excel calculator (model " + SELECTED_MODEL_NAME + ")",
        f"Calculator: one row per model-point-year. Columns A–{_L(4)} identify the row (ERC_Run, Year, Term cohort, MP_ID); "
        f"{_L(5)}–{_L(4 + n_inputs)} are inputs; {_L(5 + n_inputs)}–{_L(4 + n_inputs + len(LOG1P_FEATURES))} are drivers z = LN(1+MAX(x,0));",
        "term columns follow, each with its coefficient in row 2; Linear predictor = Intercept + SUMPRODUCT(coefficients, terms).",
        "Raw proxy = EXP(linear predictor) × smearing; Factor = SUMIFS lookup by ERC_Run, Year and Term cohort; Calibrated = Raw × Factor.",
        "Python_Raw / Python_Calibrated are the notebook's values; Check = relative difference (should be ~1e-12).",
        "Coefficients, Knots, Parameters and Factors sheets hold the full specification. Copy the Calculator rows to score more model points.",
        "Aggregation basis for factors: " + BASIS_LABEL + ". Alternative-basis factors are in Factors column F.",
        "Term cohort is used only to look up the calibration factor; it is not a regression predictor.",
    ]
    for i, l in enumerate(lines, start=1):
        ws_readme.cell(row=i, column=1, value=l)

    ws_p = wb.create_sheet("Parameters")
    ws_p.append(["Parameter", "Value"])
    ws_p.append(["Intercept", float(final_model.intercept_)])
    ws_p.append(["Smearing", float(DUAN_SMEARING_FACTOR)])
    ws_k = wb.create_sheet("Knots")
    kcols = [c for c in knots.columns if c.startswith("t")]
    ws_k.append(["Driver", "Source_Field"] + kcols)
    knot_cell = {}
    for r, (_, row) in enumerate(knots.iterrows(), start=2):
        ws_k.append([row["Driver"], row["Source_Field"]] + [float(row[c]) for c in kcols])
        knot_cell[row["Driver"]] = [f"Knots!${get_column_letter(3 + j)}${r}" for j in range(len(kcols))]
    ws_c = wb.create_sheet("Coefficients")
    ws_c.append(list(terms.columns))
    for _, row in terms.iterrows():
        ws_c.append([None if (isinstance(v, float) and np.isnan(v)) else v for v in row.tolist()])
    ws_f = wb.create_sheet("Factors")
    ws_f.append(["ERC_Run", "Year", "Term", "Lookup_Key", "Factor", "Factor_Alternative_Basis"])
    for _, row in factors.iterrows():
        ws_f.append([row[RUN_COL], int(row[YEAR_COL]), int(row[TERM_COL]), row["Lookup_Key"], float(row["Calibration_Factor"]),
                     float(row["Calibration_Factor_Alternative_Basis"])])
    n_f = len(factors) + 1

    ws = wb.create_sheet("Calculator", 1)
    id_cols = [RUN_COL, YEAR_COL, TERM_COL, MP_COL]
    raw_cols = list(LOG1P_FEATURES.values())
    cat_cols = CATEGORICAL_FEATURES
    headers = id_cols + raw_cols + cat_cols
    col_of = {h: get_column_letter(i + 1) for i, h in enumerate(headers)}
    zc0 = len(headers) + 1
    z_col = {}
    for j, (zname, src) in enumerate(LOG1P_FEATURES.items()):
        z_col[zname] = get_column_letter(zc0 + j)
        headers.append(zname)
    tc0 = len(headers) + 1
    term_rows = terms[terms["Type"] != "intercept"].reset_index(drop=True)
    term_cols = [get_column_letter(tc0 + j) for j in range(len(term_rows))]
    headers += list(term_rows["Term"])
    out_names = ["Linear_Predictor", "Raw_Proxy", "Calibration_Factor", "Calibrated_Proxy", "Python_Raw", "Python_Calibrated", "Check_Raw", "Check_Calibrated"]
    oc = {n: get_column_letter(len(headers) + 1 + i) for i, n in enumerate(out_names)}
    headers += out_names
    ws.cell(row=1, column=1, value="Coefficient row (row 2) applies to the term column below it")
    for j, (_, t) in enumerate(term_rows.iterrows()):
        ws.cell(row=2, column=tc0 + j, value=float(t["Coefficient"]))
    for i, h in enumerate(headers, start=1):
        c = ws.cell(row=3, column=i, value=h)
        c.font = Font(bold=True)
        c.alignment = Alignment(wrap_text=True)
    first_term, last_term = term_cols[0], term_cols[-1]
    for r_i, (_, row) in enumerate(sample.iterrows(), start=4):
        for h in id_cols + raw_cols:
            v = row[h]
            ws[f"{col_of[h]}{r_i}"] = int(v) if h in (YEAR_COL, TERM_COL) else (str(v) if h in (RUN_COL, MP_COL) else float(v))
        for h in cat_cols:
            ws[f"{col_of[h]}{r_i}"] = str(row[h])
        for zname, src in LOG1P_FEATURES.items():
            ws[f"{z_col[zname]}{r_i}"] = f"=LN(1+MAX({col_of[src]}{r_i},0))"
        for j, (_, t) in enumerate(term_rows.iterrows()):
            cell = f"{term_cols[j]}{r_i}"
            if t["Type"] == "linear":
                f = f"={z_col[t['Var1']]}{r_i}"
            elif t["Type"] == "rcs":
                z = f"{z_col[t['Var1']]}{r_i}"
                k = knot_cell[t["Var1"]]
                K, jj = len(k), int(t["Knot_j"]) - 1
                tj, tkm1, tk, t1 = k[jj], k[K - 2], k[K - 1], k[0]
                f = (f"=(MAX({z}-{tj},0)^3-MAX({z}-{tkm1},0)^3*({tk}-{tj})/({tk}-{tkm1})"
                     f"+MAX({z}-{tk},0)^3*({tkm1}-{tj})/({tk}-{tkm1}))/({tk}-{t1})^2")
            elif t["Type"] == "product":
                f = f"={z_col[t['Var1']]}{r_i}*{z_col[t['Var2']]}{r_i}"
            elif t["Type"] == "indicator":
                f = f'=IF(TRIM({col_of[t["Var1"]]}{r_i}&"")="{t["Level"]}",1,0)'
            else:
                f = f'=IF(TRIM({col_of[t["Var1"]]}{r_i}&"")="{t["Level"]}",1,0)*{z_col[t["Var2"]]}{r_i}'
            ws[cell] = f
        ws[f"{oc['Linear_Predictor']}{r_i}"] = f"=Parameters!$B$2+SUMPRODUCT(${first_term}$2:${last_term}$2,{first_term}{r_i}:{last_term}{r_i})"
        ws[f"{oc['Raw_Proxy']}{r_i}"] = f"=EXP({oc['Linear_Predictor']}{r_i})*Parameters!$B$3"
        ws[f"{oc['Calibration_Factor']}{r_i}"] = (f"=SUMIFS(Factors!$E$2:$E${n_f},Factors!$A$2:$A${n_f},{col_of[RUN_COL]}{r_i},"
                                                  f"Factors!$B$2:$B${n_f},{col_of[YEAR_COL]}{r_i},"
                                                  f"Factors!$C$2:$C${n_f},{col_of[TERM_COL]}{r_i})")
        ws[f"{oc['Calibrated_Proxy']}{r_i}"] = f"={oc['Raw_Proxy']}{r_i}*{oc['Calibration_Factor']}{r_i}"
        ws[f"{oc['Python_Raw']}{r_i}"] = float(row["Prod_Raw"])
        ws[f"{oc['Python_Calibrated']}{r_i}"] = float(row["Prod_Cal"])
        ws[f"{oc['Check_Raw']}{r_i}"] = f"=ABS({oc['Raw_Proxy']}{r_i}/{oc['Python_Raw']}{r_i}-1)"
        ws[f"{oc['Check_Calibrated']}{r_i}"] = f"=ABS({oc['Calibrated_Proxy']}{r_i}/{oc['Python_Calibrated']}{r_i}-1)"
    ws.freeze_panes = "D4"
    for c in list(oc.values()):
        ws[f"{c}3"].fill = PatternFill("solid", fgColor="FCE4D6")
    wb.save(path)


sample_years = [1, 5, 10, 11, 18, 25, 26, 33, 40]
calc_sample = (fit.merge(model_data[[RUN_COL, MP_COL, YEAR_COL] + list(LOG1P_FEATURES.values())], on=[RUN_COL, MP_COL, YEAR_COL])
               .loc[lambda d: d[YEAR_COL].isin(sample_years)]
               .sample(frac=1.0, random_state=RANDOM_STATE)
               .drop_duplicates(CALIBRATION_GRAIN)
               .sort_values(CALIBRATION_GRAIN)
               .reset_index(drop=True))
calc_path = out_path("ERC_v2_Excel_Calculator.xlsx")
build_excel_calculator(calc_path, calc_sample, excel_terms, knots_table, calibration_factors)
_publish(calc_path, "ERC_v2_Excel_Calculator.xlsx")
OUTPUT_FILES.append("ERC_v2_Excel_Calculator.xlsx")
print(f"Excel calculator written with {len(calc_sample)} model-point-years and {len(excel_terms) - 1} term columns.")


# COMMAND ----------

# MAGIC %md
# MAGIC # 9. Optional – scoring a new batch with the frozen model and factors
# MAGIC
# MAGIC Set `SCORING_FILE` in Section 0 to score a new file with the same input columns (no target needed). The raw proxy uses the frozen coefficients; the calibration uses the frozen `ERC_Run × Year × Term cohort` factor table. Rows whose combination is not in the table receive factor 1 and are flagged. **Frozen factors reconcile exactly only for the fitting population.** For a changed model-point mix they are a best estimate of the scenario-year correction (Section 6.3 shows they still remove more than half of the scenario-year error for unseen model points).

# COMMAND ----------

scoring_predictions = pd.DataFrame()
if SCORING_FILE:
    sc_path = join_path(INPUT_DIR, SCORING_FILE)
    if not exists(sc_path):
        raise FileNotFoundError(sc_path)
    sc_raw = pd.read_csv(local_copy_for_read(sc_path), low_memory=False)
    for c in ("Run", "ERC_Run"):
        sc_raw[c] = sc_raw[c].astype(str).str.strip()
    sc = make_features(sc_raw)
    scoring_predictions = sc[[RUN_COL, MP_COL, YEAR_COL, TERM_COL]].copy()
    scoring_predictions[TERM_COL] = scoring_predictions[TERM_COL].astype(float).astype(int).astype(str)
    scoring_predictions[YEAR_COL] = scoring_predictions[YEAR_COL].astype(int)
    scoring_predictions["Proxy_Raw"] = np.exp(final_model.predict_log(sc)) * DUAN_SMEARING_FACTOR
    scoring_predictions = scoring_predictions.merge(calibration_factors[CALIBRATION_GRAIN + ["Calibration_Factor"]],
                                                    on=CALIBRATION_GRAIN, how="left")
    scoring_predictions["Factor_Status"] = np.where(scoring_predictions["Calibration_Factor"].isna(), "No factor – 1 applied", "Frozen factor")
    scoring_predictions["Calibration_Factor"] = scoring_predictions["Calibration_Factor"].fillna(1.0)
    scoring_predictions["Proxy_Calibrated"] = scoring_predictions["Proxy_Raw"] * scoring_predictions["Calibration_Factor"]
    save_csv(scoring_predictions, "scoring_batch_predictions")
    print(f"Scored {len(scoring_predictions):,} rows.")
else:
    print("SCORING_FILE is None – optional scoring skipped.")


# COMMAND ----------

# MAGIC %md
# MAGIC # 10. Outputs and executive summary
# MAGIC
# MAGIC All outputs go to the new folder printed below. The previous `outputs/` folder is untouched.

# COMMAND ----------

# 10.1 Export tables, row-level predictions, model artefacts and the summary workbook
row_level_cols = [RUN_COL, PRICING_RUN_COL, MP_COL, YEAR_COL, "Contract_Type", "Premium Segment", "Benefit Type", "Benefit Period",
                  "DefPeriod", "Age", "OccClass", "Sex", "Smoker", "Term", "Term Remaining", WEIGHT_COL, "Count", TARGET_COL,
                  "Indep_Raw", "Indep_Cal", "Prod_Raw", "Calibration_Factor", "Prod_Cal", "Prod_Cal_AltBasis",
                  "Prod_Cal_ScenarioYear", "MPCV_Raw", "MPCV_Cal_ScenarioYear", "MPCV_Cal", "PctErr_Indep_Raw", "PctErr_Prod_Raw", "PctErr_Prod_Cal"]
holdout_out = test_data[[RUN_COL, PRICING_RUN_COL, MP_COL, YEAR_COL, TARGET_COL]].copy()
for name in MODEL_ORDER:
    holdout_out[f"Pred_{name}"] = holdout_pred[name]

tables = {
    "01_selection_summary": selection_summary, "02_model_comparison": model_comparison,
    "03_previous_vs_revised": previous_vs_revised, "04_validation_fold_review": fold_review,
    "05_loro_by_run": run_level_wape, "06_e2_tuning": e2_tuning, "07_overfit_assessment": overfit_table,
    "08_response_curves": response_table, "09_pooled_vs_separate": pooled_vs_separate, "10_rp_specific_fields": rp_field_test,
    "11_gof_overall_before_after": gof_all, "12_gof_segments_before": seg_before, "13_gof_segments_after": seg_after,
    "14_weight_basis_evidence": basis_evidence, "15_weight_basis_consequence": basis_consequence,
    "16_weight_vs_unweighted_factors": basis_cmp, "17_calibration_grain_comparison": grain_comparison,
    "18_calibration_generalisation": calibration_generalisation, "19_calibration_factors": calibration_factors,
    "20_scenario_year_reconciliation": recon, "21_reconciliation_by_scenario": recon_by_scenario,
    "22_inter_scenario_offset": inter_scenario, "23_guaranteed_reviewable_offset": gr_offset,
    "24_year_offset": year_offset, "25_model_point_adjustments": mp_change, "26_cross_subsidy_summary": cross_subsidy_summary, "26b_term_cohort_check": term_cohort_check,
    "27_within_scenario_segment_error": within.reset_index(), "28_excel_parameters": excel_parameters,
    "29_excel_knots": knots_table, "30_excel_terms_coefficients": excel_terms, "31_structural_gr_check": gr_check,
    "32_structural_rp_identities": rp_identities, "33_structural_weight_profile": weight_profile,
    "34_data_quality": data_quality, "35_mapping_validation": mapping_validation,
}
for name, frame in tables.items():
    if frame is not None and len(frame):
        save_csv(frame, name)
save_csv(fit[row_level_cols], "model_point_predictions_before_after_calibration")
save_csv(holdout_out, "holdout_predictions_all_models")

summary_path = out_path("ERC_v2_Model_and_Calibration_Summary.xlsx")
with pd.ExcelWriter(summary_path, engine="openpyxl") as xw:
    for name, frame in tables.items():
        if frame is not None and len(frame):
            frame.to_excel(xw, sheet_name=name[:31], index=False)
_publish(summary_path, "ERC_v2_Model_and_Calibration_Summary.xlsx")
OUTPUT_FILES.append("ERC_v2_Model_and_Calibration_Summary.xlsx")

model_file = out_path(f"erc_v2_{SELECTED_MODEL_NAME}.joblib")
joblib.dump({"model": final_model, "smearing": DUAN_SMEARING_FACTOR, "factors": calibration_factors}, model_file)
_publish(model_file, model_file.name)
metadata = {
    "selected_model": SELECTED_MODEL_NAME, "target": TARGET_COL, "target_transform": "log",
    "driver_transform": "ln(1 + max(x, 0))", "drivers": LOG1P_FEATURES, "rating_factors": CATEGORICAL_FEATURES,
    "excluded_predictors": EXCLUDED_PREDICTORS, "reference_levels": REFERENCE_LEVELS,
    "ridge_alpha": E2_ALPHA, "spline_knots": E2_KNOTS, "duan_smearing_factor": DUAN_SMEARING_FACTOR,
    "n_terms": int(len(excel_terms) - 1), "calibration_grain": CALIBRATION_GRAIN, "aggregation_basis": BASIS_LABEL,
    "primary_validation": "leave-one-pricing-run-out (12 training runs)", "holdout_pricing_runs": TEST_RUNS,
    "max_abs_reconciliation_difference": MAX_ABS_RECON, "spec_reimplementation_max_rel_diff": SPEC_MAX_REL_DIFF,
    "input_dir": INPUT_DIR, "created_utc": datetime.now(timezone.utc).isoformat(),
    "versions": {"pandas": pd.__version__, "numpy": np.__version__, "scikit-learn": sklearn.__version__},
}
meta_path = out_path("erc_v2_model_metadata.json")
meta_path.write_text(json.dumps(metadata, indent=2, default=str))
_publish(meta_path, meta_path.name)
OUTPUT_FILES += [model_file.name, meta_path.name]
print(f"{len(OUTPUT_FILES)} output files written to {OUTPUT_DIR}")


# COMMAND ----------

# 10.2 Live executive summary (figures from this run)
g = gof_all.set_index("Prediction")
cs = cross_subsidy_summary.set_index("Level")
CS1, CS2, CS3, CS4, CS6 = (next(l for l in cs.index if l.startswith(k)) for k in ("1.", "2.", "3.", "4.", "6."))
cg = calibration_generalisation[calibration_generalisation["Basis"].eq("weighted" if BASIS_COL == WEIGHT_COL else "unweighted")].set_index(
    "Factors applied to held-out model points")
mc = model_comparison.set_index("Model")
exec_summary = pd.DataFrame([
    ("Selected model", SELECTED_MODEL_NAME),
    ("Terms in Excel formula", f"{len(excel_terms) - 1} + intercept (one SUMPRODUCT)"),
    ("Independent accuracy – new pricing run (LORO WAPE / MdAPE)", f"{pct(mc.loc[SELECTED_MODEL_NAME, 'LORO_WAPE'])} / {pct(mc.loc[SELECTED_MODEL_NAME, 'LORO_MdAPE'])}"),
    ("Independent accuracy – unseen model points (WAPE)", pct(mc.loc[SELECTED_MODEL_NAME, "MPCV_WAPE"])),
    ("Independent accuracy – untouched holdout runs (WAPE)", pct(mc.loc[SELECTED_MODEL_NAME, "Holdout_WAPE"])),
    ("Previous Spline Ridge (E) – LORO / holdout WAPE", f"{pct(mc.loc['E_Spline_Ridge', 'LORO_WAPE'])} / {pct(mc.loc['E_Spline_Ridge', 'Holdout_WAPE'])}"),
    ("Random Forest benchmark – LORO / unseen MP / holdout WAPE",
     f"{pct(mc.loc['F_Random_Forest', 'LORO_WAPE'])} / {pct(mc.loc['F_Random_Forest', 'MPCV_WAPE'])} / {pct(mc.loc['F_Random_Forest', 'Holdout_WAPE'])}"),
    ("Before calibration – max |scenario error| (independent)", pct(g.loc["A. Independent raw proxy (LORO)", "Scenario |error| max"])),
    ("Before calibration – mean |scenario-year error| (independent)", pct(g.loc["A. Independent raw proxy (LORO)", "Scenario-year |error| mean"])),
    ("After calibration – max |scenario-year difference|", f"{MAX_ABS_RECON:.1e} (exact)"),
    ("Cross-subsidy (offset) between scenarios: before → after", f"{pct(cs.loc[CS1, 'Offset – Before – production raw'], 2)} → {pct(cs.loc[CS1, 'Offset – After – production calibrated'], 2)}"),
    ("Cross-subsidy (offset) G vs R on same pricing run: before → after", f"{pct(cs.loc[CS2, 'Offset – Before – production raw'], 2)} → {pct(cs.loc[CS2, 'Offset – After – production calibrated'], 2)}"),
    ("Cross-subsidy (offset) between projection years: before → after", f"{pct(cs.loc[CS3, 'Offset – Before – production raw'], 2)} → {pct(cs.loc[CS3, 'Offset – After – production calibrated'], 2)}"),
    ("Gross scenario-year error: before → after", f"{pct(cs.loc[CS3, 'Gross – Before – production raw'], 2)} → {pct(cs.loc[CS3, 'Gross – After – production calibrated'], 2)}"),
    ("Gross model-point error within scenario-year (precision): before → after", f"{pct(cs.loc[CS6, 'Gross – Before – production raw'], 2)} → {pct(cs.loc[CS6, 'Gross – After – production calibrated'], 2)}"),
    ("Cross-subsidy (offset) between term cohorts: before → ERC_Run × Year only → recommended",
     f"{pct(cs.loc[CS4, 'Offset – Before – production raw'], 2)} → {pct(cs.loc[CS4, 'Offset – After – ERC_Run × Year only'], 2)} → {pct(cs.loc[CS4, 'Offset – After – production calibrated'], 2)}"),
    ("Model-point WAPE: production raw → calibrated", f"{pct(g.loc['C. Production raw proxy', 'MP WAPE'])} → {pct(g.loc['D. Production calibrated proxy (deliverable)', 'MP WAPE'])}"),
    ("Model-point MdAPE: production raw → calibrated", f"{pct(g.loc['C. Production raw proxy', 'MP MdAPE'])} → {pct(g.loc['D. Production calibrated proxy (deliverable)', 'MP MdAPE'])}"),
    ("Unseen model points: term-10 cohort scenarios out by >5%: raw → ERC_Run × Year → recommended",
     f"{cg.loc['None (raw proxy)', 'Term-10 cohort: scenarios with |error| > 5%']} → {cg.loc[GRAIN_SY_LABEL, 'Term-10 cohort: scenarios with |error| > 5%']} → {cg.loc[GRAIN_REC_LABEL, 'Term-10 cohort: scenarios with |error| > 5%']} (of 32)"),
    ("Unseen model points: scenario-year error raw → with factors from other MPs",
     f"{pct(cg.loc['None (raw proxy)', 'Scenario-year |error| mean'])} → {pct(cg.loc[GRAIN_REC_LABEL, 'Scenario-year |error| mean'])}"),
    ("Calibration factors: range (5th–95th pct)", f"{calibration_factors['Calibration_Factor'].min():.3f}–{calibration_factors['Calibration_Factor'].max():.3f} "
                                                  f"({calibration_factors['Calibration_Factor'].quantile(0.05):.3f}–{calibration_factors['Calibration_Factor'].quantile(0.95):.3f})"),
    ("Aggregation basis", BASIS_LABEL),
    ("Excel specification reproduces Python (max rel. diff.)", f"{SPEC_MAX_REL_DIFF:.1e}"),
], columns=["Item", "Result"])
save_csv(exec_summary, "00_executive_summary")
show(exec_summary, "EXECUTIVE SUMMARY – figures from this run")
print("Outputs:", OUTPUT_DIR)
