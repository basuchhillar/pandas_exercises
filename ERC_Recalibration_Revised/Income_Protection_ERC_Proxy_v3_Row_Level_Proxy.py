# Databricks notebook source
# MAGIC %md
# MAGIC # Income Protection ERC Proxy – Accuracy at Model-Point-Year (Projection) Level
# MAGIC
# MAGIC ## Objective of this version
# MAGIC
# MAGIC The previous recalibrated proxy (E2 with `ERC_Run × Year × Term cohort` calibration) reconciles every ERC scenario-year *in aggregate*. This version asks a different question: **is each individual projection – one model point, in one projection year, in one ERC scenario – predicted accurately, without relying on calibration?**
# MAGIC
# MAGIC The notebook (1) shows that the previous model's row-level error is systematic and caused by functional form, not by missing inputs; (2) compares regression, tree and neural candidates on row-level measures (mean, median and tail error, share within ±5% / ±10%); (3) selects a model by a pre-stated rule that does not use the lowest WAPE; (4) shows how calibration relates to row-level accuracy; and (5) exports a fully specified model with an Excel workbook that reproduces it.
# MAGIC
# MAGIC ## What is unchanged from the previous notebooks
# MAGIC
# MAGIC - Inputs, the 32 independent `ERC_Run` scenarios, and the rule that the shared pricing `Run` is **never** a calibration identifier (it is used only to group validation folds).
# MAGIC - Seven cashflow drivers and nine rating factors; `Term`, `Term Remaining` and `Year` are **not** predictors; RP-only fields are not treated as zero for NLP.
# MAGIC - The validation design (leave-one-pricing-run-out, unseen model points, untouched holdout of four pricing runs) and the E2 specification.
# MAGIC - Previous outputs are retained; everything here is written to the new folder `outputs_v3_row_level_proxy`.
# MAGIC
# MAGIC ## How to run
# MAGIC
# MAGIC 1. Upload this file to the same data-lake folder as the existing inputs. 2. Attach to a cluster (Databricks Runtime ML 13+ or any runtime with `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `openpyxl`, `joblib`). 3. Run all. The input folder is inferred from the notebook location, or set `INPUT_DIR_OVERRIDE` in Section 0. 4. Expected run time: about 45–90 minutes on a 4-core node (the neural candidates are validated with many repeated fits; folds run in parallel). Set `N_JOBS = 1` in Section 4.1 for a strictly sequential run.
# MAGIC
# MAGIC The executive summary with all figures from the run is the last cell of the notebook and is saved as `00_executive_summary.csv`.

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
OUTPUT_SUBFOLDER = "outputs_v3_row_level_proxy"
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
E2_KNOTS, E2_ALPHA = 6, 0.3        # E2 specification selected in the previous notebook (tuned on training runs only)
BOOST_PARAMS = dict(max_iter=600, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0)
NN_HIDDEN = (32, 32)               # two hidden layers of tanh units in the correction network
NN_ALPHA = 1e-3                    # L2 penalty on the network weights
NN_SEEDS = (0, 1, 2)               # one network per seed; the correction is their average
NN_MAX_ITER = 400                  # Adam epochs (early stopping on training loss only)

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


_STAGING = Path(tempfile.mkdtemp(prefix="erc_v3_"))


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
# MAGIC # 4. Modelling for accuracy at model-point-year level
# MAGIC
# MAGIC ## 4.1 What changes compared with the previous notebooks
# MAGIC
# MAGIC The earlier recalibration judged candidates mainly by WAPE (a £-weighted error) and by how well *aggregates* reconcile. This notebook has a different objective: **each individual projection – one model point in one projection year of one ERC scenario – must be predicted accurately**, without relying on calibration to fix the totals.
# MAGIC
# MAGIC The yardsticks therefore change from aggregate and £-weighted measures to row-level measures, which treat every projection equally:
# MAGIC
# MAGIC | Measure | Meaning |
# MAGIC |---|---|
# MAGIC | **MAPE** | Mean absolute percentage error of a projection. *Primary measure.* |
# MAGIC | **MdAPE** | Median absolute percentage error: the typical projection. |
# MAGIC | **P90 / P95 APE** | The error that 90% / 95% of projections stay below: how bad the bad cases are. |
# MAGIC | **Within ±5% / ±10%** | Share of projections predicted to within that tolerance. |
# MAGIC | WAPE, bias | £-weighted error and net over/under-prediction, kept for continuity. |
# MAGIC
# MAGIC The train/test design is unchanged from the previous notebook (Section 4 there): the same 75/25 split by pricing run, leave-one-pricing-run-out (LORO) as the primary test, model-point-grouped cross-validation as the secondary test, and the untouched holdout as the final test. No candidate sees a held-out pricing run, model point or holdout run when it is fitted.
# MAGIC
# MAGIC The ridge models, Random Forest and settings carried over from the previous notebook (E2 with 6 knots and alpha 0.3, tuned there on training runs only) are re-evaluated here on the new yardsticks so that the comparison is like for like.

# COMMAND ----------

# 4.1 Split, folds and row-level metrics (identical split to the previous notebooks)
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor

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
LORO_FOLDS = list(LeaveOneGroupOut().split(train_data, groups=train_data[PRICING_RUN_COL]))
for f_idx, v_idx in LORO_FOLDS:
    for c in ["Premium Segment", "Benefit Type", "Benefit Period"]:
        assert set(train_data.iloc[v_idx][c]) <= set(train_data.iloc[f_idx][c])
MP_FOLDS = list(GroupKFold(n_splits=MODEL_POINT_CV_FOLDS).split(model_data, groups=model_data[MP_COL]))
print(f"Training rows {len(train_data):,} ({train_data[PRICING_RUN_COL].nunique()} pricing runs); "
      f"holdout rows {len(test_data):,} ({TEST_RUNS}); {len(LORO_FOLDS)} LORO folds; {len(MP_FOLDS)} model-point folds.")


def row_metrics(actual, predicted):
    """Row-level (projection-level) error measures. Percentage errors are relative to the actual VaR."""
    a, p = np.asarray(actual, float), np.asarray(predicted, float)
    ape = np.abs(p - a) / np.maximum(a, 1e-12)
    return {"Rows": len(a), "MAPE": float(ape.mean()), "MdAPE": float(np.median(ape)),
            "P90_APE": float(np.quantile(ape, 0.90)), "P95_APE": float(np.quantile(ape, 0.95)),
            "Within_5pct": float((ape <= 0.05).mean()), "Within_10pct": float((ape <= 0.10).mean()),
            "WAPE": float(np.abs(p - a).sum() / a.sum()), "Bias_Pct": float((p - a).sum() / a.sum())}


N_JOBS = -1   # folds are fitted in parallel; set to 1 for a strictly sequential run


def cross_validate(make_model, df, folds, label=""):
    """Out-of-fold predictions; the folds are independent fits and run in parallel."""
    def one(fit_idx, val_idx):
        with threadpool_limits(limits=1):          # one BLAS thread per fold: the folds already run in parallel
            p, pl, _, _ = fit_and_predict(make_model, df.iloc[fit_idx], df.iloc[val_idx])
        return val_idx, p, pl
    results = Parallel(n_jobs=N_JOBS)(delayed(one)(f, v) for f, v in folds)
    oof, oof_log = np.full(len(df), np.nan), np.full(len(df), np.nan)
    fold_id = np.full(len(df), -1)
    for k, (val_idx, p, pl) in enumerate(results, start=1):
        oof[val_idx], oof_log[val_idx], fold_id[val_idx] = p, pl, k
    if np.isnan(oof).any():
        raise RuntimeError(f"Incomplete out-of-fold predictions for {label}")
    return oof, oof_log, fold_id


# COMMAND ----------

# MAGIC %md
# MAGIC ## 4.2 Why a different kind of model is needed – diagnosing the row-level error
# MAGIC
# MAGIC **Question:** the selected model (E2) reconciles well in aggregate but its individual projections are only moderately accurate. Is the remaining row-level error *noise* (random simulation error in the stochastic VaR, which no proxy can remove) or *structure* (something systematic the model does not capture)?
# MAGIC
# MAGIC **How we tell:** if the errors were noise, an over-prediction in one projection year would be unrelated to the next year's error. If they are structure, errors persist across years of the same model point and are shared by the Guaranteed and Reviewable scenarios (which have identical inputs).
# MAGIC
# MAGIC **What to look for:** high correlation between neighbouring years' errors, and between the Guaranteed and Reviewable errors.

# COMMAND ----------

# 4.2 Residual structure of the previous best model (E2) on unseen pricing runs
E2_KNOTS_FIXED, E2_ALPHA_FIXED = E2_KNOTS, E2_ALPHA


def make_e2():
    return TransparentRidge(NUMERIC_FEATURES, CATEGORICAL_FEATURES, spline_vars=NUMERIC_FEATURES, n_knots=E2_KNOTS_FIXED,
                            poly=True, slope_factors=CATEGORICAL_FEATURES, alpha=E2_ALPHA_FIXED)


e2_oof, _, _ = cross_validate(make_e2, train_data, LORO_FOLDS, "E2 diagnosis")
diag = train_data[[RUN_COL, PRICING_RUN_COL, MP_COL, YEAR_COL, "Contract_Type", TARGET_COL]].copy()
diag["log_err"] = np.log(e2_oof / diag[TARGET_COL])
diag = diag.sort_values([RUN_COL, MP_COL, YEAR_COL]).reset_index(drop=True)
g = diag.groupby([RUN_COL, MP_COL])["log_err"]
prev_err = g.shift(1)
ok = prev_err.notna()
lag1 = float(np.corrcoef(diag.loc[ok, "log_err"], prev_err[ok])[0, 1])
pair = diag.pivot_table(index=[PRICING_RUN_COL, MP_COL, YEAR_COL], columns="Contract_Type", values="log_err")
mp_const_share = float(g.transform("mean").var() / diag["log_err"].var())
residual_diagnosis = pd.DataFrame([
    {"Check": "Correlation of a projection's error with the previous year's error (same model point and scenario)",
     "Result": lag1, "Reading": "Near 0 would mean random noise; near 1 means systematic structure"},
    {"Check": "Correlation of Guaranteed and Reviewable errors for identical inputs",
     "Result": float(pair.corr().iloc[0, 1]), "Reading": "Shared inputs → shared error: the model is missing a function of the inputs"},
    {"Check": "Share of error variance that is constant for a model point within a scenario",
     "Result": mp_const_share, "Reading": "A persistent level shift for the whole projection"},
])
show(residual_diagnosis, "Is the row-level error of E2 structure or noise? (unseen pricing runs)")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** The errors are strongly persistent from year to year (correlation about 0.83) and almost identical for the Guaranteed and Reviewable scenarios of a pricing run (about 0.85). About a third of the error variance is a constant shift for a whole model-point projection. This is **structure, not noise**: the proxy is missing a smooth function of the inputs, so a more flexible model can reduce the error substantially. It also means the error is not something the aggregate calibration can remove, because calibration scales whole groups rather than correcting individual projections.
# MAGIC
# MAGIC The next question is whether *information* is missing – the previous models used seven cashflow drivers, and the files contain further cashflow columns.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4.3 Do the unused cashflow columns add information?
# MAGIC
# MAGIC **Question:** the files hold other cashflow items (written premium, expenses, claims, interest, `ERC`, end-of-year sums at risk, further movements, PV of expenses and interest, benefit amount). Does any of them improve the row-level error of E2 when added?
# MAGIC
# MAGIC **How:** each column is added on its own as one extra term to E2 (signed `ln(1+|x|)`), and the LORO row-level error is compared with E2 alone.
# MAGIC
# MAGIC **Why some columns are deliberately not tested:** `Interest Rate` takes a different value in each projection year, so it acts as a hidden projection-year clock and would break the rule that Year is not a predictor. Constant columns (`Premium`, `Commission`, `Commission_Term`, `PV Commission`, `Movement: Active Maturity`, `Movement: Sick End of BP`, `SumAssuredBand`, `is_full_term`) cannot carry information. `Count` and `Weight` are portfolio weights, not drivers.

# COMMAND ----------

SCREEN_COLUMNS = {
    "Written Premium": "Written Premium", "Expenses": "Expenses", "Claims": "Claims", "Interest": "Interest", "ERC": "ERC",
    "SAR Active EOY": "Annual Sum at Risk Active Lives EOY", "SAR Sick EOY": "Annual Sum at Risk Sick Lives EOY",
    "Movement: Active Death": "Movement: Active Death", "Movement: Active Lapse": "Movement: Active Lapse",
    "Movement: Sick Death": "Movement: Sick Death", "PV Expenses": "PV Expenses", "PV Interest": "PV Interest",
    "BenefitAmount": "BenefitAmount",
}
screen_frame = train_data.copy()
for label, src in SCREEN_COLUMNS.items():
    v = pd.to_numeric(screen_frame[src], errors="coerce").fillna(0)
    screen_frame["x_" + label] = np.sign(v) * np.log1p(v.abs())
screen_rows = []
for label in [None] + list(SCREEN_COLUMNS):
    extra = [] if label is None else ["x_" + label]
    mk = lambda extra=extra: TransparentRidge(NUMERIC_FEATURES, CATEGORICAL_FEATURES, spline_vars=NUMERIC_FEATURES,
                                              n_knots=E2_KNOTS_FIXED, poly=True, slope_factors=CATEGORICAL_FEATURES,
                                              alpha=E2_ALPHA_FIXED, extra_linear=extra)
    p, _, _ = cross_validate(mk, screen_frame, LORO_FOLDS, str(label))
    screen_rows.append({"Column added to E2": label or "(none – E2 as is)", **{k: v for k, v in row_metrics(screen_frame[TARGET_COL], p).items()
                                                                              if k in ("MAPE", "MdAPE", "P95_APE", "Within_5pct", "WAPE")}})
extra_input_screen = pd.DataFrame(screen_rows)
show(extra_input_screen, "Row-level LORO error of E2 with one extra cashflow column added")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** No extra column improves the row-level error: MAPE stays at about 5.9–6.1% for every one of them, and several make it slightly worse. That includes `ERC`, whose log is 96% correlated with VaR: whatever it adds is already carried by the seven drivers. **The row-level error is therefore not caused by missing inputs, but by the shape of the function that links the same inputs to VaR.** The seven drivers and nine rating factors are kept, and the remaining effort goes into a more flexible – but still deterministic and Excel-reproducible – functional form.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4.4 Candidate models
# MAGIC
# MAGIC | Model | Specification | Role |
# MAGIC |---|---|---|
# MAGIC | **C, D, E** | Additive, interaction and spline ridges | Earlier candidates, re-measured at row level |
# MAGIC | **E2** | Spline-interaction ridge (176 terms) | Selected in the previous notebook for aggregate work |
# MAGIC | **F** Random Forest | As in the previous notebook | Non-linear benchmark; not Excel-reproducible |
# MAGIC | **G2** Boosted trees | 600 boosting rounds, 31 leaves, tuned (the previous Gradient Boosting was under-tuned) | Shows how accurate a flexible fit can be on the same inputs; not Excel-reproducible |
# MAGIC | **H** Neural network | 2 hidden layers (64, 32) of `tanh` units on the standardised drivers and rating-factor indicators | Flexible, and reproducible in Excel with matrix arithmetic and `TANH` |
# MAGIC | **I** E2 + neural correction | E2 as the backbone, plus one small network (32, 32) trained on E2's residual | Keeps E2's stable global behaviour; the network only learns the correction |
# MAGIC | **J** E2 + 3-network correction | As I, with the correction averaged over three networks (seeds 0, 1, 2) | Reduces the seed-to-seed variation of a single network |
# MAGIC
# MAGIC **How the neural models are made deterministic.** Weights are initialised from a fixed seed, trained with full-batch-order-independent settings (Adam, fixed batch size, no early-stopping split) and then *frozen*: the exported weights are the model. Re-running the notebook reproduces them; the Excel workbook uses the exported numbers and needs no training. Network size and penalty were chosen from a small development search (hidden widths 32–64, L2 penalty 1e-4 to 1e-3) judged on LORO only; the differences between those settings were smaller than the seed-to-seed variation reported in Section 4.7.
# MAGIC
# MAGIC **Term, Term Remaining and Year are not inputs of any candidate.** The network sees the same seven drivers and nine rating factors as every other model.

# COMMAND ----------

class NeuralModel:
    """Small tanh network(s) on log(VaR), optionally on top of an E2 backbone (`backbone=True`).

    Inputs: the seven drivers standardised with training mean/sd, and a full set of rating-factor indicators.
    With a backbone, the network is trained on the backbone's in-sample residual and the prediction is
    backbone + mean over networks of the (de-standardised) network output.
    """
    kind = "neural"

    def __init__(self, hidden=(32, 32), alpha=1e-3, seeds=(0,), backbone=True, max_iter=NN_MAX_ITER):
        self.hidden, self.alpha, self.seeds, self.backbone, self.max_iter = tuple(hidden), alpha, tuple(seeds), backbone, max_iter

    def _inputs(self, df, fit=False):
        if fit:
            n = df[NUMERIC_FEATURES].to_numpy(float)
            self.mu_, self.sd_ = n.mean(0), n.std(0)
            self.levels_ = {c: sorted(df[c].astype(str).unique(), key=lambda s: (len(s), s)) for c in CATEGORICAL_FEATURES}
            self.input_names_ = [f"z({v})" for v in NUMERIC_FEATURES] + [f"[{c} = {l}]" for c in CATEGORICAL_FEATURES for l in self.levels_[c]]
        num = (df[NUMERIC_FEATURES].to_numpy(float) - self.mu_) / self.sd_
        ind = [(df[c].astype(str).to_numpy() == l).astype(float) for c in CATEGORICAL_FEATURES for l in self.levels_[c]]
        return np.column_stack([num] + ind)

    def fit(self, df, y_log, sample_weight=None):
        X = self._inputs(df, fit=True)
        self.base_ = make_e2().fit(df, y_log) if self.backbone else None
        target = y_log - self.base_.predict_log(df) if self.backbone else y_log
        self.ym_, self.ys_ = float(target.mean()), float(target.std())
        self.nets_ = []
        for sd in self.seeds:
            m = MLPRegressor(hidden_layer_sizes=self.hidden, activation="tanh", alpha=self.alpha, solver="adam",
                             learning_rate_init=3e-3, max_iter=self.max_iter, batch_size=512, random_state=sd,
                             n_iter_no_change=30, tol=1e-6).fit(X, (target - self.ym_) / self.ys_)
            self.nets_.append({"seed": sd, "weights": [w.copy() for w in m.coefs_], "biases": [b.copy() for b in m.intercepts_]})
        return self

    @staticmethod
    def _forward(net, X):
        h = X
        for w, b in zip(net["weights"][:-1], net["biases"][:-1]):
            h = np.tanh(h @ w + b)
        return (h @ net["weights"][-1] + net["biases"][-1]).ravel()

    def predict_log(self, df):
        X = self._inputs(df)
        out = np.mean([self._forward(n, X) for n in self.nets_], axis=0) * self.ys_ + self.ym_
        return out + self.base_.predict_log(df) if self.backbone else out

    def n_parameters(self):
        n = sum(w.size + b.size for net in self.nets_ for w, b in zip(net["weights"], net["biases"]))
        return n + (self.base_.n_parameters() if self.backbone else 0)


class BoostedTrees:
    """Tuned histogram gradient boosting on the same drivers and rating-factor indicators (benchmark only)."""
    kind = "tree"

    def __init__(self, **kw):
        self.kw = kw

    def _X(self, df, fit=False):
        if fit:
            self.enc_ = make_ohe().fit(df[CATEGORICAL_FEATURES].astype(str))
        return np.hstack([df[NUMERIC_FEATURES].to_numpy(float), self.enc_.transform(df[CATEGORICAL_FEATURES].astype(str))])

    def fit(self, df, y_log, sample_weight=None):
        self.m_ = HistGradientBoostingRegressor(random_state=RANDOM_STATE, **self.kw).fit(self._X(df, True), y_log)
        return self

    def predict_log(self, df):
        return self.m_.predict(self._X(df))

    def n_parameters(self):
        return int(sum(p.nodes.shape[0] for stage in self.m_._predictors for p in stage))


CANDIDATES = {
    "C_Additive_Ridge": dict(make=lambda: TransparentRidge(NUMERIC_FEATURES, CATEGORICAL_FEATURES, alpha=RIDGE_ALPHA),
                             family="Regression"),
    "D_Interaction_Ridge": dict(make=lambda: TransparentRidge(NUMERIC_FEATURES, CATEGORICAL_FEATURES, poly=True, alpha=RIDGE_ALPHA),
                                family="Regression"),
    "E_Spline_Ridge": dict(make=lambda: TransparentRidge(NUMERIC_FEATURES, CATEGORICAL_FEATURES, spline_vars=NUMERIC_FEATURES,
                                                         n_knots=SPLINE_KNOTS, alpha=RIDGE_ALPHA), family="Regression"),
    "E2_Spline_Interaction_Ridge": dict(make=make_e2, family="Regression"),
    "F_Random_Forest": dict(make=lambda: TreeModel(RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1, **RF_PARAMS),
                                                   NUMERIC_FEATURES, CATEGORICAL_FEATURES), family="Tree"),
    "G2_Boosted_Trees": dict(make=lambda: BoostedTrees(**BOOST_PARAMS), family="Tree"),
    "H_Neural_Network": dict(make=lambda: NeuralModel(hidden=(64, 32), alpha=1e-4, seeds=(0,), backbone=False), family="Neural"),
    "I_E2_plus_Neural_Correction": dict(make=lambda: NeuralModel(hidden=NN_HIDDEN, alpha=NN_ALPHA, seeds=(NN_SEEDS[0],)), family="Neural"),
    "J_E2_plus_3_Network_Correction": dict(make=lambda: NeuralModel(hidden=NN_HIDDEN, alpha=NN_ALPHA, seeds=NN_SEEDS), family="Neural"),
}
print("Candidates:", list(CANDIDATES))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4.5 Validation of all candidates at row level
# MAGIC
# MAGIC **Three independent tests, all measured per projection:**
# MAGIC 1. **LORO (primary):** each of the 12 training pricing runs is predicted by a model fitted on the other 11 – a product configuration the model has never seen.
# MAGIC 2. **Unseen model points (secondary):** all 57,600 rows, six folds in which twelve whole model points (every year, every scenario) are held out – a policy cell the model has never seen.
# MAGIC 3. **Untouched holdout (final):** the four held-out pricing runs, fitted once on the 12 training runs.
# MAGIC
# MAGIC **What to look for:** a model that is better on **all three** tests, not just one; a mean error (MAPE) and a tail (P95) that both fall; and a share of projections within ±5% that rises. A model that is excellent on LORO but unstable on unseen model points would be unsafe.

# COMMAND ----------

primary_oof, mp_oof, holdout_pred, fitted_on_train, timings = {}, {}, {}, {}, {}
import time
for name, spec_ in CANDIDATES.items():
    t0 = time.time()
    primary_oof[name], _, _ = cross_validate(spec_["make"], train_data, LORO_FOLDS, name)
    mp_oof[name], _, mp_fold_id = cross_validate(spec_["make"], model_data, MP_FOLDS, name)
    holdout_pred[name], _, _, fitted_on_train[name] = fit_and_predict(spec_["make"], train_data, test_data)
    timings[name] = time.time() - t0
    print(f"  {name}: done in {timings[name]:.0f}s")

validation_rows = []
for name in CANDIDATES:
    for test, actual, pred in [("LORO (unseen pricing runs)", train_data[TARGET_COL], primary_oof[name]),
                               ("Unseen model points", model_data[TARGET_COL], mp_oof[name]),
                               ("Untouched holdout runs", test_data[TARGET_COL], holdout_pred[name])]:
        validation_rows.append({"Model": name, "Family": CANDIDATES[name]["family"], "Test": test, **row_metrics(actual, pred)})
validation_long = pd.DataFrame(validation_rows)
validation_wide = validation_long.pivot(index="Model", columns="Test", values="MAPE").reindex(list(CANDIDATES))
validation_wide.columns = [f"MAPE – {c}" for c in validation_wide.columns]
show(validation_long[validation_long["Test"].str.startswith("LORO")].drop(columns=["Test", "Rows"]).round(4),
     "Primary test – leave-one-pricing-run-out (row-level)")
show(validation_long[validation_long["Test"].str.startswith("Unseen")].drop(columns=["Test", "Rows"]).round(4),
     "Secondary test – unseen model points (row-level)")
show(validation_long[validation_long["Test"].str.startswith("Untouched")].drop(columns=["Test", "Rows"]).round(4),
     "Final test – untouched holdout runs (row-level)")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 7 – Row-level error of every candidate on the three tests
# MAGIC
# MAGIC **Why / question:** a single picture of whether the more flexible models are really better, and whether they stay better on all three tests.
# MAGIC **Look for:** bars that are lower for the same model in every panel. Bars that are low in one panel and high in another mark an unstable model.

# COMMAND ----------

fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), sharey=True)
model_order = list(CANDIDATES)
fam_color = {"Regression": C_BEFORE, "Tree": C_GREY, "Neural": C_AFTER}
for ax, test in zip(axes, ["LORO (unseen pricing runs)", "Unseen model points", "Untouched holdout runs"]):
    d = validation_long[validation_long["Test"].eq(test)].set_index("Model").loc[model_order]
    ax.bar(range(len(d)), d["MAPE"] * 100, color=[fam_color[f] for f in d["Family"]])
    ax.scatter(range(len(d)), d["MdAPE"] * 100, color="#191919", zorder=3, s=22, label="Median (MdAPE)")
    ax.set_xticks(range(len(d)))
    ax.set_xticklabels([m.split("_")[0] for m in d.index], fontsize=9)
    ax.set(title=test, ylim=(0, max(14, float(validation_long["MAPE"].max() * 100 + 1))))
axes[0].set_ylabel("Mean absolute % error per projection (bars)")
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in fam_color.values()]
axes[0].legend(handles + [plt.Line2D([], [], marker="o", ls="", color="#191919")], list(fam_color) + ["Median error"], fontsize=8, loc="upper right")
fig.suptitle("Chart 7 – Row-level error (MAPE) of each candidate; C–E and E2 are regressions", y=1.02)
save_chart(fig, "candidate_row_level_error")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** Row-level accuracy depends on the functional form much more than the earlier aggregate-focused comparison suggested.
# MAGIC
# MAGIC - The ridge regressions, including E2, leave a mean error of about 6% per projection on unseen pricing runs (4.4% median, 16% at the 95th percentile, only about half of projections within ±5%). The Random Forest is better on pricing runs but worse on unseen model points.
# MAGIC - The tuned boosted trees (G2) show that a flexible fit on the same inputs can reach about 3.5% mean error on unseen pricing runs, so the inputs *do* contain the information; the earlier regressions were simply too rigid.
# MAGIC - The neural correction models are the most accurate overall: the three-network average (J) has a mean error of about 2.4% on unseen pricing runs, 3.6% on unseen model points and 3.2% on the untouched holdout, with 90% / 76% / 78% of projections within ±5% (E2: 55% / 52% / 54%).
# MAGIC - The plain neural network (H) is excellent on pricing runs but not safe on unseen model points: its error there is large in two of the six folds. Keeping E2 as the backbone and letting the network learn only the correction (I, J) removes that instability. The next section quantifies the seed-to-seed variation.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4.6 Are the neural models stable? Seeds, individual networks and the ensemble
# MAGIC
# MAGIC **Question:** a neural network's weights depend on a random starting point. Is the improvement a property of the method, or of one lucky seed? And does averaging three networks (J) reduce the variation?
# MAGIC
# MAGIC **How:** the three networks inside J are the same specification trained from seeds 0, 1 and 2. Each is evaluated on its own on the same three tests, and compared with their average.

# COMMAND ----------

seed_rows = []
seed_models = {f"I_seed{sd}": (lambda sd=sd: NeuralModel(hidden=NN_HIDDEN, alpha=NN_ALPHA, seeds=(sd,))) for sd in NN_SEEDS}
for label, mk in seed_models.items():
    if label == f"I_seed{NN_SEEDS[0]}":
        lo, mp_, ho = primary_oof["I_E2_plus_Neural_Correction"], mp_oof["I_E2_plus_Neural_Correction"], holdout_pred["I_E2_plus_Neural_Correction"]
    else:
        lo, _, _ = cross_validate(mk, train_data, LORO_FOLDS, label)
        mp_, _, _ = cross_validate(mk, model_data, MP_FOLDS, label)
        ho, _, _, _ = fit_and_predict(mk, train_data, test_data)
    for test, actual, pred in [("LORO (unseen pricing runs)", train_data[TARGET_COL], lo), ("Unseen model points", model_data[TARGET_COL], mp_),
                               ("Untouched holdout runs", test_data[TARGET_COL], ho)]:
        seed_rows.append({"Network": label, "Test": test, **row_metrics(actual, pred)})
for test, actual, d in [("LORO (unseen pricing runs)", train_data[TARGET_COL], primary_oof), ("Unseen model points", model_data[TARGET_COL], mp_oof),
                        ("Untouched holdout runs", test_data[TARGET_COL], holdout_pred)]:
    seed_rows.append({"Network": "J (average of the three)", "Test": test, **row_metrics(actual, d["J_E2_plus_3_Network_Correction"])})
seed_stability = pd.DataFrame(seed_rows)
show(seed_stability[["Network", "Test", "MAPE", "MdAPE", "P95_APE", "Within_5pct", "WAPE"]].round(4), "Single networks (seeds 0, 1, 2) versus their average")
seed_spread = (seed_stability[~seed_stability["Network"].str.startswith("J")].groupby("Test")["MAPE"].agg(["min", "max"]))
show(seed_spread.round(4), "Range of MAPE across the three single-network seeds")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** Every individual network improves substantially on E2 on all three tests, so the gain is not a lucky seed. Single networks do vary: the mean error moves by roughly half a percentage point from seed to seed. Averaging three networks (J) is better than every individual network on every test (for example unseen model points 3.6% against 4.1–5.2%) and removes most of the dependence on any one seed. Since the cost of the extra two networks is only additional columns in Excel (Section 8), the three-network average (J) is preferred for production unless the selection rule below says otherwise.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4.7 Does the neural model respond sensibly? – stability check on inputs
# MAGIC
# MAGIC **Why:** a flexible model must still behave like capital when the business changes size. As in the previous notebook, all seven monetary inputs are scaled together (a change in benefit amount), because the drivers move together in the data and single-driver changes are not identified.
# MAGIC
# MAGIC **Look for:** a median response of about +1.0 for a +10% input (capital roughly proportional), a narrow spread, and no rows where capital moves the wrong way.

# COMMAND ----------

MONETARY_INPUTS = list(LOG1P_FEATURES.values())


def capital_elasticity(model, frame, cols, factor=1.10):
    up = frame.copy()
    for c in cols:
        up[c] = up[c] * factor
    return (model.predict_log(make_features(up)) - model.predict_log(frame)) / np.log(factor)


resp_rows = []
for name in ["E2_Spline_Interaction_Ridge", "F_Random_Forest", "H_Neural_Network", "I_E2_plus_Neural_Correction", "J_E2_plus_3_Network_Correction"]:
    ej = capital_elasticity(fitted_on_train[name], test_data, MONETARY_INPUTS)
    resp_rows.append({"Model": name, "Median elasticity": float(np.median(ej)), "5th pct": float(np.percentile(ej, 5)),
                      "95th pct": float(np.percentile(ej, 95)), "Share outside 0.5–1.5": float(np.mean((ej < 0.5) | (ej > 1.5))),
                      "Share negative": float(np.mean(ej < 0))})
response_table = pd.DataFrame(resp_rows)
show(response_table.round(3), "Elasticity of predicted capital to a joint +10% change in all monetary inputs (holdout rows)")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** Capital stays close to proportional to benefit amount for E2 and the neural correction models (median response about 1.04 for the selected model, 5th–95th percentile about 0.93–1.18) with no wrong-way responses, whereas the Random Forest's response is erratic (about 19% of rows outside 0.5–1.5 and some negative). The plain network is also well behaved here, so the reason for keeping E2 as the backbone is the unseen-model-point instability in Section 4.5, not the scaling response.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4.8 Selection rule and decision
# MAGIC
# MAGIC The rule is set out before looking at the winner, and does **not** pick the model with the lowest WAPE:
# MAGIC
# MAGIC 1. The model must be reproducible with Excel formulas (a regression or a network with `TANH`; the tree models are benchmarks only).
# MAGIC 2. It must beat the previous selection (E2) on **every** one of the three tests (LORO, unseen model points, untouched holdout) for mean error (MAPE), median error (MdAPE) and the 95th-percentile error.
# MAGIC 3. Its **worst of the six unseen-model-point folds** must be no worse than E2's worst fold (a model that is brilliant in five folds and fails in the sixth is not safe).
# MAGIC 4. Among the models that pass, choose the one whose **worst MAPE across the three tests** is smallest (a minimax rule: we pick the model we can least regret).

# COMMAND ----------

mp_fold_worst = {}
for name in CANDIDATES:
    d = pd.DataFrame({"fold": mp_fold_id, "a": model_data[TARGET_COL].to_numpy(), "ape": np.abs(mp_oof[name] - model_data[TARGET_COL].to_numpy()) / model_data[TARGET_COL].to_numpy()})
    mp_fold_worst[name] = float(d.groupby("fold")["ape"].mean().max())

BASE_NAME = "E2_Spline_Interaction_Ridge"
v = validation_long.set_index(["Model", "Test"])
selection_rows = []
for name, spec_ in CANDIDATES.items():
    tests = ["LORO (unseen pricing runs)", "Unseen model points", "Untouched holdout runs"]
    beats = all(v.loc[(name, t), m] < v.loc[(BASE_NAME, t), m] for t in tests for m in ("MAPE", "MdAPE", "P95_APE")) if name != BASE_NAME else False
    selection_rows.append({
        "Model": name, "Excel-reproducible": spec_["family"] != "Tree",
        "Beats E2 on MAPE, MdAPE and P95 in all 3 tests": beats if name != BASE_NAME else "(reference)",
        "Worst unseen-MP fold (MAPE)": mp_fold_worst[name],
        "Fold no worse than E2's worst": mp_fold_worst[name] <= mp_fold_worst[BASE_NAME] if name != BASE_NAME else "(reference)",
        "Worst MAPE across the 3 tests": float(max(v.loc[(name, t), "MAPE"] for t in tests)),
    })
selection_table = pd.DataFrame(selection_rows)
selection_table["Eligible"] = (selection_table["Excel-reproducible"] & selection_table["Beats E2 on MAPE, MdAPE and P95 in all 3 tests"].eq(True)
                               & selection_table["Fold no worse than E2's worst"].eq(True))
eligible = selection_table[selection_table["Eligible"]]
SELECTED_MODEL_NAME = eligible.sort_values("Worst MAPE across the 3 tests").iloc[0]["Model"] if len(eligible) else BASE_NAME
selection_table["Selected"] = selection_table["Model"].eq(SELECTED_MODEL_NAME)
show(selection_table.round(4), "Selection rule applied to every candidate")
print("Selected:", SELECTED_MODEL_NAME)
if not CANDIDATES[SELECTED_MODEL_NAME]["family"] == "Neural":
    raise RuntimeError("The workbook and export sections below implement the neural-correction model; "
                       "the selection rule chose a different model, so review Section 4 before continuing.")
NN_SEEDS_FINAL = NN_SEEDS if SELECTED_MODEL_NAME.startswith("J") else NN_SEEDS[:1]
make_selected = CANDIDATES[SELECTED_MODEL_NAME]["make"]

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** Several models improve on E2 in the mean, but the rule also requires the median, the tail and the worst unseen-model-point fold to improve, and requires every test to agree. The plain network (H) and the boosted trees (G2) are strong on pricing runs but are either not Excel-reproducible (G2, trees) or fail the stability conditions (H). The E2-plus-correction models pass; the three-network average has the smallest worst-case error and the smallest dependence on the seed, so it is the selected model.
# MAGIC
# MAGIC This is a deliberate extension of the earlier approach: a neural-network correction is a new modelling element. It is justified by the new objective (accuracy of each projection, not of aggregates), by the evidence in 4.2–4.3 that the remaining error is functional form and not missing inputs, and because it keeps the E2 regression as an unchanged, auditable backbone.

# COMMAND ----------

# MAGIC %md
# MAGIC # 5. Final model – independent row-level accuracy for every scenario
# MAGIC
# MAGIC ## 5.1 Refit on all 32 scenarios and independent predictions for every row
# MAGIC
# MAGIC The selected model is refitted on all 16 pricing runs (the **production proxy**). To measure genuine accuracy on every ERC scenario, the model is also fitted 16 times, each time leaving one pricing run out entirely (**independent proxy**). The same is done for E2, so that the "before" and "after" columns in the rest of the notebook are measured identically.

# COMMAND ----------

y_all = np.log(model_data[TARGET_COL].to_numpy(float))
FULL_LORO_FOLDS = list(LeaveOneGroupOut().split(model_data, groups=model_data[PRICING_RUN_COL]))
indep_final, indep_final_log, _ = cross_validate(make_selected, model_data, FULL_LORO_FOLDS, SELECTED_MODEL_NAME)
indep_e2, indep_e2_log, _ = cross_validate(make_e2, model_data, FULL_LORO_FOLDS, "E2")

final_model = make_selected().fit(model_data, y_all)
final_log = final_model.predict_log(model_data)
DUAN_SMEARING_FACTOR = float(np.mean(np.exp(np.clip(y_all - indep_final_log, -20, 20))))
e2_full = make_e2().fit(model_data, y_all)
E2_SMEARING_FACTOR = float(np.mean(np.exp(np.clip(y_all - indep_e2_log, -20, 20))))

meta_cols = [RUN_COL, PRICING_RUN_COL, MP_COL, YEAR_COL, "Contract_Type", "Premium Segment", "Benefit Type", "Benefit Period",
             "DefPeriod", "Age", "OccClass", "Sex", "Smoker", "Term", "Term Remaining", WEIGHT_COL, "Count", TARGET_COL]
fit = model_data[meta_cols].copy()
fit["E2_Indep"] = indep_e2
fit["Indep_Raw"] = indep_final
fit["E2_Prod"] = np.exp(np.clip(e2_full.predict_log(model_data), -30, 30)) * E2_SMEARING_FACTOR
fit["Prod_Log_Prediction"] = final_log
fit["Prod_Raw"] = np.exp(np.clip(final_log, -30, 30)) * DUAN_SMEARING_FACTOR
fit["BT x BP"] = fit["Benefit Type"] + " / " + fit["Benefit Period"]
fit["Year band"] = pd.cut(fit[YEAR_COL], [0, 1, 5, 10, 25, 40], labels=["1", "2-5", "6-10", "11-25", "26-40"]).astype(str)
fit["Term"] = fit["Term"].astype(int).astype(str)
fit["Size band"] = pd.qcut(fit[TARGET_COL], 5, labels=["Smallest 20%", "20-40%", "40-60%", "60-80%", "Largest 20%"]).astype(str)
fit["Unit"] = 1.0
BASIS_COL = WEIGHT_COL if AGGREGATION_BASIS else "Unit"
ALT_BASIS_COL = "Unit" if AGGREGATION_BASIS else WEIGHT_COL
BASIS_LABEL = "weighted (Σ Weight × VaR)" if AGGREGATION_BASIS else "unweighted (Σ VaR)"
print(f"Final model {SELECTED_MODEL_NAME}: {final_model.n_parameters():,} parameters | Duan smearing {DUAN_SMEARING_FACTOR:.6f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5.2 Row-level goodness of fit – before (E2) and after (selected model)
# MAGIC
# MAGIC **Why / question:** for each projection (a model point in one year of one ERC scenario), how close is the *independent* prediction to the stochastic result, and has the new model improved on E2 for **all** kinds of rows or only on average?
# MAGIC
# MAGIC **Notes on reading the tables.** "Within ±5%" is the share of projections predicted to within 5%. These are all independent predictions: every row is predicted by a model that has not seen its pricing run. They are **not** calibrated; calibration is examined separately in Section 6.

# COMMAND ----------

PRED_SETS = {"E2 (previous)": "E2_Indep", "Selected model": "Indep_Raw"}


def row_table(df, preds):
    rows = []
    for label, col in preds.items():
        rows.append({"Prediction": label, **row_metrics(df[TARGET_COL], df[col])})
    return pd.DataFrame(rows)


def row_segment(df, cut, preds):
    out = []
    for seg, d in df.groupby(cut, observed=True):
        for label, col in preds.items():
            m = row_metrics(d[TARGET_COL], d[col])
            out.append({"Cut": cut, "Segment": seg, "Prediction": label, **{k: m[k] for k in ("Rows", "MAPE", "MdAPE", "P95_APE", "Within_5pct", "Bias_Pct")}})
    return pd.DataFrame(out)


overall_row_gof = row_table(fit, PRED_SETS)
show(overall_row_gof.round(4), "Overall row-level goodness of fit, independent predictions, all 57,600 projections")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 8 – How close is each projection? Share of projections within a tolerance
# MAGIC
# MAGIC **Why / question:** a direct picture of projection-level accuracy. For any tolerance on the horizontal axis, the curve shows the share of all projections predicted at least that closely.
# MAGIC **Look for:** the selected model's curve above E2's everywhere; a curve that rises steeply to 1 (few bad misses). Dotted guides mark ±5% and ±10%.

# COMMAND ----------

fig, ax = plt.subplots(figsize=(8, 5))
tol = np.linspace(0, 0.30, 301)
for label, col, colr in [("E2 (previous)", "E2_Indep", C_BEFORE), ("Selected model", "Indep_Raw", C_AFTER)]:
    ape = np.abs(fit[col] - fit[TARGET_COL]) / fit[TARGET_COL]
    ax.plot(tol * 100, [(ape <= t).mean() * 100 for t in tol], color=colr, lw=2, label=label)
for x in (5, 10):
    ax.axvline(x, color=C_GREY, ls=":", lw=1)
ax.set(xlabel="Tolerance: absolute % error of the projection", ylabel="Share of projections within tolerance (%)", ylim=(0, 100.5),
       title="Chart 8 – Share of projections within a tolerance (independent predictions)")
ax.legend(loc="lower right")
save_chart(fig, "share_within_tolerance")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** On these all-scenario independent predictions (each pricing run predicted by a model fitted on the other 15) about 59% of projections are within ±5% for E2 and about 99% for the selected model. These figures are more favourable than the stricter tests in Section 4.5, where the model is fitted on only 11–12 runs (about 55% → 90% within ±5%) or must predict model points it has never seen (about 52% → 76%). Quote the stricter figures when describing accuracy for genuinely new business. The curve is higher at every tolerance, so the improvement is not bought at the expense of the tail.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 9 – Predicted against actual capital for every projection
# MAGIC
# MAGIC **Why / question:** is the prediction close to the stochastic result across the whole range of capital sizes, including the smallest and largest values?
# MAGIC **Look for:** points tight around the diagonal. A fan that widens at the small end indicates large percentage errors on small values; a curve away from the diagonal indicates a bias that depends on size. Colour shows how many projections fall in each hexagon (log scale).

# COMMAND ----------

fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), sharex=True, sharey=True)
lo, hi = float(np.log10(fit[TARGET_COL].min())), float(np.log10(fit[TARGET_COL].max()))
for ax, (label, col) in zip(axes, PRED_SETS.items()):
    hb = ax.hexbin(np.log10(fit[TARGET_COL]), np.log10(fit[col]), gridsize=70, bins="log", cmap="Blues", mincnt=1, extent=(lo, hi, lo, hi))
    ax.plot([lo, hi], [lo, hi], color=C_AFTER, lw=1.2)
    ax.set(xlabel="Actual capital, log10", title=f"{label}  (MAPE {row_metrics(fit[TARGET_COL], fit[col])['MAPE']:.1%})")
    ax.grid(False)
axes[0].set_ylabel("Predicted capital, log10")
fig.colorbar(hb, ax=list(axes), label="Projections per hexagon", fraction=0.03)
fig.suptitle("Chart 9 – Predicted against actual, independent predictions, every projection (orange line = perfect prediction)", y=1.0)
save_chart(fig, "actual_vs_predicted")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** The selected model's cloud is visibly narrower around the diagonal over the full range of values. E2's wider spread is the row-level error that aggregate reconciliation hid. Remember that this chart uses the 15-run independent fits; accuracy for model points the model has never seen is lower (Section 4.5).

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 10 – Row-level error by projection year
# MAGIC
# MAGIC **Why / question:** does accuracy deteriorate in particular projection years (for example near the end of a policy term, where capital is small and falling quickly)?
# MAGIC **Look for:** a flat, low line. Year is *not* an input of any model; it is used here only to examine the errors.

# COMMAND ----------

fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
for label, col, colr in [("E2 (previous)", "E2_Indep", C_BEFORE), ("Selected model", "Indep_Raw", C_AFTER)]:
    ape = (np.abs(fit[col] - fit[TARGET_COL]) / fit[TARGET_COL]).groupby(fit[YEAR_COL])
    axes[0].plot(ape.mean().index, ape.mean() * 100, color=colr, lw=2, label=label)
    axes[1].plot(ape.quantile(0.95).index, ape.quantile(0.95) * 100, color=colr, lw=2, label=label)
axes[0].set(title="Mean absolute % error of the projection", xlabel="Projection year", ylabel="%")
axes[1].set(title="95th-percentile absolute % error", xlabel="Projection year", ylabel="%")
axes[0].legend()
fig.suptitle("Chart 10 – Row-level error by projection year (independent predictions)", y=1.02)
save_chart(fig, "error_by_year")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** The selected model reduces the error in every projection year and the line is nearly flat (about 1–1.6%). The first projection year and the last years before expiry remain the highest, the same places flagged in the previous notebook, but at a much lower level.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5.3 Does the improvement hold for every kind of row?
# MAGIC
# MAGIC **Why / question:** a better average could hide a worse result for some part of the book. The tables compare E2 with the selected model for each rating segment and for the size of the capital value.
# MAGIC **Look for:** the selected model lower than E2 on mean error (MAPE) in every row. Any segment where it is not is a flag for review.

# COMMAND ----------

SEGMENT_CUTS_V3 = ["Premium Segment", "Contract_Type", "Benefit Type", "Benefit Period", "BT x BP", "DefPeriod", "Age", "OccClass",
                   "Sex", "Smoker", "Term", "Year band", "Size band"]
segment_row_gof = pd.concat([row_segment(fit, c, PRED_SETS) for c in SEGMENT_CUTS_V3], ignore_index=True)
seg_wide = segment_row_gof.pivot_table(index=["Cut", "Segment"], columns="Prediction", values="MAPE").reset_index()
seg_wide["Improvement (pp)"] = (seg_wide["E2 (previous)"] - seg_wide["Selected model"]) * 100
seg_wide["Selected better?"] = seg_wide["Selected model"] < seg_wide["E2 (previous)"]
show(seg_wide.round(4), "Mean absolute % error by segment: E2 versus selected model", n=200)
print("Segments where the selected model is not better than E2:", int((~seg_wide["Selected better?"]).sum()), "of", len(seg_wide))
show(row_segment(fit, "ERC_Run", PRED_SETS).pivot_table(index="Segment", columns="Prediction", values=["MAPE", "P95_APE"]).round(4).reset_index(),
     "By ERC scenario", n=40)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 11 – Mean error of each segment, E2 versus the selected model
# MAGIC
# MAGIC **Why / question:** the same comparison as the table, made easy to scan.
# MAGIC **Look for:** orange (selected) bars below blue (E2) in every segment, and where the remaining error is concentrated.

# COMMAND ----------

chart_cuts = ["Contract_Type", "Premium Segment", "BT x BP", "DefPeriod", "Age", "Year band", "Size band"]
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
for ax, cut in zip(axes.ravel(), chart_cuts):
    w = seg_wide[seg_wide["Cut"].eq(cut)]
    x = np.arange(len(w))
    ax.bar(x - 0.2, w["E2 (previous)"] * 100, 0.4, color=C_BEFORE, label="E2 (previous)")
    ax.bar(x + 0.2, w["Selected model"] * 100, 0.4, color=C_AFTER, label="Selected model")
    ax.set_xticks(x)
    ax.set_xticklabels(w["Segment"], rotation=30, ha="right", fontsize=8)
    ax.set_title(cut)
    ax.set_ylabel("MAPE %")
axes.ravel()[0].legend(fontsize=8)
for ax in axes.ravel()[len(chart_cuts):]:
    ax.axis("off")
fig.suptitle("Chart 11 – Mean absolute % error by segment (independent predictions)", y=1.01)
fig.tight_layout()
save_chart(fig, "error_by_segment")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** The selected model is lower than E2 in every segment shown. The remaining error is spread evenly: the highest-error segments (projection year 1, NRA benefit period (Escalating and Level), age 55 / term 10) are all only about 1.4–1.6% on the 15-run independent fits, well below E2 in every segment. Section 4.5 shows the larger errors that appear for unseen model points.

# COMMAND ----------

# MAGIC %md
# MAGIC # 6. Is calibration still needed?
# MAGIC
# MAGIC The earlier recalibration multiplied every `ERC_Run × Year × Term cohort` group by one factor so that its total matched the stochastic total. That fixes totals; it cannot fix individual projections, because every row in a group receives the same multiplier. This section measures what calibration does to the new model and whether it is still worthwhile.
# MAGIC
# MAGIC Two honest tests are shown. **(a)** Calibration fitted on the same rows it is judged on (as in production) – this reconciles totals by construction and tells us how far calibration moves individual rows. **(b)** Calibration fitted on *other* model points and applied to held-out model points – the realistic test of whether factors carry over.

# COMMAND ----------

def calibration_table(df, pred_col, grain, basis_col):
    t = df.assign(_a=df[TARGET_COL] * df[basis_col], _p=df[pred_col] * df[basis_col])
    g = t.groupby(grain, observed=True).agg(Actual_Aggregate=("_a", "sum"), Raw_Proxy_Aggregate=("_p", "sum"),
                                           Model_Points=(MP_COL, "nunique"), Rows=(MP_COL, "size")).reset_index()
    if (g["Actual_Aggregate"] <= 0).any() or (g["Raw_Proxy_Aggregate"] <= 0).any():
        raise ValueError("Multiplicative calibration requires positive aggregates in every group.")
    g["Calibration_Factor"] = g["Actual_Aggregate"] / g["Raw_Proxy_Aggregate"]
    return g


def apply_calibration(df, pred_col, grain, basis_col, factor_source=None):
    src = df if factor_source is None else factor_source
    tab = calibration_table(src, pred_col, grain, basis_col)
    f = df[grain].merge(tab[grain + ["Calibration_Factor"]], on=grain, how="left")["Calibration_Factor"]
    return df[pred_col].to_numpy(float) * f.fillna(1.0).to_numpy(float)


def scenario_year_error(df, pred_col, basis_col=None):
    basis_col = basis_col or BASIS_COL
    t = df.assign(_a=df[TARGET_COL] * df[basis_col], _p=df[pred_col] * df[basis_col]).groupby([RUN_COL, YEAR_COL])[["_a", "_p"]].sum()
    e = (t["_p"] / t["_a"] - 1).abs()
    return float(e.mean()), float(e.max())


# (a) production factors
calibration_factors = calibration_table(fit, "Prod_Raw", CALIBRATION_GRAIN, BASIS_COL)
alt = calibration_table(fit, "Prod_Raw", CALIBRATION_GRAIN, ALT_BASIS_COL)
calibration_factors = calibration_factors.merge(alt[CALIBRATION_GRAIN + ["Calibration_Factor"]].rename(columns={"Calibration_Factor": "Calibration_Factor_Alternative_Basis"}),
                                                on=CALIBRATION_GRAIN)
calibration_factors = run_mapping[["ERC_Run", "Run", "Contract_Type", "Premium_Code", "Benefit Type", "Benefit Period"]].merge(calibration_factors, on=RUN_COL)
calibration_factors["Basis"] = BASIS_LABEL
calibration_factors["Lookup_Key"] = calibration_factors[CALIBRATION_GRAIN].astype(str).agg("|".join, axis=1)
calibration_factors["Review_Flag"] = ~calibration_factors["Calibration_Factor"].between(*FACTOR_REVIEW_RANGE)
fit["Calibration_Factor"] = fit[CALIBRATION_GRAIN].merge(calibration_factors[CALIBRATION_GRAIN + ["Calibration_Factor"]], on=CALIBRATION_GRAIN, how="left")["Calibration_Factor"].to_numpy()
fit["Prod_Cal"] = fit["Prod_Raw"] * fit["Calibration_Factor"]
fit["E2_Prod_Cal"] = apply_calibration(fit, "E2_Prod", CALIBRATION_GRAIN, BASIS_COL)

# (b) factors from other model points applied to held-out model points
fit["E2_MPCV"], fit["Sel_MPCV"] = mp_oof[BASE_NAME], mp_oof[SELECTED_MODEL_NAME]
fit["E2_MPCV_Cal"], fit["Sel_MPCV_Cal"] = np.nan, np.nan
for f_idx, v_idx in MP_FOLDS:
    for raw_col, cal_col in (("E2_MPCV", "E2_MPCV_Cal"), ("Sel_MPCV", "Sel_MPCV_Cal")):
        fit.iloc[v_idx, fit.columns.get_loc(cal_col)] = apply_calibration(fit.iloc[v_idx], raw_col, CALIBRATION_GRAIN, BASIS_COL, factor_source=fit.iloc[f_idx])

rows = []
for label, col, test in [("E2 – raw", "E2_Indep", "Independent (LORO)"), ("Selected – raw", "Indep_Raw", "Independent (LORO)"),
                         ("E2 – raw", "E2_Prod", "Production fit"), ("E2 – calibrated", "E2_Prod_Cal", "Production fit (calibrated on the same rows)"),
                         ("Selected – raw", "Prod_Raw", "Production fit"), ("Selected – calibrated", "Prod_Cal", "Production fit (calibrated on the same rows)"),
                         ("E2 – raw", "E2_MPCV", "Unseen model points"), ("E2 – calibrated", "E2_MPCV_Cal", "Unseen model points, factors from other model points"),
                         ("Selected – raw", "Sel_MPCV", "Unseen model points"), ("Selected – calibrated", "Sel_MPCV_Cal", "Unseen model points, factors from other model points")]:
    m = row_metrics(fit[TARGET_COL], fit[col])
    sy_mean, sy_max = scenario_year_error(fit, col)
    rows.append({"Prediction": label, "Test": test, "Row MAPE": m["MAPE"], "Row MdAPE": m["MdAPE"], "Row P95": m["P95_APE"], "Within ±5%": m["Within_5pct"],
                 "Scenario-year |error| mean": sy_mean, "Scenario-year |error| max": sy_max})
calibration_relevance = pd.DataFrame(rows)
show(calibration_relevance.round(4), "Effect of calibration on projection-level and aggregate accuracy")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.**
# MAGIC
# MAGIC - **Independent predictions (no calibration)** of the selected model are already close in aggregate: its mean scenario-year error is about 0.8% against 3.2% for E2. Row-level accuracy is the headline gain; the aggregate gain is a by-product.
# MAGIC - **Calibration on the same rows** makes each scenario-year total exact by construction and changes row accuracy very little (it is in-sample, since the fit already matches these rows closely). Treat these figures as reconciliation, not as proof of accuracy.
# MAGIC - **Calibration on unseen model points** is the realistic test. Factors derived from other model points **reduce the aggregate scenario-year error** (selected model about 2.2% → 0.9%; E2 about 2.9% → 1.1%) but **make the individual projections worse** (selected model row MAPE about 3.6% → 4.3%; E2 about 6.5% → 7.2%), because one multiplier per group cannot suit every model point in that group.
# MAGIC
# MAGIC **Recommendation:** for projection-level accuracy use the selected model's **raw** prediction. Use the `ERC_Run × Year × Term cohort` factors only where an exact scenario-year total is required, accepting the loss of row-level accuracy that this costs for model points outside the calibration set. They are exported and are in the Excel workbook (`Calibrated_Proxy`).

# COMMAND ----------

# MAGIC %md
# MAGIC # 7. Model specification for Excel
# MAGIC
# MAGIC ## 7.1 Mathematical specification
# MAGIC
# MAGIC For a model-point-year with drivers `x₁…x₇` and rating factors:
# MAGIC
# MAGIC 1. `zᵢ = LN(1 + MAX(xᵢ, 0))`
# MAGIC 2. **Regression backbone (E2):** `η_E2 = β₀ + Σ βⱼ · termⱼ` (the same 176 terms as before: linear, restricted cubic spline, pairwise products, rating-factor indicators and factor × driver slopes). One `SUMPRODUCT`.
# MAGIC 3. **Network input vector `u`:** the seven `zᵢ` standardised, `(zᵢ − μᵢ)/σᵢ`, followed by one indicator (1/0) per rating-factor level.
# MAGIC 4. **Each network `s`:** `h¹ = TANH(W¹ u + b¹)`, `h² = TANH(W² h¹ + b²)`, `o_s = w³ · h² + b³`. Each hidden unit is one `TANH(SUMPRODUCT(...) + bias)`.
# MAGIC 5. **Correction:** `c = mean over networks of o_s, then c × σ_target + μ_target`.
# MAGIC 6. **Prediction:** `Raw = EXP(η_E2 + c) × S`, with `S` the Duan smearing factor.
# MAGIC 7. *Optional:* `Calibrated = Raw × F(ERC_Run, Year, Term cohort)` by `SUMIFS`.
# MAGIC
# MAGIC **Deterministic and reproducible.** Training uses fixed seeds. After training the weights are frozen, exported in full, and the workbook contains only arithmetic, `LN`, `EXP`, `TANH`, `SUMPRODUCT`, `IF`, `SUMIFS`; nothing in Excel is random or iterative. Section 7.2 re-implements the whole model *from the exported tables only* and checks that it reproduces the fitted predictions on all 57,600 rows to better than 1e-9.

# COMMAND ----------

base = final_model.base_
excel_terms = base.term_table()
excel_terms["Source_Field_Var1"] = excel_terms["Var1"].map(LOG1P_FEATURES).fillna("")
excel_terms["Source_Field_Var2"] = excel_terms["Var2"].map(LOG1P_FEATURES).fillna("")
knots_table = pd.DataFrame([{"Driver": v_, "Source_Field": LOG1P_FEATURES[v_], **{f"t{j + 1}": float(t) for j, t in enumerate(k)}} for v_, k in base.knots_.items()])
nn_inputs = pd.DataFrame({"Input_No": range(1, len(final_model.input_names_) + 1), "Input": final_model.input_names_})
nn_standardisation = pd.DataFrame({"Driver": NUMERIC_FEATURES, "Source_Field": [LOG1P_FEATURES[c] for c in NUMERIC_FEATURES],
                                   "Mean": final_model.mu_, "StdDev": final_model.sd_})
nn_rows = []
for k, net in enumerate(final_model.nets_):
    for layer, (w, b) in enumerate(zip(net["weights"], net["biases"]), start=1):
        for unit in range(w.shape[1]):
            for i in range(w.shape[0]):
                nn_rows.append((k, net["seed"], layer, unit + 1, i + 1, float(w[i, unit])))
            nn_rows.append((k, net["seed"], layer, unit + 1, 0, float(b[unit])))
nn_weights = pd.DataFrame(nn_rows, columns=["Net", "Seed", "Layer", "Unit", "Input_No", "Weight"])   # Input_No 0 = bias
excel_parameters = pd.DataFrame([
    {"Parameter": "Model", "Value": SELECTED_MODEL_NAME},
    {"Parameter": "E2 intercept (beta_0)", "Value": base.intercept_},
    {"Parameter": "Correction mean (mu_target)", "Value": final_model.ym_},
    {"Parameter": "Correction scale (sigma_target)", "Value": final_model.ys_},
    {"Parameter": "Duan smearing factor (S)", "Value": DUAN_SMEARING_FACTOR},
    {"Parameter": "E2 terms (excluding intercept)", "Value": len(excel_terms) - 1},
    {"Parameter": "Networks averaged", "Value": len(final_model.nets_)},
    {"Parameter": "Hidden layers", "Value": " x ".join(map(str, final_model.hidden))},
    {"Parameter": "Network inputs", "Value": len(final_model.input_names_)},
    {"Parameter": "Total parameters", "Value": final_model.n_parameters()},
    {"Parameter": "Activation", "Value": "tanh"},
    {"Parameter": "Calibration grain (optional)", "Value": " x ".join(CALIBRATION_GRAIN)},
    {"Parameter": "Driver transform", "Value": "z = LN(1 + MAX(x, 0))"},
])


def score_from_specification(frame, terms, knots, nn_in, std, nnw, intercept_eta, ym, ys, smear):
    """Re-implement the proxy from the exported tables only (no use of the fitted model objects)."""
    z = {v_: np.log1p(pd.to_numeric(frame[src], errors="coerce").clip(lower=0).to_numpy(float)) for v_, src in LOG1P_FEATURES.items()}
    kn = {r["Driver"]: np.array([r[c] for c in knots.columns if c.startswith("t") and pd.notna(r[c])]) for _, r in knots.iterrows()}
    eta = np.zeros(len(frame))
    for _, t in terms.iterrows():
        if t["Type"] == "intercept":
            val = np.ones(len(frame))
        elif t["Type"] == "linear":
            val = z[t["Var1"]]
        elif t["Type"] == "rcs":
            val = rcs_term(z[t["Var1"]], kn[t["Var1"]], int(t["Knot_j"]) - 1)
        elif t["Type"] == "product":
            val = z[t["Var1"]] * z[t["Var2"]]
        elif t["Type"] == "indicator":
            val = (frame[t["Var1"]].astype(str).str.strip().to_numpy() == str(t["Level"])).astype(float)
        else:
            val = (frame[t["Var1"]].astype(str).str.strip().to_numpy() == str(t["Level"])).astype(float) * z[t["Var2"]]
        eta += t["Coefficient"] * val
    cols = []
    for _, r in std.iterrows():
        cols.append((z[r["Driver"]] - r["Mean"]) / r["StdDev"])
    for name in nn_in["Input"].iloc[len(std):]:
        factor, level = name[1:-1].split(" = ", 1)
        cols.append((frame[factor].astype(str).str.strip().to_numpy() == level).astype(float))
    u = np.column_stack(cols)
    outs = []
    for net_no, g in nnw.groupby("Net"):
        h = u
        n_layers = g["Layer"].max()
        for layer in range(1, n_layers + 1):
            gl = g[g["Layer"].eq(layer)]
            units = sorted(gl["Unit"].unique())
            n_in = int(gl["Input_No"].max())
            W = np.zeros((n_in, len(units)))
            bvec = np.zeros(len(units))
            for row in gl.itertuples():
                if row.Input_No == 0:
                    bvec[row.Unit - 1] = row.Weight
                else:
                    W[row.Input_No - 1, row.Unit - 1] = row.Weight
            h = h @ W + bvec
            if layer < n_layers:
                h = np.tanh(h)
        outs.append(h.ravel())
    corr = np.mean(outs, axis=0) * ys + ym
    return np.exp(eta + corr) * smear


spec_check = score_from_specification(model_data, excel_terms, knots_table, nn_inputs, nn_standardisation, nn_weights, base.intercept_,
                                      final_model.ym_, final_model.ys_, DUAN_SMEARING_FACTOR)
SPEC_MAX_REL_DIFF = float(np.max(np.abs(spec_check / fit["Prod_Raw"].to_numpy() - 1)))
if SPEC_MAX_REL_DIFF > 1e-9:
    raise AssertionError(f"Exported specification does not reproduce the model (max rel diff {SPEC_MAX_REL_DIFF:.2e}).")
print(f"Independent re-implementation from the exported tables reproduces all {len(fit):,} predictions; max relative difference {SPEC_MAX_REL_DIFF:.2e}.")
show(excel_parameters, "Model parameters")
show(nn_inputs, "Network input vector", n=60)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7.2 Excel calculator workbook with live formulas
# MAGIC
# MAGIC `ERC_v3_Excel_Calculator.xlsx` contains one row per model-point-year for a stratified sample (every ERC scenario, years across all cohort windows). Each row holds its inputs, the drivers, the 176 E2 term columns, the network input vector, and for each network the first hidden layer, the second hidden layer and its output; each of these is a visible `TANH(SUMPRODUCT(...))` or `SUMPRODUCT`. Weights are in sheets `N<k>_L1`, `N<k>_L2`, `N<k>_Out` (a row per unit, inputs across, bias in the last column). `Python_Raw` and the check columns compare the Excel result with the notebook (differences about 1e-13). Copy the calculator rows down to score more model points.

# COMMAND ----------

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter


def build_excel_calculator(path, sample):
    _L = get_column_letter
    terms, knots, factors = excel_terms, knots_table, calibration_factors
    nets = final_model.nets_
    n_in = len(final_model.input_names_)
    wb = Workbook()
    ws_readme = wb.active
    ws_readme.title = "README"
    for i, line in enumerate([
        "Income Protection ERC proxy – Excel calculator (" + SELECTED_MODEL_NAME + "): regression backbone plus averaged tanh-network correction.",
        "Calculator: one row per model-point-year. Inputs, then z = LN(1+MAX(x,0)), then the E2 terms (coefficient in row 2), then the network inputs,",
        "then for each network its layer-1 units, layer-2 units and output. Eta = Intercept + SUMPRODUCT(coefficients, terms) + mean(network outputs) × scale + mean.",
        "Raw proxy = EXP(Eta) × smearing. Optional: Calibration factor by SUMIFS on ERC_Run, Year and Term cohort; Calibrated = Raw × Factor.",
        "Sheets Parameters, Standardisation, Knots, Coefficients, N<k>_L1 / L2 / Out and Factors hold the complete specification.",
        "Python_Raw / Python_Calibrated are the notebook's values; Check = relative difference (about 1e-13).",
        "Term cohort is used only to look up the optional calibration factor; it is not a predictor.",
    ], start=1):
        ws_readme.cell(row=i, column=1, value=line)

    ws_p = wb.create_sheet("Parameters")
    ws_p.append(["Parameter", "Value"])
    ws_p.append(["E2 intercept", float(base.intercept_)])          # B2
    ws_p.append(["Smearing", float(DUAN_SMEARING_FACTOR)])         # B3
    ws_p.append(["Correction mean", float(final_model.ym_)])       # B4
    ws_p.append(["Correction scale", float(final_model.ys_)])      # B5
    ws_s = wb.create_sheet("Standardisation")
    ws_s.append(["Driver", "Mean", "StdDev"])
    for r_, row in enumerate(nn_standardisation.itertuples(), start=2):
        ws_s.append([row.Driver, float(row.Mean), float(row.StdDev)])
    ws_k = wb.create_sheet("Knots")
    kcols = [c for c in knots.columns if c.startswith("t")]
    ws_k.append(["Driver", "Source_Field"] + kcols)
    knot_cell = {}
    for r_, (_, row) in enumerate(knots.iterrows(), start=2):
        ws_k.append([row["Driver"], row["Source_Field"]] + [float(row[c]) for c in kcols])
        knot_cell[row["Driver"]] = [f"Knots!${_L(3 + j)}${r_}" for j in range(len(kcols))]
    ws_c = wb.create_sheet("Coefficients")
    ws_c.append(list(terms.columns))
    for _, row in terms.iterrows():
        ws_c.append([None if (isinstance(val, float) and np.isnan(val)) else val for val in row.tolist()])
    for k, net in enumerate(nets):
        for lname, w, b in [("L1", net["weights"][0], net["biases"][0]), ("L2", net["weights"][1], net["biases"][1]), ("Out", net["weights"][2], net["biases"][2])]:
            ws_n = wb.create_sheet(f"N{k}_{lname}")
            for u_ in range(w.shape[1]):
                ws_n.append([f"unit {u_ + 1}"] + [float(x) for x in w[:, u_]] + [float(b[u_])])     # row u+1: weights from col B, bias last
    ws_f = wb.create_sheet("Factors")
    ws_f.append(["ERC_Run", "Year", "Term", "Lookup_Key", "Factor", "Factor_Alternative_Basis"])
    for _, row in factors.iterrows():
        ws_f.append([row[RUN_COL], int(row[YEAR_COL]), int(row[TERM_COL]), row["Lookup_Key"], float(row["Calibration_Factor"]), float(row["Calibration_Factor_Alternative_Basis"])])
    n_f = len(factors) + 1

    ws = wb.create_sheet("Calculator", 1)
    id_cols = [RUN_COL, YEAR_COL, TERM_COL, MP_COL]
    raw_cols = list(LOG1P_FEATURES.values())
    cat_cols = CATEGORICAL_FEATURES
    headers = id_cols + raw_cols + cat_cols
    col_of = {h: _L(i + 1) for i, h in enumerate(headers)}
    z_col = {}
    for zname in LOG1P_FEATURES:
        z_col[zname] = _L(len(headers) + 1)
        headers.append(zname)
    tc0 = len(headers) + 1
    term_rows = terms[terms["Type"] != "intercept"].reset_index(drop=True)
    term_cols = [_L(tc0 + j) for j in range(len(term_rows))]
    headers += list(term_rows["Term"])
    eta_col = _L(len(headers) + 1)
    headers.append("Eta_E2")
    u0 = len(headers) + 1
    u_cols = [_L(u0 + i) for i in range(n_in)]
    headers += list(final_model.input_names_)
    net_cols = []
    for k in range(len(nets)):
        c1 = [_L(len(headers) + 1 + i) for i in range(32)]
        headers += [f"N{k}_h1_{i + 1}" for i in range(32)]
        c2 = [_L(len(headers) + 1 + i) for i in range(32)]
        headers += [f"N{k}_h2_{i + 1}" for i in range(32)]
        co = _L(len(headers) + 1)
        headers.append(f"N{k}_out")
        net_cols.append((c1, c2, co))
    out_names = ["Correction", "Linear_Predictor", "Raw_Proxy", "Calibration_Factor", "Calibrated_Proxy", "Python_Raw", "Python_Calibrated", "Check_Raw", "Check_Calibrated"]
    oc = {n: _L(len(headers) + 1 + i) for i, n in enumerate(out_names)}
    headers += out_names
    ws.cell(row=1, column=1, value="Coefficient row (row 2) applies to the E2 term column below it")
    for j, (_, t) in enumerate(term_rows.iterrows()):
        ws.cell(row=2, column=tc0 + j, value=float(t["Coefficient"]))
    for i, h in enumerate(headers, start=1):
        c = ws.cell(row=3, column=i, value=h)
        c.font = Font(bold=True)
        c.alignment = Alignment(wrap_text=True)
    first_term, last_term = term_cols[0], term_cols[-1]
    n_nn_num = len(NUMERIC_FEATURES)
    for r_i, (_, row) in enumerate(sample.iterrows(), start=4):
        for h in id_cols + raw_cols:
            val = row[h]
            ws[f"{col_of[h]}{r_i}"] = int(val) if h in (YEAR_COL, TERM_COL) else (str(val) if h in (RUN_COL, MP_COL) else float(val))
        for h in cat_cols:
            ws[f"{col_of[h]}{r_i}"] = str(row[h])
        for zname, src in LOG1P_FEATURES.items():
            ws[f"{z_col[zname]}{r_i}"] = f"=LN(1+MAX({col_of[src]}{r_i},0))"
        for j, (_, t) in enumerate(term_rows.iterrows()):
            if t["Type"] == "linear":
                f = f"={z_col[t['Var1']]}{r_i}"
            elif t["Type"] == "rcs":
                z = f"{z_col[t['Var1']]}{r_i}"
                kk = knot_cell[t["Var1"]]
                K, jj = len(kk), int(t["Knot_j"]) - 1
                tj, tkm1, tk, t1 = kk[jj], kk[K - 2], kk[K - 1], kk[0]
                f = (f"=(MAX({z}-{tj},0)^3-MAX({z}-{tkm1},0)^3*({tk}-{tj})/({tk}-{tkm1})"
                     f"+MAX({z}-{tk},0)^3*({tkm1}-{tj})/({tk}-{tkm1}))/({tk}-{t1})^2")
            elif t["Type"] == "product":
                f = f"={z_col[t['Var1']]}{r_i}*{z_col[t['Var2']]}{r_i}"
            elif t["Type"] == "indicator":
                f = f'=IF(TRIM({col_of[t["Var1"]]}{r_i}&"")="{t["Level"]}",1,0)'
            else:
                f = f'=IF(TRIM({col_of[t["Var1"]]}{r_i}&"")="{t["Level"]}",1,0)*{z_col[t["Var2"]]}{r_i}'
            ws[f"{term_cols[j]}{r_i}"] = f
        ws[f"{eta_col}{r_i}"] = f"=Parameters!$B$2+SUMPRODUCT(${first_term}$2:${last_term}$2,{first_term}{r_i}:{last_term}{r_i})"
        for i, name in enumerate(final_model.input_names_):
            if i < n_nn_num:
                zc = z_col[NUMERIC_FEATURES[i]]
                ws[f"{u_cols[i]}{r_i}"] = f"=({zc}{r_i}-Standardisation!$B${i + 2})/Standardisation!$C${i + 2}"
            else:
                factor, level = name[1:-1].split(" = ", 1)
                ws[f"{u_cols[i]}{r_i}"] = f'=IF(TRIM({col_of[factor]}{r_i}&"")="{level}",1,0)'
        u_rng = f"${u_cols[0]}{r_i}:${u_cols[-1]}{r_i}"
        for k, (c1, c2, co) in enumerate(net_cols):
            for i in range(32):
                ws[f"{c1[i]}{r_i}"] = f"=TANH(SUMPRODUCT({u_rng},N{k}_L1!$B${i + 1}:${_L(1 + n_in)}${i + 1})+N{k}_L1!${_L(2 + n_in)}${i + 1})"
            h1 = f"${c1[0]}{r_i}:${c1[-1]}{r_i}"
            for i in range(32):
                ws[f"{c2[i]}{r_i}"] = f"=TANH(SUMPRODUCT({h1},N{k}_L2!$B${i + 1}:$AG${i + 1})+N{k}_L2!$AH${i + 1})"
            h2 = f"${c2[0]}{r_i}:${c2[-1]}{r_i}"
            ws[f"{co}{r_i}"] = f"=SUMPRODUCT({h2},N{k}_Out!$B$1:$AG$1)+N{k}_Out!$AH$1"
        outs = ",".join(f"{co}{r_i}" for _, _, co in net_cols)
        ws[f"{oc['Correction']}{r_i}"] = f"=AVERAGE({outs})*Parameters!$B$5+Parameters!$B$4"
        ws[f"{oc['Linear_Predictor']}{r_i}"] = f"={eta_col}{r_i}+{oc['Correction']}{r_i}"
        ws[f"{oc['Raw_Proxy']}{r_i}"] = f"=EXP({oc['Linear_Predictor']}{r_i})*Parameters!$B$3"
        ws[f"{oc['Calibration_Factor']}{r_i}"] = (f"=SUMIFS(Factors!$E$2:$E${n_f},Factors!$A$2:$A${n_f},{col_of[RUN_COL]}{r_i},"
                                                  f"Factors!$B$2:$B${n_f},{col_of[YEAR_COL]}{r_i},Factors!$C$2:$C${n_f},{col_of[TERM_COL]}{r_i})")
        ws[f"{oc['Calibrated_Proxy']}{r_i}"] = f"={oc['Raw_Proxy']}{r_i}*{oc['Calibration_Factor']}{r_i}"
        ws[f"{oc['Python_Raw']}{r_i}"] = float(row["Prod_Raw"])
        ws[f"{oc['Python_Calibrated']}{r_i}"] = float(row["Prod_Cal"])
        ws[f"{oc['Check_Raw']}{r_i}"] = f"=ABS({oc['Raw_Proxy']}{r_i}/{oc['Python_Raw']}{r_i}-1)"
        ws[f"{oc['Check_Calibrated']}{r_i}"] = f"=ABS({oc['Calibrated_Proxy']}{r_i}/{oc['Python_Calibrated']}{r_i}-1)"
    ws.freeze_panes = "E4"
    for c in oc.values():
        ws[f"{c}3"].fill = PatternFill("solid", fgColor="FCE4D6")
    wb.save(path)


if (len(final_model.nets_[0]["weights"]) != 3 or tuple(final_model.hidden) != (32, 32)):
    raise RuntimeError("The Excel layout assumes two hidden layers of 32 units; adjust build_excel_calculator for other sizes.")
sample_years = [1, 5, 10, 11, 18, 25, 26, 33, 40]
calc_sample = (fit.merge(model_data[[RUN_COL, MP_COL, YEAR_COL] + list(LOG1P_FEATURES.values())], on=[RUN_COL, MP_COL, YEAR_COL])
               .loc[lambda d: d[YEAR_COL].isin(sample_years)].sample(frac=1.0, random_state=RANDOM_STATE)
               .drop_duplicates(CALIBRATION_GRAIN).sort_values(CALIBRATION_GRAIN).reset_index(drop=True))
calc_path = out_path("ERC_v3_Excel_Calculator.xlsx")
build_excel_calculator(calc_path, calc_sample)
_publish(calc_path, "ERC_v3_Excel_Calculator.xlsx")
OUTPUT_FILES.append("ERC_v3_Excel_Calculator.xlsx")
print(f"Excel calculator written with {len(calc_sample)} model-point-years.")

# COMMAND ----------

# MAGIC %md
# MAGIC # 8. Optional – scoring a new batch with the frozen model
# MAGIC
# MAGIC Set `SCORING_FILE` in Section 0 to score a new file with the same input columns (no target needed). The raw proxy is computed from the exported tables only; the optional calibration uses the frozen factor table. Rows whose `ERC_Run × Year × Term` combination is not in the table receive factor 1 and are flagged.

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
    scoring_predictions["Proxy_Raw"] = score_from_specification(sc, excel_terms, knots_table, nn_inputs, nn_standardisation, nn_weights, base.intercept_,
                                                                final_model.ym_, final_model.ys_, DUAN_SMEARING_FACTOR)
    scoring_predictions = scoring_predictions.merge(calibration_factors[CALIBRATION_GRAIN + ["Calibration_Factor"]], on=CALIBRATION_GRAIN, how="left")
    scoring_predictions["Factor_Status"] = np.where(scoring_predictions["Calibration_Factor"].isna(), "No factor – 1 applied", "Frozen factor")
    scoring_predictions["Calibration_Factor"] = scoring_predictions["Calibration_Factor"].fillna(1.0)
    scoring_predictions["Proxy_Calibrated"] = scoring_predictions["Proxy_Raw"] * scoring_predictions["Calibration_Factor"]
    save_csv(scoring_predictions, "scoring_batch_predictions")
    print(f"Scored {len(scoring_predictions):,} rows.")
else:
    print("SCORING_FILE is None – optional scoring skipped.")

# COMMAND ----------

# MAGIC %md
# MAGIC # 9. Outputs and executive summary
# MAGIC
# MAGIC All outputs go to the new folder printed below. Earlier output folders are untouched.

# COMMAND ----------

holdout_out = test_data[[RUN_COL, PRICING_RUN_COL, MP_COL, YEAR_COL, TARGET_COL]].copy()
for name in CANDIDATES:
    holdout_out[f"Pred_{name}"] = holdout_pred[name]
row_level_cols = [RUN_COL, PRICING_RUN_COL, MP_COL, YEAR_COL, "Contract_Type", "Premium Segment", "Benefit Type", "Benefit Period", "DefPeriod", "Age", "OccClass",
                  "Sex", "Smoker", "Term", "Term Remaining", WEIGHT_COL, "Count", TARGET_COL, "E2_Indep", "Indep_Raw", "E2_Prod", "Prod_Raw",
                  "Calibration_Factor", "Prod_Cal", "E2_MPCV", "Sel_MPCV", "E2_MPCV_Cal", "Sel_MPCV_Cal"]
tables = {
    "01_selection_rule": selection_table, "02_validation_all_tests": validation_long, "03_seed_stability": seed_stability,
    "04_residual_diagnosis": residual_diagnosis, "05_extra_input_screen": extra_input_screen, "06_response_to_scaling": response_table,
    "07_row_level_overall": overall_row_gof, "08_row_level_segments": segment_row_gof, "09_calibration_relevance": calibration_relevance,
    "10_calibration_factors": calibration_factors, "11_excel_parameters": excel_parameters, "12_excel_e2_terms": excel_terms,
    "13_excel_knots": knots_table, "14_excel_network_inputs": nn_inputs, "15_excel_standardisation": nn_standardisation,
    "16_excel_network_weights": nn_weights,
}
for name, frame in tables.items():
    if frame is not None and len(frame) and name != "16_excel_network_weights":
        save_csv(frame, name)
save_csv(nn_weights, "16_excel_network_weights")
save_csv(fit[row_level_cols], "projection_level_predictions")
save_csv(holdout_out, "holdout_predictions_all_models")

summary_path = out_path("ERC_v3_Model_Summary.xlsx")
with pd.ExcelWriter(summary_path, engine="openpyxl") as xw:
    for name, frame in tables.items():
        if frame is not None and len(frame) and name != "16_excel_network_weights":
            frame.to_excel(xw, sheet_name=name[:31], index=False)
_publish(summary_path, "ERC_v3_Model_Summary.xlsx")
OUTPUT_FILES.append("ERC_v3_Model_Summary.xlsx")

model_file = out_path("erc_v3_selected_model.joblib")
joblib.dump({"model": final_model, "smearing": DUAN_SMEARING_FACTOR, "factors": calibration_factors}, model_file)
_publish(model_file, model_file.name)
metadata = {
    "selected_model": SELECTED_MODEL_NAME, "target": TARGET_COL, "target_transform": "log", "driver_transform": "ln(1 + max(x, 0))",
    "drivers": LOG1P_FEATURES, "rating_factors": CATEGORICAL_FEATURES, "excluded_predictors": EXCLUDED_PREDICTORS,
    "e2_knots": E2_KNOTS, "e2_alpha": E2_ALPHA, "network_hidden": list(NN_HIDDEN), "network_alpha": NN_ALPHA, "network_seeds": list(NN_SEEDS_FINAL),
    "duan_smearing_factor": DUAN_SMEARING_FACTOR, "parameters": int(final_model.n_parameters()),
    "primary_validation": "leave-one-pricing-run-out (12 training runs)", "holdout_pricing_runs": TEST_RUNS,
    "spec_reimplementation_max_rel_diff": SPEC_MAX_REL_DIFF, "calibration_grain": CALIBRATION_GRAIN, "aggregation_basis": BASIS_LABEL,
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "versions": {"pandas": pd.__version__, "numpy": np.__version__, "scikit-learn": sklearn.__version__},
}
meta_path = out_path("erc_v3_model_metadata.json")
meta_path.write_text(json.dumps(metadata, indent=2, default=str))
_publish(meta_path, meta_path.name)
OUTPUT_FILES += [model_file.name, meta_path.name]
print(f"{len(OUTPUT_FILES)} output files written to {OUTPUT_DIR}")

# COMMAND ----------

# 9.2 Live executive summary (figures from this run)
vv = validation_long.set_index(["Model", "Test"])
T3 = ["LORO (unseen pricing runs)", "Unseen model points", "Untouched holdout runs"]


def cell(model, test, m, fmt=pct):
    return fmt(vv.loc[(model, test), m])


rc = calibration_relevance.set_index(["Prediction", "Test"])
exec_summary = pd.DataFrame(
    [("Selected model", SELECTED_MODEL_NAME), ("Parameters (E2 terms + network weights)", f"{final_model.n_parameters():,}"),
     ("Reproducible in Excel", f"Yes – LN, EXP, TANH, SUMPRODUCT, IF, SUMIFS; independent re-implementation max rel. diff {SPEC_MAX_REL_DIFF:.1e}")]
    + [(f"{t}: mean / median / 95th pct error – E2 → selected",
        f"{cell(BASE_NAME, t, 'MAPE')} / {cell(BASE_NAME, t, 'MdAPE')} / {cell(BASE_NAME, t, 'P95_APE')}  →  "
        f"{cell(SELECTED_MODEL_NAME, t, 'MAPE')} / {cell(SELECTED_MODEL_NAME, t, 'MdAPE')} / {cell(SELECTED_MODEL_NAME, t, 'P95_APE')}") for t in T3]
    + [(f"{t}: share within ±5% / ±10% – E2 → selected",
        f"{cell(BASE_NAME, t, 'Within_5pct')} / {cell(BASE_NAME, t, 'Within_10pct')}  →  {cell(SELECTED_MODEL_NAME, t, 'Within_5pct')} / {cell(SELECTED_MODEL_NAME, t, 'Within_10pct')}") for t in T3]
    + [("All 57,600 projections, independent: share within ±5% – E2 → selected",
        f"{pct(overall_row_gof.set_index('Prediction').loc['E2 (previous)', 'Within_5pct'])} → {pct(overall_row_gof.set_index('Prediction').loc['Selected model', 'Within_5pct'])}"),
       ("Mean scenario-year aggregate error, independent (E2 → selected)",
        f"{pct(rc.loc[('E2 – raw', 'Independent (LORO)'), 'Scenario-year |error| mean'])} → {pct(rc.loc[('Selected – raw', 'Independent (LORO)'), 'Scenario-year |error| mean'])}"),
       ("Calibration on the same rows: row MAPE before → after",
        f"{pct(rc.loc[('Selected – raw', 'Production fit'), 'Row MAPE'])} → {pct(rc.loc[('Selected – calibrated', 'Production fit (calibrated on the same rows)'), 'Row MAPE'])}"),
       ("Segments where selected model is not better than E2", f"{int((~seg_wide['Selected better?']).sum())} of {len(seg_wide)}")],
    columns=["Item", "Result"])
save_csv(exec_summary, "00_executive_summary")
show(exec_summary, "EXECUTIVE SUMMARY – figures from this run")
print("Outputs:", OUTPUT_DIR)
