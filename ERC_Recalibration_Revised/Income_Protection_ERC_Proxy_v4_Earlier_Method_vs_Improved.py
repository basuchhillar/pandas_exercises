# Databricks notebook source
# MAGIC %md
# MAGIC # Income Protection ERC Proxy – Earlier Method versus an Improved Proxy (projection-level accuracy)
# MAGIC
# MAGIC ## What this notebook does
# MAGIC
# MAGIC 1. **Follows the method used in the earlier notebooks** (`01_Exploration`, `02_Fit`, `03_Potential_Improvements`): a model of the log of VaR (here `ln(1 + VaR)`, see Section 3) built on log-transformed cashflow drivers, **fitted without weights**, tested on a **policy-level 75/25 split stratified by deferred period (seed 42)**, with the whole policy kept together so that no projection year of a test policy is seen in training.
# MAGIC 2. **Re-fits the earlier models first**, then adds a short ladder of improvements: all seven drivers, interactions between drivers, rating factors, smooth curves, and finally a small neural-network correction.
# MAGIC 3. **Does not use Deferred Period or Benefit Period as predictors in any model.** They are used only to *report* accuracy by segment.
# MAGIC 4. Reports a **small set of error measures**, each explained before it is first used (Section 4.1).
# MAGIC 5. **Retains the exploratory analysis**, the **RP versus NLP** analysis and the **Guaranteed versus Reviewable** analysis, and splits the final results by Deferred Period, Benefit Period and other levels – for the whole book, for Guaranteed and Reviewable separately, and for RP and NLP separately.
# MAGIC
# MAGIC The earlier calibration (`ERC_Run × Year × Term` factors) is not part of this notebook: the fit is unweighted and judged on individual projections. It remains available in the earlier output folder.
# MAGIC
# MAGIC ## How to run
# MAGIC
# MAGIC Upload this file to the data-lake folder that holds the input files, attach to a cluster with `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `openpyxl` and `joblib`, and run all. The input folder is inferred from the notebook location or set in `INPUT_DIR_OVERRIDE` (Section 0). Outputs go to the new folder `outputs_v4_earlier_method_vs_improved` – nothing existing is overwritten. Expected run time on a 4-core node: roughly 20–40 minutes (most of it is the neural-network checks).

# COMMAND ----------


# MAGIC %md
# MAGIC ## 0. Configuration and helpers
# MAGIC
# MAGIC All decisions that a reviewer may want to change are set here and printed. In particular:
# MAGIC
# MAGIC - The fit is **unweighted**, as in the earlier notebooks. `Weight` and `Count` are used only to describe the data (Sections 1–2).
# MAGIC - `Run` (the pricing run, shared by a Guaranteed and a Reviewable scenario) is used to keep paired scenarios together when the data are split. `ERC_Run` identifies the independent scenario.
# MAGIC - `Term`, `Year`, `Term Remaining`, **Deferred Period and Benefit Period** are never predictors; they are used only for exploration, diagnostics and for reporting accuracy by segment. Entry `Age` is a predictor.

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
OUTPUT_SUBFOLDER = "outputs_v4_earlier_method_vs_improved"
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


_STAGING = Path(tempfile.mkdtemp(prefix="erc_v4_"))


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
# MAGIC ### Chart 1 – Distribution of ln(1+VaR)
# MAGIC
# MAGIC **Why / question:** is VaR heavily skewed, and does a log scale give a regular distribution suitable for a log-linear (multiplicative) model?
# MAGIC **Look for:** a roughly unimodal log distribution; long tails or separate humps would indicate segments that need their own effects.

# COMMAND ----------

eda = data.copy()
eda["log_VaR"] = np.log1p(eda[TARGET_COL])
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
axes[0].hist(eda[TARGET_COL], bins=80, color=C_BEFORE)
axes[0].set(title="VaR (capital scale)", xlabel="var_stochastic", ylabel="Rows")
axes[1].hist(eda["log_VaR"], bins=60, color=C_BEFORE)
axes[1].set(title="ln(1+VaR)", xlabel="ln(1+var_stochastic)", ylabel="Rows")
fig.suptitle("Chart 1 – Distribution of stochastic VaR", y=1.02)
save_chart(fig, "var_distribution")
print(eda[TARGET_COL].describe().to_string())

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** On the capital scale VaR is extremely right-skewed (median about 200, maximum above 13,000). On the log scale it is broad but regular. This supports, as before, modelling `ln(1+VaR)` and treating effects as multiplicative. It also means that a few large model points dominate any £-weighted error measure such as WAPE, whereas the median absolute percentage error describes the typical model point; both are reported throughout.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 2 – ln(1+VaR) against the main cashflow drivers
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
axes[0].set_ylabel("ln(1+VaR)")
axes[0].legend(markerscale=3)
fig.suptitle("Chart 2 – ln(1+VaR) against the main cashflow drivers (8,000-row sample)", y=1.02)
save_chart(fig, "drivers_scatter")
driver_corr = pd.DataFrame([{"Driver": c, "Correlation with ln(1+VaR)":
                             np.corrcoef(np.log1p(eda[c].clip(lower=0)), eda["log_VaR"])[0, 1]}
                            for c, _ in drivers + [("Annual Sum at Risk Sick Lives BOY", ""),
                                                   ("Movement: Active Sick", ""), ("Movement: Sick Recovery", "")]])
show(driver_corr, "Correlation of log(1 + driver) with ln(1+VaR)")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** All three present values are strongly related to ln(1+VaR) (correlations about 0.93–0.94) but the bands are curved and fan out, and RP and NLP form visibly different bands against PV Premiums. A straight-line model on one or two drivers (models A and B) therefore cannot be adequate; the model needs curvature (splines) and the ability for the slope to differ between segments. The zero-PV points at the left edge are the final-year deferred-52 rows noted in Section 1.3.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 3 – ln(1+VaR) by business segment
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
axes[0].set_ylabel("ln(1+VaR)")
fig.suptitle("Chart 3 – ln(1+VaR) by business segment (boxes = interquartile range)", y=1.02)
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
# MAGIC ## 2.7 The relationships found in the earlier exploration, re-drawn on this data
# MAGIC
# MAGIC **Why / question:** the earlier exploration notebook concluded that (i) PV of Claims alone is a weak predictor of VaR, (ii) PV of Commuted Claims is a strong, almost linear predictor on the log scale, and (iii) what is left over is separated by deferred period and by how many years remain. We check that these hold in the recalibrated data, because they are the reason the earlier models were built the way they were.
# MAGIC
# MAGIC **What to look for:** Chart 7 should show a wide, curved cloud with projection year as the main source of spread. Chart 8 should show a tight, straight band; the three deferred periods lie on slightly different levels, with the 1-week period (DP1) visibly apart. The right-hand streaks in Chart 8 are the effect of outstanding term.

# COMMAND ----------

model_view = data.assign(**{"Term Remaining": data[TERM_COL] - data[YEAR_COL] + 1})
model_view["DefPeriod"] = model_view["DefPeriod"].astype(str)
_s = model_view.sample(n=min(20000, len(model_view)), random_state=RANDOM_STATE)
fig, ax = plt.subplots(figsize=(7.5, 5))
sc = ax.scatter(np.log1p(_s["PV Claims"].clip(lower=0)), np.log1p(_s[TARGET_COL]), c=_s[YEAR_COL], s=4, alpha=0.35, cmap="viridis")
ax.set(xlabel="ln(1 + PV Claims)", ylabel="ln(1+VaR)", title="Chart 7 – ln(1+VaR) against log(PV Claims), coloured by projection year")
fig.colorbar(sc, ax=ax, label="Projection year")
save_chart(fig, "log_var_vs_pv_claims")

# COMMAND ----------

fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True)
for ax, dp in zip(axes, sorted(model_view["DefPeriod"].astype(str).unique(), key=int)):
    d = model_view[model_view["DefPeriod"].astype(str).eq(dp)].sample(n=6000, random_state=RANDOM_STATE, replace=False) if (model_view["DefPeriod"].astype(str).eq(dp)).sum() > 6000 else model_view[model_view["DefPeriod"].astype(str).eq(dp)]
    sc = ax.scatter(np.log1p(d["PV Commuted Claims"].clip(lower=0)), np.log1p(d[TARGET_COL]), c=d["Term Remaining"], s=4, alpha=0.4, cmap="turbo")
    ax.set(xlabel="ln(1 + PV Commuted Claims)", title=f"Deferred period {dp}")
axes[0].set_ylabel("ln(1+VaR)")
fig.colorbar(sc, ax=list(axes), label="Term remaining (years)", fraction=0.02)
fig.suptitle("Chart 8 – ln(1+VaR) against log(PV Commuted Claims) by deferred period, coloured by term remaining", y=1.02)
save_chart(fig, "log_var_vs_pv_commuted")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** The picture matches the earlier exploration. PV of Claims alone gives a wide, fanned cloud in which projection year drives the spread. PV of Commuted Claims gives a close-to-linear relationship on the log scale, with a level shift between deferred periods and "streaks" that follow the outstanding term. The earlier conclusion therefore stands: PV of Commuted Claims is the main driver, and a second variable (PV of Claims, the movements) is needed to separate new incidence from older claims. This is the starting point of the model ladder in Section 4.

# COMMAND ----------

# MAGIC %md
# MAGIC # 3. Feature engineering
# MAGIC
# MAGIC ## 3.0 The modelled quantity: `ln(1 + VaR)` – and why not VaR itself, or `ln(VaR)`
# MAGIC
# MAGIC Everything from here on – the exploration charts in Section 2 and the models in Section 4 – works on **`ln(1 + VaR)`**, the same `ln(1 + x)` transform that is applied to the cashflow drivers. Predictions are converted back with `VaR = EXP(prediction) × S − 1`, where `S` is the smearing factor of Section 4.3.
# MAGIC
# MAGIC **Why not model VaR directly?**
# MAGIC - VaR is extremely right-skewed (median about 207, maximum about 13,400, 809 of 57,600 rows below 10). A model fitted on the raw scale is dominated by the few largest values and fits the small ones poorly, whereas the measure we care about (percentage error of each projection) treats every projection alike.
# MAGIC - The relationship between VaR and its drivers is multiplicative: Charts 2, 7 and 8 are straight bands on the log scale and fan out on the raw scale, and capital should scale roughly proportionally with benefit amount. On the raw scale this would need heavy interaction terms to imitate.
# MAGIC - A formula fitted on the raw scale can predict a **negative** VaR for some inputs, which is invalid. A formula on the log scale cannot.
# MAGIC
# MAGIC **Why not `ln(VaR)`?**
# MAGIC - In the current data it would work (every VaR is positive; the smallest is 1.29). But `ln(VaR)` is undefined for a VaR of zero and extreme for a very small one, so a single zero in future data – a scenario or year with no capital – would stop the fit or distort it. `ln(1 + VaR)` is defined for every VaR ≥ 0.
# MAGIC - It is consistent with the drivers, which already use `ln(1 + max(x, 0))`, and in Excel it is the same `LN(1 + …)` / `EXP(…) − 1` pattern.
# MAGIC - For all but the smallest values the two are practically identical (for a VaR of 200 they differ by 0.5%). The transform only matters for the lowest values, where `ln(1 + VaR)` is slightly flatter: below 10 it compresses the scale a little, so small values are fitted slightly less tightly in percentage terms. Accuracy on those rows is reported in Section 5.
# MAGIC
# MAGIC The earlier notebooks modelled `log(VaR)`; the change is deliberate and is not expected to alter the conclusions.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3.1 Drivers and rating factors
# MAGIC
# MAGIC **Drivers.** Seven cashflow and exposure measures enter as `ln(1 + max(x, 0))`. As in the earlier notebooks, the sums at risk are the **end-of-year (EOY)** values, and the log keeps genuine zeros (so the rows where PV of Commuted Claims is zero need no special treatment in the new models).
# MAGIC
# MAGIC | Feature | Source field |
# MAGIC |---|---|
# MAGIC | `ln_PV_Commuted` | PV Commuted Claims |
# MAGIC | `ln_PV_Claims` | PV Claims |
# MAGIC | `ln_PV_Premiums` | PV Premiums |
# MAGIC | `ln_SAR_Active` | Annual Sum at Risk Active Lives **EOY** |
# MAGIC | `ln_SAR_Sick` | Annual Sum at Risk Sick Lives **EOY** |
# MAGIC | `ln_Active_Sick_Move` | Movement: Active Sick |
# MAGIC | `ln_Sick_Recovery` | Movement: Sick Recovery |
# MAGIC
# MAGIC **Rating factors used as predictors (seven):** Contract_Type, Premium Segment (RP/NLP), Benefit Type, entry Age, OccClass, Sex, Smoker.
# MAGIC
# MAGIC **Deferred Period and Benefit Period are NOT predictors.** They are kept in the data only to report accuracy by segment (Section 5). Whatever differences they cause must therefore be explained by the cashflow drivers themselves.
# MAGIC
# MAGIC **Never predictors:** Term, Year, Term Remaining, attained age, `Weight`, `Count`, and the RP-only fields (not defined for NLP).
# MAGIC
# MAGIC **Policy and scenario identifiers.** A *policy* is a pricing `Run` + `MP_ID` – the Guaranteed and Reviewable scenarios of the same pricing run share identical inputs, so they stay together when the data are split. A *scenario path* is `ERC_Run` + `MP_ID` (one row per projection year); it is the unit for the present-value measure in Section 4.1.

# COMMAND ----------

LOG1P_FEATURES = {
    "ln_PV_Commuted": "PV Commuted Claims",
    "ln_PV_Claims": "PV Claims",
    "ln_PV_Premiums": "PV Premiums",
    "ln_SAR_Active": "Annual Sum at Risk Active Lives EOY",
    "ln_SAR_Sick": "Annual Sum at Risk Sick Lives EOY",
    "ln_Active_Sick_Move": "Movement: Active Sick",
    "ln_Sick_Recovery": "Movement: Sick Recovery",
}
NUMERIC_FEATURES = list(LOG1P_FEATURES)
CATEGORICAL_FEATURES = ["Contract_Type", "Premium Segment", "Benefit Type", "Age", "OccClass", "Sex", "Smoker"]
REPORT_ONLY = ["DefPeriod", "Benefit Period"]          # never predictors
EXCLUDED_PREDICTORS = ["Term", "Year", "Term Remaining", "Attained Age", "Weight", "Count"] + RP_ONLY_FIELDS + REPORT_ONLY


def make_features(frame):
    x = frame.copy()
    for out_col, src in LOG1P_FEATURES.items():
        x[out_col] = np.log1p(pd.to_numeric(x[src], errors="coerce").clip(lower=0))
    if "Premium Segment" not in x:
        x["Premium Segment"] = np.where(x["Premium Type"].astype(str).eq("Risk Premium"), "RP", "NLP")
    for c in CATEGORICAL_FEATURES + REPORT_ONLY:
        x[c] = x[c].astype(str).str.strip()
    x["Scenario_ID"] = x[RUN_COL].astype(str) + "_" + x[MP_COL].astype(str)
    x["Policy_ID"] = x[PRICING_RUN_COL].astype(str) + "_" + x[MP_COL].astype(str)
    x["Year band"] = pd.cut(x[YEAR_COL], [0, 1, 5, 10, 25, 40], labels=["1", "2-5", "6-10", "11-25", "26-40"]).astype(str)
    return x.sort_values(["Scenario_ID", YEAR_COL]).reset_index(drop=True)


model_data = make_features(data)
assert not set(EXCLUDED_PREDICTORS) & set(NUMERIC_FEATURES + CATEGORICAL_FEATURES)
for c, ref in REFERENCE_LEVELS.items():
    if c in CATEGORICAL_FEATURES and ref not in set(model_data[c]):
        raise ValueError(f"Reference level {ref} not found for {c}")
print("Drivers:", NUMERIC_FEATURES)
print("Rating factors used as predictors:", CATEGORICAL_FEATURES)
print("Used for reporting only:", REPORT_ONLY)
print(f"{model_data['Policy_ID'].nunique()} policies, {model_data['Scenario_ID'].nunique()} scenario paths, {len(model_data):,} projection rows")

# COMMAND ----------

# 3.2 Spline and ridge engine (restricted cubic splines in truncated-power form, explicit term table)
REFERENCE_LEVELS_NOTE = "reference level of each factor for the varying-slope terms"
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
    """Ridge regression on ln(1+VaR) with an explicit, exportable term table.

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

# COMMAND ----------

# MAGIC %md
# MAGIC # 4. Modelling
# MAGIC
# MAGIC ## 4.1 How accuracy is measured – read this first
# MAGIC
# MAGIC Every model is judged **out of sample**: on policies (or pricing runs) that were not used to fit it. Only five measures are used. All are errors of the **VaR itself** (not of its logarithm), because that is what has a financial meaning.
# MAGIC
# MAGIC | Measure | What it is | Why we look at it | How to read it |
# MAGIC |---|---|---|---|
# MAGIC | **MAPE** – mean absolute percentage error | For each projection, `|predicted − actual| / actual`; then the average over all projections | The main measure, as in the earlier notebooks. Every projection counts equally, whether its capital is large or small | 5% means a typical projection is out by 5% of its own value. Lower is better |
# MAGIC | **Median APE** | The middle value of the same percentage errors | Shows the *typical* projection and is not pulled up by a few bad ones | If the median is much lower than MAPE, a minority of projections carry large errors |
# MAGIC | **WAPE** – weighted absolute percentage error | `Σ |predicted − actual| / Σ actual`, i.e. total absolute error divided by total capital | Measures the error **in money**: a miss on a large capital value counts more than the same percentage miss on a small one. It answers "how much capital is mis-stated, relative to the capital held" | If WAPE is far below MAPE, the model is accurate where the capital is large and weaker on small values. If it is above MAPE, the largest values are the worst predicted |
# MAGIC | **Within ±5%** | Share of projections whose percentage error is at most 5% | An easy-to-communicate tolerance test | 90% means nine projections in ten are within 5% of the stochastic result. Higher is better |
# MAGIC | **PV VaR MAPE** | For each scenario path (one policy, one scenario, all years) the VaR is discounted and added up over the projection (mid-year average, discounted with `Interest Rate`, as in the earlier `02_Fit` notebook); then `|predicted − actual| / actual` is averaged over paths | The earlier notebooks' present-value view: year-by-year errors partly cancel over a path, so this shows the error that matters if the path total is used | Lower than MAPE is expected, because over- and under-prediction in different years offset. It must **not** be read as projection-level accuracy |
# MAGIC
# MAGIC **Worked example.** Two projections: actual 100 and 1,000. Predicted 110 and 1,000. Percentage errors are 10% and 0%, so MAPE = 5% and the median is 5%. WAPE = (10 + 0) / 1,100 = 0.9%, because the miss is on the small value. Within ±5% = 50%.
# MAGIC
# MAGIC Other measures used in the previous notebooks (R², RMSE, P95, bias) are not repeated here, to keep the comparison focused.
# MAGIC
# MAGIC ## 4.2 Two tests
# MAGIC
# MAGIC 1. **Test A – the earlier split (primary).** 75% of policies for fitting, 25% for testing, stratified by deferred period, seed 42 – identical in design to `02_Fit`. This tests how well the model predicts model points it has not seen, for pricing runs it has seen.
# MAGIC 2. **Test B – a stricter check on unseen pricing runs.** The 16 pricing runs are placed into four groups of four; each group is predicted by a model fitted on the other twelve. Here the model faces product configurations (premium type, benefit type, benefit period) it has never seen. Because Benefit Period is not a predictor, only the cashflow drivers can tell it about a new configuration.
# MAGIC
# MAGIC **What to look for:** a model that is better on both tests. A model that is much better on Test A than on Test B is relying on having seen similar products.

# COMMAND ----------

from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor

policy_table = model_data.groupby("Policy_ID")["DefPeriod"].first().reset_index()
train_pol, test_pol = train_test_split(policy_table, test_size=TEST_SIZE, stratify=policy_table["DefPeriod"], random_state=RANDOM_STATE)
train_data = model_data[model_data["Policy_ID"].isin(train_pol["Policy_ID"])].reset_index(drop=True)
test_data = model_data[model_data["Policy_ID"].isin(test_pol["Policy_ID"])].reset_index(drop=True)
assert not set(train_data["Policy_ID"]) & set(test_data["Policy_ID"])
split_summary = pd.concat([model_data["DefPeriod"].value_counts().rename("Rows – all"), train_data["DefPeriod"].value_counts().rename("Rows – train"),
                           test_data["DefPeriod"].value_counts().rename("Rows – test")], axis=1).sort_index(key=lambda s: s.astype(int)).reset_index(names="DefPeriod")
split_summary["Policies – train"] = train_pol["DefPeriod"].value_counts().reindex(split_summary["DefPeriod"]).to_numpy()
split_summary["Policies – test"] = test_pol["DefPeriod"].value_counts().reindex(split_summary["DefPeriod"]).to_numpy()
show(split_summary, "Test A split: the deferred-period mix is similar in train and test")

run_order = (model_data.groupby(PRICING_RUN_COL)[["Premium Segment", "Benefit Type", "Benefit Period"]].first().reset_index()
             .sort_values(["Premium Segment", "Benefit Type", "Benefit Period", PRICING_RUN_COL]).reset_index(drop=True))
run_order["Group"] = run_order.index % 4
RUN_GROUP = dict(zip(run_order[PRICING_RUN_COL], run_order["Group"]))
model_data["Run_Group"] = model_data[PRICING_RUN_COL].map(RUN_GROUP)
show(run_order.groupby("Group")[PRICING_RUN_COL].apply(lambda s: ", ".join(s)).reset_index(), "Test B: pricing-run groups")


def error_measures(frame, pred):
    """The five measures of Section 4.1 for one set of predictions on `frame`."""
    a = frame[TARGET_COL].to_numpy(float)
    p = np.asarray(pred, float)
    ape = np.abs(p - a) / a
    t = frame[["Scenario_ID", YEAR_COL, TARGET_COL, "Interest Rate"]].copy()
    t["P"] = p
    g = t.groupby("Scenario_ID", sort=False)
    t["a_mid"] = 0.5 * t[TARGET_COL] + 0.5 * g[TARGET_COL].shift(-1).fillna(0)
    t["p_mid"] = 0.5 * t["P"] + 0.5 * g["P"].shift(-1).fillna(0)
    t["disc"] = g["Interest Rate"].transform(lambda s: ((1 + s / 100) ** -1).cumprod())
    pv_a = (t["a_mid"] * t["disc"]).groupby(t["Scenario_ID"]).sum()
    pv_p = (t["p_mid"] * t["disc"]).groupby(t["Scenario_ID"]).sum()
    return {"Rows": len(a), "MAPE": float(ape.mean()), "Median APE": float(np.median(ape)),
            "WAPE": float(np.abs(p - a).sum() / a.sum()), "Within ±5%": float((ape <= 0.05).mean()),
            "PV VaR MAPE": float(((pv_p - pv_a).abs() / pv_a).mean())}

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4.3 The models
# MAGIC
# MAGIC **Part 1 – the earlier method (no weights, no rating factors, no Deferred Period or Benefit Period).** As in `02_Fit` and `03_Potential_Improvements`, rows with PV of Commuted Claims = 0 (final-year, 52-week deferred business) are left out of the *fit* and predicted with the fitted formula afterwards.
# MAGIC
# MAGIC | | Model | Form |
# MAGIC |---|---|---|
# MAGIC | **E1** | PV Commuted Claims | `ln(1+VaR) = a + b·ln(PVCC)` |
# MAGIC | **E2** | Final proposal of `02_Fit` | adds `ln(PV Claims)` |
# MAGIC | **E3** | Best linear model of `03_Potential_Improvements` | adds Active Sick, Sick Recovery and one interaction (`ln(SAR Sick EOY) × ln(Sick Recovery)`) |
# MAGIC
# MAGIC **Part 2 – the improvement ladder (each step adds one idea; Excel-reproducible throughout).**
# MAGIC
# MAGIC | | Model | What is added |
# MAGIC |---|---|---|
# MAGIC | **N1** | Seven drivers, linear | All seven drivers: adds PV Premiums and both sums at risk |
# MAGIC | **N2** | + driver interactions | Every pairwise product of the seven drivers (28 products, squares included) |
# MAGIC | **N3** | + rating factors | Contract type, premium segment (RP/NLP), benefit type, entry age, occupation class, sex, smoker as indicators – no deferred or benefit period |
# MAGIC | **N4** | + curves and factor slopes | Smooth restricted cubic splines (6 knots) in each driver, and each rating factor allowed to change the slope of each driver; ridge-penalised (alpha 0.3) |
# MAGIC | **N5** | N4 + neural-network correction | Average of three small `tanh` networks (two layers of 32 units) trained on what N4 gets wrong. Fixed seeds; weights frozen after training |
# MAGIC
# MAGIC N1–N4 are sums of terms: one `SUMPRODUCT` in Excel. N5 adds `TANH(SUMPRODUCT(...))` cells. All models are fitted on `ln(1+VaR)` and converted back with `VaR = EXP(prediction) × S − 1`, where `S` is the standard smearing factor (the average of `exp(residual)` over the fitting rows), which removes the small downward bias of exponentiating a log-model.

# COMMAND ----------

class SimpleLinear:
    """Ordinary least squares on named columns (plus optional products), as in the earlier notebooks.

    Rows with PV Commuted Claims = 0 are excluded from the fit when `drop_zero_pvcc` is set.
    """
    kind = "linear"

    def __init__(self, columns, products=(), drop_zero_pvcc=False, names=None):
        self.columns, self.products, self.drop_zero_pvcc = list(columns), list(products), drop_zero_pvcc
        self.names = names

    def fit_rows(self, df):
        return df["PV Commuted Claims"].to_numpy() != 0 if self.drop_zero_pvcc else np.ones(len(df), bool)

    def _X(self, df):
        return np.column_stack([df[c].to_numpy(float) for c in self.columns] + [df[a].to_numpy(float) * df[b].to_numpy(float) for a, b in self.products])

    def fit(self, df, y_log, sample_weight=None):
        keep = self.fit_rows(df)
        X = self._X(df)[keep]
        A = np.column_stack([np.ones(len(X)), X])
        sol = np.linalg.lstsq(A, y_log[keep], rcond=None)[0]
        self.intercept_, self.coef_ = float(sol[0]), sol[1:]
        return self

    def predict_log(self, df):
        return self.intercept_ + self._X(df) @ self.coef_

    def n_parameters(self):
        return 1 + len(self.coef_)

    def formula(self):
        names = self.columns + [f"{a}×{b}" for a, b in self.products]
        return f"ln(1+VaR) = {self.intercept_:.4f} " + " ".join(f"{b:+.4f}·{n}" for b, n in zip(self.coef_, names))


def fit_and_predict(make_model, fit_df, pred_df):
    """Fit on ln(1+VaR); convert back with the smearing factor computed on the rows used for fitting."""
    y = np.log1p(fit_df[TARGET_COL].to_numpy(float))
    m = make_model().fit(fit_df, y)
    keep = m.fit_rows(fit_df) if hasattr(m, "fit_rows") else np.ones(len(fit_df), bool)
    smear = float(np.mean(np.exp(np.clip(y[keep] - m.predict_log(fit_df)[keep], -20, 20))))
    return np.exp(np.clip(m.predict_log(pred_df), -30, 30)) * smear - 1.0, smear, m


def make_spline_ridge():
    return TransparentRidge(NUMERIC_FEATURES, CATEGORICAL_FEATURES, spline_vars=NUMERIC_FEATURES, n_knots=E2_KNOTS, poly=True,
                            slope_factors=CATEGORICAL_FEATURES, alpha=E2_ALPHA)


class NeuralCorrection:
    """E2-style backbone (`make_spline_ridge`) plus the average of small tanh networks fitted to its residual."""
    kind = "neural"

    def __init__(self, hidden=(32, 32), alpha=1e-3, seeds=(0, 1, 2), max_iter=NN_MAX_ITER):
        self.hidden, self.alpha, self.seeds, self.max_iter = tuple(hidden), alpha, tuple(seeds), max_iter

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
        self.base_ = make_spline_ridge().fit(df, y_log)
        target = y_log - self.base_.predict_log(df)
        self.ym_, self.ys_ = float(target.mean()), float(target.std())
        self.nets_ = []
        for sd in self.seeds:
            m = MLPRegressor(hidden_layer_sizes=self.hidden, activation="tanh", alpha=self.alpha, solver="adam", learning_rate_init=3e-3,
                             max_iter=self.max_iter, batch_size=512, random_state=sd, n_iter_no_change=30, tol=1e-6).fit(X, (target - self.ym_) / self.ys_)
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
        return np.mean([self._forward(n, X) for n in self.nets_], axis=0) * self.ys_ + self.ym_ + self.base_.predict_log(df)

    def n_parameters(self):
        return self.base_.n_parameters() + sum(w.size + b.size for net in self.nets_ for w, b in zip(net["weights"], net["biases"]))


ALL_DRIVER_PRODUCTS = [(a, b) for i, a in enumerate(NUMERIC_FEATURES) for b in NUMERIC_FEATURES[i:]]
MODELS = {
    "E1 PV Commuted Claims":             dict(part="Earlier method", make=lambda: SimpleLinear(["ln_PV_Commuted"], drop_zero_pvcc=True)),
    "E2 + PV Claims":                    dict(part="Earlier method", make=lambda: SimpleLinear(["ln_PV_Commuted", "ln_PV_Claims"], drop_zero_pvcc=True)),
    "E3 + movements + interaction":      dict(part="Earlier method", make=lambda: SimpleLinear(
        ["ln_PV_Commuted", "ln_PV_Claims", "ln_Active_Sick_Move", "ln_Sick_Recovery"], products=[("ln_SAR_Sick", "ln_Sick_Recovery")], drop_zero_pvcc=True)),
    "N1 seven drivers, linear":          dict(part="Improvement ladder", make=lambda: SimpleLinear(NUMERIC_FEATURES)),
    "N2 + driver interactions":          dict(part="Improvement ladder", make=lambda: SimpleLinear(NUMERIC_FEATURES, products=ALL_DRIVER_PRODUCTS)),
    "N3 + rating factors":               dict(part="Improvement ladder", make=lambda: TransparentRidge(NUMERIC_FEATURES, CATEGORICAL_FEATURES, poly=True, alpha=0.3)),
    "N4 + curves and factor slopes":     dict(part="Improvement ladder", make=make_spline_ridge),
    "N5 N4 + neural-network correction": dict(part="Improvement ladder", make=lambda: NeuralCorrection(NN_HIDDEN, NN_ALPHA, NN_SEEDS)),
}
print(list(MODELS))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4.4 Fitting the earlier models – the formulas
# MAGIC
# MAGIC **Why / question:** before anything new, we re-fit the earlier models on the recalibrated data and check that they behave as in the earlier notebooks. The coefficients below should be of the same size as in `02_Fit` (about 0.6–0.7 on PV Commuted Claims and 0.2–0.5 on PV Claims).

# COMMAND ----------

for name in list(MODELS)[:3]:
    _, _, m = fit_and_predict(MODELS[name]["make"], train_data, test_data)
    print(f"{name}:\n   {m.formula()}\n")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4.5 Test A and Test B results
# MAGIC
# MAGIC **Why / question:** how accurate is each model on projections it has not seen, and does every added idea actually help?
# MAGIC
# MAGIC **What to look for:** MAPE, median APE and WAPE falling down the table, and Within ±5% rising. Compare the *Test A* and *Test B* blocks: a model that is good on both is the one to trust. Remember that WAPE is in money terms and PV VaR MAPE is a path-total measure (Section 4.1).

# COMMAND ----------

def cv_group_predictions(make_model, df, group_col):
    """Predict every row from a model fitted on the other groups (parallel over groups)."""
    groups = sorted(df[group_col].unique())

    def one(g):
        with threadpool_limits(limits=1):
            fit_df, val_df = df[df[group_col] != g], df[df[group_col] == g]
            p, _, _ = fit_and_predict(make_model, fit_df.reset_index(drop=True), val_df.reset_index(drop=True))
        return val_df.index, p

    out = np.full(len(df), np.nan)
    for idx, p in Parallel(n_jobs=-1)(delayed(one)(g) for g in groups):
        out[idx] = p
    return out


test_a_pred, test_b_pred, fitted_models, result_rows = {}, {}, {}, []
for name, spec_ in MODELS.items():
    p_a, _, fitted_models[name] = fit_and_predict(spec_["make"], train_data, test_data)
    p_b = cv_group_predictions(spec_["make"], model_data, "Run_Group")
    test_a_pred[name], test_b_pred[name] = p_a, p_b
    result_rows.append({"Model": name, "Part": spec_["part"], "Test": "A – unseen model points", **error_measures(test_data, p_a)})
    result_rows.append({"Model": name, "Part": spec_["part"], "Test": "B – unseen pricing runs", **error_measures(model_data, p_b)})
    print("  done:", name, flush=True)
results = pd.DataFrame(result_rows)
measure_cols = ["MAPE", "Median APE", "WAPE", "Within ±5%", "PV VaR MAPE"]
for t in ["A – unseen model points", "B – unseen pricing runs"]:
    show(results[results["Test"].eq(t)][["Model", "Part"] + measure_cols].round(4), f"Test {t}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 9 – Mean error (MAPE) of every model on both tests
# MAGIC
# MAGIC **Why / question:** one picture of how much each step of the ladder helps.
# MAGIC **Look for:** bars falling from left to right and the earlier-method bars (grey) clearly above the ladder. A bar that is low on Test A but high on Test B signals dependence on having seen similar products.

# COMMAND ----------

fig, ax = plt.subplots(figsize=(11, 4.8))
names = list(MODELS)
x = np.arange(len(names))
for off, t, colr in [(-0.2, "A – unseen model points", C_BEFORE), (0.2, "B – unseen pricing runs", C_AFTER)]:
    v = results[results["Test"].eq(t)].set_index("Model").loc[names, "MAPE"] * 100
    ax.bar(x + off, v, 0.4, color=colr, label=f"Test {t}")
    for xi, vi in zip(x + off, v):
        ax.text(xi, vi + 0.3, f"{vi:.1f}", ha="center", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels([n.split(" ", 1)[0] + "\n" + n.split(" ", 1)[1] for n in names], fontsize=8)
ax.set(ylabel="MAPE (%)", title="Chart 9 – Mean absolute percentage error by model (lower is better)")
ax.legend()
save_chart(fig, "model_mape_both_tests")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** Read down the ladder (mean error, Test A / Test B):
# MAGIC
# MAGIC - **Earlier models** improve as variables are added – E1 39% / 41%, E2 24% / 32%, E3 16% / 18% – exactly the direction concluded in the earlier notebooks, but a linear formula in a few drivers leaves a typical projection 15–20% out, and only about 1 projection in 5 within ±5%.
# MAGIC - **N1 (all seven drivers)** 13.7% / 15.3%; **N2 (interactions)** 9.5% / 13.2%. The interactions matter because the effect of one driver depends on the level of the others.
# MAGIC - **N3 (rating factors)** 8.6% / 12.6% and **N4 (curves and factor slopes)** 6.7% / 10.6%: smaller, steady gains. Without deferred or benefit period, the factors can only correct for risk level.
# MAGIC - **N5 (neural-network correction)** 1.2% / 6.7%. On Test A, 98% of projections are within ±5%.
# MAGIC
# MAGIC **Test B is much harder, and the honest message is in the gap.** On pricing runs the model has never seen, N5 is still the best model on every measure and cuts the error of the best earlier model by more than half (17.8% → 6.7%), but only about half of projections (54%) are within ±5%, against 98% on Test A. The 1.2% in Test A therefore reflects interpolation between product configurations the model has seen; the 6.7% in Test B is the better guide to a genuinely new configuration. The weakest cases in Test B are Benefit Period NRA (10% mean error) and deferred period 1 (8%).
# MAGIC
# MAGIC **Selection rule (stated before choosing):** among models that can be written as Excel formulas, choose the one with the lowest *worse-of-the-two-tests* MAPE, provided it is also best or equal-best on WAPE and Within ±5% in both tests. The model is not chosen on WAPE alone.

# COMMAND ----------

pivot_m = results.pivot(index="Model", columns="Test", values="MAPE").loc[list(MODELS)]
pivot_m["Worse of the two"] = pivot_m.max(axis=1)
SELECTED_MODEL_NAME = pivot_m["Worse of the two"].idxmin()
sel_check = results[results["Model"].eq(SELECTED_MODEL_NAME)].set_index("Test")
others = results[~results["Model"].eq(SELECTED_MODEL_NAME)]
agrees = all((sel_check.loc[t, "WAPE"] <= others[others["Test"].eq(t)]["WAPE"].min() + 1e-12) and (sel_check.loc[t, "Within ±5%"] >= others[others["Test"].eq(t)]["Within ±5%"].max() - 1e-12)
             for t in sel_check.index)
show(pivot_m.round(4).reset_index(), "Worse-of-the-two-tests MAPE (selection rule)")
print(f"Selected: {SELECTED_MODEL_NAME} | also best on WAPE and Within ±5% in both tests: {agrees}")
if SELECTED_MODEL_NAME != "N5 N4 + neural-network correction":
    print("NOTE: the rule did not select N5; the Excel export below follows the selected model only if it is N5 – review Section 4.5.")
BEST_EARLIER = results[results["Part"].eq("Earlier method")].groupby("Model")["MAPE"].max().idxmin()
print("Best earlier-method model (used as the 'before' in Section 5):", BEST_EARLIER)

# COMMAND ----------

# MAGIC %md
# MAGIC # 5. Results in detail – whole book, Guaranteed vs Reviewable, RP vs NLP
# MAGIC
# MAGIC From here the comparison is between the **best earlier-method model** (the "before") and the **selected model** (the "after"), on **Test A** (the earlier split). Test B results for the same tables are exported to CSV.
# MAGIC
# MAGIC ## 5.1 Where is the error? Predicted against actual, and error by projection year
# MAGIC
# MAGIC **Why / question:** do the models track the stochastic result across the whole range of values, and is any projection year worse than others (for example the last year before a policy ends)? Projection year is used here only to *look at* the errors; it is not a predictor.
# MAGIC
# MAGIC **What to look for:** in Chart 10, points hugging the diagonal; a fan or a curve away from it means a size-dependent error. In Chart 11, a low, flat line; spikes mark years the model handles badly.

# COMMAND ----------

BEFORE, AFTER = BEST_EARLIER, SELECTED_MODEL_NAME
pred_A = {"Before": test_a_pred[BEFORE], "After": test_a_pred[AFTER]}
fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4), sharex=True, sharey=True)
lo, hi = float(np.log10(test_data[TARGET_COL].min())), float(np.log10(test_data[TARGET_COL].max()))
for ax, (lab, p), nm in zip(axes, pred_A.items(), [BEFORE, AFTER]):
    hb = ax.hexbin(np.log10(test_data[TARGET_COL]), np.log10(p), gridsize=60, bins="log", cmap="Blues", mincnt=1, extent=(lo, hi, lo, hi))
    ax.plot([lo, hi], [lo, hi], color=C_AFTER, lw=1.2)
    ax.set(xlabel="Actual VaR, log10", title=f"{lab}: {nm}\nMAPE {error_measures(test_data, p)['MAPE']:.1%}")
    ax.grid(False)
axes[0].set_ylabel("Predicted VaR, log10")
fig.colorbar(hb, ax=list(axes), label="Projections per hexagon", fraction=0.03)
fig.suptitle("Chart 10 – Predicted against actual VaR, Test A (orange line = perfect)", y=1.01)
save_chart(fig, "actual_vs_predicted")

fig, ax = plt.subplots(figsize=(9, 4.5))
for lab, p, colr in [("Before: " + BEFORE, pred_A["Before"], C_BEFORE), ("After: " + AFTER, pred_A["After"], C_AFTER)]:
    ape = pd.Series(np.abs(p - test_data[TARGET_COL].to_numpy()) / test_data[TARGET_COL].to_numpy()).groupby(test_data[YEAR_COL].to_numpy()).mean() * 100
    ax.plot(ape.index, ape.values, lw=2, color=colr, label=lab)
ax.set(xlabel="Projection year", ylabel="MAPE (%)", title="Chart 11 – Mean absolute % error by projection year, Test A")
ax.legend()
save_chart(fig, "error_by_year")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** Chart 10: the earlier model scatters widely around the diagonal; the selected model's band is much narrower over the whole range. Chart 11: the earlier model's error varies by projection year; the selected model is low and nearly flat. Both are Test A (model points not seen in fitting); on unseen pricing runs (Test B) the selected model's mean error is 6.7% instead of 1.2% (Section 4.5), so treat Test A as the best case.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5.2 Accuracy by Deferred Period, Benefit Period and other levels – for every group
# MAGIC
# MAGIC **Why / question:** an average can hide segments that are badly predicted. Because Deferred Period and Benefit Period are not predictors, this table is the test of whether the cashflow drivers alone capture their effects. The same split is shown for the whole book, for **Guaranteed** and **Reviewable** separately, and for **RP** and **NLP** separately.
# MAGIC
# MAGIC **What to look for:** *After* lower than *Before* in every cell; any segment where it is not; and whether Guaranteed and Reviewable (or RP and NLP) differ from each other – a systematic difference would mean that the contract type or premium segment needs its own treatment. Cells with few rows are noisy; the row count is shown.

# COMMAND ----------

SCOPES = {"All business": lambda d: np.ones(len(d), bool), "Guaranteed": lambda d: d["Contract_Type"].eq("Guaranteed").to_numpy(),
          "Reviewable": lambda d: d["Contract_Type"].eq("Reviewable").to_numpy(), "RP": lambda d: d["Premium Segment"].eq("RP").to_numpy(),
          "NLP": lambda d: d["Premium Segment"].eq("NLP").to_numpy()}
CUTS = ["DefPeriod", "Benefit Period", "Benefit Type", "OccClass", "Age", "Sex", "Smoker", "Year band"]


def segment_table(frame, p_before, p_after):
    rows = []
    a_all = frame[TARGET_COL].to_numpy(float)
    for scope, sel_fn in SCOPES.items():
        sel = sel_fn(frame)
        for cut in ["(all rows)"] + CUTS:
            keys = pd.Series("All", index=frame.index) if cut == "(all rows)" else frame[cut]
            for seg in sorted(keys[sel].unique(), key=lambda s: (len(str(s)), str(s))):
                m = sel & (keys == seg).to_numpy()
                a = a_all[m]
                row = {"Scope": scope, "Cut": cut, "Segment": seg, "Rows": int(m.sum())}
                for lab, p in (("Before", p_before), ("After", p_after)):
                    ape = np.abs(p[m] - a) / a
                    row[f"MAPE {lab}"] = float(ape.mean())
                    row[f"WAPE {lab}"] = float(np.abs(p[m] - a).sum() / a.sum())
                    row[f"Within ±5% {lab}"] = float((ape <= 0.05).mean())
                rows.append(row)
    return pd.DataFrame(rows)


seg_A = segment_table(test_data, test_a_pred[BEFORE], test_a_pred[AFTER])
seg_B = segment_table(model_data, test_b_pred[BEFORE], test_b_pred[AFTER])
for scope in SCOPES:
    show(seg_A[seg_A["Scope"].eq(scope)].drop(columns="Scope").round(4), f"Test A – {scope}: Before ({BEFORE}) versus After ({AFTER})", n=80)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 12 – Deferred Period and Benefit Period results: Guaranteed vs Reviewable, and RP vs NLP
# MAGIC
# MAGIC **Why / question:** the two splits you asked for, side by side. Light bars are the earlier-method model, solid bars the selected model; colours separate the two groups being compared.
# MAGIC **What to look for:** solid bars well below light bars; Guaranteed and Reviewable (top row) or RP and NLP (bottom row) at similar heights – a gap would mean a systematic difference between the groups.

# COMMAND ----------

fig, axes = plt.subplots(2, 2, figsize=(14, 8.5))
for r, (pair, colors) in enumerate([(("Guaranteed", "Reviewable"), (C_GUAR, C_REV)), (("RP", "NLP"), (C_RP, C_NLP))]):
    for c, cut in enumerate(["DefPeriod", "Benefit Period"]):
        ax = axes[r, c]
        segs = sorted(seg_A[(seg_A["Cut"].eq(cut))]["Segment"].unique(), key=lambda s: (len(str(s)), str(s)))
        x = np.arange(len(segs))
        for k, (scope, colr) in enumerate(zip(pair, colors)):
            d = seg_A[(seg_A["Scope"].eq(scope)) & (seg_A["Cut"].eq(cut))].set_index("Segment").reindex(segs)
            w = 0.19
            ax.bar(x + (2 * k - 1.5) * w, d["MAPE Before"] * 100, w, color=colr, alpha=0.35, label=f"{scope} – before")
            ax.bar(x + (2 * k - 0.5) * w, d["MAPE After"] * 100, w, color=colr, label=f"{scope} – after")
        ax.set_xticks(x)
        ax.set_xticklabels(segs)
        ax.set(title=f"{' vs '.join(pair)} by {cut}", ylabel="MAPE (%)")
        ax.legend(fontsize=7, ncol=2)
fig.suptitle("Chart 12 – MAPE by Deferred Period and Benefit Period, before and after, Test A", y=1.0)
fig.tight_layout()
save_chart(fig, "dp_bp_by_group")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 13 – Map of the selected model's error for every group and level
# MAGIC
# MAGIC **Why / question:** an overview of the whole of Section 5.2 for the selected model.
# MAGIC **What to look for:** a uniformly light map. Dark cells are the places to investigate; a dark row would mean one group (for example Reviewable) is systematically worse.

# COMMAND ----------

hm = seg_A[(seg_A["Cut"].ne("(all rows)")) & (seg_A["Rows"] >= 50)].copy()
hm["Level"] = hm["Cut"] + " = " + hm["Segment"].astype(str)
grid = hm.pivot(index="Scope", columns="Level", values="MAPE After").reindex(list(SCOPES))
fig, ax = plt.subplots(figsize=(16, 3.8))
im = ax.imshow(grid.to_numpy() * 100, aspect="auto", cmap="Blues", vmin=0)
ax.set_xticks(range(grid.shape[1]))
ax.set_xticklabels(grid.columns, rotation=75, ha="right", fontsize=7)
ax.set_yticks(range(grid.shape[0]))
ax.set_yticklabels(grid.index)
ax.grid(False)
fig.colorbar(im, ax=ax, label="MAPE (%)", fraction=0.02)
ax.set_title("Chart 13 – MAPE of the selected model by group and level, Test A (cells with < 50 rows left blank)")
save_chart(fig, "error_map")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5.3 Guaranteed versus Reviewable and RP versus NLP – the two retained analyses, with the new model
# MAGIC
# MAGIC **Why / question:** the earlier work found that Reviewable capital is below Guaranteed (by an amount that depends on deferred period and term remaining) and that NLP capital is close to RP capital for otherwise identical business. A proxy that has no deferred-period or benefit-period input should still reproduce these gaps. The table compares the **actual** ratios with the **predicted** ratios for every matched pair (Reviewable and Guaranteed of the same pricing run, model point and year; NLP and RP of the same benefit type, benefit period, contract type, model point and year). It uses the Test B predictions, where each pricing run is predicted by a model that has not seen it, so that every pair is available.
# MAGIC
# MAGIC **What to look for:** predicted ratios close to actual ratios in every deferred period, for both models; the *After* model should be much closer.

# COMMAND ----------

def pair_ratio(frame, p, col, num, den):
    key = [PRICING_RUN_COL, MP_COL, YEAR_COL] if col == "Contract_Type" else ["Benefit Type", "Benefit Period", "Contract_Type", MP_COL, YEAR_COL]
    t = frame[key + [col, "DefPeriod", TARGET_COL]].copy()
    t["P"] = p
    a = t[t[col].eq(num)].set_index(key)
    b = t[t[col].eq(den)].set_index(key)
    j = a.join(b, lsuffix="_n", rsuffix="_d", how="inner")
    j["Actual ratio"] = j[TARGET_COL + "_n"] / j[TARGET_COL + "_d"]
    j["Predicted ratio"] = j["P_n"] / j["P_d"]
    g = j.groupby("DefPeriod_n")
    return pd.concat([g.size().rename("Pairs"), g[["Actual ratio", "Predicted ratio"]].median()], axis=1)


ratio_rows = []
for lab, p in [("Before", test_b_pred[BEFORE]), ("After", test_b_pred[AFTER])]:
    for title, col, num, den in [("Reviewable ÷ Guaranteed", "Contract_Type", "Reviewable", "Guaranteed"), ("NLP ÷ RP", "Premium Segment", "NLP", "RP")]:
        for dp, row in pair_ratio(model_data, p, col, num, den).iterrows():
            ratio_rows.append({"Ratio": title, "Model": lab, "DefPeriod": dp, "Pairs": int(row["Pairs"]), "Median actual ratio": row["Actual ratio"],
                               "Median predicted ratio": row["Predicted ratio"]})
pair_ratios = pd.DataFrame(ratio_rows)
pair_ratios["Difference"] = pair_ratios["Median predicted ratio"] - pair_ratios["Median actual ratio"]
show(pair_ratios.round(4), "Median actual versus predicted ratios of matched pairs (all pairs, Test B predictions)")

# COMMAND ----------

# MAGIC **Interpretation.** Both models are asked to reproduce a gap they have no explicit input for (Contract_Type and Premium Segment enter only in the improvement ladder, and the earlier model has no rating factors at all). The earlier model has no rating factors, so it predicts a ratio of exactly 1.00 and misses the Reviewable discount (actual 0.87 in deferred period 1, 0.93 in 13, 0.94 in 52). The selected model reproduces it to within about one percentage point (0.857, 0.925, 0.942) and NLP/RP to within 0.6 points, so the drivers and rating factors carry these effects even though Deferred Period is not an input.

# COMMAND ----------

# MAGIC %md
# MAGIC # 6. Final model specification and Excel replication
# MAGIC
# MAGIC ## 6.1 Final model fitted on all data and its mathematical specification
# MAGIC
# MAGIC For a model-point-year with drivers `x₁…x₇` and rating factors:
# MAGIC
# MAGIC 1. `zᵢ = LN(1 + MAX(xᵢ, 0))`
# MAGIC 2. **Regression backbone (N4):** `η_E2 = β₀ + Σ βⱼ · termⱼ` (the same terms as model N4: linear, restricted cubic spline, pairwise products, rating-factor indicators and factor × driver slopes). One `SUMPRODUCT`.
# MAGIC 3. **Network input vector `u`:** the seven `zᵢ` standardised, `(zᵢ − μᵢ)/σᵢ`, followed by one indicator (1/0) per rating-factor level.
# MAGIC 4. **Each network `s`:** `h¹ = TANH(W¹ u + b¹)`, `h² = TANH(W² h¹ + b²)`, `o_s = w³ · h² + b³`. Each hidden unit is one `TANH(SUMPRODUCT(...) + bias)`.
# MAGIC 5. **Correction:** `c = mean over networks of o_s, then c × σ_target + μ_target`.
# MAGIC 6. **Prediction:** `Prediction = EXP(η_E2 + c) × S − 1`, with `S` the smearing factor.
# MAGIC
# MAGIC **Deterministic and reproducible.** Training uses fixed seeds. After training the weights are frozen, exported in full, and the workbook contains only arithmetic, `LN`, `EXP`, `TANH`, `SUMPRODUCT`, `IF`, ; nothing in Excel is random or iterative. The cell below re-implements the whole model *from the exported tables only* and checks that it reproduces the fitted predictions on all rows to better than 1e-9.

# COMMAND ----------

final_pred_all, DUAN_SMEARING_FACTOR, final_model = fit_and_predict(MODELS[SELECTED_MODEL_NAME]["make"], model_data, model_data)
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
    return np.exp(eta + corr) * smear - 1.0


spec_check = score_from_specification(model_data, excel_terms, knots_table, nn_inputs, nn_standardisation, nn_weights, base.intercept_,
                                      final_model.ym_, final_model.ys_, DUAN_SMEARING_FACTOR)
SPEC_MAX_REL_DIFF = float(np.max(np.abs(spec_check / final_pred_all - 1)))
if SPEC_MAX_REL_DIFF > 1e-9:
    raise AssertionError(f"Exported specification does not reproduce the model (max rel diff {SPEC_MAX_REL_DIFF:.2e}).")
print(f"Independent re-implementation from the exported tables reproduces all {len(model_data):,} predictions; max relative difference {SPEC_MAX_REL_DIFF:.2e}.")
show(excel_parameters, "Model parameters")
show(nn_inputs, "Network input vector", n=60)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6.2 Excel calculator workbook with live formulas
# MAGIC
# MAGIC `ERC_v4_Excel_Calculator.xlsx` contains one row per model-point-year for a stratified sample (every ERC scenario, years across all cohort windows). Each row holds its inputs, the drivers, the 176 E2 term columns, the network input vector, and for each network the first hidden layer, the second hidden layer and its output; each of these is a visible `TANH(SUMPRODUCT(...))` or `SUMPRODUCT`. Weights are in sheets `N<k>_L1`, `N<k>_L2`, `N<k>_Out` (a row per unit, inputs across, bias in the last column). `Python_Raw` and the check columns compare the Excel result with the notebook (differences about 1e-13). Copy the calculator rows down to score more model points.

# COMMAND ----------

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter


def build_excel_calculator(path, sample):
    _L = get_column_letter
    terms, knots = excel_terms, knots_table
    nets = final_model.nets_
    n_in = len(final_model.input_names_)
    wb = Workbook()
    ws_readme = wb.active
    ws_readme.title = "README"
    for i, line in enumerate([
        "Income Protection ERC proxy – Excel calculator (" + SELECTED_MODEL_NAME + "): regression backbone plus averaged tanh-network correction.",
        "Calculator: one row per model-point-year. Inputs, then z = LN(1+MAX(x,0)), then the E2 terms (coefficient in row 2), then the network inputs,",
        "then for each network its layer-1 units, layer-2 units and output. Eta = Intercept + SUMPRODUCT(coefficients, terms) + mean(network outputs) × scale + mean.",
        "Prediction = EXP(Eta) × smearing − 1. No calibration is applied in this version.",
        "Sheets Parameters, Standardisation, Knots, Coefficients, N<k>_L1 / L2 / Out hold the complete specification.",
        "Python_Prediction is the notebook's value; Check = relative difference (about 1e-13).",
        "Term, Year, Deferred Period and Benefit Period are not predictors; Year and Term are shown only to identify the row.",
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
    out_names = ["Correction", "Linear_Predictor", "Prediction", "Python_Prediction", "Check"]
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
        ws[f"{oc['Prediction']}{r_i}"] = f"=EXP({oc['Linear_Predictor']}{r_i})*Parameters!$B$3-1"
        ws[f"{oc['Python_Prediction']}{r_i}"] = float(row["Python_Prediction"])
        ws[f"{oc['Check']}{r_i}"] = f"=ABS({oc['Prediction']}{r_i}/{oc['Python_Prediction']}{r_i}-1)"
    ws.freeze_panes = "E4"
    for c in oc.values():
        ws[f"{c}3"].fill = PatternFill("solid", fgColor="FCE4D6")
    wb.save(path)


if (len(final_model.nets_[0]["weights"]) != 3 or tuple(final_model.hidden) != (32, 32)):
    raise RuntimeError("The Excel layout assumes two hidden layers of 32 units; adjust build_excel_calculator for other sizes.")
sample_years = [1, 5, 10, 11, 18, 25, 26, 33, 40]
model_data["Python_Prediction"] = final_pred_all
calc_sample = (model_data.loc[model_data[YEAR_COL].isin(sample_years)].sample(frac=1.0, random_state=RANDOM_STATE)
               .drop_duplicates([RUN_COL, YEAR_COL, TERM_COL]).sort_values([RUN_COL, YEAR_COL, TERM_COL]).reset_index(drop=True))
calc_path = out_path("ERC_v4_Excel_Calculator.xlsx")
build_excel_calculator(calc_path, calc_sample)
_publish(calc_path, "ERC_v4_Excel_Calculator.xlsx")
OUTPUT_FILES.append("ERC_v4_Excel_Calculator.xlsx")
print(f"Excel calculator written with {len(calc_sample)} model-point-years.")

# COMMAND ----------

# COMMAND ----------

# MAGIC %md
# MAGIC # 7. Outputs and executive summary
# MAGIC
# MAGIC All outputs go to the new folder printed below. Earlier output folders are untouched.

# COMMAND ----------

tables = {
    "01_results_both_tests": results, "02_selection_rule": pivot_m.reset_index(), "03_split_summary": split_summary,
    "04_segments_testA_before_vs_after": seg_A, "05_segments_testB_before_vs_after": seg_B, "06_pair_ratios": pair_ratios,
    "07_excel_parameters": excel_parameters, "08_excel_e2_terms": excel_terms, "09_excel_knots": knots_table,
    "10_excel_network_inputs": nn_inputs, "11_excel_standardisation": nn_standardisation,
}
for name, frame in tables.items():
    save_csv(frame, name)
save_csv(nn_weights, "12_excel_network_weights")
pred_out = model_data[[RUN_COL, PRICING_RUN_COL, MP_COL, YEAR_COL, "Contract_Type", "Premium Segment", "Benefit Type", "Benefit Period", "DefPeriod",
                       "Age", "OccClass", "Sex", "Smoker", TARGET_COL]].copy()
for name in MODELS:
    pred_out["TestB_" + name.split(" ")[0]] = test_b_pred[name]
pred_out["Final_model_fitted_all_data"] = final_pred_all
save_csv(pred_out, "projection_level_predictions")

summary_path = out_path("ERC_v4_Model_Summary.xlsx")
with pd.ExcelWriter(summary_path, engine="openpyxl") as xw:
    for name, frame in tables.items():
        frame.to_excel(xw, sheet_name=name[:31], index=False)
_publish(summary_path, "ERC_v4_Model_Summary.xlsx")
OUTPUT_FILES.append("ERC_v4_Model_Summary.xlsx")
model_file = out_path("erc_v4_selected_model.joblib")
joblib.dump({"model": final_model, "smearing": DUAN_SMEARING_FACTOR}, model_file)
_publish(model_file, model_file.name)
meta_path = out_path("erc_v4_model_metadata.json")
meta_path.write_text(json.dumps({
    "selected_model": SELECTED_MODEL_NAME, "best_earlier_model": BEFORE, "target": TARGET_COL, "drivers": LOG1P_FEATURES,
    "rating_factors": CATEGORICAL_FEATURES, "not_predictors_reporting_only": REPORT_ONLY, "weights_in_fit": "none (unweighted)",
    "test_a": "policy-level 75/25 split stratified by DefPeriod, seed 42", "test_b": "4 groups of pricing runs",
    "smearing_factor": DUAN_SMEARING_FACTOR, "parameters": int(final_model.n_parameters()), "spec_reimplementation_max_rel_diff": SPEC_MAX_REL_DIFF,
    "created_utc": datetime.now(timezone.utc).isoformat(), "versions": {"pandas": pd.__version__, "numpy": np.__version__, "scikit-learn": sklearn.__version__},
}, indent=2, default=str))
_publish(meta_path, meta_path.name)
OUTPUT_FILES += [model_file.name, meta_path.name]
print(f"{len(OUTPUT_FILES)} output files written to {OUTPUT_DIR}")

# COMMAND ----------

r = results.set_index(["Model", "Test"])
TA, TB = "A – unseen model points", "B – unseen pricing runs"


def pair_txt(metric, test, fmt=pct):
    return f"{fmt(r.loc[(BEFORE, test), metric])} → {fmt(r.loc[(AFTER, test), metric])}"


worse = seg_A[(seg_A["Cut"].ne("(all rows)")) & (seg_A["MAPE After"] >= seg_A["MAPE Before"])]
exec_summary = pd.DataFrame([
    ("Selected model", AFTER), ("Best earlier-method model (the 'before')", BEFORE),
    ("Not used as predictors", "Deferred Period, Benefit Period, Term, Year, Term Remaining, Weight, Count"), ("Fit", "unweighted; ln(1+VaR) target with smearing"),
    ("Test A  MAPE: before → after", pair_txt("MAPE", TA)), ("Test A  Median APE", pair_txt("Median APE", TA)), ("Test A  WAPE", pair_txt("WAPE", TA)),
    ("Test A  Within ±5%", pair_txt("Within ±5%", TA)), ("Test A  PV VaR MAPE", pair_txt("PV VaR MAPE", TA)),
    ("Test B  MAPE: before → after", pair_txt("MAPE", TB)), ("Test B  Median APE", pair_txt("Median APE", TB)), ("Test B  WAPE", pair_txt("WAPE", TB)),
    ("Test B  Within ±5%", pair_txt("Within ±5%", TB)), ("Test B  PV VaR MAPE", pair_txt("PV VaR MAPE", TB)),
    ("Segments (all scopes, Test A) where 'after' is not better than 'before'", f"{len(worse)} of {int((seg_A['Cut'].ne('(all rows)')).sum())}"),
    ("Excel specification reproduces Python (max rel. diff.)", f"{SPEC_MAX_REL_DIFF:.1e}"),
], columns=["Item", "Result"])
save_csv(exec_summary, "00_executive_summary")
show(exec_summary, "EXECUTIVE SUMMARY – figures from this run")
print("Outputs:", OUTPUT_DIR)
