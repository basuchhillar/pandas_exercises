# Databricks notebook source
# MAGIC %md
# MAGIC # Income Protection ERC proxy – model training (regression with at most 12 coefficients)
# MAGIC
# MAGIC **Purpose**
# MAGIC
# MAGIC - Build a proxy for the stochastic ERC capital (`var_stochastic`, "VaR") for each model point and projection year.
# MAGIC - Keep it to a regression formula with **at most 12 coefficients**, including the constant.
# MAGIC - The exploratory analysis is in the companion notebook.
# MAGIC
# MAGIC **Priorities**
# MAGIC
# MAGIC - The PV of VaR must be right. The year-by-year VaR also matters.
# MAGIC - Early durations carry most of the PV, so they come first (Section 2.2).
# MAGIC
# MAGIC **Models compared**
# MAGIC
# MAGIC 1. **Model 1 – numeric only:** the seven cashflow fields and their products.
# MAGIC 2. **Model 2 – numeric and categorical:** as Model 1, plus RP/NLP, NRA against non-NRA, term remaining, and their products with term remaining.
# MAGIC 3. **Benchmarks:** the earlier E3 formula, and the v6 model (formula plus decision trees, about 9,500 rules) for reference only.
# MAGIC
# MAGIC **Tests**
# MAGIC
# MAGIC - Unseen model points only: whole model points are held out in all 32 runs.
# MAGIC - Three measures: PV-weighted row error (headline), PV of VaR per path, and row error by duration band.
# MAGIC - Each extra coefficient must earn its place. Overfitting and unstable terms are checked (Section 5).
# MAGIC
# MAGIC **Model rules**
# MAGIC
# MAGIC - `Weight` and `Count` are not used. RP-only fields are dropped on load. Missing values are never set to zero.
# MAGIC - Deferred Period is not an input; it is used only to report results.
# MAGIC - `Term` and `Year` are not inputs.
# MAGIC - Premium segment, NRA against non-NRA and term remaining are tested as inputs here, as requested.
# MAGIC - Fixed and repeatable: least squares, fixed folds and seeds.
# MAGIC
# MAGIC **How to run**
# MAGIC
# MAGIC - Upload to the data-lake folder that holds the input files and run all. Needs `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `joblib`.
# MAGIC - Input folder: found from the notebook location, or set `INPUT_DIR_OVERRIDE` (Section 0).
# MAGIC - Outputs go to a new sub-folder (`OUTPUT_SUBFOLDER`). Run time on a 4-core node: a few minutes.
# MAGIC - No Excel calculator is built in this version.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 0. Configuration and helpers
# MAGIC
# MAGIC - Settings a reviewer may want to change are here: number of folds and repeats, coefficient limit, minimum gain per coefficient.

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
from matplotlib.colors import LinearSegmentedColormap

from sklearn.ensemble import GradientBoostingRegressor
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits
import sklearn
import joblib

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 60)
pd.set_option("display.float_format", lambda v: f"{v:,.4f}")

# ---- Locations --------------------------------------------------------------
INPUT_DIR_OVERRIDE = None          # e.g. "/Volumes/catalog/schema/erc/ERC Recalibration"
OUTPUT_SUBFOLDER = "outputs_v8_model_training"

RP_FILE = "ERC_Fit_Data_RP_Recalibrated.csv"
NLP_FILE = "ERC_Fit_Data_NLP_Recalibrated.csv"
MAPPING_FILE = "ERC_Run_Mapping.csv"

# ---- Identifiers and target ---------------------------------------------------
TARGET_COL = "var_stochastic"
RUN_COL = "ERC_Run"                # independent ERC scenario
PRICING_RUN_COL = "Run"            # shared by a Guaranteed/Reviewable pair: used only to keep pairs together
YEAR_COL = "Year"
MP_COL = "MP_ID"
TERM_COL = "Term"                  # never a predictor
RP_ONLY_FIELDS = ["Premium scalar", "commuted_claims", "pv_commuted_claims"]   # dropped if present; never used

# ---- Tests: unseen model points only ----------------------------------------
N_FOLDS = 5                        # each fold holds out about 14 of the 72 model points in all 32 runs
CV_SEEDS = [42, 43, 44, 45, 46]    # the 5-fold split is repeated with 5 seeds
RANDOM_STATE = 42

# ---- Regression models ----------------------------------------------------------
MAX_COEFFICIENTS = 12              # including the intercept
MIN_GAIN_PER_COEFFICIENT = 0.25    # percentage points of the headline measure an extra coefficient must earn

# ---- Reference only: the v6 final model (5-term formula + boosted trees) -------------
REF_PART1_TERMS, REF_TREE_DEPTH, REF_N_TREES, REF_LEARNING_RATE, REF_MIN_LEAF, REF_SEED = 5, 6, 200, 0.1, 20, 0

# ---- Chart palette -------------------------------------------------------------
# Each run attribute keeps the same colours in every chart, so a colour never means two things.
C_GUAR, C_REV = "#257de0", "#f47230"          # contract type: Guaranteed blue, Reviewable orange
C_RP, C_NLP = "#00b894", "#6a4ce2"            # premium segment: RP teal, NLP purple
C_ESC, C_LEV = "#c2185b", "#9a7b00"           # benefit type: Escalating crimson, Level olive
DP_COLOURS = {"1": "#1f1f1f", "13": "#6e6e6e", "52": "#b0b0b0"}   # deferred period: dark to light grey
BP_COLOURS = {"NRA": "#1f1f1f", "STIP1": "#e6a817", "STIP2": "#c46a00", "STIP5": "#7f3b08"}   # benefit period: NRA black, STIP light to dark brown
# Charts that compare models or test sets use black and grey with different line styles and markers.
C_INK, C_MID = "#1f1f1f", "#6e6e6e"
C_GREY = "#8c8c8c"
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


_STAGING = Path(tempfile.mkdtemp(prefix="erc_"))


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
if not is_uri(OUTPUT_DIR):
    Path(fuse_path(OUTPUT_DIR)).mkdir(parents=True, exist_ok=True)
if os.path.abspath(fuse_path(OUTPUT_DIR)) == os.path.abspath(fuse_path(INPUT_DIR)):
    raise ValueError("The output folder must be a separate sub-folder, not the input folder.")

print("Input folder :", INPUT_DIR)
print("Output folder:", OUTPUT_DIR, "(separate sub-folder; existing files are not touched)")


# COMMAND ----------

# MAGIC %md
# MAGIC # 1. Data
# MAGIC
# MAGIC - Load and check the data. The full data review is in the exploratory notebook.
# MAGIC - Any failed check stops the notebook.

# COMMAND ----------

# 1.1 Load inputs
paths = {k: join_path(INPUT_DIR, v) for k, v in {"rp": RP_FILE, "nlp": NLP_FILE, "mapping": MAPPING_FILE}.items()}
for key, p in paths.items():
    if not exists(p):
        raise FileNotFoundError(f"Missing input '{key}': {p}. Check INPUT_DIR (Section 0).")

rp = pd.read_csv(local_copy_for_read(paths["rp"]), low_memory=False)
nlp = pd.read_csv(local_copy_for_read(paths["nlp"]), low_memory=False)
run_mapping = pd.read_csv(local_copy_for_read(paths["mapping"]), low_memory=False)

dropped = sorted((set(rp.columns) | set(nlp.columns)) & set(RP_ONLY_FIELDS))
rp = rp.drop(columns=[c for c in RP_ONLY_FIELDS if c in rp.columns])
nlp = nlp.drop(columns=[c for c in RP_ONLY_FIELDS if c in nlp.columns])
rp["_Input_Dataset"] = "RP"
nlp["_Input_Dataset"] = "NLP"
data = pd.concat([rp, nlp], ignore_index=True, sort=False)

print(f"RP rows {len(rp):,} | NLP rows {len(nlp):,} | combined {len(data):,}")
print("RP-only fields dropped on load:", dropped if dropped else "none present")


# COMMAND ----------

# 1.2 Schema and mapping checks
required_cols = [
    "Run", "ERC_Run", "Contract_Type", "Benefit Period", "MP_ID", "Age", "Term", "Sex", "Smoker",
    "OccClass", "DefPeriod", "Premium Type", "Benefit Type", "Year", "Interest Rate",
    "PV Premiums", "PV Claims", "PV Commuted Claims",
    "Annual Sum at Risk Active Lives EOY", "Annual Sum at Risk Sick Lives EOY",
    "Movement: Active Sick", "Movement: Sick Recovery", TARGET_COL,
]
missing_cols = sorted(set(required_cols) - set(data.columns))
if missing_cols:
    raise ValueError(f"Fitting data is missing columns: {missing_cols}")

for frame in (data, run_mapping):
    for c in ("Run", "ERC_Run"):
        frame[c] = frame[c].astype(str).str.strip()
data[MP_COL] = data[MP_COL].astype(str).str.strip()
numeric_inputs = ["Age", "Term", "OccClass", "DefPeriod", "Year", "Interest Rate", "PV Premiums", "PV Claims", "PV Commuted Claims",
                  "Annual Sum at Risk Active Lives EOY", "Annual Sum at Risk Sick Lives EOY",
                  "Movement: Active Sick", "Movement: Sick Recovery", TARGET_COL]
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

if data.duplicated([RUN_COL, MP_COL, YEAR_COL]).any():
    raise ValueError("Duplicate ERC_Run / MP_ID / Year keys.")
if data[TARGET_COL].isna().any() or (data[TARGET_COL] < 0).any():
    raise ValueError("var_stochastic must be present and non-negative.")
data["Term Remaining"] = data["Term"] - data[YEAR_COL] + 1       # diagnostic only
if (data["Term Remaining"] < 1).any():
    raise ValueError("Rows beyond the policy term found.")

print("All schema, key and mapping checks passed.")
print(f"{data[RUN_COL].nunique()} ERC scenarios | {data[PRICING_RUN_COL].nunique()} pricing runs | "
      f"{data[MP_COL].nunique()} model points | years {int(data[YEAR_COL].min())}-{int(data[YEAR_COL].max())}")
show(mapping_validation, "Mapping validation (first 8 scenarios)", n=8)


# COMMAND ----------

# MAGIC %md
# MAGIC # 2. The modelled quantity and the inputs
# MAGIC
# MAGIC ## 2.1 Why `ln(1 + VaR)`
# MAGIC
# MAGIC - The models fit `ln(1 + VaR)`. Capital is `VaR = EXP(prediction) × S − 1`.
# MAGIC - `S` corrects the small downward bias from taking `EXP` of a fitted log: the average of `EXP(residual)` on the fitting rows.
# MAGIC
# MAGIC **Why not VaR itself**
# MAGIC
# MAGIC - VaR is very skewed (exploratory Chart 1). A fit on the capital scale is dominated by the largest values.
# MAGIC - VaR moves in proportion to its drivers: straight on the log scale, fanned on the capital scale (exploratory Charts 2, 8, 9).
# MAGIC - A formula on the capital scale can give negative capital. On the log scale it cannot.
# MAGIC
# MAGIC **Why `ln(1 + VaR)` rather than `ln(VaR)`**
# MAGIC
# MAGIC - Defined for every VaR ≥ 0. `ln(VaR)` fails at zero. The smallest VaR here is 1.29, but new data may contain zeros.
# MAGIC - Same transform as the inputs, which contain genuine zeros: one `LN(1 + …)` / `EXP(…) − 1` pattern throughout.
# MAGIC - Slightly less weight on tiny values (table below). Rows with VaR below 10 are 1.4% of rows.
# MAGIC - In v6 the two targets differed by at most 0.3 points of mean error for the final model.

# COMMAND ----------

_v = data[TARGET_COL]
transform_note = pd.DataFrame({
    "VaR": [1.5, 5, 10, 50, 200, 1000, 5000],
})
transform_note["Effect of a 1% change on ln(VaR)"] = 0.01
transform_note["Effect on ln(1+VaR)"] = 0.01 * transform_note["VaR"] / (1 + transform_note["VaR"])
transform_note["Ratio"] = transform_note["Effect on ln(1+VaR)"] / transform_note["Effect of a 1% change on ln(VaR)"]
show(transform_note.round(4), "Sensitivity of the two transforms to a 1% change in VaR")
print(f"Smallest VaR {_v.min():.2f} | median {_v.median():.0f} | largest {_v.max():,.0f} | rows with VaR < 10: {(_v < 10).sum():,} of {len(_v):,} ({(_v < 10).mean():.1%}) | zeros: {(_v == 0).sum()}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2.2 Inputs and the PV weight of each row
# MAGIC
# MAGIC **Numeric (both models):** seven cashflow fields, each `ln(1 + max(x, 0))`, and all products of two of them.
# MAGIC
# MAGIC | Input | Source field |
# MAGIC |---|---|
# MAGIC | `ln_PV_Commuted` | PV Commuted Claims |
# MAGIC | `ln_PV_Claims` | PV Claims |
# MAGIC | `ln_PV_Premiums` | PV Premiums |
# MAGIC | `ln_SAR_Active` | Annual Sum at Risk Active Lives EOY |
# MAGIC | `ln_SAR_Sick` | Annual Sum at Risk Sick Lives EOY |
# MAGIC | `ln_Active_Sick_Move` | Movement: Active Sick |
# MAGIC | `ln_Sick_Recovery` | Movement: Sick Recovery |
# MAGIC
# MAGIC **Categorical (Model 2 only)**
# MAGIC
# MAGIC | Input | Definition |
# MAGIC |---|---|
# MAGIC | `NLP` | 1 for NLP, 0 for RP |
# MAGIC | `NRA` | 1 for NRA benefit period, 0 for STIP1, STIP2, STIP5 |
# MAGIC | `ln_TR` | ln(Term Remaining); 0 in the final year |
# MAGIC | `NLP × ln_TR`, `NRA × ln_TR` | the categorical effect changing with time left |
# MAGIC
# MAGIC **PV weight of a row**
# MAGIC
# MAGIC - PV of VaR of a path = Σ discount_t × (0.5 VaR_t + 0.5 VaR_t+1), discounted with `Interest Rate`.
# MAGIC - So each row's VaR carries a weight 0.5 discount_t + 0.5 discount_t−1. Σ weight × VaR is exactly the PV.
# MAGIC - The headline measure uses this weight (Section 3).
# MAGIC
# MAGIC **Look for:** how much of the PV of VaR sits in the early years.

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
DURATION_BANDS = [(1, 5), (6, 10), (11, 25), (26, 40)]
DURATION_LABELS = [f"Years {a}-{b}" for a, b in DURATION_BANDS]

md_ = data.copy()
for out_col, src in LOG1P_FEATURES.items():
    md_[out_col] = np.log1p(pd.to_numeric(md_[src], errors="coerce").clip(lower=0))
md_["NLP"] = md_["Premium Segment"].astype(str).str.strip().eq("NLP").astype(float)          # 1 = NLP, 0 = RP
md_["NRA"] = md_["Benefit Period"].astype(str).str.strip().eq("NRA").astype(float)           # 1 = NRA, 0 = STIP1/2/5
md_["ln_TR"] = np.log(md_["Term Remaining"].astype(float))                                   # 0 in the final year
md_["Path_ID"] = md_[RUN_COL].astype(str) + "_" + md_[MP_COL].astype(str)
md_["Duration band"] = pd.cut(md_[YEAR_COL], [0, 5, 10, 25, 40], labels=DURATION_LABELS).astype(str)
md_ = md_.sort_values(["Path_ID", YEAR_COL]).reset_index(drop=True)

# Weight of each row in the PV of VaR of its scenario path.
# PV = sum over t of disc_t x (0.5 VaR_t + 0.5 VaR_t+1), so VaR_t carries 0.5 disc_t + 0.5 disc_t-1 (disc_0 = 0).
g_ = md_.groupby("Path_ID", sort=False)
md_["disc"] = g_["Interest Rate"].transform(lambda s: ((1 + s / 100) ** -1).cumprod())
md_["pv_weight"] = 0.5 * md_["disc"] + 0.5 * g_["disc"].shift(1).fillna(0)
md_["Y_LOG"] = np.log1p(md_[TARGET_COL])
model_data = md_
check_pv = (model_data["pv_weight"] * model_data[TARGET_COL]).sum()
mid = 0.5 * model_data[TARGET_COL] + 0.5 * g_[TARGET_COL].shift(-1).fillna(0)
assert abs(check_pv / (mid * model_data["disc"]).sum() - 1) < 1e-12
pv_share = (model_data.assign(pv=model_data["pv_weight"] * model_data[TARGET_COL])
            .groupby("Duration band")["pv"].sum().reindex(DURATION_LABELS) / check_pv)
show(pv_share.rename("Share of total PV of VaR").round(3).reset_index(), "Where the PV of VaR sits, by projection year")
print(f"{model_data[MP_COL].nunique()} model points, {model_data['Path_ID'].nunique():,} scenario paths, {len(model_data):,} rows")

# COMMAND ----------

# MAGIC %md
# MAGIC # 3. How the models are tested
# MAGIC
# MAGIC **Unseen model points**
# MAGIC
# MAGIC - The 72 model points are split into 5 groups (14 or 15 each), balanced by deferred period.
# MAGIC - Each group is predicted by a model fitted on the other four, **in all 32 runs at once**. So the model has never seen that model point in any run.
# MAGIC - The split is repeated with 5 seeds; results are averaged unless stated.
# MAGIC - Runs are not held out.
# MAGIC
# MAGIC **Three measures** (all on VaR itself, not its log)
# MAGIC
# MAGIC | Measure | Definition | Why |
# MAGIC |---|---|---|
# MAGIC | **1. PV-weighted row error (headline)** | Σ PV weight × \|predicted − actual\| ÷ Σ PV weight × actual | Year-by-year error, weighted by each row's share of the PV. Early years and large capital count most. Errors in different years cannot offset |
# MAGIC | **2. PV of VaR per path** | For each scenario path (model point × run): \|predicted PV ÷ actual PV − 1\|. Mean, share within ±2% and ±5%, worst | The pricing quantity |
# MAGIC | **3. Row error by duration band** | Mean % error and share within ±5% for years 1–5, 6–10, 11–25, 26–40 | Accuracy of each projection, early years first |
# MAGIC
# MAGIC **Example (measure 1):** two rows, PV weights 0.9 and 0.5, actual 100 and 100, predicted 110 and 80. Error = (0.9 × 10 + 0.5 × 20) ÷ (0.9 × 100 + 0.5 × 100) = 19 ÷ 140 = 13.6%.
# MAGIC
# MAGIC **Rules for adding a coefficient**
# MAGIC
# MAGIC - Terms are added one at a time (Section 4).
# MAGIC - A coefficient is kept only if it improves measure 1 on unseen model points by at least **0.25 percentage points** (average of the 5 repeats). Stop at the first that does not.
# MAGIC - Overfitting check: measure 1 on the fitting data against unseen model points. A widening gap means overfitting.
# MAGIC - Overcomplication check: a term whose coefficient does not keep its sign in at least 23 of the 25 refits is dropped (Section 5).

# COMMAND ----------

def measures(frame, pred):
    """The three test measures (plus overall row errors) for predictions `pred` on the rows of `frame`."""
    a = frame[TARGET_COL].to_numpy(float)
    p = np.asarray(pred, float)
    w = frame["pv_weight"].to_numpy(float)
    ape = np.abs(p - a) / a
    out = {"PV-weighted row error": np.sum(w * np.abs(p - a)) / np.sum(w * a)}
    pv = pd.DataFrame({"id": frame["Path_ID"].to_numpy(), "a": w * a, "p": w * p}).groupby("id")[["a", "p"]].sum()
    e = (pv["p"] / pv["a"] - 1).abs()
    out.update({"PV path: mean error": e.mean(), "PV path: within ±2%": (e <= 0.02).mean(),
                "PV path: within ±5%": (e <= 0.05).mean(), "PV path: worst": e.max()})
    band = frame["Duration band"].to_numpy()
    for lab in DURATION_LABELS:
        m = band == lab
        out[f"{lab}: MAPE"] = ape[m].mean() if m.any() else np.nan
        out[f"{lab}: within ±5%"] = (ape[m] <= 0.05).mean() if m.any() else np.nan
    out["All rows: MAPE"] = ape.mean()
    out["All rows: within ±5%"] = (ape <= 0.05).mean()
    return out


HEADLINE = "PV-weighted row error"
MAIN_COLS = [HEADLINE, "PV path: mean error", "PV path: within ±2%", "PV path: within ±5%", "PV path: worst"]
BAND_COLS = [f"{lab}: {m}" for lab in DURATION_LABELS for m in ("MAPE", "within ±5%")]


def fmt_pct(frame, cols):
    out = frame.copy()
    for c in cols:
        out[c] = out[c].map(lambda v: f"{100 * v:.1f}%")
    return out


# Unseen model points: each fold holds out whole model points in all 32 runs, balanced by deferred period
mp_table = model_data.groupby(MP_COL)["DefPeriod"].first().astype(str).reset_index()


def mp_folds(seed):
    rng = np.random.default_rng(seed)
    fold = {}
    for _, grp in mp_table.groupby("DefPeriod"):
        ids = grp[MP_COL].to_numpy()
        ids = ids[rng.permutation(len(ids))]
        for i, mp in enumerate(ids):
            fold[mp] = i % N_FOLDS
    return model_data[MP_COL].map(fold).to_numpy()


FOLDS = {s: mp_folds(s) for s in CV_SEEDS}
fold0 = mp_table[MP_COL].map(dict(zip(model_data[MP_COL], FOLDS[CV_SEEDS[0]]))).rename("Fold")
show(pd.crosstab(mp_table["DefPeriod"], fold0).reset_index(), "Model points per fold and deferred period (first repeat)")

# COMMAND ----------

# MAGIC %md
# MAGIC # 4. Building the models
# MAGIC
# MAGIC ## 4.1 Candidate terms
# MAGIC
# MAGIC - Model 1: the 7 numeric fields and all 28 products of pairs (squares included), 35 candidates.
# MAGIC - Model 2: the same 35 plus 5 categorical terms, 40 candidates.

# COMMAND ----------

# Candidate terms. Model 1 uses the numeric pool only; Model 2 may also use the categorical terms.
NUM_POOL = ([(v,) for v in NUMERIC_FEATURES] +
            [(a, b) for i, a in enumerate(NUMERIC_FEATURES) for b in NUMERIC_FEATURES[i:]])
CAT_POOL = [("NLP",), ("NRA",), ("ln_TR",), ("NLP", "ln_TR"), ("NRA", "ln_TR")]
POOLS = {"Model 1 – numeric only": NUM_POOL, "Model 2 – numeric + categorical × term remaining": NUM_POOL + CAT_POOL}
M1, M2 = list(POOLS)


def term_name(t):
    if len(t) == 1:
        return t[0]
    return f"{t[0]}²" if t[0] == t[1] else f"{t[0]} × {t[1]}"


def term_matrix(df, terms):
    cols = []
    for t in terms:
        v = df[t[0]].to_numpy(float)
        cols.append(v if len(t) == 1 else v * df[t[1]].to_numpy(float))
    return np.column_stack(cols)


def forward_select(X, y, k_max):
    """Forward stepwise: at each step add the candidate that most reduces the squared error on ln(1+VaR)."""
    Xr = X - X.mean(0)
    r = y - y.mean()
    selected = []
    for _ in range(k_max):
        norm = (Xr ** 2).sum(0)
        norm[norm < 1e-9] = np.inf
        gain = (Xr.T @ r) ** 2 / norm
        gain[selected] = -1
        j = int(np.argmax(gain))
        selected.append(j)
        q = Xr[:, j] / np.sqrt((Xr[:, j] ** 2).sum())
        r = r - q * (q @ r)
        Xr = Xr - np.outer(q, q @ Xr)
    return selected


class Regression:
    """Least squares on ln(1+VaR) with fixed terms; back to capital with EXP(.) x S - 1 (S = smearing factor)."""

    def __init__(self, terms):
        self.terms = list(terms)

    def fit(self, df):
        y = df["Y_LOG"].to_numpy(float)
        A = np.column_stack([np.ones(len(df)), term_matrix(df, self.terms)])
        self.beta_ = np.linalg.lstsq(A, y, rcond=None)[0]
        self.smear_ = float(np.mean(np.exp(y - A @ self.beta_)))
        return self

    def predict(self, df):
        A = np.column_stack([np.ones(len(df)), term_matrix(df, self.terms)])
        return np.exp(A @ self.beta_) * self.smear_ - 1.0

    def table(self):
        return pd.DataFrame({"Term": ["Intercept"] + [term_name(t) for t in self.terms], "Coefficient": self.beta_})

    def formula(self):
        t = self.table()
        return "ln(1+VaR) = " + f"{t.Coefficient[0]:.4f} " + " ".join(f"{b:+.4f}·{n}" for n, b in zip(t.Term[1:], t.Coefficient[1:]))


show(pd.DataFrame({"Model": [M1] * len(NUM_POOL) + [M2] * len(CAT_POOL),
                   "Candidate term": [term_name(t) for t in NUM_POOL + CAT_POOL]}).groupby("Model")["Candidate term"]
     .agg(["size", lambda s: ", ".join(list(s)[:9]) + (" …" if len(s) > 9 else "")]).reset_index()
     .rename(columns={"size": "Candidates", "<lambda_0>": "Examples"}), "Candidate terms")
print("Categorical terms tested in Model 2:", [term_name(t) for t in CAT_POOL])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4.2 Adding terms one at a time
# MAGIC
# MAGIC **Method**
# MAGIC
# MAGIC - Forward stepwise: at each step add the candidate that most reduces the squared error on `ln(1 + VaR)`. Refit all coefficients by least squares.
# MAGIC - Done inside each fitting set, so the term choice is itself tested on unseen model points.
# MAGIC - Up to 11 terms plus the constant (12 coefficients).
# MAGIC
# MAGIC **Look for**
# MAGIC
# MAGIC - The gain from each extra coefficient on unseen model points.
# MAGIC - The point where the gain drops below 0.25 points.
# MAGIC - The gap between fitting data and unseen model points.

# COMMAND ----------

K_MAX = MAX_COEFFICIENTS - 1          # terms, plus the intercept
KS = list(range(1, K_MAX + 1))


def stepwise_cv(pool, seed):
    """Unseen-model-point predictions for every number of terms k, with terms re-selected inside each fold.
    Also returns the training-set headline error (for the over-fitting check) and the terms chosen per fold."""
    folds = FOLDS[seed]
    pred = {k: np.full(len(model_data), np.nan) for k in KS}
    train_err = {k: [] for k in KS}
    chosen = []
    for f in range(N_FOLDS):
        tr, te = model_data[folds != f], model_data[folds == f]
        order = forward_select(term_matrix(tr, pool), tr["Y_LOG"].to_numpy(float), K_MAX)
        chosen.append([pool[j] for j in order])
        for k in KS:
            m = Regression([pool[j] for j in order[:k]]).fit(tr)
            pred[k][te.index] = m.predict(te)
            train_err[k].append(measures(tr, m.predict(tr))[HEADLINE])
    return pred, {k: float(np.mean(v)) for k, v in train_err.items()}, chosen


curve_rows, chosen_by_fold = [], {}
for name, pool in POOLS.items():
    for seed in CV_SEEDS:
        pred, tr_err, chosen = stepwise_cv(pool, seed)
        chosen_by_fold[(name, seed)] = chosen
        for k in KS:
            curve_rows.append({"Model": name, "Repeat": seed, "Coefficients": k + 1, "Training: " + HEADLINE: tr_err[k],
                               **measures(model_data, pred[k])})
    print("  stepwise done:", name, flush=True)
curve_all = pd.DataFrame(curve_rows)
curve = curve_all.groupby(["Model", "Coefficients"]).mean(numeric_only=True).drop(columns="Repeat").reset_index()
curve["Gain from this coefficient (points)"] = -100 * curve.groupby("Model")[HEADLINE].diff()
curve["Repeats where it helps"] = (curve_all.assign(d=curve_all.groupby(["Model", "Repeat"])[HEADLINE].diff())
                                   .groupby(["Model", "Coefficients"])["d"].apply(lambda d: int((d < 0).sum())).values)
curve["Training − test gap (points)"] = 100 * (curve[HEADLINE] - curve["Training: " + HEADLINE])
for name in POOLS:
    show(fmt_pct(curve[curve["Model"].eq(name)], [HEADLINE, "Training: " + HEADLINE, "PV path: mean error", "PV path: within ±5%",
                                                    "Years 1-5: MAPE", "Years 6-10: MAPE"])
         [["Coefficients", HEADLINE, "Gain from this coefficient (points)", "Repeats where it helps", "Training: " + HEADLINE,
           "Training − test gap (points)", "PV path: mean error", "PV path: within ±5%", "Years 1-5: MAPE", "Years 6-10: MAPE"]].round(2),
         f"{name}: unseen model points, average of {len(CV_SEEDS)} repeats of the 5-fold split")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 1 – Headline error against the number of coefficients
# MAGIC
# MAGIC **Look for:** where the solid line flattens; whether the dashed line (fitting data) pulls away from the solid line (overfitting). The dotted line marks the stopping point of the 0.25-point rule.

# COMMAND ----------

def choose_size(name):
    """Add coefficients in the order selected; stop at the first one that earns less than MIN_GAIN_PER_COEFFICIENT
    points of the headline measure on unseen model points (average of the repeats)."""
    c_ = curve[curve["Model"].eq(name)].set_index("Coefficients")
    size = int(c_.index.min())
    for k in c_.index[1:]:
        if c_.loc[k, "Gain from this coefficient (points)"] < MIN_GAIN_PER_COEFFICIENT:
            break
        size = int(k)
    return size


CHOSEN = {name: choose_size(name) for name in POOLS}
final_terms, final_models = {}, {}
for name, pool in POOLS.items():
    order = forward_select(term_matrix(model_data, pool), model_data["Y_LOG"].to_numpy(float), CHOSEN[name] - 1)
    final_terms[name] = [pool[j] for j in order]
    final_models[name] = Regression(final_terms[name]).fit(model_data)
    print(f"{name}: {CHOSEN[name]} coefficients")
    print("   " + final_models[name].formula())
    show(final_models[name].table().round(5), f"{name}: terms in the order selected, fitted on all data (smearing factor S = {final_models[name].smear_:.5f})")

# COMMAND ----------

fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), sharey=True)
for ax, name in zip(axes, POOLS):
    c_ = curve[curve["Model"].eq(name)]
    ax.plot(c_["Coefficients"], 100 * c_[HEADLINE], color=C_INK, marker="o", lw=2, label="Unseen model points")
    ax.plot(c_["Coefficients"], 100 * c_["Training: " + HEADLINE], color=C_GREY, ls="--", marker="s", ms=4, lw=1.5, label="Fitting data")
    ax.axvline(CHOSEN[name], color=C_MID, ls=":", lw=1.2, label=f"Stopping point: {CHOSEN[name]} coefficients")
    ax.set(xlabel="Number of coefficients (including intercept)", title=name)
    ax.set_xticks(c_["Coefficients"])
    ax.legend()
axes[0].set_ylabel("PV-weighted row error (%)")
fig.suptitle("Chart 1 – Headline error against the number of coefficients (average of 5 repeats)", y=1.02)
save_chart(fig, "error_by_coefficients")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation**
# MAGIC
# MAGIC **Model 1 – numeric only (average of 5 repeats)**
# MAGIC
# MAGIC - Headline error falls from 47.3% (2 coefficients) to 20.1% (6). Most of the gain comes from the first five terms.
# MAGIC - After 6, each coefficient gains 0.39 to 1.01 points up to 10 (17.0%).
# MAGIC - The 11th gains only 0.24 points, so the rule stops at **10 coefficients**. Even 12 reach only 16.3%.
# MAGIC
# MAGIC **Model 2 – numeric + categorical**
# MAGIC
# MAGIC - Same first five terms, so the same path to 6 coefficients (20.4%).
# MAGIC - Gains stay at 0.46 to 1.19 points per coefficient up to 12 (15.7%), so the rule stops at the **12-coefficient limit**.
# MAGIC - The added terms are `ln_Sick_Recovery` and `ln_TR` (term remaining). None of the RP/NLP or NRA terms is picked.
# MAGIC - One term (`ln_PV_Commuted × ln_PV_Claims`) then fails the stability check and is dropped (Section 5): **11 coefficients**.
# MAGIC
# MAGIC **Overfitting**
# MAGIC
# MAGIC - Fitting data and unseen model points stay close: the gap is at most 2.1 points (at 5 coefficients) and at most 0.7 points from 7 coefficients on.
# MAGIC - No sign of overfitting. With 57,600 rows and at most 12 coefficients this is expected.
# MAGIC - The limit is the number of coefficients, not overfitting: both curves are still falling at 12.

# COMMAND ----------

# MAGIC %md
# MAGIC # 5. Overfitting and overcomplication checks
# MAGIC
# MAGIC **Three checks on the chosen terms**
# MAGIC
# MAGIC 1. How often each term is picked in the first *k* steps across the 25 fitting sets.
# MAGIC 2. Coefficient stability: the same terms refitted on each of the 25 fitting sets. A term is dropped if its sign is not the same in at least 23 of 25.
# MAGIC 3. Overlap between terms (VIF): how far each term is explained by the others. High values mean the terms share information, so individual coefficients should not be read on their own.
# MAGIC
# MAGIC **Look for:** terms picked in most fitting sets, stable signs, and very high overlap.

# COMMAND ----------

# 1. Is each chosen term picked in the same place across the 25 fitting sets?
stab_rows = []
for name in POOLS:
    k = CHOSEN[name] - 1
    picks = [tuple(c[:k]) for s in CV_SEEDS for c in chosen_by_fold[(name, s)]]
    for t in final_terms[name]:
        stab_rows.append({"Model": name, "Term": term_name(t), "Chosen in (of 25 fitting sets)": sum(t in p for p in picks)})
    stab_rows.append({"Model": name, "Term": "(same term set as the final model)", "Chosen in (of 25 fitting sets)": sum(set(p) == set(final_terms[name]) for p in picks)})
show(pd.DataFrame(stab_rows), "How often each final term is selected within the chosen number of terms")

# 2. Do the coefficients hold their sign when the same terms are fitted on each fitting set?
#    A term whose sign is not the same in at least SIGN_STABLE_MIN of the 25 fits adds nothing reliable: it is dropped
#    and the model re-fitted (repeated until every term is stable).
SIGN_STABLE_MIN = 23
coef_rows, dropped_terms = [], {}
for name in POOLS:
    dropped_terms[name] = []
    while True:
        betas = np.array([Regression(final_terms[name]).fit(model_data[FOLDS[s] != f]).beta_ for s in CV_SEEDS for f in range(N_FOLDS)])
        full = Regression(final_terms[name]).fit(model_data).beta_
        same = (np.sign(betas[:, 1:]) == np.sign(full[1:])).sum(0)
        if same.min() >= SIGN_STABLE_MIN:
            break
        j = int(np.argmin(same))
        dropped_terms[name].append(term_name(final_terms[name][j]))
        final_terms[name] = final_terms[name][:j] + final_terms[name][j + 1:]
    final_models[name] = Regression(final_terms[name]).fit(model_data)
    for i, term in enumerate(["Intercept"] + [term_name(t) for t in final_terms[name]]):
        coef_rows.append({"Model": name, "Term": term, "All data": full[i], "Min over 25 fits": betas[:, i].min(),
                          "Max over 25 fits": betas[:, i].max(), "Same sign in (of 25)": int((np.sign(betas[:, i]) == np.sign(full[i])).sum())})
    print(f"{name}: dropped as unstable: {dropped_terms[name] or 'none'} -> {len(final_terms[name]) + 1} coefficients")
    print("   " + final_models[name].formula())
show(pd.DataFrame(coef_rows).round(4), "Coefficient stability: the final terms re-fitted on each of the 25 fitting sets")

# 3. Overlap between terms (variance inflation factor): high values mean terms explain each other
vif_rows = []
for name in POOLS:
    X = term_matrix(model_data, final_terms[name])
    for i, t in enumerate(final_terms[name]):
        others = np.column_stack([np.ones(len(X)), np.delete(X, i, axis=1)])
        resid = X[:, i] - others @ np.linalg.lstsq(others, X[:, i], rcond=None)[0]
        r2 = 1 - resid.var() / X[:, i].var()
        vif_rows.append({"Model": name, "Term": term_name(t), "VIF": 1 / max(1 - r2, 1e-12)})
show(pd.DataFrame(vif_rows).round(1), "Overlap between the final terms (VIF)")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation**
# MAGIC
# MAGIC **Term choice**
# MAGIC
# MAGIC - The first terms are stable: `ln_PV_Commuted × ln_PV_Claims`, `ln_Sick_Recovery²` and `ln_PV_Claims` are picked in all 25 fitting sets, `ln_PV_Commuted` in 22 to 24, `ln_SAR_Sick²` in 23 to 24.
# MAGIC - The others are interchangeable: `ln_SAR_Sick × ln_Sick_Recovery` and the later products are picked in 10 to 17 of 25 sets (`ln_TR` in 22). The exact term set is repeated in only 3 (Model 1) and 2 (Model 2) of 25 sets.
# MAGIC - Hypothesis: the products of log fields carry much the same information, so different combinations give almost the same fit.
# MAGIC
# MAGIC **Coefficient stability**
# MAGIC
# MAGIC - Model 1: every coefficient keeps its sign in all 25 refits. The range is narrow (for example `ln_PV_Claims` 0.657 to 0.719).
# MAGIC - Model 2: `ln_PV_Commuted × ln_PV_Claims` was close to zero and changed sign in 10 of 25 refits. It added nothing reliable and is dropped, giving 11 coefficients.
# MAGIC - After that, every Model 2 coefficient keeps its sign in at least 23 of 25 refits. `ln_SAR_Sick × ln_Sick_Recovery` is the weakest (23 of 25).
# MAGIC
# MAGIC **Overlap**
# MAGIC
# MAGIC - VIFs are high: up to 708 (Model 1) and 420 (Model 2). Only `ln_TR` (9.6) and `ln_PV_Commuted` (17.7 to 33.8) are low.
# MAGIC - The predictions are stable, but no single coefficient has a meaning of its own. Read each formula as a whole.
# MAGIC - This is the cost of building curvature from products of logs. It is a reason not to go beyond 12 coefficients.

# COMMAND ----------

# MAGIC %md
# MAGIC # 6. Do the categorical terms add value?
# MAGIC
# MAGIC **Question:** stepwise selection did not pick RP/NLP or NRA. Do they help when added directly?
# MAGIC
# MAGIC - Each block is added to Model 1's 10 terms (no re-selection), and measured on unseen model points.
# MAGIC - Blocks that take the model over 12 coefficients are shown for information.
# MAGIC
# MAGIC **Look for:** a gain of at least 0.25 points per coefficient on the headline measure.

# COMMAND ----------

# Direct test of the categorical terms: add each block to Model 1's chosen terms (no re-selection)
BLOCKS = {"RP/NLP": [("NLP",)], "RP/NLP × term remaining": [("NLP",), ("NLP", "ln_TR")],
          "NRA vs non-NRA": [("NRA",)], "NRA vs non-NRA × term remaining": [("NRA",), ("NRA", "ln_TR")],
          "Term remaining": [("ln_TR",)],
          "NRA + term remaining + NRA × term remaining": [("NRA",), ("ln_TR",), ("NRA", "ln_TR")],
          "NLP + term remaining + NLP × term remaining": [("NLP",), ("ln_TR",), ("NLP", "ln_TR")]}


def cv_fixed(terms):
    """Average measures over the repeats, terms fixed, for unseen model points."""
    res = []
    for s in CV_SEEDS:
        pred = np.full(len(model_data), np.nan)
        for f in range(N_FOLDS):
            tr, te = model_data[FOLDS[s] != f], model_data[FOLDS[s] == f]
            pred[te.index] = Regression(terms).fit(tr).predict(te)
        res.append(measures(model_data, pred))
    return pd.DataFrame(res).mean().to_dict()


base_terms = final_terms[M1]
base = cv_fixed(base_terms)
cat_rows = [{"Added to Model 1": "(nothing)", "Coefficients": len(base_terms) + 1, **base}]
for lab, blk in BLOCKS.items():
    cat_rows.append({"Added to Model 1": lab + (" (over the limit)" if len(base_terms) + 1 + len(blk) > MAX_COEFFICIENTS else ""), "Coefficients": len(base_terms) + 1 + len(blk), **cv_fixed(base_terms + blk)})
cat_test = pd.DataFrame(cat_rows)
cat_test["Gain (points)"] = 100 * (base[HEADLINE] - cat_test[HEADLINE])
cat_test["Gain per coefficient (points)"] = cat_test["Gain (points)"] / (cat_test["Coefficients"] - (len(base_terms) + 1)).replace(0, np.nan)
show(fmt_pct(cat_test, MAIN_COLS[:2] + ["PV path: within ±5%", "Years 1-5: MAPE", "Years 6-10: MAPE"])
     [["Added to Model 1", "Coefficients", HEADLINE, "Gain (points)", "Gain per coefficient (points)", "PV path: mean error",
       "PV path: within ±5%", "Years 1-5: MAPE", "Years 6-10: MAPE"]].round(2),
     "Categorical terms added to Model 1 (unseen model points, average of 5 repeats)")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation**
# MAGIC
# MAGIC - **RP/NLP: no value.** Gain 0.00 points; with its term remaining product, 0.03 points for 2 coefficients. This agrees with the exploratory notebook: RP and NLP capital have the same shape.
# MAGIC - **NRA against non-NRA: worth one coefficient.** Gain 0.38 points (above the 0.25 bar). PV path error 10.0% → 9.7%, years 1–5 error 14.6% → 14.4%.
# MAGIC   - Its product with term remaining adds nothing more (0.36 points for 2 coefficients).
# MAGIC - **Term remaining alone:** 0.17 points, below the bar when added to Model 1.
# MAGIC - NRA + term remaining + their product (13 coefficients, over the limit): 0.45 points for 3 coefficients.
# MAGIC - Why stepwise did not pick NRA: the selection fits `ln(1 + VaR)` with every row counting equally, while the headline measure weights rows by PV. Hypothesis: NRA helps mainly on the large early-year rows that dominate the PV.

# COMMAND ----------

# MAGIC %md
# MAGIC # 7. Results
# MAGIC
# MAGIC ## 7.1 Overall, on unseen model points
# MAGIC
# MAGIC - First repeat of the 5-fold split, so all models use the same folds.
# MAGIC - The v6 formula plus trees is shown for reference only. It has about 9,500 rules, far beyond the 12-coefficient limit.

# COMMAND ----------

from sklearn.ensemble import GradientBoostingRegressor

E3_TERMS = [("ln_PV_Commuted",), ("ln_PV_Claims",), ("ln_Active_Sick_Move",), ("ln_Sick_Recovery",), ("ln_SAR_Sick", "ln_Sick_Recovery")]
FACTOR_CODING = {"Contract_Type": ("Guaranteed", "Reviewable"), "Premium Segment": ("NLP", "RP"), "Benefit Type": ("Escalating", "Level"),
                 "Sex": ("F", "M"), "Smoker": ("N", "S"), "Age": None, "OccClass": None}
for c_, cod in FACTOR_CODING.items():
    model_data[f"code_{c_}"] = (pd.to_numeric(model_data[c_]).astype(float) if cod is None
                                else model_data[c_].astype(str).str.strip().eq(cod[1]).astype(float))
TREE_INPUTS = NUMERIC_FEATURES + [f"code_{c_}" for c_ in FACTOR_CODING]


class ReferenceTrees:
    """v6 final model, for reference only: 5-term stepwise formula + boosted trees on what it misses."""

    def fit(self, df):
        y = df["Y_LOG"].to_numpy(float)
        order = forward_select(term_matrix(df, NUM_POOL), y, REF_PART1_TERMS)
        self.p1 = Regression([NUM_POOL[j] for j in order]).fit(df)
        base_ = np.column_stack([np.ones(len(df)), term_matrix(df, self.p1.terms)]) @ self.p1.beta_
        self.gb = GradientBoostingRegressor(n_estimators=REF_N_TREES, learning_rate=REF_LEARNING_RATE, max_depth=REF_TREE_DEPTH,
                                            min_samples_leaf=REF_MIN_LEAF, subsample=1.0, init="zero", random_state=REF_SEED)
        self.gb.fit(df[TREE_INPUTS].to_numpy(float), y - base_)
        self.smear_ = float(np.mean(np.exp(y - base_ - self.gb.predict(df[TREE_INPUTS].to_numpy(float)))))
        return self

    def predict(self, df):
        base_ = np.column_stack([np.ones(len(df)), term_matrix(df, self.p1.terms)]) @ self.p1.beta_
        return np.exp(base_ + self.gb.predict(df[TREE_INPUTS].to_numpy(float))) * self.smear_ - 1.0


def cv_predict(make, seed):
    folds = FOLDS[seed]

    def one(f):
        with threadpool_limits(limits=1):
            tr, te = model_data[folds != f], model_data[folds == f]
            return te.index, make().fit(tr).predict(te)

    pred = np.full(len(model_data), np.nan)
    for idx, p in Parallel(n_jobs=N_FOLDS)(delayed(one)(f) for f in range(N_FOLDS)):
        pred[idx] = p
    return pred


SEED0 = CV_SEEDS[0]
NAME1, NAME2 = f"{M1} ({len(final_terms[M1]) + 1} coefficients)", f"{M2} ({len(final_terms[M2]) + 1} coefficients)"
MODELS = {"E3 – earlier work (6 coefficients)": lambda: Regression(E3_TERMS),
          NAME1: lambda: Regression(final_terms[M1]),
          NAME2: lambda: Regression(final_terms[M2]),
          "Reference: v6 formula + trees (about 9,500 rules)": ReferenceTrees}
cv_pred = {n: cv_predict(mk, SEED0) for n, mk in MODELS.items()}
results = pd.DataFrame([{"Model": n, **measures(model_data, p)} for n, p in cv_pred.items()])
show(fmt_pct(results, MAIN_COLS[:4] + ["All rows: MAPE", "All rows: within ±5%"])[["Model"] + MAIN_COLS[:4] + ["PV path: worst", "All rows: MAPE", "All rows: within ±5%"]].round(3),
     "Results on unseen model points (first repeat of the 5-fold split): headline and PV of VaR per path")
show(fmt_pct(results, BAND_COLS)[["Model"] + BAND_COLS], "Results by duration band: mean % error and share within ±5%")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation**
# MAGIC
# MAGIC | | E3 | Model 1 | Model 2 | Reference (trees) |
# MAGIC |---|---|---|---|---|
# MAGIC | Coefficients | 6 | 10 | 11 | about 9,500 rules |
# MAGIC | 1. PV-weighted row error | 18.3% | 17.2% | **15.2%** | 6.8% |
# MAGIC | 2. PV path: mean error | 12.8% | 10.0% | **8.9%** | 3.4% |
# MAGIC | 2. PV path: within ±5% | 23.0% | 34.5% | **38.8%** | 77.0% |
# MAGIC | 3. Years 1–5: mean error | 18.4% | 14.5% | **12.8%** | 5.7% |
# MAGIC | 3. Years 6–10: mean error | 18.6% | 11.7% | **11.0%** | 4.5% |
# MAGIC
# MAGIC - Model 2 is the best regression on every measure. It beats Model 1 by 2.0 points on the headline for one extra coefficient.
# MAGIC - Both beat E3, most on the PV per path and the early years.
# MAGIC - **But a 12-coefficient regression is a long way from the reference:** headline 15.2% against 6.8%; 38.8% of paths within ±5% against 77.0%; years 1–5 error 12.8% against 5.7%.
# MAGIC - Worst path PV error: 52.1% (Model 2), 55.3% (Model 1), 25.6% (reference).

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7.2 By projection year and by path
# MAGIC
# MAGIC ### Chart 2 – Mean % error by projection year
# MAGIC
# MAGIC **Look for:** a low line in the early years, which carry most of the PV; spikes in final years (10, 25, 40).
# MAGIC
# MAGIC ### Chart 3 – PV of VaR per scenario path
# MAGIC
# MAGIC **Look for:** left, how quickly each line reaches 100% (share of paths within a given PV error); right, points on the diagonal.

# COMMAND ----------

STYLES = dict(zip(MODELS, [(C_GREY, ":", "^"), (C_MID, "--", "s"), (C_INK, "-", "o"), ("#b0b0b0", "-.", "d")]))
fig, ax = plt.subplots(figsize=(11, 4.6))
year_tab = {}
for n, p in cv_pred.items():
    ape = np.abs(p - model_data[TARGET_COL]) / model_data[TARGET_COL]
    by = ape.groupby(model_data[YEAR_COL]).mean()
    year_tab[n.split(" (")[0]] = by
    colr, ls, mk = STYLES[n]
    ax.plot(by.index, 100 * by.values, color=colr, ls=ls, marker=mk, ms=3, lw=1.8, label=n)
ax.set(xlabel="Projection year", ylabel="Mean % error", title="Chart 2 – Mean % error by projection year, unseen model points")
ax.legend(fontsize=8)
save_chart(fig, "error_by_year")
show(fmt_pct(pd.DataFrame(year_tab).loc[[1, 2, 3, 5, 6, 10, 11, 25, 26, 40]].reset_index(), list(year_tab)), "Mean % error in selected projection years")

fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
for n, p in cv_pred.items():
    w = model_data["pv_weight"]
    pv = pd.DataFrame({"a": w * model_data[TARGET_COL], "p": w * p, "id": model_data["Path_ID"]}).groupby("id")[["a", "p"]].sum()
    e = np.sort(100 * (pv["p"] / pv["a"] - 1).abs().to_numpy())
    colr, ls, mk = STYLES[n]
    axes[0].plot(e, 100 * np.arange(1, len(e) + 1) / len(e), color=colr, ls=ls, lw=2, label=n)
axes[0].axvline(2, color=C_GREY, lw=0.8)
axes[0].axvline(5, color=C_GREY, lw=0.8)
axes[0].set(xlim=(0, 20), xlabel="Absolute % error in PV of VaR of the path", ylabel="Share of scenario paths (%)",
            title="Share of paths within a given PV error")
axes[0].legend(fontsize=8, loc="lower right")
best = NAME2 if results.set_index("Model").loc[NAME2, HEADLINE] <= results.set_index("Model").loc[NAME1, HEADLINE] else NAME1
w = model_data["pv_weight"]
pv = pd.DataFrame({"a": w * model_data[TARGET_COL], "p": w * cv_pred[best], "id": model_data["Path_ID"]}).groupby("id")[["a", "p"]].sum()
axes[1].scatter(pv["a"], pv["p"], s=6, alpha=0.4, color=C_MID, label="Scenario path")
lim = [pv.min().min(), pv.max().max()]
axes[1].plot(lim, lim, color=C_INK, ls="--", lw=1.2, label="Predicted = actual")
axes[1].set(xscale="log", yscale="log", xlabel="Actual PV of VaR", ylabel="Predicted PV of VaR", title=f"PV per path: {best.split(' (')[0]}")
axes[1].legend(loc="upper left")
fig.suptitle("Chart 3 – PV of VaR per scenario path, unseen model points", y=1.02)
save_chart(fig, "pv_per_path")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation**
# MAGIC
# MAGIC - **Year 1 is the weakest early year for the regressions:** Model 2 15.6%, Model 1 19.7%, falling to about 10% by year 6. The reference model is 7.0% in year 1.
# MAGIC   - This matters: years 1–5 hold 36.8% of the PV.
# MAGIC   - Hypothesis: in year 1 some fields carry little information (for deferred 52, Sick Recovery is zero in year 1), so the formula has less to work with.
# MAGIC - All models spike in the final year of each term (years 10, 25 and 40), where capital is small. Model 2 reaches 31.8% in year 40, but years 26–40 hold only 4.4% of the PV.
# MAGIC - Chart 3 (left): at ±5% Model 2 covers 38.8% of paths and the reference 77.0%.
# MAGIC - Chart 3 (right): Model 2's path PVs lie along the diagonal with a wider spread for the largest paths.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7.3 Headline error by segment
# MAGIC
# MAGIC **Look for:** segments where a model is much worse than its overall figure, and whether Model 2 beats Model 1 everywhere.

# COMMAND ----------

seg_rows = []
for cut in ["DefPeriod", "Benefit Period", "Premium Segment", "Contract_Type", "Benefit Type", "Term"]:
    for lev, idx in model_data.groupby(model_data[cut].astype(str)).groups.items():
        sub_ = model_data.loc[idx]
        row = {"Cut": cut, "Level": lev}
        for n, p in cv_pred.items():
            row[n.split(" (")[0]] = measures(sub_, p[idx])[HEADLINE]
        seg_rows.append(row)
seg = pd.DataFrame(seg_rows)
show(fmt_pct(seg, [c for c in seg.columns if c not in ("Cut", "Level")]), "PV-weighted row error by segment, unseen model points")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation**
# MAGIC
# MAGIC - Model 2 beats Model 1 in every segment shown.
# MAGIC - **Deferred 1 is the weak spot:** 16.7% (Model 2) against 7.8% (DP 13) and 6.8% (DP 52). It holds most of the capital, so it drives the headline.
# MAGIC - **Reviewable** is harder than Guaranteed: 17.7% against 13.2% (Model 2). Neither model has a contract type input.
# MAGIC - Benefit period: NRA and STIP5 15.9%, STIP1 14.9%, STIP2 13.2% (Model 2).
# MAGIC - RP and NLP are the same (15.1% and 15.3%), as expected.
# MAGIC - The reference model is 3.1% to 9.1% in every segment.

# COMMAND ----------

# MAGIC %md
# MAGIC # 8. Conclusions
# MAGIC
# MAGIC **Test results**
# MAGIC
# MAGIC - Best regression within 12 coefficients: **Model 2 (11 coefficients)**. Headline 15.2%, PV path error 8.9%, 38.8% of paths within ±5%, years 1–5 error 12.8%.
# MAGIC - The added value over Model 1 comes from `ln_Sick_Recovery` and term remaining, not from RP/NLP or NRA.
# MAGIC - RP/NLP adds nothing. NRA against non-NRA is worth one coefficient (0.38 points) when added directly. The term remaining products add nothing.
# MAGIC
# MAGIC **Overfitting and complexity**
# MAGIC
# MAGIC - No overfitting: fitting and unseen errors stay within 0.7 points from 7 coefficients on.
# MAGIC - But the terms overlap heavily and the later ones are interchangeable. More products of logs would add little that can be explained.
# MAGIC - The 12-coefficient limit, not overfitting, is what limits accuracy. Both curves are still falling at 12.
# MAGIC
# MAGIC **Points for decision**
# MAGIC
# MAGIC 1. **Accuracy against simplicity.** At 12 coefficients the PV per path is within ±5% for under 40% of paths, against 77% for the reference trees model. Is that accuracy acceptable for pricing?
# MAGIC 2. **NRA flag.** Worth one coefficient on the headline measure. Hypothesis: a fit that gives each row its PV weight would pick it. To be tested.
# MAGIC 3. **Term remaining** enters Model 2 directly. It was earlier limited to the Reviewable discount. Confirm it is acceptable as a general input.
# MAGIC 4. **Year 1** is the weakest early year. A fit weighted by PV would put more weight on it. To be tested.

# COMMAND ----------

# MAGIC %md
# MAGIC # 9. Outputs
# MAGIC
# MAGIC - Tables and charts are saved in the output sub-folder printed in Section 0. Nothing existing is overwritten.
# MAGIC - Includes the predictions for unseen model points for every model.

# COMMAND ----------

for name, frame in {"01_stepwise_curve": curve, "02_stepwise_curve_by_repeat": curve_all, "03_categorical_test": cat_test,
                    "04_results": results, "05_segments": seg,
                    "06_final_terms": pd.concat([final_models[n].table().assign(Model=n) for n in POOLS]),
                    "07_coefficient_stability": pd.DataFrame(coef_rows), "08_term_selection_stability": pd.DataFrame(stab_rows),
                    "09_vif": pd.DataFrame(vif_rows)}.items():
    save_csv(frame, name)
pred_out = model_data[[RUN_COL, PRICING_RUN_COL, MP_COL, YEAR_COL, "Contract_Type", "Premium Segment", "Benefit Type", "Benefit Period",
                       "DefPeriod", "Age", "OccClass", "Sex", "Smoker", TARGET_COL]].copy()
for n, p in cv_pred.items():
    pred_out["CV_" + n.split(" (")[0].split(" –")[0]] = p
save_csv(pred_out, "projection_level_predictions_unseen_model_points")
print("Outputs:", OUTPUT_DIR)
