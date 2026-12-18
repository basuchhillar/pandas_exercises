# Databricks notebook source
# MAGIC %md
# MAGIC # Income Protection ERC proxy – model fitting
# MAGIC
# MAGIC **Purpose**
# MAGIC
# MAGIC - Fit a proxy for the stochastic ERC capital (`var_stochastic`, "VaR") for each model point and projection year.
# MAGIC - A single regression formula, accurate for the PV of VaR and for the VaR in each projection year, early years first.
# MAGIC - The exploratory analysis is in the companion notebook.
# MAGIC
# MAGIC **Structure**
# MAGIC
# MAGIC 1. **Step 1 – the pre-recalibration model on the updated data** (Section 4).
# MAGIC 2. **Step 2 – stepwise selection** from numeric fields, categorical flags and their products (Section 5).
# MAGIC 3. **Step 3 – selecting the model:** accuracy against the number of coefficients, stability checks, value of each input (Section 6).
# MAGIC 4. **Step 4 – the selected model in detail:** actual against modelled VaR by projection year for each rating factor, and the PV of VaR (Section 7).
# MAGIC 5. **Step 5 – checks on the final model:** cross-validation for overfitting, and a single model against models split by Reviewable/Guaranteed, NLP/RP and both (Section 8).
# MAGIC
# MAGIC **Pre-recalibration model**
# MAGIC
# MAGIC - `ln(VaR) = a + b·ln(PV Commuted Claims) + c·ln(PV Claims)`: 3 coefficients.
# MAGIC - Its coefficients were fitted on an earlier dataset, which has since changed. Here the same form is refitted on the current data and tested in the same way as the new models.
# MAGIC
# MAGIC **Tests**
# MAGIC
# MAGIC - Unseen model points only: whole model points are held out in all 32 runs.
# MAGIC - Three measures: PV-weighted row error (headline), PV of VaR per path, and row error by duration band.
# MAGIC
# MAGIC **Model rules**
# MAGIC
# MAGIC - `Weight` and `Count` are not used. RP-only fields are dropped on load. Missing values are never set to zero.
# MAGIC - Deferred Period is not an input; it is used only to report results.
# MAGIC - `Term` and `Year` are not inputs.
# MAGIC - Inputs: the seven cashflow fields, term remaining and four product flags (RP/NLP, NRA against non-NRA, Guaranteed/Reviewable, Escalating/Level).
# MAGIC - Entry age, sex, smoker status and occupation class are not inputs. They are used only to report results (Step 4).
# MAGIC - Each product flag × term remaining is always included in Model 2.
# MAGIC - Fixed and repeatable: least squares, fixed folds and seeds.
# MAGIC
# MAGIC **How to run**
# MAGIC
# MAGIC - Upload to the data-lake folder that holds the input files and run all. Needs `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `joblib`.
# MAGIC - Input folder: found from the notebook location, or set `INPUT_DIR_OVERRIDE` (Section 0).
# MAGIC - Outputs go to a new sub-folder (`OUTPUT_SUBFOLDER`). Run time on a 4-core node: about 8 to 12 minutes.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 0. Configuration and helpers
# MAGIC
# MAGIC - Settings a reviewer may want to change are here: number of folds and repeats, search limit on coefficients, minimum gain per coefficient, sign-stability bar.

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
OUTPUT_SUBFOLDER = "outputs_v13_model_fitting"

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
MAX_COEFFICIENTS = 40              # search limit, including the intercept (not a target)
MIN_GAIN_PER_COEFFICIENT = 0.25    # percentage points of the headline measure an extra coefficient must earn
SIGN_STABLE_MIN = 23               # a term must keep its sign in at least this many of the 25 refits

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
# MAGIC **Product flags and term remaining (Model 2 only)**
# MAGIC
# MAGIC | Input | Definition |
# MAGIC |---|---|
# MAGIC | `NLP` | 1 for NLP, 0 for RP |
# MAGIC | `NRA` | 1 for NRA benefit period, 0 for STIP1, STIP2, STIP5 |
# MAGIC | `REV` | 1 for Reviewable, 0 for Guaranteed |
# MAGIC | `LEVEL` | 1 for Level, 0 for Escalating |
# MAGIC | `ln_TR` | ln(Term Remaining); 0 in the final year |
# MAGIC
# MAGIC - **Always included in Model 2:** `NLP × ln_TR`, `NRA × ln_TR`, `REV × ln_TR`, `LEVEL × ln_TR`. Each lets the run-off of capital with term remaining differ by product.
# MAGIC - Model 2 may also use: each flag and `ln_TR` alone, `ln_TR²`, flag × flag, flag or `ln_TR` × any cashflow field, and flag × `ln_TR` × any cashflow field.
# MAGIC - Not inputs: deferred period, policy term, projection year, entry age, sex, smoker status, occupation class.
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
# Product flags (base level = 0). Deferred period, entry age, sex, smoker status and occupation are not inputs.
md_["REV"] = md_["Contract_Type"].astype(str).str.strip().eq("Reviewable").astype(float)         # 1 = Reviewable, 0 = Guaranteed
md_["LEVEL"] = md_["Benefit Type"].astype(str).str.strip().eq("Level").astype(float)            # 1 = Level, 0 = Escalating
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
# MAGIC - Terms are added one at a time (Section 5). In Model 2 the four product flag × term remaining terms are in from the start.
# MAGIC - A coefficient must improve measure 1 on unseen model points by at least **0.25 percentage points** (average of the 5 repeats). Stop when two in a row fall short (one alone can be noise), and keep the size before them.
# MAGIC - Overfitting check: measure 1 on the fitting data against unseen model points. A widening gap means overfitting.
# MAGIC - Overcomplication checks (Section 6.1): a term is dropped if its sign is not the same in at least 23 of 25 refits, or if removing it costs less than 0.05 points on unseen model points. The four always-included terms are kept and their value reported (Section 6.2).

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
# MAGIC # 4. Step 1 – Pre-recalibration model with the updated data
# MAGIC
# MAGIC **Model**
# MAGIC
# MAGIC - `ln(VaR) = a + b·ln(PV Commuted Claims) + c·ln(PV Claims)`.
# MAGIC - Fitted without the rows where PV Commuted Claims = 0. Applied with `max(PV Commuted Claims, 1)`. VaR = `EXP(prediction)`.
# MAGIC - Its coefficients were fitted on an earlier dataset, which has since changed. Here the same form is refitted on the current data: on all data for the formula, and on the unseen-model-point folds for the test.
# MAGIC
# MAGIC **Look for**
# MAGIC
# MAGIC - How far the refitted coefficients move between fitting sets.
# MAGIC - The three test measures: the baseline for Steps 2 and 3.
# MAGIC - Chart 1: actual against modelled VaR by projection year, overall and by deferred period.

# COMMAND ----------

class PreRecalibration:
    """Pre-recalibration model: ln(VaR) = a + b ln(PV Commuted Claims) + c ln(PV Claims).
    Fitted without the rows where PV Commuted Claims = 0; applied with max(PV Commuted Claims, 1); VaR = EXP(prediction)."""
    FIELDS = ["PV Commuted Claims", "PV Claims"]

    def _x(self, df):
        return np.column_stack([np.ones(len(df))] + [np.log(pd.to_numeric(df[f]).clip(lower=1).to_numpy(float)) for f in self.FIELDS])

    def fit(self, df):
        d = df[pd.to_numeric(df["PV Commuted Claims"]) > 0]
        self.beta_ = np.linalg.lstsq(self._x(d), np.log(d[TARGET_COL].to_numpy(float)), rcond=None)[0]
        return self

    def predict(self, df):
        return np.exp(self._x(df) @ self.beta_)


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



PRE_NAME = "Pre-recalibration model (3 coefficients)"
pre = PreRecalibration().fit(model_data)
n_used = int((pd.to_numeric(model_data["PV Commuted Claims"]) > 0).sum())
print(f"Refitted on the current data ({n_used:,} of {len(model_data):,} rows; rows with PV Commuted Claims = 0 left out):")
print(f"   ln(VaR) = {pre.beta_[0]:.4f} {pre.beta_[1]:+.4f}·ln(max(PV Commuted Claims, 1)) {pre.beta_[2]:+.4f}·ln(PV Claims)")

pre_runs = {s_: cv_predict(lambda: PreRecalibration(), s_) for s_ in CV_SEEDS}
pre_cv = pre_runs[CV_SEEDS[0]]
pre_betas = np.array([PreRecalibration().fit(model_data[FOLDS[s_] != f]).beta_ for s_ in CV_SEEDS for f in range(N_FOLDS)])
show(pd.DataFrame({"Term": ["Intercept", "ln(max(PV Commuted Claims, 1))", "ln(PV Claims)"], "All data": pre.beta_,
                   "Min over 25 fits": pre_betas.min(0), "Max over 25 fits": pre_betas.max(0)}).round(4),
     "Pre-recalibration model: coefficients on the current data")
pre_avg = pd.DataFrame([measures(model_data, p) for p in pre_runs.values()]).mean()
pre_tab = pd.DataFrame([{"Basis": "Unseen model points, first repeat", **measures(model_data, pre_cv)},
                        {"Basis": "Unseen model points, average of 5 repeats", **pre_avg.to_dict()}])
show(fmt_pct(pre_tab, MAIN_COLS[:4] + [c for c in BAND_COLS if c.endswith("MAPE")])[["Basis"] + MAIN_COLS[:4] + [c for c in BAND_COLS if c.endswith("MAPE")]],
     "Pre-recalibration model on the current data: test measures")

# Actual against modelled total VaR by projection year (sum over all scenario paths in the cut)
AVM_STYLE = {"Actual": (C_INK, "-", 2.2)}
SHORT = {}


def fig_legend(fig, ax, ncol=3):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=ncol, bbox_to_anchor=(0.5, -0.65 / fig.get_size_inches()[1]), fontsize=9)


def avm_panel(ax, mask, preds, title):
    yr = model_data.loc[mask, YEAR_COL]
    ax.plot(*_yr_sum(model_data.loc[mask, TARGET_COL], yr), color=C_INK, ls="-", lw=2.2, label="Actual")
    for n, p in preds.items():
        colr, ls, lw = AVM_STYLE[n]
        ax.plot(*_yr_sum(pd.Series(p[mask.to_numpy()], index=yr.index), yr), color=colr, ls=ls, lw=lw, label=SHORT.get(n, n))
    ax.set(title=title, xlabel="Projection year")


def _yr_sum(v, yr):
    t = v.groupby(yr).sum() / 1e3
    return t.index, t.values


AVM_STYLE[PRE_NAME] = ("#e6550d", ":", 2.0)
fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))
avm_panel(axes[0], model_data[YEAR_COL].notna(), {PRE_NAME: pre_cv}, "All business")
for ax, dp in zip(axes[1:], ["1", "13", "52"]):
    avm_panel(ax, model_data["DefPeriod"].astype(str).eq(dp), {PRE_NAME: pre_cv}, f"Deferred period {dp}")
axes[0].set_ylabel("Total VaR over all paths (thousands)")
fig_legend(fig, axes[0])
fig.suptitle("Chart 1 – Pre-recalibration model on the current data: actual against modelled VaR by projection year, unseen model points", y=1.03)
save_chart(fig, "pre_recalibration_actual_vs_modelled")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation**
# MAGIC
# MAGIC - Refitted on the current data (56,832 of 57,600 rows):
# MAGIC   - `ln(VaR) = −2.0804 + 0.5797·ln(max(PV Commuted Claims, 1)) + 0.4620·ln(PV Claims)`.
# MAGIC - The coefficients are stable: 0.5720 to 0.5862 and 0.4534 to 0.4703 over the 25 fitting sets.
# MAGIC - **Accuracy on unseen model points:** headline 25.2% (25.3% over 5 repeats), PV path error 18.7%, 18.0% of paths within ±5%, years 1–5 error 20.2%.
# MAGIC - **Chart 1:** the total over all business looks close, but only because errors offset.
# MAGIC   - Deferred 1 is understated and deferred 13 and 52 are overstated. PV of VaR: 94.2%, 119.7% and 126.2% of actual (Section 7.2).
# MAGIC   - Hypothesis: two cashflow fields cannot separate the deferred periods. The level shift by deferred period seen in exploratory Chart 9 is missing.
# MAGIC - **Conclusion:** refitting the existing form on the updated data is not enough. Steps 2 and 3 look for a better formula.

# COMMAND ----------

# MAGIC %md
# MAGIC # 5. Step 2 – Stepwise selection
# MAGIC
# MAGIC ## 5.1 Candidate terms
# MAGIC
# MAGIC - **Model 1 – numeric only:** the 7 cashflow fields and all 28 products of pairs (squares included), 35 candidates.
# MAGIC - **Model 2 – numeric, categorical and products:** 114 candidates (table below).
# MAGIC   - Always included: `NLP × ln_TR`, `NRA × ln_TR`, `REV × ln_TR`, `LEVEL × ln_TR`.
# MAGIC   - Selected from: the same 35 numeric terms; each flag and `ln_TR` alone; `ln_TR²`; flag × flag; flag or `ln_TR` × each cashflow field; flag × `ln_TR` × each cashflow field.

# COMMAND ----------

# Candidate terms. Model 1 uses the numeric pool only; Model 2 adds product flags, term remaining and products.
# Model 2 always includes each product flag x term remaining (FORCED); stepwise selection adds terms on top.
INDICATORS = ["NLP", "NRA", "REV", "LEVEL"]
NUM_POOL = ([(v,) for v in NUMERIC_FEATURES] +
            [(a, b) for i, a in enumerate(NUMERIC_FEATURES) for b in NUMERIC_FEATURES[i:]])
FORCED_M2 = [(c, "ln_TR") for c in INDICATORS]
CAT_POOL = ([(c,) for c in INDICATORS] + [("ln_TR",), ("ln_TR", "ln_TR")] +
            [(a, b) for i, a in enumerate(INDICATORS) for b in INDICATORS[i + 1:]] +
            [(c, v) for c in INDICATORS + ["ln_TR"] for v in NUMERIC_FEATURES] +
            [(c, "ln_TR", v) for c in INDICATORS for v in NUMERIC_FEATURES])          # three-way: flag x term remaining x field
POOLS = {"Model 1 – numeric only": NUM_POOL, "Model 2 – numeric, categorical and products": FORCED_M2 + NUM_POOL + CAT_POOL}
M1, M2 = list(POOLS)
FORCED = {M1: [], M2: FORCED_M2}


def term_name(t):
    if len(t) == 1:
        return t[0]
    if len(t) == 2 and t[0] == t[1]:
        return f"{t[0]}²"
    return " × ".join(t)


def term_matrix(df, terms):
    cols = []
    for t in terms:
        v = df[t[0]].to_numpy(float)
        for x in t[1:]:
            v = v * df[x].to_numpy(float)
        cols.append(v)
    return np.column_stack(cols)


def forward_select(X, y, k_max, n_forced=0):
    """Forward stepwise: at each step add the candidate that most reduces the squared error on ln(1+VaR).
    The first n_forced columns are always included, before any other term."""
    Xr = X - X.mean(0)
    r = y - y.mean()
    selected = []
    for step in range(k_max):
        if step < n_forced:
            j = step
        else:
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


def term_group(t):
    if len(t) == 3:
        return "product flag × term remaining × numeric field"
    if all(x in NUMERIC_FEATURES for x in t):
        return "numeric field or product of two"
    if len(t) == 1:
        return "product flag or term remaining"
    if all(x in INDICATORS for x in t):
        return "product flag × product flag"
    if "ln_TR" in t and any(x in INDICATORS for x in t):
        return "product flag × term remaining (always included in Model 2)"
    if "ln_TR" in t and t[0] == t[1]:
        return "term remaining squared"
    return "product flag or term remaining × numeric field"


cand = pd.DataFrame({"Candidate": [term_name(t) for t in POOLS[M2]], "Group": [term_group(t) for t in POOLS[M2]]})
show(cand.groupby("Group")["Candidate"].agg(["size", lambda s: ", ".join(list(s)[:4]) + (" …" if len(s) > 4 else "")]).reset_index()
     .rename(columns={"size": "Candidates", "<lambda_0>": "Examples"}), f"Candidate terms: Model 1 {len(NUM_POOL)}, Model 2 {len(POOLS[M2])} (of which {len(FORCED_M2)} always included)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5.2 Adding terms one at a time
# MAGIC
# MAGIC **Method**
# MAGIC
# MAGIC - Forward stepwise: at each step add the candidate that most reduces the squared error on `ln(1 + VaR)`. Refit all coefficients by least squares.
# MAGIC - Model 2 starts from its four always-included terms (5 coefficients with the intercept); stepwise adds terms on top.
# MAGIC - Done inside each fitting set, so the term choice is itself tested on unseen model points.
# MAGIC - Searched up to 40 coefficients, to see where the curve flattens. 40 is a search limit, not a target.
# MAGIC
# MAGIC **Look for**
# MAGIC
# MAGIC - The gain from each extra coefficient on unseen model points.
# MAGIC - The point where two coefficients in a row gain less than 0.25 points.
# MAGIC - The gap between fitting data and unseen model points.

# COMMAND ----------

K_MAX = MAX_COEFFICIENTS - 1          # terms, plus the intercept


def stepwise_cv(pool, seed, n_forced=0):
    """Unseen-model-point predictions for every number of terms k, with terms re-selected inside each fold.
    Also returns the training-set headline error (for the over-fitting check) and the terms chosen per fold."""
    folds = FOLDS[seed]
    KS = list(range(max(1, n_forced), min(K_MAX, len(pool)) + 1))
    pred = {k: np.full(len(model_data), np.nan) for k in KS}
    train_err = {k: [] for k in KS}
    chosen = []
    for f in range(N_FOLDS):
        tr, te = model_data[folds != f], model_data[folds == f]
        order = forward_select(term_matrix(tr, pool), tr["Y_LOG"].to_numpy(float), KS[-1], n_forced)
        chosen.append([pool[j] for j in order])
        for k in KS:
            m = Regression([pool[j] for j in order[:k]]).fit(tr)
            pred[k][te.index] = m.predict(te)
            train_err[k].append(measures(tr, m.predict(tr))[HEADLINE])
    return pred, {k: float(np.mean(v)) for k, v in train_err.items()}, chosen


curve_rows, chosen_by_fold = [], {}
for name, pool in POOLS.items():
    for seed in CV_SEEDS:
        pred, tr_err, chosen = stepwise_cv(pool, seed, len(FORCED[name]))
        chosen_by_fold[(name, seed)] = chosen
        for k in pred:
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
    show(fmt_pct(curve[curve["Model"].eq(name) & curve["Coefficients"].le(MAX_COEFFICIENTS)], [HEADLINE, "Training: " + HEADLINE, "PV path: mean error", "PV path: within ±5%",
                                                    "Years 1-5: MAPE", "Years 6-10: MAPE"])
         [["Coefficients", HEADLINE, "Gain from this coefficient (points)", "Repeats where it helps", "Training: " + HEADLINE,
           "Training − test gap (points)", "PV path: mean error", "PV path: within ±5%", "Years 1-5: MAPE", "Years 6-10: MAPE"]].round(2),
         f"{name}: unseen model points, average of {len(CV_SEEDS)} repeats of the 5-fold split")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 2 – Headline error against the number of coefficients
# MAGIC
# MAGIC **Look for:** where the solid line flattens; whether the dashed line (fitting data) pulls away from the solid line (overfitting). The dotted line marks the stopping point of the 0.25-point rule, before the checks in Section 6.1.

# COMMAND ----------

def choose_size(name):
    """Add coefficients in the order selected. Stop when two coefficients in a row each earn less than
    MIN_GAIN_PER_COEFFICIENT points of the headline measure (average of the repeats); keep the size before them."""
    c_ = curve[curve["Model"].eq(name)].set_index("Coefficients")["Gain from this coefficient (points)"]
    ks = list(c_.index)
    size = ks[0]
    for i, k in enumerate(ks[1:], start=1):
        nxt = c_.get(ks[i + 1], 0.0) if i + 1 < len(ks) else 0.0
        if c_[k] < MIN_GAIN_PER_COEFFICIENT and nxt < MIN_GAIN_PER_COEFFICIENT:
            break
        size = k
    return int(size)


CHOSEN = {name: choose_size(name) for name in POOLS}
final_terms, final_models = {}, {}
for name, pool in POOLS.items():
    order = forward_select(term_matrix(model_data, pool), model_data["Y_LOG"].to_numpy(float), CHOSEN[name] - 1, len(FORCED[name]))
    final_terms[name] = [pool[j] for j in order]
    final_models[name] = Regression(final_terms[name]).fit(model_data)
    print(f"{name}: {CHOSEN[name]} coefficients")
    print("   " + final_models[name].formula())
    show(final_models[name].table().round(5), f"{name}: terms in the order selected, fitted on all data (smearing factor S = {final_models[name].smear_:.5f})")

# COMMAND ----------

fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), sharey=True)
for ax, name in zip(axes, POOLS):
    c_ = curve[curve["Model"].eq(name)]
    ax.plot(c_["Coefficients"], 100 * c_[HEADLINE], color=C_INK, marker="o", lw=2, label="Unseen model points")
    ax.plot(c_["Coefficients"], 100 * c_["Training: " + HEADLINE], color=C_GREY, ls="--", marker="s", ms=4, lw=1.5, label="Fitting data")
    ax.axvline(CHOSEN[name], color=C_MID, ls=":", lw=1.2, label=f"Stopping point: {CHOSEN[name]} coefficients")
    ax.set(xlabel="Number of coefficients (including intercept)", title=name)
    ax.set_xticks(range(2, int(c_["Coefficients"].max()) + 1, 2))
    ax.legend()
axes[0].set_ylabel("PV-weighted row error (%)")
axes[0].set_ylim(0, 50)       # Model 2 with only its 4 always-included terms is above 100% and falls off the scale
fig.suptitle("Chart 2 – Headline error against the number of coefficients (average of 5 repeats)", y=1.02)
save_chart(fig, "error_by_coefficients")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation**
# MAGIC
# MAGIC **Model 1 – numeric only (average of 5 repeats)**
# MAGIC
# MAGIC - Headline error falls from 47.3% (2 coefficients) to 20.1% (6), then to 17.0% (10) and 14.7% (15).
# MAGIC - The 16th and 17th each gain 0.24 points, so the rule stops at **15 coefficients**.
# MAGIC - It is flat at about 14.0% from 20 coefficients on: the numeric fields alone cannot go much further.
# MAGIC
# MAGIC **Model 2 – numeric, categorical and products**
# MAGIC
# MAGIC - The four always-included terms alone (5 coefficients) give 105.3%: they set the shape by product, not the level. This point is off the scale of Chart 2.
# MAGIC - Then 42.1% at 6 coefficients, 18.4% at 10, 15.8% at 12, 13.1% at 17, **11.7% at 21**.
# MAGIC - The 22nd and 23rd gain 0.22 and 0.11 points, so the rule stops at **21 coefficients**.
# MAGIC - It keeps falling slowly beyond that, to 9.3% at 40, at under 0.25 points per coefficient.
# MAGIC
# MAGIC **Overfitting**
# MAGIC
# MAGIC - Fitting data and unseen model points stay close. The largest gap is 1.81 points (Model 1, 5 coefficients) and 1.12 points (Model 2, 6 coefficients).
# MAGIC - From 13 coefficients the Model 1 gap is at most 0.26 points; from 10 coefficients the Model 2 gap is at most 0.47 points.
# MAGIC - No sign of overfitting: the gap does not widen as terms are added.
# MAGIC - The 0.25-point rule, not overfitting, sets the size.

# COMMAND ----------

# MAGIC %md
# MAGIC # 6. Step 3 – Selecting the model
# MAGIC
# MAGIC **Criteria**
# MAGIC
# MAGIC - Accuracy on unseen model points: the three measures, early years first.
# MAGIC - Not overcomplicated: each coefficient must earn at least 0.25 points on the headline; terms with unstable signs or no value are dropped.
# MAGIC - No overfitting: errors on fitting data and on unseen model points stay close.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6.1 Overfitting and overcomplication checks
# MAGIC
# MAGIC **Checks on the chosen terms**
# MAGIC
# MAGIC 1. How often each term is picked within the chosen size across the 25 fitting sets.
# MAGIC 2. **Sign check:** the same terms refitted on each of the 25 fitting sets. If a term's sign is not the same in at least 23 of 25, the least stable term is dropped and the check repeated. Always-included terms are not dropped.
# MAGIC 3. **Backward check:** each term is removed in turn, with the others fixed, and the headline on unseen model points re-measured (average of 5 repeats). If the cheapest term costs less than 0.05 points, it is dropped and the check repeated. Always-included terms are not dropped.
# MAGIC 4. Overlap between terms (VIF): how far each term is explained by the others. High values mean the terms share information, so individual coefficients should not be read on their own.
# MAGIC
# MAGIC **Look for:** terms picked in most fitting sets, stable signs, terms that add nothing, and very high overlap.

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

def cv_fixed(terms):
    """Average measures over the 5 repeats for unseen model points, with the terms fixed."""
    res = []
    for s_ in CV_SEEDS:
        pred = np.full(len(model_data), np.nan)
        for f in range(N_FOLDS):
            tr, te = model_data[FOLDS[s_] != f], model_data[FOLDS[s_] == f]
            pred[te.index] = Regression(terms).fit(tr).predict(te)
        res.append(measures(model_data, pred))
    return pd.DataFrame(res).mean().to_dict()


# 2. Sign check: each term must keep its sign in at least SIGN_STABLE_MIN of the 25 refits; the least stable is dropped
#    and the model re-fitted, until every term passes.
# 3. Backward check: each term must be worth at least MIN_KEEP_POINTS on unseen model points (loss when it is removed);
#    the least useful is dropped and the check repeated.
MIN_KEEP_POINTS = 0.05
dropped_terms = {}
for name in POOLS:
    dropped_terms[name] = []
    while True:
        betas = np.array([Regression(final_terms[name]).fit(model_data[FOLDS[s_] != f]).beta_ for s_ in CV_SEEDS for f in range(N_FOLDS)])
        full_b = Regression(final_terms[name]).fit(model_data).beta_
        same = (np.sign(betas[:, 1:]) == np.sign(full_b[1:])).sum(0).astype(float)
        same[[t in FORCED[name] for t in final_terms[name]]] = np.inf        # always-included terms are kept
        if same.min() >= SIGN_STABLE_MIN:
            break
        j = int(np.argmin(same))
        dropped_terms[name].append((term_name(final_terms[name][j]), f"sign stable in {int(same[j])} of 25"))
        final_terms[name] = final_terms[name][:j] + final_terms[name][j + 1:]
    while len(final_terms[name]) > 1:
        base_err = cv_fixed(final_terms[name])[HEADLINE]
        losses = [np.inf if final_terms[name][j] in FORCED[name] else
                  100 * (cv_fixed(final_terms[name][:j] + final_terms[name][j + 1:])[HEADLINE] - base_err) for j in range(len(final_terms[name]))]
        j = int(np.argmin(losses))
        if losses[j] >= MIN_KEEP_POINTS:
            break
        dropped_terms[name].append((term_name(final_terms[name][j]), f"worth {losses[j]:+.2f} points"))
        final_terms[name] = final_terms[name][:j] + final_terms[name][j + 1:]
    final_models[name] = Regression(final_terms[name]).fit(model_data)
    print(f"{name}: dropped {dropped_terms[name] or 'none'} -> {len(final_terms[name]) + 1} coefficients")
    print("   " + final_models[name].formula())

coef_rows = []
for name in POOLS:
    betas = np.array([Regression(final_terms[name]).fit(model_data[FOLDS[s_] != f]).beta_ for s_ in CV_SEEDS for f in range(N_FOLDS)])
    full_b = final_models[name].beta_
    for i, term in enumerate(["Intercept"] + [term_name(t) for t in final_terms[name]]):
        coef_rows.append({"Model": name, "Term": term + (" (always included)" if i and final_terms[name][i - 1] in FORCED[name] else ""), "All data": full_b[i], "Min over 25 fits": betas[:, i].min(),
                          "Max over 25 fits": betas[:, i].max(), "Same sign in (of 25)": int((np.sign(betas[:, i]) == np.sign(full_b[i])).sum())})
show(pd.DataFrame(coef_rows).round(4), "Final terms: coefficients on all data and over the 25 fitting sets")

# 3. Overlap between terms (variance inflation factor): high values mean terms explain each other
vif_rows = []
for name in POOLS:
    X = term_matrix(model_data, final_terms[name])
    for i, t in enumerate(final_terms[name]):
        others = np.column_stack([np.ones(len(X)), np.delete(X, i, axis=1)])
        resid = X[:, i] - others @ np.linalg.lstsq(others, X[:, i], rcond=None)[0]
        r2 = 1 - resid.var() / X[:, i].var()
        vif_rows.append({"Model": name, "Term": term_name(t), "VIF": 1 / max(1 - r2, 1e-12)})
vif_df = pd.DataFrame(vif_rows)
show(vif_df.groupby("Model")["VIF"].agg(Terms="size", Median="median", Max="max",
                                        Above_100=lambda v: int((v > 100).sum())).round(1).reset_index(), "Overlap between the final terms (VIF): summary")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation**
# MAGIC
# MAGIC **Term choice**
# MAGIC
# MAGIC - The first terms are stable: `ln_PV_Commuted × ln_PV_Claims`, `ln_Sick_Recovery²` and `ln_PV_Claims` are picked in all 25 fitting sets in both models.
# MAGIC - Later terms are interchangeable. The exact term set is repeated in 4 (Model 1) and 8 (Model 2) of 25 sets.
# MAGIC - Least often picked in Model 2: `ln_TR × ln_PV_Commuted` (12 of 25), `REV × ln_TR × ln_PV_Premiums` and `ln_PV_Commuted × ln_SAR_Sick` (13 each).
# MAGIC - Hypothesis: products of log fields carry much the same information, so different combinations give almost the same fit.
# MAGIC
# MAGIC **Terms dropped**
# MAGIC
# MAGIC - Model 1, 15 → **10 coefficients**. Five terms add nothing once the others are present: `ln_SAR_Sick²`, `ln_SAR_Sick × ln_Active_Sick_Move`, `ln_PV_Commuted × ln_Active_Sick_Move`, `ln_SAR_Active`, `ln_PV_Commuted` (each worth between −0.34 and +0.01 points).
# MAGIC   - Removing `ln_SAR_Sick²` improves the headline by 0.34 points: stepwise order does not guarantee every term still helps at the end.
# MAGIC - Model 2, 21 → **17 coefficients**.
# MAGIC   - Sign check: `ln_Sick_Recovery²` (same sign in 20 of 25) and `ln_PV_Claims²` (19 of 25).
# MAGIC   - Backward check: `ln_PV_Commuted × ln_PV_Claims` (−0.11 points) and `ln_PV_Commuted` (−0.03 points).
# MAGIC - After the checks, every coefficient in both models keeps its sign in all 25 refits, including the four always-included terms.
# MAGIC - `NLP × ln_TR` is very small: −0.0016 (range −0.0018 to −0.0013 over 25 fits).
# MAGIC
# MAGIC **Overlap**
# MAGIC
# MAGIC - Model 1: VIF median 131.7, max 527.0 (8 of 9 terms above 100). Model 2: median 53.9, max 390.8 (6 of 16 above 100).
# MAGIC - Model 2 overlaps less than Model 1, but no single coefficient has a meaning of its own. Read each formula as a whole.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6.2 What each categorical input is worth in Model 2
# MAGIC
# MAGIC - For each input, all Model 2 terms that use it are removed and the model refitted (no re-selection). Measured on unseen model points, average of 5 repeats.
# MAGIC - For each product flag this includes its always-included term with term remaining.
# MAGIC
# MAGIC **Look for:** the loss on the headline and on the early years when an input is removed.

# COMMAND ----------

# Value of each categorical input inside Model 2: remove every term that uses it, refit, and measure the loss
INPUT_LABELS = {"NLP": "RP/NLP", "NRA": "NRA vs non-NRA", "REV": "Guaranteed/Reviewable", "LEVEL": "Escalating/Level",
                "ln_TR": "Term remaining"}
full_terms = final_terms[M2]
full = cv_fixed(full_terms)
drop_rows = [{"Input removed": "(none – Model 2 as chosen)", "Terms removed": 0, "Coefficients": len(full_terms) + 1, **full}]
for key, lab in INPUT_LABELS.items():
    keys = {key}
    keep = [t for t in full_terms if not keys & set(t)]
    if len(keep) == len(full_terms):
        drop_rows.append({"Input removed": lab, "Terms removed": 0, "Coefficients": len(full_terms) + 1, **full})
        continue
    drop_rows.append({"Input removed": lab, "Terms removed": len(full_terms) - len(keep), "Coefficients": len(keep) + 1, **cv_fixed(keep)})
cat_test = pd.DataFrame(drop_rows)
cat_test["Loss when removed (points)"] = 100 * (cat_test[HEADLINE] - full[HEADLINE])
show(fmt_pct(cat_test, [HEADLINE, "PV path: mean error", "PV path: within ±5%", "Years 1-5: MAPE", "Years 6-10: MAPE"])
     [["Input removed", "Terms removed", "Coefficients", HEADLINE, "Loss when removed (points)", "PV path: mean error",
       "PV path: within ±5%", "Years 1-5: MAPE", "Years 6-10: MAPE"]].round(2),
     "Value of each categorical input in Model 2: all its terms removed (unseen model points, average of 5 repeats)")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation**
# MAGIC
# MAGIC - Model 2 as chosen: headline 11.0%, PV path error 7.3%, 48.4% of paths within ±5%, years 1–5 error 10.4% (average of 5 repeats).
# MAGIC - **Term remaining is the most valuable input:** 8 terms; removing them costs 5.11 points (headline 16.1%), years 1–5 error 10.4% → 13.8%.
# MAGIC - **Guaranteed/Reviewable is next:** 2 terms (`REV × ln_TR`, `REV × ln_TR × ln_PV_Premiums`); removing them costs 2.27 points, and paths within ±5% fall from 48.4% to 37.0%.
# MAGIC   - Hypothesis: a Reviewable premium does not offset capital in the same way as a Guaranteed one, and the difference changes with time left.
# MAGIC - **NRA against non-NRA:** 0.46 points; paths within ±5% fall from 48.4% to 40.5% without it.
# MAGIC - **Escalating/Level:** 0.22 points, just below the 0.25-point bar.
# MAGIC - **RP/NLP:** 0.01 points. Kept as requested; it does no harm. This agrees with the exploratory notebook: RP and NLP capital have the same shape.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6.3 Products of factors not selected, checked directly
# MAGIC
# MAGIC **Question:** do any further products of factors improve Model 2?
# MAGIC
# MAGIC - Each product of two flags, and each three-way product flag × term remaining × cashflow field not already in the model, is added directly to Model 2 as chosen, without re-selection.
# MAGIC - Measured on unseen model points (average of 5 repeats).
# MAGIC
# MAGIC **Look for:** a gain of at least 0.25 points on the headline, and no loss in years 1–5.

# COMMAND ----------

# Products of factors, added one at a time to Model 2 as chosen (no re-selection), unseen model points, average of 5 repeats.
# Includes three-way products (factor x term remaining x cashflow field), which are not in the stepwise candidates.
SHOW_COLS = [HEADLINE, "PV path: mean error", "PV path: within ±5%", "Years 1-5: MAPE", "Years 6-10: MAPE"]
INT_TESTS = {"REV × ln_TR": [("REV", "ln_TR")], "NRA × ln_TR": [("NRA", "ln_TR")], "NLP × ln_TR": [("NLP", "ln_TR")],
             "REV × ln_TR, with REV": [("REV", "ln_TR"), ("REV",)],
             "REV × NRA": [("REV", "NRA")], "REV × NLP": [("REV", "NLP")], "REV × LEVEL": [("REV", "LEVEL")], "NRA × NLP": [("NRA", "NLP")]}
for c in ["REV", "NRA"]:
    for v in NUMERIC_FEATURES:
        INT_TESTS[f"{c} × ln_TR × {v}"] = [(c, "ln_TR", v)]
base_terms = final_terms[M2]
already = {term_name(t) for t in base_terms}
int_base = cv_fixed(base_terms)
int_rows = [{"Added to Model 2": "(none – Model 2 as chosen)", "Coefficients": len(base_terms) + 1, **{k: int_base[k] for k in SHOW_COLS}, "Gain (points)": 0.0}]
for label, add in INT_TESTS.items():
    if any(term_name(t) in already for t in add):
        continue
    r_ = cv_fixed(base_terms + add)
    int_rows.append({"Added to Model 2": label, "Coefficients": len(base_terms) + 1 + len(add), **{k: r_[k] for k in SHOW_COLS},
                     "Gain (points)": round(100 * (int_base[HEADLINE] - r_[HEADLINE]), 2)})
int_test = pd.DataFrame(int_rows)
show(fmt_pct(int_test, SHOW_COLS)[["Added to Model 2", "Coefficients", HEADLINE, "Gain (points)"] + SHOW_COLS[1:]], "Products of factors added to Model 2 one at a time (unseen model points, average of 5 repeats)")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation**
# MAGIC
# MAGIC - **None adds value.** Every product gains between −0.04 and +0.06 points.
# MAGIC - Flag × flag (`REV × NRA`, `REV × NLP`, `REV × LEVEL`, `NRA × NLP`): 0.00 to 0.01 points.
# MAGIC - Further Reviewable × term remaining × cashflow terms: at most 0.06 points. `REV × ln_TR × ln_PV_Premiums` already carries this effect.
# MAGIC - NRA × term remaining × cashflow terms: −0.04 to −0.01 points. `NRA × ln_TR` already carries this effect.
# MAGIC - So Model 2 is not missing a product of factors.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6.4 Comparison on unseen model points
# MAGIC
# MAGIC - Pre-recalibration model, Model 1 and Model 2, on the first repeat of the 5-fold split, so all models use the same folds.

# COMMAND ----------

SEED0 = CV_SEEDS[0]
NAME1, NAME2 = f"{M1} ({len(final_terms[M1]) + 1} coefficients)", f"{M2} ({len(final_terms[M2]) + 1} coefficients)"
MODELS = {PRE_NAME: lambda: PreRecalibration(),
          NAME1: lambda: Regression(final_terms[M1]),
          NAME2: lambda: Regression(final_terms[M2])}
cv_pred = {PRE_NAME: pre_cv}
cv_pred.update({n: cv_predict(mk, SEED0) for n, mk in MODELS.items() if n != PRE_NAME})
results = pd.DataFrame([{"Model": n, **measures(model_data, p)} for n, p in cv_pred.items()])
show(fmt_pct(results, MAIN_COLS[:4] + ["All rows: MAPE", "All rows: within ±5%"])[["Model"] + MAIN_COLS[:4] + ["PV path: worst", "All rows: MAPE", "All rows: within ±5%"]].round(3),
     "Results on unseen model points (first repeat of the 5-fold split): headline and PV of VaR per path")
SELECTED = min([NAME1, NAME2], key=lambda n: results.set_index("Model").loc[n, HEADLINE])
show(fmt_pct(results, BAND_COLS)[["Model"] + BAND_COLS], "Results by duration band: mean % error and share within ±5%")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation**
# MAGIC
# MAGIC | | Pre-recalibration | Model 1 | Model 2 |
# MAGIC |---|---|---|---|
# MAGIC | Coefficients | 3 | 10 | 17 |
# MAGIC | 1. PV-weighted row error | 25.2% | 14.8% | **10.9%** |
# MAGIC | 2. PV path: mean error | 18.7% | 9.7% | **7.3%** |
# MAGIC | 2. PV path: within ±2% | 8.3% | 10.5% | **20.5%** |
# MAGIC | 2. PV path: within ±5% | 18.0% | 29.7% | **48.4%** |
# MAGIC | 2. PV path: worst | 78.9% | 46.3% | **38.8%** |
# MAGIC | 3. Years 1–5: mean error | 20.2% | 13.9% | **10.4%** |
# MAGIC | 3. Years 6–10: mean error | 22.9% | 10.9% | **9.0%** |
# MAGIC
# MAGIC - Model 2 is the best on every measure.
# MAGIC - Against the pre-recalibration model: headline 25.2% → 10.9%, PV path error 18.7% → 7.3%, years 1–5 error 20.2% → 10.4%.
# MAGIC - Against Model 1: 3.9 points better on the headline for 7 more coefficients.
# MAGIC - Model 2 still leaves just over half the paths outside ±5% on PV.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 3 – Mean % error by projection year
# MAGIC
# MAGIC **Look for:** a low line in the early years, which carry most of the PV; spikes in final years (10, 25, 40).
# MAGIC
# MAGIC ### Chart 4 – PV of VaR per scenario path
# MAGIC
# MAGIC **Look for:** left, how quickly each line reaches 100% (share of paths within a given PV error); right, points on the diagonal.

# COMMAND ----------

STYLES = dict(zip(MODELS, [(C_GREY, ":", "^"), (C_MID, "--", "s"), (C_INK, "-", "o")]))
fig, ax = plt.subplots(figsize=(11, 4.6))
year_tab = {}
for n, p in cv_pred.items():
    ape = np.abs(p - model_data[TARGET_COL]) / model_data[TARGET_COL]
    by = ape.groupby(model_data[YEAR_COL]).mean()
    year_tab[n.split(" (")[0]] = by
    colr, ls, mk = STYLES[n]
    ax.plot(by.index, 100 * by.values, color=colr, ls=ls, marker=mk, ms=3, lw=1.8, label=n)
ax.set(xlabel="Projection year", ylabel="Mean % error", title="Chart 3 – Mean % error by projection year, unseen model points")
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
best = SELECTED
w = model_data["pv_weight"]
pv = pd.DataFrame({"a": w * model_data[TARGET_COL], "p": w * cv_pred[best], "id": model_data["Path_ID"]}).groupby("id")[["a", "p"]].sum()
axes[1].scatter(pv["a"], pv["p"], s=6, alpha=0.4, color=C_MID, label="Scenario path")
lim = [pv.min().min(), pv.max().max()]
axes[1].plot(lim, lim, color=C_INK, ls="--", lw=1.2, label="Predicted = actual")
axes[1].set(xscale="log", yscale="log", xlabel="Actual PV of VaR", ylabel="Predicted PV of VaR", title=f"PV per path: {best.split(' (')[0]}")
axes[1].legend(loc="upper left")
fig.suptitle("Chart 4 – PV of VaR per scenario path, unseen model points", y=1.02)
save_chart(fig, "pv_per_path")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation**
# MAGIC
# MAGIC - **Year 1 is the weakest early year:** Model 2 12.3%, Model 1 16.8%, pre-recalibration 21.9%. Model 2 falls to 8.7% by year 5.
# MAGIC   - Years 1–5 hold 36.8% of the PV.
# MAGIC   - Hypothesis: in year 1 some fields carry little information (for deferred 52, Sick Recovery is zero in year 1), so the formula has less to work with.
# MAGIC - All models spike in the final year of each term (years 10, 25 and 40), where capital is small. Model 2: 9.8%, 11.5% and 17.6%; pre-recalibration 31.1%, 37.4% and 52.3%.
# MAGIC - Model 2 is below Model 1 in every projection year.
# MAGIC - Chart 4 (left): at ±5% Model 2 covers 48.4% of paths, Model 1 29.7%, pre-recalibration 18.0%.
# MAGIC - Chart 4 (right): Model 2's path PVs lie along the diagonal, with a wider spread for the largest paths.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6.5 Selected model
# MAGIC
# MAGIC - The model with the lowest headline error on unseen model points, after the checks in Section 6.1.

# COMMAND ----------

sel = final_models[M2 if SELECTED == NAME2 else M1]
print(f"Selected model: {SELECTED}")
print(f"   {sel.formula()}")
print(f"   VaR = EXP(prediction) x {sel.smear_:.5f} - 1")
show(sel.table().round(4), "Selected model: coefficients fitted on all data")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation**
# MAGIC
# MAGIC - **Selected: Model 2, 17 coefficients.**
# MAGIC - Why this size:
# MAGIC   - Stepwise stops at 21 coefficients: the 22nd and 23rd gain only 0.22 and 0.11 points (Section 5).
# MAGIC   - The checks then remove 4 terms that change sign or add nothing (Section 6.1).
# MAGIC   - Every remaining coefficient keeps its sign in all 25 refits.
# MAGIC - Inputs used: the 7 cashflow fields, term remaining and the four product flags (each through its product with term remaining). Reviewable also enters through `REV × ln_TR × ln_PV_Premiums`.
# MAGIC - Capital: `VaR = EXP(prediction) × 1.00641 − 1`.

# COMMAND ----------

# MAGIC %md
# MAGIC # 7. Step 4 – The selected model in detail
# MAGIC
# MAGIC - Modelled VaR for each model point comes from a fit that did not see that model point (first repeat of the 5-fold split). The charts therefore show accuracy for new model points, not the fit to the data.
# MAGIC - Actual and modelled VaR are summed over all scenario paths in the cut.
# MAGIC - The pre-recalibration model (Step 1) is shown for comparison.
# MAGIC - Entry age, occupation class, sex and smoker status are not inputs. They are shown here to check the model holds across them.
# MAGIC - Policy term is not shown separately: each entry age has a single policy term (25: 40 years, 40: 25 years, 55: 10 years), so its results are the same as for entry age.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7.1 Actual against modelled VaR by projection year
# MAGIC
# MAGIC ### Chart 5 – All business
# MAGIC
# MAGIC ### Charts 6a–6i – By rating factor
# MAGIC
# MAGIC **Look for:** the modelled lines on the actual line, especially in years 1–5; any level where one model drifts away.

# COMMAND ----------

# Actual against modelled VaR by projection year, for each rating factor. Modelled = unseen model point predictions.
# Policy term is not shown separately: each entry age has one policy term (25: 40 years, 40: 25 years, 55: 10 years).
AVM_STYLE[SELECTED] = ("#2b8cbe", "--", 2.0)
SHORT.update({SELECTED: f"Selected model ({len(sel.terms) + 1} coefficients)", PRE_NAME: "Pre-recalibration model (3 coefficients)"})
PRED2 = {SELECTED: cv_pred[SELECTED], PRE_NAME: cv_pred[PRE_NAME]}
FACTOR_LABELS = {"DefPeriod": "Deferred period", "Benefit Period": "Benefit period", "Contract_Type": "Contract type",
                 "Premium Segment": "Premium segment", "Benefit Type": "Benefit type",
                 "Age": "Entry age", "OccClass": "Occupation class", "Sex": "Sex", "Smoker": "Smoker status"}
FACTORS = list(FACTOR_LABELS)


def _levels(cut):
    lv = model_data[cut].astype(str).unique()
    return sorted(lv, key=lambda v: (float(v) if v.replace(".", "").isdigit() else np.inf, v))


fig, ax = plt.subplots(figsize=(9, 4.4))
avm_panel(ax, model_data[YEAR_COL].notna(), PRED2, "All business")
ax.set_ylabel("Total VaR over all paths (thousands)")
ax.legend(fontsize=9)
fig.suptitle("Chart 5 – Actual against modelled VaR by projection year, all business, unseen model points", y=1.02)
save_chart(fig, "actual_vs_modelled_total")

for i, cut in enumerate(FACTORS):
    lv = _levels(cut)
    fig, axes = plt.subplots(1, len(lv), figsize=(4.3 * len(lv), 3.6), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, l in zip(axes, lv):
        avm_panel(ax, model_data[cut].astype(str).eq(l), PRED2, f"{FACTOR_LABELS[cut]}: {l}")
    axes[0].set_ylabel("Total VaR (thousands)")
    fig_legend(fig, axes[0])
    fig.suptitle(f"Chart 6{chr(97 + i)} – Actual against modelled VaR by projection year: {FACTOR_LABELS[cut].lower()}", y=1.04)
    save_chart(fig, f"actual_vs_modelled_{cut.lower().replace(' ', '_')}")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation**
# MAGIC
# MAGIC **All business (Chart 5, and Chart 9 in Section 7.2)**
# MAGIC
# MAGIC - Selected model: total VaR 3.2%, 3.6% and 2.7% above actual in years 1–3, then within ±3.4% from year 4 to year 39. Year 40: 9.9% above, on small capital.
# MAGIC - Pre-recalibration model: 3.1% above in year 1, drifting below from year 19 (−4.1%) to −41.1% in year 40.
# MAGIC
# MAGIC **Years 1–5 by rating factor (table above)**
# MAGIC
# MAGIC - Selected model within ±5% for most levels: deferred period (2.3%, 2.2%, −3.8%), NRA 3.8%, STIP2 −2.5%, Guaranteed 0.3%, Reviewable 3.8%, RP and NLP, Escalating and Level, entry age 55, occupation 1 and 4, both sexes and both smoker levels.
# MAGIC - Outside ±5%: STIP5 +12.7%, STIP1 −11.2%, entry age 25 −7.0%, entry age 40 +5.5%.
# MAGIC - Pre-recalibration model: deferred 13 +19.5%, deferred 52 +23.8%, NRA +24.8%, STIP1 −32.5%, STIP2 −19.7%, male −15.8%, female +13.5%.
# MAGIC - Hypothesis: the model has a single NRA flag, so STIP1, STIP2 and STIP5 are treated as one group. STIP1 sits below that group's level and STIP5 above it.
# MAGIC
# MAGIC **Charts 6a–6i**
# MAGIC
# MAGIC - From about year 10 the selected model follows the actual line closely in most cuts. STIP1 stays slightly below actual up to year 25.
# MAGIC - The pre-recalibration model is visibly off for deferred 13 and 52, STIP1, STIP2, NRA and sex.
# MAGIC - The selected model holds across entry age, occupation, sex and smoker status, although none of them is an input.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7.2 PV of VaR
# MAGIC
# MAGIC ### Chart 7 – PV of VaR by rating factor
# MAGIC
# MAGIC ### Chart 8 – PV of VaR by ERC scenario (32 scenarios)
# MAGIC
# MAGIC ### Chart 9 – Over- or under-statement of total VaR by projection year
# MAGIC
# MAGIC **Look for:** points inside the ±5% band (dashed lines); scenarios or levels that are consistently over or under; the model points behind the largest path errors.

# COMMAND ----------

# PV of VaR, actual against modelled, for each level of each rating factor (sum over all scenario paths in the level)
W = model_data["pv_weight"]
rows = []
for cut in FACTORS:
    for l in _levels(cut):
        m = model_data[cut].astype(str).eq(l).to_numpy()
        a = float((W * model_data[TARGET_COL])[m].sum())
        r = {"Factor": FACTOR_LABELS[cut], "Level": l, "Actual PV of VaR (thousands)": a / 1e3}
        for n, p in PRED2.items():
            r[f"{n.split(' (')[0]}: modelled ÷ actual"] = float((W * p)[m].sum()) / a
        rows.append(r)
pv_fac = pd.DataFrame(rows)

# Early years: total VaR in years 1-5, modelled against actual, by level (early durations carry most of the PV)
early = model_data[YEAR_COL].le(5).to_numpy()
erows = []
for cut in FACTORS:
    for l in _levels(cut):
        m = model_data[cut].astype(str).eq(l).to_numpy() & early
        a_ = float(model_data[TARGET_COL].to_numpy()[m].sum())
        erows.append({"Factor": FACTOR_LABELS[cut], "Level": l, **{SHORT[n]: float(p[m].sum()) / a_ - 1 for n, p in PRED2.items()}})
early_fac = pd.DataFrame(erows)
show(fmt_pct(early_fac, [SHORT[n] for n in PRED2]), "Total VaR in years 1-5 by rating factor: modelled ÷ actual − 1 (unseen model points)")
RC = [c for c in pv_fac.columns if c.endswith("÷ actual")]
show(pv_fac.assign(**{c: pv_fac[c].map(lambda v: f"{100 * v:.1f}%") for c in RC}).round(1), "PV of VaR by rating factor: modelled as % of actual (unseen model points)")

fig, ax = plt.subplots(figsize=(8.5, 9))
ylab = [f"{f}: {l}" for f, l in zip(pv_fac["Factor"], pv_fac["Level"])][::-1]
yy = np.arange(len(ylab))
for c, (n, mk) in zip(RC, [(SELECTED, "o"), (PRE_NAME, "s")]):
    ax.scatter(100 * pv_fac[c].to_numpy()[::-1], yy, color=AVM_STYLE[n][0], marker=mk, s=40, label=SHORT[n], zorder=3)
ax.axvline(100, color=C_INK, lw=1)
for x in (95, 105):
    ax.axvline(x, color=C_GREY, lw=0.8, ls="--")
ax.set_yticks(yy)
ax.set_yticklabels(ylab, fontsize=8)
ax.set(xlabel="Modelled PV of VaR as % of actual", title="Chart 7 – PV of VaR by rating factor: modelled as % of actual")
fig_legend(fig, ax, ncol=2)
save_chart(fig, "pv_by_factor")

# By ERC scenario (32 runs)
pv_run = pd.DataFrame({"a": W * model_data[TARGET_COL], **{n: W * p for n, p in PRED2.items()}, "run": model_data[RUN_COL]}).groupby("run").sum()
for n in PRED2:
    pv_run[n] = pv_run[n] / pv_run["a"]
pv_run = pv_run.reset_index().rename(columns={"run": RUN_COL, "a": "Actual PV of VaR"})
fig, ax = plt.subplots(figsize=(12, 4))
xx = np.arange(len(pv_run))
for n, mk in [(SELECTED, "o"), (PRE_NAME, "s")]:
    ax.scatter(xx, 100 * pv_run[n], color=AVM_STYLE[n][0], marker=mk, s=30, label=SHORT[n], zorder=3)
ax.axhline(100, color=C_INK, lw=1)
for y_ in (95, 105):
    ax.axhline(y_, color=C_GREY, lw=0.8, ls="--")
ax.set_xticks(xx)
ax.set_xticklabels(pv_run[RUN_COL], rotation=90, fontsize=7)
ax.set(ylabel="Modelled PV as % of actual", title="Chart 8 – PV of VaR by ERC scenario: modelled as % of actual")
fig_legend(fig, ax, ncol=2)
save_chart(fig, "pv_by_erc_run")
show(pd.DataFrame({"Model": list(PRED2), "Scenarios within ±2%": [(pv_run[n].sub(1).abs() <= 0.02).sum() for n in PRED2],
                   "Within ±5%": [(pv_run[n].sub(1).abs() <= 0.05).sum() for n in PRED2],
                   "Lowest": [f"{100 * pv_run[n].min():.1f}%" for n in PRED2], "Highest": [f"{100 * pv_run[n].max():.1f}%" for n in PRED2]}),
     "PV of VaR by ERC scenario (32 scenarios): modelled ÷ actual")

# Over- or under-statement by projection year, all business
fig, ax = plt.subplots(figsize=(10, 3.8))
bias_tab = {}
for n in PRED2:
    t = pd.DataFrame({"a": model_data[TARGET_COL], "p": PRED2[n], "y": model_data[YEAR_COL]}).groupby("y").sum()
    colr, ls, lw = AVM_STYLE[n]
    bias_tab[SHORT[n]] = t["p"] / t["a"] - 1
    ax.plot(t.index, 100 * (t["p"] / t["a"] - 1), color=colr, ls=ls, lw=lw, label=SHORT[n])
ax.axhline(0, color=C_INK, lw=1)
ax.set(xlabel="Projection year", ylabel="Modelled ÷ actual − 1 (%)", title="Chart 9 – Over (+) or under (−) statement of total VaR by projection year")
ax.legend(fontsize=9)
save_chart(fig, "bias_by_year")
show(fmt_pct(pd.DataFrame(bias_tab).loc[[1, 2, 3, 5, 10, 15, 20, 25, 30, 35, 40]].reset_index().rename(columns={"y": "Year"}), list(bias_tab)),
     "Total VaR by projection year: modelled ÷ actual − 1 (unseen model points)")

# Worst scenario paths for the selected model
pvp = pd.DataFrame({"a": W * model_data[TARGET_COL], "p": W * cv_pred[SELECTED], "Path_ID": model_data["Path_ID"]}).groupby("Path_ID").sum()
pvp["Modelled ÷ actual"] = pvp["p"] / pvp["a"]
attrs = model_data.groupby("Path_ID")[[RUN_COL, MP_COL] + FACTORS].first()
worst = pvp.join(attrs).assign(err=lambda d: (d["Modelled ÷ actual"] - 1).abs()).sort_values("err", ascending=False).head(10)
worst = worst.drop(columns="err").rename(columns={"a": "Actual PV", "p": "Modelled PV"}).reset_index()
show(worst.assign(**{"Modelled ÷ actual": worst["Modelled ÷ actual"].map(lambda v: f"{100 * v:.1f}%")}).round(0), "Ten scenario paths with the largest PV error, selected model")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation**
# MAGIC
# MAGIC **By rating factor (Chart 7)**
# MAGIC
# MAGIC - Selected model: PV within ±5% of actual for 20 of 22 levels. Outside: STIP1 91.0% and STIP5 108.9%.
# MAGIC - Pre-recalibration model: 13 of 22 levels outside ±5%, from 67.3% (STIP1) to 126.2% (deferred 52).
# MAGIC
# MAGIC **By ERC scenario (Chart 8)**
# MAGIC
# MAGIC - Selected model: 17 of 32 scenarios within ±5% (11 within ±2%), range 88.8% to 112.8%.
# MAGIC - Pre-recalibration model: 6 of 32 within ±5%, range 60.3% to 130.5%.
# MAGIC
# MAGIC **Largest path errors (selected model)**
# MAGIC
# MAGIC - All ten are deferred 1, occupation 4, Reviewable STIP5 male lives, except one: model point 120 (STIP1, entry age 25, occupation 1), understated by 31.1% in Run30.
# MAGIC   - Model points 603 and 623 (entry age 55): overstated by 30.7% to 38.8%.
# MAGIC   - Model point 383 (entry age 40): overstated by 33.6% to 35.6%.
# MAGIC - The largest errors come from a few model points and repeat across runs.
# MAGIC - Hypothesis: these sit at the edge of the STIP group (see the previous hypothesis), so a new model point like them would carry a similar error.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7.3 Headline error by segment
# MAGIC
# MAGIC **Look for:** segments where a model is much worse than its overall figure.

# COMMAND ----------

seg_rows = []
for cut in FACTORS:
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
# MAGIC - Model 2 beats Model 1 and the pre-recalibration model in every segment shown.
# MAGIC - **Deferred 1 is the weak spot:** 11.8% against 6.6% (DP 13) and 5.3% (DP 52). It holds most of the capital, so it drives the headline.
# MAGIC - **Benefit period:** STIP5 13.6%, STIP1 12.3%, STIP2 9.9%, NRA 9.1%.
# MAGIC - Reviewable 11.5% against Guaranteed 10.4%. RP and NLP are close (10.7% and 11.2%).
# MAGIC - Male 13.0% against female 9.5%; entry age 55 12.3% against 10.4% and 11.0%.
# MAGIC - Pre-recalibration model: 20.1% (STIP5) to 33.8% (STIP1).

# COMMAND ----------

# MAGIC %md
# MAGIC # 8. Step 5 – Checks on the final model
# MAGIC
# MAGIC - The final model is Model 2, 17 coefficients, with its terms fixed as selected in Section 6.5.
# MAGIC - Section 8.1: is the final model overfitting?
# MAGIC - Section 8.2: is it better to fit separate models for segments of the business?

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8.1 Cross-validation of the final model
# MAGIC
# MAGIC **Method**
# MAGIC
# MAGIC - The 17 terms are fixed; only the coefficients are refitted.
# MAGIC - The same 5-fold split of model points as Section 3, repeated with 5 seeds: 25 fits in all.
# MAGIC - In each fit, the measures are taken on the fitting data (4 folds) and on the unseen model points (the fifth).
# MAGIC
# MAGIC **Look for**
# MAGIC
# MAGIC - The gap between fitting data and unseen model points. A gap of more than a point or two would suggest overfitting.
# MAGIC - How much the unseen error varies between folds.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 10 – Final model: fitting data against unseen model points

# COMMAND ----------

# Final model, terms fixed: refit on each of the 25 fitting sets and compare fitting data with unseen model points.
SEL_KEY = M2 if SELECTED == NAME2 else M1
FT = final_terms[SEL_KEY]


def seg_mask(df, fixed):
    m = np.ones(len(df), bool)
    for k, v in fixed.items():
        m &= df[k].to_numpy() == v
    return m


def seg_terms(terms, fixed):
    """Terms of the final model inside a segment where some flags are fixed: a term with a flag fixed at 0 drops out,
    a flag fixed at 1 is removed from the product; duplicates are dropped."""
    out, seen = [], set()
    for t in terms:
        if any(fixed.get(x) == 0 for x in t):
            continue
        t2 = tuple(x for x in t if x not in fixed)
        key = tuple(sorted(t2))
        if t2 and key not in seen:
            seen.add(key)
            out.append(t2)
    return out


def run_scheme(segs, seed):
    """Unseen-model-point predictions, fitting-data measures and per-fold unseen headline for one split scheme."""
    folds = FOLDS[seed]
    pred = np.full(len(model_data), np.nan)
    tr_meas, fold_head = [], []
    for f in range(N_FOLDS):
        trm = folds != f
        tr_pred = np.full(len(model_data), np.nan)
        for fixed in segs:
            sm = seg_mask(model_data, fixed)
            mdl = Regression(seg_terms(FT, fixed)).fit(model_data[sm & trm])
            pred[sm & ~trm] = mdl.predict(model_data[sm & ~trm])
            tr_pred[sm & trm] = mdl.predict(model_data[sm & trm])
        tr_meas.append(measures(model_data[trm], tr_pred[trm]))
        fold_head.append(measures(model_data[~trm], pred[~trm])[HEADLINE])
    return pred, pd.DataFrame(tr_meas).mean().to_dict(), fold_head


SHOW_M = [HEADLINE, "PV path: mean error", "PV path: within ±5%", "Years 1-5: MAPE"]
ov_rows, fold_heads = [], []
for s_ in CV_SEEDS:
    p_, trm_, fh_ = run_scheme([{}], s_)
    te_ = measures(model_data, p_)
    fold_heads += fh_
    row = {"Repeat (seed)": s_}
    for c in SHOW_M:
        row[f"{c}: fitting data"] = trm_[c]
        row[f"{c}: unseen"] = te_[c]
    ov_rows.append(row)
overfit = pd.DataFrame(ov_rows)
mean_row = overfit.mean(numeric_only=True).to_dict()
mean_row["Repeat (seed)"] = "Average"
overfit = pd.concat([overfit, pd.DataFrame([mean_row])], ignore_index=True)
overfit["Headline gap (points)"] = 100 * (overfit[f"{HEADLINE}: unseen"] - overfit[f"{HEADLINE}: fitting data"])
pct_cols = [c for c in overfit.columns if c.endswith("fitting data") or c.endswith("unseen")]
show(fmt_pct(overfit, pct_cols).round(2), f"Final model ({len(FT) + 1} coefficients, terms fixed): fitting data against unseen model points, each repeat of the 5-fold split")
fh = np.array(fold_heads)
print(f"Unseen headline over the 25 folds: mean {100 * fh.mean():.1f}%, lowest {100 * fh.min():.1f}%, highest {100 * fh.max():.1f}%")

fig, ax = plt.subplots(figsize=(8, 3.8))
xs = np.arange(len(CV_SEEDS))
ax.plot(xs, 100 * overfit[f"{HEADLINE}: fitting data"][:len(CV_SEEDS)], color=C_GREY, marker="s", ls="--", lw=1.5, label="Fitting data")
ax.plot(xs, 100 * overfit[f"{HEADLINE}: unseen"][:len(CV_SEEDS)], color=C_INK, marker="o", lw=2, label="Unseen model points")
ax.set_xticks(xs)
ax.set_xticklabels([f"Repeat {i + 1}" for i in xs])
ax.set_ylim(0, None)
ax.set(ylabel="PV-weighted row error (%)", title="Chart 10 – Final model: fitting data against unseen model points, 5 repeats")
ax.legend()
save_chart(fig, "final_model_cross_validation")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation**
# MAGIC
# MAGIC - Fitting data 10.8% in every repeat; unseen model points 10.9% to 11.2%.
# MAGIC - Gap 0.15 to 0.39 points, average **0.24 points**.
# MAGIC - The other measures show the same: PV path error 7.1% fitting against 7.3% unseen; paths within ±5% 49.7% against 48.4%; years 1–5 error 10.2% against 10.4%.
# MAGIC - Over the 25 single folds the unseen headline ranges from 9.6% to 13.3% (mean 11.0%). The spread comes from which model points fall in the fold, not from the formula.
# MAGIC - **Conclusion: no sign of overfitting.** The final model does about as well on new model points as on the data it was fitted to.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8.2 Single model against split models
# MAGIC
# MAGIC **Method**
# MAGIC
# MAGIC - Three ways of splitting the business are compared with the single model:
# MAGIC   1. Reviewable / Guaranteed: 2 models.
# MAGIC   2. NLP / RP: 2 models.
# MAGIC   3. 2 × 2: NLP-Reviewable, NLP-Guaranteed, RP-Reviewable, RP-Guaranteed: 4 models.
# MAGIC - Each segment model uses the same terms as the final model. A flag fixed within a segment drops out: a term with a flag fixed at 0 is removed, and a flag fixed at 1 is removed from its term. Repeated terms are merged.
# MAGIC - Each segment model has its own coefficients and smearing factor.
# MAGIC - Tested in the same way: unseen model points, the same folds, average of 5 repeats.
# MAGIC
# MAGIC **Look for**
# MAGIC
# MAGIC - The gain on the headline against the extra coefficients. As in Section 3, each extra coefficient should earn at least 0.25 points.
# MAGIC - Whether a split helps in the cells it separates (table by cell).

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 11 – Single model against split models

# COMMAND ----------

# Separate models by segment: the final model's terms, with separate coefficients in each segment.
SPLITS = {
    "Single model": [{}],
    "Split: Reviewable / Guaranteed": [{"REV": 1}, {"REV": 0}],
    "Split: NLP / RP": [{"NLP": 1}, {"NLP": 0}],
    "Split: 2 × 2 (NLP/RP × Reviewable/Guaranteed)": [{"NLP": n, "REV": r} for n in (1, 0) for r in (1, 0)],
}
split_rows, split_pred = [], {}
for name, segs in SPLITS.items():
    n_coef = sum(len(seg_terms(FT, fx)) + 1 for fx in segs)
    res, trs = [], []
    for s_ in CV_SEEDS:
        p_, trm_, _ = run_scheme(segs, s_)
        if s_ == CV_SEEDS[0]:
            split_pred[name] = p_
        res.append(measures(model_data, p_))
        trs.append(trm_[HEADLINE])
    avg = pd.DataFrame(res).mean().to_dict()
    split_rows.append({"Model": name, "Separate models": len(segs), "Coefficients in total": n_coef, **avg,
                       "Fitting data: " + HEADLINE: float(np.mean(trs))})
split_tab = pd.DataFrame(split_rows)
split_tab["Gain against single model (points)"] = 100 * (split_tab[HEADLINE].iloc[0] - split_tab[HEADLINE])
split_tab["Headline gap (points)"] = 100 * (split_tab[HEADLINE] - split_tab["Fitting data: " + HEADLINE])
cols_ = [HEADLINE, "PV path: mean error", "PV path: within ±2%", "PV path: within ±5%", "Years 1-5: MAPE", "Years 6-10: MAPE", "Years 11-25: MAPE"]
show(fmt_pct(split_tab, cols_)[["Model", "Separate models", "Coefficients in total"] + cols_ + ["Gain against single model (points)", "Headline gap (points)"]].round(2),
     "Single model against split models: unseen model points, average of 5 repeats")

for fx, nm in [({"REV": 1}, "Reviewable"), ({"REV": 0}, "Guaranteed"), ({"NLP": 1}, "NLP"), ({"NLP": 0}, "RP")]:
    print(f"Terms in the {nm} model: {len(seg_terms(FT, fx)) + 1} coefficients")

# Headline error inside each of the four cells, first repeat
cell_rows = []
for n in (1, 0):
    for r_ in (1, 0):
        m = seg_mask(model_data, {"NLP": n, "REV": r_})
        row = {"Cell": f"{'NLP' if n else 'RP'} – {'Reviewable' if r_ else 'Guaranteed'}"}
        for name in SPLITS:
            row[name] = measures(model_data[m], split_pred[name][m])[HEADLINE]
        cell_rows.append(row)
cell_tab = pd.DataFrame(cell_rows)
show(fmt_pct(cell_tab, list(SPLITS)), "PV-weighted row error in each NLP/RP × Reviewable/Guaranteed cell (unseen model points, first repeat)")

fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), sharey=True)
labs = ["Single", "Rev / Guar", "NLP / RP", "2 × 2"]
for ax, c in zip(axes, [HEADLINE, "PV path: mean error", "Years 1-5: MAPE"]):
    v = 100 * split_tab[c].to_numpy()
    ax.barh(labs[::-1], v[::-1], color=C_MID, height=0.55)
    for y_, val in enumerate(v[::-1]):
        ax.text(val + 0.1, y_, f"{val:.1f}%", va="center", fontsize=9)
    ax.set(title=c, xlim=(0, v.max() * 1.25))
    ax.set_xlabel("% error, unseen model points")
fig.suptitle("Chart 11 – Single model against split models (average of 5 repeats)", y=1.03)
save_chart(fig, "single_vs_split_models")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation**
# MAGIC
# MAGIC | | Single | Rev / Guar | NLP / RP | 2 × 2 |
# MAGIC |---|---|---|---|---|
# MAGIC | Coefficients in total | 17 | 32 | 33 | 61 |
# MAGIC | 1. PV-weighted row error | 11.0% | 10.9% | 11.0% | 10.8% |
# MAGIC | Gain against single (points) | – | 0.15 | 0.01 | 0.23 |
# MAGIC | 2. PV path: mean error | 7.3% | 7.1% | 7.3% | 7.2% |
# MAGIC | 2. PV path: within ±5% | 48.4% | 49.9% | 47.8% | 49.4% |
# MAGIC | 2. PV path: worst | 39.9% | 38.9% | 39.4% | 36.9% |
# MAGIC | 3. Years 1–5: mean error | 10.4% | 10.3% | 10.4% | 10.2% |
# MAGIC | Gap, fitting to unseen (points) | 0.24 | 0.27 | 0.24 | 0.27 |
# MAGIC
# MAGIC - **Reviewable / Guaranteed:** 15 more coefficients for 0.15 points. Paths within ±5% rise from 48.4% to 49.9%.
# MAGIC - **NLP / RP:** 16 more coefficients for 0.01 points; paths within ±5% fall to 47.8%. This agrees with Section 6.2: RP and NLP need no separate treatment.
# MAGIC - **2 × 2:** 44 more coefficients for 0.23 points. The worst path improves from 39.9% to 36.9%.
# MAGIC - By cell (first repeat), the 2 × 2 split improves each cell by at most 0.5 points (NLP-Reviewable 11.7% → 11.2%); RP-Guaranteed is slightly worse (10.1% → 10.2%).
# MAGIC - Every split is far below 0.25 points per extra coefficient, and the fitting-to-unseen gap widens slightly.
# MAGIC - Hypothesis: the product flags × term remaining already let the run-off differ by segment, so separate coefficients add little.
# MAGIC - **Conclusion: keep the single model.**

# COMMAND ----------

# MAGIC %md
# MAGIC # 9. Conclusions
# MAGIC
# MAGIC **Step 1 – pre-recalibration model on the updated data**
# MAGIC
# MAGIC - Headline 25.2%, PV path error 18.7%, 18.0% of paths within ±5%, years 1–5 error 20.2%.
# MAGIC - It shifts capital between segments: PV of VaR 119.7% (deferred 13), 126.2% (deferred 52), 67.3% (STIP1) of actual.
# MAGIC
# MAGIC **Steps 2 and 3 – selected model: Model 2, 17 coefficients**
# MAGIC
# MAGIC - Inputs: the 7 cashflow fields, term remaining, and RP/NLP, NRA, Reviewable and Level, each through its product with term remaining. No policyholder factors.
# MAGIC - Headline 10.9%, PV path error 7.3%, 48.4% of paths within ±5%, years 1–5 error 10.4%.
# MAGIC - Value comes from term remaining (5.11 points), Guaranteed/Reviewable (2.27 points) and NRA (0.46 points). Escalating/Level adds 0.22 points and RP/NLP 0.01.
# MAGIC - No further product of factors adds value (Section 6.3).
# MAGIC - No overfitting: from 10 coefficients on, the fitting and unseen errors stay within 0.47 points.
# MAGIC - Every coefficient keeps its sign in all 25 refits. The terms overlap, so read the formula as a whole.
# MAGIC
# MAGIC **Step 4 – selected model in detail**
# MAGIC
# MAGIC - Total VaR within ±3.4% of actual from year 4 to year 39; 2.7% to 3.6% above in years 1–3.
# MAGIC - PV of VaR within ±5% for 20 of 22 rating-factor levels and 17 of 32 ERC scenarios.
# MAGIC - It holds across entry age, occupation, sex and smoker status, which are not inputs.
# MAGIC - Weakest areas: STIP1 (PV 91.0%, years 1–5 −11.2%) and STIP5 (PV 108.9%, years 1–5 +12.7%), mainly deferred 1 Reviewable STIP5.
# MAGIC
# MAGIC **Step 5 – checks on the final model**
# MAGIC
# MAGIC - No overfitting: with the terms fixed, the headline is 10.8% on fitting data and 11.0% on unseen model points (average gap 0.24 points over 5 repeats).
# MAGIC - Splitting the model does not pay: Reviewable/Guaranteed gains 0.15 points for 15 more coefficients, NLP/RP 0.01 points for 16, and the 2 × 2 split 0.23 points for 44.
# MAGIC - The single model is kept.
# MAGIC
# MAGIC **Decisions taken**
# MAGIC
# MAGIC - 17 coefficients is accepted for this accuracy.
# MAGIC - Term remaining is accepted as a general input.
# MAGIC - Entry age, sex, smoker status and occupation class are not inputs.
# MAGIC - NLP, NRA, Reviewable and Level × term remaining are always included.
# MAGIC
# MAGIC **Point for decision**
# MAGIC
# MAGIC - **STIP1 and STIP5.** One flag for NRA leaves STIP1 understated and STIP5 overstated. Adding separate STIP1 and STIP5 flags with term remaining would cost two coefficients. To be tested if wanted.

# COMMAND ----------

# MAGIC %md
# MAGIC # 10. Outputs
# MAGIC
# MAGIC - Tables and charts are saved in the output sub-folder printed in Section 0. Nothing existing is overwritten.
# MAGIC - Includes the predictions for unseen model points for every model.

# COMMAND ----------

for name, frame in {"01_stepwise_curve": curve, "02_stepwise_curve_by_repeat": curve_all, "03_categorical_test": cat_test,
                    "04_results": results, "05_segments": seg,
                    "06_final_terms": pd.concat([final_models[n].table().assign(Model=n) for n in POOLS]),
                    "07_coefficient_stability": pd.DataFrame(coef_rows), "08_term_selection_stability": pd.DataFrame(stab_rows),
                    "09_vif": vif_df, "10_interaction_test": int_test, "11_pre_recalibration": pre_tab,
                    "12_pv_by_factor": pv_fac, "13_pv_by_erc_run": pv_run, "14_worst_paths": worst, "15_years_1_5_by_factor": early_fac,
                    "16_final_model_cross_validation": overfit, "17_split_models": split_tab, "18_split_models_by_cell": cell_tab}.items():
    save_csv(frame, name)
pred_out = model_data[[RUN_COL, PRICING_RUN_COL, MP_COL, YEAR_COL, "Contract_Type", "Premium Segment", "Benefit Type", "Benefit Period",
                       "DefPeriod", "Age", "OccClass", "Sex", "Smoker", TARGET_COL]].copy()
for n, p in cv_pred.items():
    pred_out["CV_" + n.split(" (")[0].split(" –")[0]] = p
save_csv(pred_out, "projection_level_predictions_unseen_model_points")
print("Outputs:", OUTPUT_DIR)
