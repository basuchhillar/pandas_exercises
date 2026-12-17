# Databricks notebook source
# MAGIC %md
# MAGIC # Income Protection ERC proxy – model training
# MAGIC
# MAGIC **Purpose**
# MAGIC
# MAGIC - Build a proxy for the stochastic ERC capital (`var_stochastic`, "VaR") for each model point and projection year.
# MAGIC - The proxy must be reproducible in Excel with plain formulas.
# MAGIC - The exploratory analysis is in the companion notebook. This notebook starts from the choice of `ln(1 + VaR)`.
# MAGIC
# MAGIC **The proxy has two parts**
# MAGIC
# MAGIC 1. **Part 1 – a short regression formula:** five terms and a constant, built from the cashflow fields.
# MAGIC 2. **Part 2 – a correction made of small decision trees:** each tree is a few `IF` rules on the cashflow fields and rating factors, and corrects what Part 1 misses. The tree depth is your choice (Section 5.3).
# MAGIC
# MAGIC **How it is used in pricing**
# MAGIC
# MAGIC - Each `ERC_Run` is rescaled to the stochastic PV of VaR by a multiplier, outside the proxy.
# MAGIC - So the shape inside a run matters, not its level. A wrong shape moves capital between policyholders in the same run.
# MAGIC - The tests in Section 3.4 check the proxy on that basis.
# MAGIC
# MAGIC **Model rules**
# MAGIC
# MAGIC - Fit is unweighted; `Weight` and `Count` are not used.
# MAGIC - Deferred Period and Benefit Period are not inputs. They are used only to report results.
# MAGIC - `Term`, `Year` and `Term Remaining` are not inputs of the final model. `Term Remaining` is allowed only in a Reviewable discount (an alternative in Section 6.7). Entry `Age` is allowed.
# MAGIC - RP-only fields are dropped on load. Missing values are never set to zero.
# MAGIC - The pricing `Run` is not a scenario identifier; it only keeps Guaranteed and Reviewable pairs together when the data are split.
# MAGIC - Models are compared on several measures, never on one alone.
# MAGIC - The final model is fixed and repeatable: no random sampling, frozen coefficients and rules, fixed seed.
# MAGIC
# MAGIC **How to run**
# MAGIC
# MAGIC - Upload to the data-lake folder that holds the input files and run all. Needs `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `openpyxl`, `joblib`.
# MAGIC - Input folder: found from the notebook location, or set `INPUT_DIR_OVERRIDE` (Section 0).
# MAGIC - Outputs go to a new sub-folder (`OUTPUT_SUBFOLDER`). Run time on a 4-core node: about 20–30 minutes.
# MAGIC - **Your one choice:** `CHOSEN_TREE_DEPTH` in Section 5.3. Left as `None`, the recommended depth is used.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 0. Configuration and helpers
# MAGIC
# MAGIC - Settings a reviewer may want to change are here.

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
from sklearn.model_selection import StratifiedKFold, train_test_split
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
OUTPUT_SUBFOLDER = "outputs_v7_model_training"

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

# ---- Validation ---------------------------------------------------------------
TEST_SIZE = 0.25                   # Test A: 75% of policies to fit, 25% to test
RANDOM_STATE = 42

# ---- Part 1: stepwise regression ------------------------------------------------
PART1_TERMS = 5                    # number of terms (plus an intercept); Section 4.2 shows why 5
STEPWISE_PATH = [1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 35]    # sizes shown in the stepwise table

# ---- Part 2: boosted trees --------------------------------------------------------
TREE_DEPTHS = [1, 2, 3, 4, 5, 6]   # depths compared in Section 5.2
N_TREES = 200                      # number of trees
TREE_LEARNING_RATE = 0.1           # each tree is added with this weight
TREE_MIN_LEAF = 20                 # rows needed in every leaf
TREE_SEED = 0                      # fixed: the fit is deterministic
# The depth that is carried into the final model is set in Section 5.3 (CHOSEN_TREE_DEPTH).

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
# MAGIC - RP-only fields are dropped on load. Any failed check stops the notebook.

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

# Term remaining bands and the PV of VaR of each row (mid-year VaR discounted along its scenario path),
# used by the pricing tests in Section 3.4
TR_BAND_EDGES, TR_BAND_LABELS = [0, 1, 5, 10, 25, 40], ["1", "2-5", "6-10", "11-25", "26-40"]


def add_row_pv(frame, value_col, out_col):
    t = frame.sort_values([RUN_COL, MP_COL, YEAR_COL])
    g = t.groupby([RUN_COL, MP_COL], sort=False)
    mid = 0.5 * t[value_col] + 0.5 * g[value_col].shift(-1).fillna(0)
    disc = g["Interest Rate"].transform(lambda s: ((1 + s / 100) ** -1).cumprod())
    frame[out_col] = (mid * disc).reindex(frame.index)
    return frame

# COMMAND ----------

# MAGIC %md
# MAGIC # 2. The modelled quantity and the inputs
# MAGIC
# MAGIC ## 2.1 Why `ln(1 + VaR)`, and not `VaR` or `ln(VaR)`
# MAGIC
# MAGIC - The models fit **`ln(1 + VaR)`**, the same `ln(1 + x)` transform used for the cashflow fields.
# MAGIC - A prediction is turned back into capital by `VaR = EXP(prediction) × S − 1`, with `S` a small correction factor (Section 3.3).
# MAGIC
# MAGIC **Why not VaR itself**
# MAGIC
# MAGIC - VaR is very skewed (exploratory notebook, Chart 1). A fit on the capital scale is dominated by the largest values and fits small ones poorly.
# MAGIC - VaR moves in proportion to its drivers: straight bands on the log scale, fans on the capital scale (exploratory Charts 2, 8 and 9).
# MAGIC - A formula on the capital scale can give negative capital. On the log scale it cannot.
# MAGIC
# MAGIC **Why `ln(1 + VaR)` rather than `ln(VaR)` (used in the earlier work)**
# MAGIC
# MAGIC - Accuracy does not decide it. `ln(VaR)` is slightly more accurate: about 0.1–0.3 points of mean error for the final model, up to 0.7 for Part 1 alone (Sections 4.4 and 6.5).
# MAGIC - We use `ln(1 + VaR)` for robustness and consistency:
# MAGIC   1. **Defined for every VaR ≥ 0.** `ln(VaR)` fails at zero and is extreme for tiny values. The smallest VaR here is 1.29, but future data may contain zeros.
# MAGIC   2. **Same as the inputs.** Every driver is `ln(1 + max(x, 0))` because the drivers contain genuine zeros. In Excel it is the same `LN(1 + …)` and `EXP(…) − 1` pattern throughout.
# MAGIC   3. **Less weight on tiny values.** A 1% change in VaR moves `ln(1 + VaR)` by `0.01 × VaR / (1 + VaR)`, a little less for the smallest values (table below). Rows with VaR below 10 are 1.4% of rows and about 0.01% of capital.
# MAGIC - For all but the smallest values the two are practically the same.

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
# MAGIC ## 2.2 Inputs
# MAGIC
# MAGIC **Cashflow fields (drivers):** seven fields, each entered as `ln(1 + max(x, 0))`. Sums at risk are end-of-year values.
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
# MAGIC **Rating factors (Part 2 only):** Contract_Type, Premium Segment, Benefit Type, entry Age, OccClass, Sex, Smoker.
# MAGIC
# MAGIC - Two-level factors are coded 0/1; Age and OccClass enter as numbers (coding in Section 5.1).
# MAGIC
# MAGIC **Not inputs of the final model:** Deferred Period, Benefit Period, Term, Year, Term Remaining, attained age, `Weight`, `Count`.
# MAGIC
# MAGIC **Used only by the alternatives in Section 6.7**
# MAGIC
# MAGIC - `ln(Term Remaining)`, only inside a Reviewable discount. It measures the time left to reprice (exploratory Chart 5).
# MAGIC - Six ratios of the drivers. Each is the difference of two `ln(1 + x)` drivers, so it does not depend on policy size. They stand in for deferred period:
# MAGIC
# MAGIC | Input | Definition | Measures |
# MAGIC |---|---|---|
# MAGIC | `r_inc` | `ln_Active_Sick_Move − ln_SAR_Active` | new claims ÷ active sum at risk |
# MAGIC | `r_sick_act` | `ln_SAR_Sick − ln_SAR_Active` | claims in payment ÷ active exposure |
# MAGIC | `r_rec` | `ln_Sick_Recovery − ln_SAR_Sick` | recoveries ÷ claims in payment |
# MAGIC | `r_clm_prem` | `ln_PV_Claims − ln_PV_Premiums` | future claims ÷ future premiums |
# MAGIC | `r_cc_clm` | `ln_PV_Commuted − ln_PV_Claims` | commuted claims ÷ claims |
# MAGIC | `r_cc_prem` | `ln_PV_Commuted − ln_PV_Premiums` | commuted claims ÷ premiums |
# MAGIC
# MAGIC **Identifiers**
# MAGIC
# MAGIC - Policy: pricing `Run` + `MP_ID`. Its Guaranteed and Reviewable scenarios always stay together when data are split.
# MAGIC - Scenario path: `ERC_Run` + `MP_ID`, one row per year. Used for present values.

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
# Rating factors for Part 2 and how each becomes a number: (level coded 0, level coded 1); None = used as a number
FACTOR_CODING = {"Contract_Type": ("Guaranteed", "Reviewable"), "Premium Segment": ("NLP", "RP"),
                 "Benefit Type": ("Escalating", "Level"), "Sex": ("F", "M"), "Smoker": ("N", "S"),
                 "Age": None, "OccClass": None}
RATING_FACTORS = list(FACTOR_CODING)
REPORT_ONLY = ["DefPeriod", "Benefit Period"]          # never predictors
TREE_FEATURES = NUMERIC_FEATURES + [f"code_{c}" for c in RATING_FACTORS]
EXCLUDED_PREDICTORS = ["Term", "Year", "Term Remaining", "Attained Age", "Weight", "Count"] + RP_ONLY_FIELDS + REPORT_ONLY
RATIO_DEFS = {"r_inc": ("ln_Active_Sick_Move", "ln_SAR_Active"), "r_sick_act": ("ln_SAR_Sick", "ln_SAR_Active"),
             "r_rec": ("ln_Sick_Recovery", "ln_SAR_Sick"), "r_clm_prem": ("ln_PV_Claims", "ln_PV_Premiums"),
             "r_cc_clm": ("ln_PV_Commuted", "ln_PV_Claims"), "r_cc_prem": ("ln_PV_Commuted", "ln_PV_Premiums")}
RATIO_FEATURES = list(RATIO_DEFS)
DISCOUNT_FEATURES = ["ln_TR"] + RATIO_FEATURES      # Section 6.7 alternatives only
DISCOUNT_DEPTH, DISCOUNT_TREES = 3, 150


def make_features(frame):
    x = frame.copy()
    for out_col, src in LOG1P_FEATURES.items():
        x[out_col] = np.log1p(pd.to_numeric(x[src], errors="coerce").clip(lower=0))
    for c in RATING_FACTORS + REPORT_ONLY:
        x[c] = x[c].astype(str).str.strip()
    for c, coding in FACTOR_CODING.items():
        if coding is None:
            x[f"code_{c}"] = pd.to_numeric(x[c], errors="raise").astype(float)
        else:
            unknown = set(x[c]) - set(coding)
            if unknown:
                raise ValueError(f"{c}: unexpected levels {unknown}; update FACTOR_CODING.")
            x[f"code_{c}"] = (x[c] == coding[1]).astype(float)
    x["Scenario_ID"] = x[RUN_COL].astype(str) + "_" + x[MP_COL].astype(str)
    x["Policy_ID"] = x[PRICING_RUN_COL].astype(str) + "_" + x[MP_COL].astype(str)
    for out_col, (a_, b_) in RATIO_DEFS.items():
        x[out_col] = x[a_] - x[b_]
    x["ln_TR"] = np.log(x["Term Remaining"])                # Reviewable discount alternative only
    x["Year band"] = pd.cut(x[YEAR_COL], [0, 1, 5, 10, 25, 40], labels=["1", "2-5", "6-10", "11-25", "26-40"]).astype(str)
    return x.sort_values(["Scenario_ID", YEAR_COL]).reset_index(drop=True)


model_data = make_features(data)
assert not set(EXCLUDED_PREDICTORS) & set(NUMERIC_FEATURES + RATING_FACTORS + TREE_FEATURES)
model_data["Y_LOG"] = np.log1p(model_data[TARGET_COL])
print("Drivers:", NUMERIC_FEATURES)
print("Rating factors (Part 2 only):", RATING_FACTORS)
print("Reporting only:", REPORT_ONLY)
print(f"{model_data['Policy_ID'].nunique()} policies, {model_data['Scenario_ID'].nunique()} scenario paths, {len(model_data):,} projection rows")

# COMMAND ----------

# MAGIC %md
# MAGIC # 3. How the models are tested
# MAGIC
# MAGIC ## 3.1 Error measures
# MAGIC
# MAGIC - Every model is judged on data **not used to fit it**.
# MAGIC - All measures are errors of VaR itself, not of its log.
# MAGIC
# MAGIC | Measure | Definition | Reading |
# MAGIC |---|---|---|
# MAGIC | **MAPE** (mean % error) | Average of `|predicted − actual| / actual` over all rows | Main measure. Every row counts equally. Lower is better |
# MAGIC | **Median APE** | Middle value of the same % errors | The typical row. Much lower than MAPE means a minority of rows carry large errors |
# MAGIC | **WAPE** (£-weighted % error) | `Σ |predicted − actual| / Σ actual` | Error in money. Large capital values count more |
# MAGIC | **Within ±5%** | Share of rows with % error ≤ 5% | Higher is better |
# MAGIC | **PV VaR MAPE** | % error on the PV of VaR of each scenario path (mid-year VaR, discounted with `Interest Rate`) | Errors in different years partly offset. Not a row-level measure |
# MAGIC
# MAGIC **Example:** actual 100 and 1,000, predicted 110 and 1,000. MAPE 5%, median 5%, WAPE 10 / 1,100 = 0.9%, within ±5% = 50%.
# MAGIC
# MAGIC - Section 3.4 adds the pricing tests (after the run multiplier).
# MAGIC
# MAGIC ## 3.2 Two tests
# MAGIC
# MAGIC 1. **Test A – unseen model points.**
# MAGIC    - 75% of policies fit, 25% test, balanced by deferred period (seed 42).
# MAGIC    - Each policy is kept whole, so no year of a test policy is seen in fitting.
# MAGIC 2. **Test B – unseen pricing runs (stricter).**
# MAGIC    - The 16 pricing runs are put into four groups of four; each group is predicted by a model fitted on the other twelve.
# MAGIC    - Each group is one benefit period (NRA, STIP1, STIP2, STIP5), so the model faces a benefit period it has not seen.
# MAGIC    - Part 1 terms are re-selected and trees re-grown for each group.
# MAGIC
# MAGIC **Look for:** a model better on both tests. Much better on A than B means it relies on having seen similar products.

# COMMAND ----------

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
train_data["Run_Group"] = train_data[PRICING_RUN_COL].map(RUN_GROUP)
test_data["Run_Group"] = test_data[PRICING_RUN_COL].map(RUN_GROUP)
show(run_order.groupby("Group").agg(Runs=(PRICING_RUN_COL, lambda s: ", ".join(s)), Benefit_Period=("Benefit Period", lambda s: ", ".join(sorted(set(s))))).reset_index(), "Test B: pricing-run groups (each group = the four runs of one benefit period)")


def error_measures(frame, pred):
    """The five measures of Section 3.1 for one set of predictions on `frame`."""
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
# MAGIC ## 3.3 Turning a prediction back into capital
# MAGIC
# MAGIC - `EXP` of a predicted log gives, on average, slightly too low a value.
# MAGIC - Correction: `S` = average of `EXP(residual)` over the fitting rows (Duan's smearing factor).
# MAGIC - `VaR = EXP(prediction) × S − 1`. One cell in Excel. Always calculated on fitting rows only.

# COMMAND ----------

class SimpleLinear:
    """Ordinary least squares on named columns (plus optional products). Used for the earlier-work baselines E1-E3.

    Rows with PV Commuted Claims = 0 are left out of the fit when `drop_zero_pvcc` is set (as the earlier work did).
    """
    kind = "linear"

    def __init__(self, columns, products=(), drop_zero_pvcc=False):
        self.columns, self.products, self.drop_zero_pvcc = list(columns), list(products), drop_zero_pvcc

    def fit_rows(self, df):
        return df["PV Commuted Claims"].to_numpy() != 0 if self.drop_zero_pvcc else np.ones(len(df), bool)

    def _X(self, df):
        return np.column_stack([df[c].to_numpy(float) for c in self.columns] + [df[a].to_numpy(float) * df[b].to_numpy(float) for a, b in self.products])

    def fit(self, df, y_log):
        keep = self.fit_rows(df)
        A = np.column_stack([np.ones(keep.sum()), self._X(df)[keep]])
        sol = np.linalg.lstsq(A, y_log[keep], rcond=None)[0]
        self.intercept_, self.coef_ = float(sol[0]), sol[1:]
        return self

    def predict_log(self, df):
        return self.intercept_ + self._X(df) @ self.coef_

    def formula(self):
        names = self.columns + [f"{a}×{b}" for a, b in self.products]
        return f"ln(1+VaR) = {self.intercept_:.4f} " + " ".join(f"{b:+.4f}·{n}" for b, n in zip(self.coef_, names))


def fit_and_predict(make_model, fit_df, pred_df):
    """Fit on ln(1+VaR); convert back with the smearing factor calculated on the rows used for fitting."""
    y = np.log1p(fit_df[TARGET_COL].to_numpy(float))
    m = make_model().fit(fit_df, y)
    keep = m.fit_rows(fit_df) if hasattr(m, "fit_rows") else np.ones(len(fit_df), bool)
    smear = float(np.mean(np.exp(np.clip(y[keep] - m.predict_log(fit_df)[keep], -20, 20))))
    return np.exp(np.clip(m.predict_log(pred_df), -30, 30)) * smear - 1.0, smear, m


def cv_group_predictions(make_model, df, group_col="Run_Group"):
    """Test B: predict every row from a model fitted on the other pricing-run groups (parallel over groups)."""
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
TA, TB = "A – unseen model points", "B – unseen pricing runs"
MEASURE_COLS = ["MAPE", "Median APE", "WAPE", "Within ±5%", "PV VaR MAPE"]


def evaluate(name, part, make_model):
    """Fit on the Test A training set, score the test set (Test A); then run Test B. Store predictions and measures."""
    p_a, _, fitted_models[name] = fit_and_predict(make_model, train_data, test_data)
    p_b = cv_group_predictions(make_model, model_data)
    test_a_pred[name], test_b_pred[name] = p_a, p_b
    result_rows.append({"Model": name, "Part": part, "Test": TA, **error_measures(test_data, p_a)})
    result_rows.append({"Model": name, "Part": part, "Test": TB, **error_measures(model_data, p_b)})
    print("  evaluated:", name, flush=True)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3.4 Pricing tests: errors after the run multiplier, and cross-subsidy inside a run
# MAGIC
# MAGIC **Why**
# MAGIC
# MAGIC - Pricing rescales each `ERC_Run` to the stochastic PV of VaR.
# MAGIC - A proxy 10% too high on every row of a run is harmless.
# MAGIC - A proxy 10% too high for deferred 52 and too low for deferred 1 moves capital between policyholders. This is the cross-subsidy to avoid.
# MAGIC
# MAGIC **Rescaling**
# MAGIC
# MAGIC - Run multiplier `k = Σ actual PV of VaR / Σ predicted PV of VaR` over the run's test rows.
# MAGIC - PV: mid-year VaR (`0.5 × VaR_t + 0.5 × VaR_t+1`) discounted with `Interest Rate` along each scenario path.
# MAGIC
# MAGIC **Test (i) – errors after rescaling:** the measures of Section 3.1 on rescaled predictions.
# MAGIC
# MAGIC **Test (ii) – cross-subsidy**
# MAGIC
# MAGIC - For each run and each level of a factor that varies inside it: `R = Σ rescaled predicted PV / Σ actual PV`.
# MAGIC - `R = 1.03`: that level is charged 3% too much, paid for by the rest of the run.
# MAGIC - Factors: deferred period, entry age, occupation class, sex, smoker, term remaining band (1, 2–5, 6–10, 11–25, 26–40), and term remaining band within each term (12 levels).
# MAGIC - 29 levels × 32 runs = 928 cells.
# MAGIC
# MAGIC **Tolerance**
# MAGIC
# MAGIC - A cell is flagged if `|R − 1| > 5%` **and** more than two standard errors.
# MAGIC - 5% is of the same order as the proxy's own error. Below it a separate treatment adds complexity for little benefit.
# MAGIC - The standard error allows for small counts: each cell holds 24 to 72 scenario paths, and a few paths can hold most of the capital.
# MAGIC - `SE = √(Σ (p_i − R·a_i)² × n/(n−1)) / Σ a_i`, with `p_i`, `a_i` the predicted and actual PV of path `i` in the cell.
# MAGIC
# MAGIC **Materiality**
# MAGIC
# MAGIC - Each cell shows its share of the run's PV of VaR.
# MAGIC - Capital moved, per run and factor: `½ × Σ |R − 1| × share`, the share of run capital charged to the wrong levels.
# MAGIC
# MAGIC **Test data**
# MAGIC
# MAGIC - **5-fold split by policy:** each fifth of policies is predicted by a model fitted on the other four fifths (balanced by deferred period, seed 42). Every row gets one test prediction.
# MAGIC - **Test B:** each benefit period predicted by a model that has not seen it.

# COMMAND ----------

PRICING_TOL = 0.05                          # cross-subsidy tolerance per run × level cell
N_CV_FOLDS = 5
CROSS_FACTORS = ["DefPeriod", "Age", "OccClass", "Sex", "Smoker", "TR band", "Term × TR band"]
model_data["TR band"] = pd.cut(model_data["Term Remaining"], TR_BAND_EDGES, labels=TR_BAND_LABELS).astype(str)
model_data["Term × TR band"] = "T" + model_data["Term"].astype(int).astype(str) + " " + model_data["TR band"]
TERM_TR_LEVELS = [f"T{t} {b}" for t in sorted(model_data["Term"].astype(int).unique()) for b in TR_BAND_LABELS if b in set(model_data.loc[model_data["Term"].astype(int).eq(t), "TR band"])]
model_data = add_row_pv(model_data, TARGET_COL, "pv_row")
cv_folds = StratifiedKFold(N_CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
CV_FOLD = {}
for f_, (_, te_) in enumerate(cv_folds.split(policy_table, policy_table["DefPeriod"])):
    CV_FOLD.update({p_: f_ for p_ in policy_table["Policy_ID"].iloc[te_]})
model_data["CV_Fold"] = model_data["Policy_ID"].map(CV_FOLD)
show(model_data.groupby(["CV_Fold", "DefPeriod"])["Policy_ID"].nunique().unstack().reset_index(), "5-fold cross-validation: policies per fold and deferred period")
cell_paths = pd.concat([model_data.groupby([RUN_COL, f])["Scenario_ID"].nunique() for f in CROSS_FACTORS])
print(f"Scenario paths per run × level cell: {cell_paths.min()}-{cell_paths.max()} | cells: {len(cell_paths)}")


def rescale_by_run(frame, pred):
    """Multiply each ERC_Run's predictions so that its predicted PV of VaR equals the actual. Returns (rescaled predictions, rescaled row PVs, multipliers)."""
    t = frame[[RUN_COL, MP_COL, YEAR_COL, "Interest Rate", "pv_row"]].copy()
    t["P"] = np.asarray(pred, float)
    t = add_row_pv(t, "P", "p_pv")
    k = t.groupby(RUN_COL)["pv_row"].sum() / t.groupby(RUN_COL)["p_pv"].sum()
    kk = t[RUN_COL].map(k).to_numpy()
    return t["P"].to_numpy() * kk, t["p_pv"].to_numpy() * kk, k


def cross_subsidy(frame, p_pv):
    """Ratio of rescaled predicted to actual PV of VaR for every run × factor level, with its standard error and the breach flag."""
    t = frame[[RUN_COL, "Scenario_ID", "pv_row"] + CROSS_FACTORS].assign(p_pv=p_pv)
    rows = []
    run_total = t.groupby(RUN_COL)["pv_row"].sum()
    for f in CROSS_FACTORS:
        u = t.groupby([RUN_COL, f, "Scenario_ID"])[["pv_row", "p_pv"]].sum().reset_index()
        for (run, lev), c in u.groupby([RUN_COL, f]):
            A, P, n = c["pv_row"].sum(), c["p_pv"].sum(), len(c)
            R = P / A
            se = np.sqrt(((c["p_pv"] - R * c["pv_row"]) ** 2).sum() * n / (n - 1)) / A if n > 1 else 0.0
            rows.append({RUN_COL: run, "Factor": f, "Level": str(lev), "Paths": n, "Share of run PV": A / run_total[run], "Ratio": R, "SE": se})
    x = pd.DataFrame(rows)
    x["Breach"] = ((x["Ratio"] - 1).abs() > PRICING_TOL) & ((x["Ratio"] - 1).abs() > 2 * x["SE"])
    return x


def pricing_tests(frame, pred, label):
    """Test (i) and test (ii) for one set of held-out predictions."""
    p_res, ppv, k = rescale_by_run(frame, pred)
    x = cross_subsidy(frame, ppv)
    # share of the run's PV of VaR charged to the wrong levels of a factor: ½ Σ |predicted − actual| over the levels
    moved = (x.assign(gap=(x["Ratio"] - 1).abs() * x["Share of run PV"]).groupby([RUN_COL, "Factor"])["gap"].sum() / 2)
    summary = {"Model": label, **{m: v for m, v in error_measures(frame, p_res).items() if m != "Rows"},
               "Cells": len(x), "Breaches": int(x["Breach"].sum()), "Cells outside ±5%": int(((x["Ratio"] - 1).abs() > PRICING_TOL).sum()),
               "Largest |R − 1|": float((x["Ratio"] - 1).abs().max()),
               "Capital moved, largest run × factor": float(moved.max()), "Capital moved, average run × factor": float(moved.mean()),
               "Run multiplier range": f"{k.min():.3f}–{k.max():.3f}"}
    return summary, x


def cv_fold_predictions(make_model, df, fold_col="CV_Fold"):
    """5-fold cross-validation by policy: every row predicted by a model fitted on the other four folds."""
    return cv_group_predictions(make_model, df, group_col=fold_col)

# COMMAND ----------

# MAGIC %md
# MAGIC # 4. Part 1 – a short regression formula
# MAGIC
# MAGIC ## 4.1 Starting point: the earlier models
# MAGIC
# MAGIC - Earlier work used unweighted regressions on log VaR with a few log cashflow fields.
# MAGIC - Three of them are re-fitted here as the benchmark (no rating factors):
# MAGIC
# MAGIC | | Model | Form |
# MAGIC |---|---|---|
# MAGIC | **E1** | PV Commuted Claims only | `ln(1+VaR) = a + b·ln(PVCC)` |
# MAGIC | **E2** | Earlier final proposal | adds `ln(PV Claims)` |
# MAGIC | **E3** | Best earlier linear model | adds Active→Sick, Sick Recovery and `ln(SAR Sick EOY) × ln(Sick Recovery)` |
# MAGIC
# MAGIC **Look for:** coefficients similar to the earlier work (about 0.6–0.7 on PV Commuted Claims, 0.2–0.5 on PV Claims), and errors falling as fields are added.

# COMMAND ----------

BASELINES = {
    "E1 PV Commuted Claims":        lambda: SimpleLinear(["ln_PV_Commuted"], drop_zero_pvcc=True),
    "E2 + PV Claims":               lambda: SimpleLinear(["ln_PV_Commuted", "ln_PV_Claims"], drop_zero_pvcc=True),
    "E3 + movements + interaction": lambda: SimpleLinear(["ln_PV_Commuted", "ln_PV_Claims", "ln_Active_Sick_Move", "ln_Sick_Recovery"],
                                                         products=[("ln_SAR_Sick", "ln_Sick_Recovery")], drop_zero_pvcc=True),
}
for name, make in BASELINES.items():
    _, _, m = fit_and_predict(make, train_data, test_data)
    print(f"{name}:\n   {m.formula()}\n")
    evaluate(name, "Earlier work", make)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4.2 How many terms are worth having?
# MAGIC
# MAGIC **Method**
# MAGIC
# MAGIC - Candidate terms: the 7 drivers and all 28 products of pairs (squares included), 35 in all.
# MAGIC - Terms are added one at a time: each step adds the candidate that most reduces the remaining squared error, and all coefficients are re-fitted by least squares.
# MAGIC - Fitted on `ln(1 + VaR)`, unweighted, no rating factors.
# MAGIC
# MAGIC **Choosing the number**
# MAGIC
# MAGIC - More terms always fit the fitting data better, so the number is judged on Tests A and B.
# MAGIC - In Test B the terms are re-chosen on each set of fitting runs.
# MAGIC - The table shows the share of the improvement from 1 to 35 terms achieved at each size.
# MAGIC
# MAGIC **Look for:** a steep fall over the first few terms, then a flat tail. `PART1_TERMS` (Section 0) should sit at the bend.

# COMMAND ----------

POOL = ([("linear", v, None) for v in NUMERIC_FEATURES] +
        [("product", a, b) for i, a in enumerate(NUMERIC_FEATURES) for b in NUMERIC_FEATURES[i:]])


def pool_name(t):
    kind, a, b = t
    if kind == "linear":
        return a
    return f"{a}²" if a == b else f"{a} × {b}"


def pool_matrix(df):
    cols = []
    for kind, a, b in POOL:
        v = df[a].to_numpy(float)
        cols.append(v if kind == "linear" else v * df[b].to_numpy(float))
    return np.column_stack(cols)


def forward_select(X, y, k_max):
    """Forward stepwise selection by greatest reduction in squared error (Gram-Schmidt orthogonalisation)."""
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


def ols_fit(X, y):
    A = np.column_stack([np.ones(len(X)), X])
    return np.linalg.lstsq(A, y, rcond=None)[0]


class Part1:
    """Part 1: k terms chosen by forward stepwise selection from POOL, fitted by least squares on ln(1+VaR)."""
    kind = "part1"

    def __init__(self, k=PART1_TERMS):
        self.k = k

    def fit(self, df, y_log):
        X = pool_matrix(df)
        self.selected_ = forward_select(X, y_log, self.k)
        sol = ols_fit(X[:, self.selected_], y_log)
        self.intercept_, self.coef_ = float(sol[0]), sol[1:]
        return self

    def predict_log(self, df):
        return self.intercept_ + pool_matrix(df)[:, self.selected_] @ self.coef_

    def term_table(self):
        rows = [{"Order selected": 0, "Term": "Intercept", "Type": "intercept", "Var1": "", "Var2": "", "Coefficient": self.intercept_}]
        for i, (j, b) in enumerate(zip(self.selected_, self.coef_), start=1):
            kind, a, c = POOL[j]
            rows.append({"Order selected": i, "Term": pool_name(POOL[j]), "Type": kind, "Var1": a, "Var2": c or "", "Coefficient": float(b)})
        return pd.DataFrame(rows)

    def formula(self):
        t = self.term_table()
        return "ln(1+VaR) = " + f"{t.iloc[0]['Coefficient']:.4f} " + " ".join(f"{r.Coefficient:+.4f}·{r.Term}" for r in t.iloc[1:].itertuples())


def stepwise_predictions(fit_df, val_df, ks):
    """Prediction (VaR scale) of the k-term stepwise model for every k in ks, using a single selection run."""
    y = fit_df["Y_LOG"].to_numpy()
    X, Xv = pool_matrix(fit_df), pool_matrix(val_df)
    order = forward_select(X, y, max(ks))
    out = {}
    for k in ks:
        sel = order[:k]
        b = ols_fit(X[:, sel], y)
        smear = float(np.mean(np.exp(y - (b[0] + X[:, sel] @ b[1:]))))
        out[k] = np.exp(b[0] + Xv[:, sel] @ b[1:]) * smear - 1.0
    return out


path_a = stepwise_predictions(train_data, test_data, STEPWISE_PATH)
path_b = {k: np.zeros(len(model_data)) for k in STEPWISE_PATH}
for g in sorted(model_data["Run_Group"].unique()):
    f, v = model_data[model_data["Run_Group"] != g], model_data[model_data["Run_Group"] == g]
    pb = stepwise_predictions(f.reset_index(drop=True), v.reset_index(drop=True), STEPWISE_PATH)
    for k in STEPWISE_PATH:
        path_b[k][v.index] = pb[k]
rows = []
for k in STEPWISE_PATH:
    ea, eb = error_measures(test_data, path_a[k]), error_measures(model_data, path_b[k])
    rows.append({"Terms": k, "MAPE – Test A": ea["MAPE"], "MAPE – Test B": eb["MAPE"], "WAPE – Test A": ea["WAPE"], "WAPE – Test B": eb["WAPE"],
                 "Within ±5% – Test A": ea["Within ±5%"], "Within ±5% – Test B": eb["Within ±5%"]})
stepwise_table = pd.DataFrame(rows)
k_first, k_last = STEPWISE_PATH[0], STEPWISE_PATH[-1]
for t in ("A", "B"):
    col = f"MAPE – Test {t}"
    first, last = stepwise_table.loc[stepwise_table["Terms"].eq(k_first), col].iloc[0], stepwise_table.loc[stepwise_table["Terms"].eq(k_last), col].iloc[0]
    stepwise_table[f"Share of {k_first}→{k_last}-term improvement achieved – Test {t}"] = (first - stepwise_table[col]) / (first - last)
show(stepwise_table.round(4), "Out-of-sample error by number of stepwise terms")
terms_demo = Part1(max(STEPWISE_PATH)).fit(train_data, train_data["Y_LOG"].to_numpy())
print("Order in which terms are selected (Test A training data):")
print(", ".join(f"{i + 1}. {pool_name(POOL[j])}" for i, j in enumerate(terms_demo.selected_[:10])))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 1 – Error against the number of terms
# MAGIC
# MAGIC **Question:** where does the curve bend?
# MAGIC
# MAGIC **Look for:** the end of the steep part. The dotted line is the best earlier model (E3).

# COMMAND ----------

fig, ax = plt.subplots(figsize=(9.5, 4.8))
ax.plot(stepwise_table["Terms"], stepwise_table["MAPE – Test A"] * 100, marker="o", lw=2, color=C_INK, label="Test A – unseen model points")
ax.plot(stepwise_table["Terms"], stepwise_table["MAPE – Test B"] * 100, marker="s", ls="--", lw=2, color=C_MID, label="Test B – unseen pricing runs")
e3 = [r for r in result_rows if r["Model"].startswith("E3")]
for r_, colr, lab in zip(e3, [C_INK, C_MID], ["Test A", "Test B"]):
    ax.axhline(r_["MAPE"] * 100, color=colr, ls=":", lw=1.2, label=f"Best earlier-work model (E3), {lab}")
ax.axvline(PART1_TERMS, color=C_GREY, ls="--", lw=1)
ax.text(PART1_TERMS + 0.3, ax.get_ylim()[1] * 0.93, f"{PART1_TERMS} terms", color=C_GREY, fontsize=9)
ax.set(xlabel="Number of stepwise terms (plus intercept)", ylabel="MAPE (%)", title="Chart 1 – Error against number of Part 1 terms (dotted = best earlier-work model E3)")
ax.legend()
save_chart(fig, "stepwise_terms")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation**
# MAGIC
# MAGIC - 1 → 5 terms cuts mean error from 27.2% to 13.5% (Test A) and 31.3% to 16.6% (Test B).
# MAGIC - That is 78% and 81% of the improvement from all 35 terms, using 5 of them.
# MAGIC - After 5 terms the curve flattens: a sixth term gains 0.4 points (A) and 0.3 (B). All 35 terms reach only 9.5% and 13.2%.
# MAGIC - Test B is not perfectly smooth (4 terms slightly worse than 3) because terms are re-chosen each time.
# MAGIC - **Five terms is the bend.** It already beats E3 (16.4% and 17.8%).
# MAGIC - Terms in order: PV Commuted Claims × PV Claims, Sick Recovery², SAR Sick × Sick Recovery, PV Claims, PV Commuted Claims.
# MAGIC - What is left is curvature and segment effects, which is Part 2's job.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4.3 The Part 1 formula
# MAGIC
# MAGIC - Fitted on the Test A fitting policies, compared with the earlier models on both tests.
# MAGIC - The final model is re-fitted on all data in Section 7.
# MAGIC
# MAGIC **Look for:** a one-line formula and an error clearly below E3.

# COMMAND ----------

make_part1 = lambda: Part1(PART1_TERMS)
evaluate("Part 1 (stepwise)", "Part 1", make_part1)
part1_demo = fitted_models["Part 1 (stepwise)"]
show(part1_demo.term_table().round(5), f"Part 1 formula ({PART1_TERMS} terms + intercept), fitted on the Test A training policies")
print(part1_demo.formula())
res = pd.DataFrame(result_rows)
for t in (TA, TB):
    show(res[res["Test"].eq(t)][["Model", "Part"] + MEASURE_COLS].round(4), f"Test {t}")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation**
# MAGIC
# MAGIC - Part 1 beats E3 on almost every measure.
# MAGIC   - Test A: mean error 16.4% → 13.4%, median 13.8% → 8.5%, within ±5% 18.5% → 30.8%, PV error 12.6% → 9.7%.
# MAGIC   - Test B: mean error 17.8% → 16.6%, median 15.1% → 9.7%, within ±5% 16.8% → 28.5%.
# MAGIC - WAPE barely moves (19.2% → 18.3% on A) and is slightly worse on B (22.0% → 23.0%). Part 1 helps the typical row, not the largest values.
# MAGIC - The terms include products of fields, so the coefficients are not simple elasticities. Read the formula as a whole.
# MAGIC - **Part 1 alone is not accurate enough at row level:** about 70% of rows are more than 5% out. Part 2 provides the row-level accuracy.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4.4 Check: `ln(1 + VaR)` against `ln(VaR)` for Part 1
# MAGIC
# MAGIC - The same Part 1 (same candidates, same number of terms, same tests) fitted on `ln(VaR)`.
# MAGIC - Predictions turned back with `EXP(prediction) × S`.
# MAGIC
# MAGIC **Look for:** near-identical errors; any difference in rows with VaR below 10.

# COMMAND ----------

def part1_with_target(fit_df, val_df, transform):
    """Stepwise Part 1 fitted on ln(VaR) ('log') or ln(1+VaR) ('log1p'); returns predictions on the VaR scale."""
    f = (np.log if transform == "log" else np.log1p)
    y = f(fit_df[TARGET_COL].to_numpy(float))
    X, Xv = pool_matrix(fit_df), pool_matrix(val_df)
    sel = forward_select(X, y, PART1_TERMS)
    b = ols_fit(X[:, sel], y)
    smear = float(np.mean(np.exp(y - (b[0] + X[:, sel] @ b[1:]))))
    raw = np.exp(b[0] + Xv[:, sel] @ b[1:]) * smear
    return raw if transform == "log" else raw - 1.0


def small_large_mape(frame, p):
    a = frame[TARGET_COL].to_numpy(float)
    ape = np.abs(p - a) / a
    return float(ape.mean()), float(ape[a < 10].mean()), float(ape[a >= 10].mean()), int((a < 10).sum())


rows = []
for tf, lab in (("log", "ln(VaR)"), ("log1p", "ln(1+VaR)")):
    pa = part1_with_target(train_data, test_data, tf)
    pb = np.zeros(len(model_data))
    for g in sorted(model_data["Run_Group"].unique()):
        f_, v_ = model_data[model_data["Run_Group"] != g], model_data[model_data["Run_Group"] == g]
        pb[v_.index] = part1_with_target(f_.reset_index(drop=True), v_.reset_index(drop=True), tf)
    for tname, fr, p in ((TA, test_data, pa), (TB, model_data, pb)):
        m_all, m_small, m_large, n_small = small_large_mape(fr, p)
        em = error_measures(fr, p)
        rows.append({"Target": lab, "Test": tname, "MAPE": m_all, "MAPE, VaR < 10": m_small, "MAPE, VaR ≥ 10": m_large,
                     "Rows with VaR < 10": n_small, "WAPE": em["WAPE"], "Within ±5%": em["Within ±5%"]})
target_check = pd.DataFrame(rows)
show(target_check.round(4), "Part 1 fitted on ln(VaR) versus ln(1+VaR)")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation**
# MAGIC
# MAGIC - `ln(VaR)` is slightly better for Part 1: 12.8% against 13.5% (A), 16.4% against 16.6% (B).
# MAGIC - The difference is mostly in rows with VaR below 10 (218 rows in A, 809 in B): 40% against 50% on A.
# MAGIC - For VaR of 10 or more, the two are within 0.5 points.
# MAGIC - So accuracy does not favour `ln(1 + VaR)`. It is kept for robustness and consistency (Section 2.1), at a small cost.
# MAGIC - Section 6.5 repeats this for the final model.

# COMMAND ----------

# MAGIC %md
# MAGIC # 5. Part 2 – decision trees on what Part 1 misses
# MAGIC
# MAGIC ## 5.1 What Part 2 is
# MAGIC
# MAGIC - **A decision tree** asks a few yes/no questions about a row ("is `ln_PV_Commuted` ≤ 4.1?", "is it Reviewable?") and ends in a leaf holding a number.
# MAGIC - **Boosting:** trees are built one after another. Each new tree is fitted to what is still wrong after Part 1 and the earlier trees. Its leaf values are added, scaled down by a learning rate.
# MAGIC - Prediction: `ln(1+VaR) = Part 1 + learning rate × (tree 1 + … + tree N)`, then `VaR = EXP(·) × S − 1`.
# MAGIC
# MAGIC **Why it suits this task**
# MAGIC
# MAGIC - Each tree is a set of `IF` rules with thresholds. It goes straight into Excel. No hidden weights.
# MAGIC - Trees pick up curvature and interactions between fields and rating factors, which a 5-term formula cannot.
# MAGIC - Repeatable: every tree sees every row, settings are fixed, the seed only breaks ties.
# MAGIC
# MAGIC **Inputs:** the seven drivers and the seven rating factors coded as numbers (table below). Not Deferred Period or Benefit Period.
# MAGIC
# MAGIC **Settings (Section 0):** `N_TREES` trees, learning rate `TREE_LEARNING_RATE`, at least `TREE_MIN_LEAF` rows per leaf.
# MAGIC
# MAGIC - Only the **depth** is varied. Depth *d* means up to *d* questions in a row and up to `2^d` leaves.
# MAGIC - Depth sets how much interaction a tree can capture, and how many rules to audit (`N_TREES × 2^d`).

# COMMAND ----------

coding_table = pd.DataFrame([{"Tree input": f"code_{c}", "Source field": c,
                              "Coding": (f"{coding[0]} = 0, {coding[1]} = 1" if coding else "the field's numeric value")}
                             for c, coding in FACTOR_CODING.items()] +
                            [{"Tree input": v, "Source field": LOG1P_FEATURES[v], "Coding": "ln(1 + max(x, 0))"} for v in NUMERIC_FEATURES])
show(coding_table, "Inputs to the trees and how each is coded")


class Part1PlusTrees:
    """Part 1 (k stepwise terms) plus a boosted-tree correction of depth `depth` fitted to the Part 1 residual."""
    kind = "part1_trees"

    def __init__(self, depth, k=PART1_TERMS, n_trees=N_TREES, learning_rate=TREE_LEARNING_RATE, min_leaf=TREE_MIN_LEAF):
        self.depth, self.k, self.n_trees, self.learning_rate, self.min_leaf = depth, k, n_trees, learning_rate, min_leaf

    def fit(self, df, y_log):
        self.part1_ = Part1(self.k).fit(df, y_log)
        resid = y_log - self.part1_.predict_log(df)
        self.gb_ = GradientBoostingRegressor(loss="squared_error", n_estimators=self.n_trees, learning_rate=self.learning_rate,
                                             max_depth=self.depth, min_samples_leaf=self.min_leaf, subsample=1.0, max_features=None,
                                             init="zero", random_state=TREE_SEED).fit(df[TREE_FEATURES].to_numpy(float), resid)
        return self

    def predict_log(self, df):
        return self.part1_.predict_log(df) + self.gb_.predict(df[TREE_FEATURES].to_numpy(float))

    def n_rules(self):
        return int(sum(e[0].tree_.n_leaves for e in self.gb_.estimators_))

    def tree_table(self):
        """One row per tree node: the complete rule set (also exported to Excel)."""
        rows = []
        for t_no, est in enumerate(self.gb_.estimators_[:, 0], start=1):
            tr = est.tree_
            for node in range(tr.node_count):
                leaf = tr.children_left[node] == -1
                rows.append({"Tree": t_no, "Node": node, "Is_Leaf": bool(leaf),
                             "Feature": "" if leaf else TREE_FEATURES[tr.feature[node]],
                             "Threshold": np.nan if leaf else float(tr.threshold[node]),
                             "Left_Node": -1 if leaf else int(tr.children_left[node]),
                             "Right_Node": -1 if leaf else int(tr.children_right[node]),
                             "Leaf_Value": float(tr.value[node, 0, 0]) if leaf else np.nan})
        return pd.DataFrame(rows)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5.2 Comparing tree depths
# MAGIC
# MAGIC - Deeper trees fit Test A better but have more rules and may describe seen product designs too closely. Test B exposes that.
# MAGIC
# MAGIC **Look for:** where Test B stops improving; a widening gap between A and B; the number of rules.
# MAGIC
# MAGIC - The depth rule (Section 5.3) uses the worse of the two tests, so a depth cannot win on Test A alone.

# COMMAND ----------

for d in TREE_DEPTHS:
    evaluate(f"Part 1 + trees, depth {d}", "Part 1 + trees", (lambda d=d: Part1PlusTrees(d)))
results = pd.DataFrame(result_rows)
depth_rows = []
for d in TREE_DEPTHS:
    nm = f"Part 1 + trees, depth {d}"
    ra = results[(results["Model"].eq(nm)) & (results["Test"].eq(TA))].iloc[0]
    rb = results[(results["Model"].eq(nm)) & (results["Test"].eq(TB))].iloc[0]
    depth_rows.append({"Depth": d, "Rules (leaves)": fitted_models[nm].n_rules(),
                       "MAPE – Test A": ra["MAPE"], "MAPE – Test B": rb["MAPE"], "Worse of the two": max(ra["MAPE"], rb["MAPE"]),
                       "Median APE – A": ra["Median APE"], "Median APE – B": rb["Median APE"],
                       "WAPE – A": ra["WAPE"], "WAPE – B": rb["WAPE"],
                       "Within ±5% – A": ra["Within ±5%"], "Within ±5% – B": rb["Within ±5%"],
                       "PV VaR MAPE – A": ra["PV VaR MAPE"], "PV VaR MAPE – B": rb["PV VaR MAPE"]})
depth_table = pd.DataFrame(depth_rows)
p1a = results[(results["Model"].eq("Part 1 (stepwise)")) & (results["Test"].eq(TA))].iloc[0]
p1b = results[(results["Model"].eq("Part 1 (stepwise)")) & (results["Test"].eq(TB))].iloc[0]
print(f"Reference – Part 1 alone: MAPE Test A {p1a['MAPE']:.4f} | Test B {p1b['MAPE']:.4f}")
show(depth_table.round(4), "Part 1 + boosted trees by tree depth")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 2 – Error and number of rules by tree depth
# MAGIC
# MAGIC **Look for:** Test A falling steadily while Test B flattens; grey bars are the number of rules.

# COMMAND ----------

fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
ax = axes[0]
ax.plot(depth_table["Depth"], depth_table["MAPE – Test A"] * 100, marker="o", lw=2, color=C_INK, label="Test A – unseen model points")
ax.plot(depth_table["Depth"], depth_table["MAPE – Test B"] * 100, marker="s", ls="--", lw=2, color=C_MID, label="Test B – unseen pricing runs")
ax.axhline(p1a["MAPE"] * 100, color=C_INK, ls=":", lw=1.2, label="Part 1 alone, Test A")
ax.axhline(p1b["MAPE"] * 100, color=C_MID, ls=":", lw=1.2, label="Part 1 alone, Test B")
ax.set(xlabel="Tree depth", ylabel="MAPE (%)", title="Mean error by depth (dotted = Part 1 alone)")
ax.set_ylim(0, None)
ax.legend(loc="lower left")
ax = axes[1]
ax.plot(depth_table["Depth"], depth_table["Within ±5% – A"] * 100, marker="o", lw=2, color=C_INK, label="Test A")
ax.plot(depth_table["Depth"], depth_table["Within ±5% – B"] * 100, marker="s", ls="--", lw=2, color=C_MID, label="Test B")
ax.set(xlabel="Tree depth", ylabel="Projections within ±5% (%)", title="Share within ±5% by depth")
ax2 = ax.twinx()
bars = ax2.bar(depth_table["Depth"], depth_table["Rules (leaves)"], width=0.5, color="#c8c8c8", alpha=0.6, label="Rules (leaves), right axis")
ax2.set_ylabel("Rules (leaves) in the model", color=C_GREY)
ax2.grid(False)
h1, l1 = ax.get_legend_handles_labels()
ax.legend(h1 + [bars], l1 + ["Rules (leaves), right axis"], loc="upper left")
ax.set_zorder(ax2.get_zorder() + 1)
ax.patch.set_visible(False)
fig.suptitle("Chart 2 – Boosted-tree depth: accuracy and size", y=1.02)
save_chart(fig, "tree_depth")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation**
# MAGIC
# MAGIC - Both tests improve at every depth.
# MAGIC   - Test A: 9.9% (depth 1) to 3.2% (depth 6). Test B: 14.3% to 9.8%. Part 1 alone: 13.5% and 16.6%.
# MAGIC   - Within ±5%: Test A 31% (Part 1) → 42% (depth 1) → 80% (depth 6); Test B 29% → 35% → 45%.
# MAGIC - Gains shrink with depth:
# MAGIC   - Each extra level gains 2.5, 1.4, 1.2, 1.0, 0.6 points on A but 1.5, 1.3, 0.9, 0.7, 0.3 on B.
# MAGIC   - Depth 5 → 6 adds 73% more rules (5,461 → 9,469) for 0.3 points on B.
# MAGIC - The gap between tests widens (4.4 points at depth 1, 6.6 at depth 6). Test B is the better guide to a new product design.
# MAGIC - The rule (Section 5.3) proposes depth 6: lowest worse-of-two error; depth 5 misses the 0.25-point margin by 0.01.
# MAGIC - If a smaller rule set matters more than a third of a point on Test B, depth 4 (about 2,950 rules) or 5 are reasonable.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5.3 Choose the tree depth – **your input**
# MAGIC
# MAGIC - Set `CHOSEN_TREE_DEPTH` in the next cell. Everything after it uses that depth.
# MAGIC - `None`: use the recommended depth.
# MAGIC   - Lowest worse-of-two-tests MAPE.
# MAGIC   - If a shallower depth is within 0.25 points, the shallower one is used (fewer rules).
# MAGIC - Or set any depth in `TREE_DEPTHS` (for example `3`).

# COMMAND ----------

# >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>  SET THE TREE DEPTH HERE  <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
CHOSEN_TREE_DEPTH = 6           # chosen by the model owner; None = use the recommendation below
# >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>

best_worse = depth_table["Worse of the two"].min()
RECOMMENDED_DEPTH = int(depth_table.loc[depth_table["Worse of the two"] <= best_worse + 0.0025, "Depth"].min())
if CHOSEN_TREE_DEPTH is None:
    FINAL_DEPTH, depth_source = RECOMMENDED_DEPTH, "recommended by the rule (CHOSEN_TREE_DEPTH is None)"
else:
    if CHOSEN_TREE_DEPTH not in TREE_DEPTHS:
        raise ValueError(f"CHOSEN_TREE_DEPTH must be one of {TREE_DEPTHS} or None.")
    FINAL_DEPTH, depth_source = int(CHOSEN_TREE_DEPTH), "set by you"
FINAL_NAME = f"Part 1 + trees, depth {FINAL_DEPTH}"
chosen_row = depth_table[depth_table["Depth"].eq(FINAL_DEPTH)].round(4)
print(f"Recommended depth by the rule: {RECOMMENDED_DEPTH}")
print(f"Final model: depth {FINAL_DEPTH} ({depth_source}) – '{FINAL_NAME}'")
show(chosen_row, "Chosen depth")
BEST_EARLIER = (results[results["Part"].eq("Earlier work")].groupby("Model")["MAPE"].max().idxmin())
print("Best earlier-work model (the 'before' in Section 6):", BEST_EARLIER)

# COMMAND ----------

# MAGIC %md
# MAGIC # 6. Results of the chosen model
# MAGIC
# MAGIC - Three models, all on data not used to fit them:
# MAGIC   - **Before:** best earlier model.
# MAGIC   - **Part 1** alone.
# MAGIC   - **After:** final model (Part 1 + trees at the chosen depth).
# MAGIC - Tables shown for Test A; Test B tables are exported to CSV.
# MAGIC
# MAGIC ## 6.1 Overall accuracy

# COMMAND ----------

BEFORE, MID, AFTER = BEST_EARLIER, "Part 1 (stepwise)", FINAL_NAME
final_compare = results[results["Model"].isin([BEFORE, MID, AFTER])].copy()
final_compare["Model"] = final_compare["Model"].map({BEFORE: f"Before: {BEFORE}", MID: "Part 1 alone", AFTER: f"After: {AFTER}"})
order = {f"Before: {BEFORE}": 0, "Part 1 alone": 1, f"After: {AFTER}": 2}
final_compare = final_compare.sort_values(["Test", "Model"], key=lambda s: s.map(order) if s.name == "Model" else s)
for t in (TA, TB):
    show(final_compare[final_compare["Test"].eq(t)][["Model"] + MEASURE_COLS].round(4), f"Test {t}")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation**
# MAGIC
# MAGIC - **Test A** (before → Part 1 → final):
# MAGIC   - Mean error 16.4% → 13.4% → **3.2%**; median 13.8% → 8.5% → 2.3%.
# MAGIC   - WAPE 19.2% → 18.3% → 3.9%; within ±5% 18.5% → 30.8% → **79.5%**; PV error 12.6% → 9.7% → 2.1%.
# MAGIC   - Part 2 does almost all the work at row level.
# MAGIC - **Test B** (new pricing runs, harder):
# MAGIC   - Mean error 17.8% → 16.6% → **9.8%**; median 15.1% → 9.7% → 5.9%.
# MAGIC   - WAPE 22.0% → 23.0% → 13.4%; within ±5% 16.8% → 28.5% → 45.2%; PV error 13.7% → 11.6% → 6.1%.
# MAGIC - Final model is better on every measure and both tests.
# MAGIC - Quote Test A for model points like the fitting data; Test B for a new product design (typical row about 6% out).

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6.2 Where is the error?
# MAGIC
# MAGIC **Question:** does the model track the stochastic result across the whole range, and is any projection year worse? (Year is used only to look at errors.)
# MAGIC
# MAGIC **Look for:**
# MAGIC
# MAGIC - Chart 3: points on the diagonal. A fan or curve means size-dependent error.
# MAGIC - Chart 4: a low, flat line. Spikes mark years handled badly.

# COMMAND ----------

pred_A = {"Before": test_a_pred[BEFORE], "Part 1": test_a_pred[MID], "After": test_a_pred[AFTER]}
fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), sharex=True, sharey=True)
lo, hi = float(np.log10(test_data[TARGET_COL].min())), float(np.log10(test_data[TARGET_COL].max()))
for ax, (lab, p), nm in zip(axes, pred_A.items(), [BEFORE, MID, AFTER]):
    hb = ax.hexbin(np.log10(test_data[TARGET_COL]), np.log10(np.maximum(p, 1e-3)), gridsize=60, bins="log", cmap="Blues", mincnt=1, extent=(lo, hi, lo, hi))
    ax.plot([lo, hi], [lo, hi], color=C_INK, lw=1.2, ls="--")
    ax.set(xlabel="Actual VaR, log10", title=f"{nm if lab == 'Part 1' else lab + ': ' + nm}\nMAPE {error_measures(test_data, p)['MAPE']:.1%}")
    ax.grid(False)
axes[0].set_ylabel("Predicted VaR, log10")
fig.colorbar(hb, ax=list(axes), label="Projections per hexagon", fraction=0.02)
fig.suptitle("Chart 3 – Predicted against actual VaR, Test A (dashed line = perfect)", y=1.01)
save_chart(fig, "actual_vs_predicted")

fig, ax = plt.subplots(figsize=(9.5, 4.5))
for lab, p, colr, ls_ in [("Before: " + BEFORE, pred_A["Before"], "#b0b0b0", ":"), ("Part 1 alone", pred_A["Part 1"], C_MID, "--"), ("After: " + AFTER, pred_A["After"], C_INK, "-")]:
    ape = pd.Series(np.abs(p - test_data[TARGET_COL].to_numpy()) / test_data[TARGET_COL].to_numpy()).groupby(test_data[YEAR_COL].to_numpy()).mean() * 100
    ax.plot(ape.index, ape.values, lw=2, color=colr, ls=ls_, label=lab)
ax.set(xlabel="Projection year", ylabel="MAPE (%)", title="Chart 4 – Mean absolute % error by projection year, Test A")
ax.legend()
save_chart(fig, "error_by_year")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation**
# MAGIC
# MAGIC - **Chart 3:**
# MAGIC   - Earlier model: wide scatter.
# MAGIC   - Part 1: tighter in the middle, over-predicts below about 30.
# MAGIC   - Final model: on the diagonal from about 2 to 11,000, no fan or curve.
# MAGIC - **Chart 4:**
# MAGIC   - Earlier model and Part 1 spike in years 10, 25 and 40 (up to 23%, 27% and about 50%): the last years of each term, when capital is small.
# MAGIC   - Final model: 2.6% to 4.7% in every year up to 39, 6.2% in year 40.
# MAGIC - Both charts are Test A; Test B is 9.8% (Section 6.1). Treat Test A as the best case.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6.3 Accuracy by Deferred Period, Benefit Period and other levels
# MAGIC
# MAGIC **Question:** does an average hide bad segments? Deferred Period and Benefit Period are not inputs, so this tests whether the other inputs carry their effects.
# MAGIC
# MAGIC - Shown for all business, Guaranteed and Reviewable, and RP and NLP.
# MAGIC
# MAGIC **Look for:** *After* below *Before* in every cell; any exceptions; systematic gaps between Guaranteed and Reviewable or RP and NLP. Small cells are noisy (row counts shown).

# COMMAND ----------

SCOPES = {"All business": lambda d: np.ones(len(d), bool), "Guaranteed": lambda d: d["Contract_Type"].eq("Guaranteed").to_numpy(),
          "Reviewable": lambda d: d["Contract_Type"].eq("Reviewable").to_numpy(), "RP": lambda d: d["Premium Segment"].eq("RP").to_numpy(),
          "NLP": lambda d: d["Premium Segment"].eq("NLP").to_numpy()}
CUTS = ["DefPeriod", "Benefit Period", "Benefit Type", "OccClass", "Age", "Sex", "Smoker", "Year band"]
VARIANTS = ("Before", "Part 1", "After")


def segment_table(frame, preds):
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
                for lab in VARIANTS:
                    p = preds[lab][m]
                    ape = np.abs(p - a) / a
                    row[f"MAPE {lab}"] = float(ape.mean())
                    row[f"WAPE {lab}"] = float(np.abs(p - a).sum() / a.sum())
                    row[f"Within ±5% {lab}"] = float((ape <= 0.05).mean())
                rows.append(row)
    return pd.DataFrame(rows)


seg_A = segment_table(test_data, {"Before": test_a_pred[BEFORE], "Part 1": test_a_pred[MID], "After": test_a_pred[AFTER]})
seg_B = segment_table(model_data, {"Before": test_b_pred[BEFORE], "Part 1": test_b_pred[MID], "After": test_b_pred[AFTER]})
for scope in SCOPES:
    show(seg_A[seg_A["Scope"].eq(scope)].drop(columns="Scope").round(4), f"Test A – {scope}: Before ({BEFORE}), Part 1 alone, After ({AFTER})", n=80)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 5 – Deferred Period and Benefit Period: Guaranteed against Reviewable, RP against NLP
# MAGIC
# MAGIC - Light bars: earlier model. Solid bars: final model. Colours separate the two groups compared.
# MAGIC
# MAGIC **Look for:** solid bars well below light bars; the two groups at similar heights.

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
fig.suptitle("Chart 5 – MAPE by Deferred Period and Benefit Period, before and after, Test A", y=1.0)
fig.tight_layout()
save_chart(fig, "dp_bp_by_group")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 6 – Final model error for every group and level
# MAGIC
# MAGIC **Look for:** a uniformly light map. Dark cells need review; a dark row means one group is worse.

# COMMAND ----------

hm = seg_A[(seg_A["Cut"].ne("(all rows)")) & (seg_A["Rows"] >= 50)].copy()
hm["Level"] = hm["Cut"] + " = " + hm["Segment"].astype(str)
hm["Segment"] = hm["Segment"].astype(str)
YEAR_BAND_ORDER = ["1", "2-5", "6-10", "11-25", "26-40"]
def _level_key(cut, seg):
    if cut == "Year band":
        return YEAR_BAND_ORDER.index(seg) if seg in YEAR_BAND_ORDER else 99
    try:
        return float(seg)
    except ValueError:
        return seg
level_order = [f"{c} = {s}" for c in CUTS for s in sorted(hm.loc[hm["Cut"].eq(c), "Segment"].unique(), key=lambda s, c=c: _level_key(c, s))]
grid = hm.pivot(index="Scope", columns="Level", values="MAPE After").reindex(index=list(SCOPES), columns=level_order)
fig, ax = plt.subplots(figsize=(16, 3.8))
im = ax.imshow(grid.to_numpy() * 100, aspect="auto", cmap="Blues", vmin=0)
ax.set_xticks(range(grid.shape[1]))
ax.set_xticklabels(grid.columns, rotation=75, ha="right", fontsize=7)
ax.set_yticks(range(grid.shape[0]))
ax.set_yticklabels(grid.index)
ax.grid(False)
fig.colorbar(im, ax=ax, label="MAPE (%)", fraction=0.02)
ax.set_title("Chart 6 – MAPE of the final model by group and level, Test A (cells with < 50 rows left blank)")
save_chart(fig, "error_map")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation**
# MAGIC
# MAGIC **Test A – no segment worse than before**
# MAGIC
# MAGIC - Final model beats the earlier model in all 115 cells; every cell is about 2% to 4.5%.
# MAGIC - Guaranteed 3.1%, Reviewable 3.3%; RP 3.2%, NLP 3.2%.
# MAGIC - Deferred period: DP 1 4.4%, DP 13 3.0%, DP 52 2.3%.
# MAGIC - Benefit period: NRA 3.8%, STIP1 3.0%, STIP2 2.9%, STIP5 3.3%.
# MAGIC - Weakest cells: DP 1 (4.4%, 65% within ±5%), age 55 (4.1%), first projection year (4.1%), NRA (3.8%). Review these first.
# MAGIC - Reviewable is slightly worse than Guaranteed in most cells (0.2 points overall): the discount is the hardest effect.
# MAGIC - Part 1 alone is worse than the earlier model for NRA (21.9% against 16.8%) and the last projection years. Part 2 fixes this.
# MAGIC
# MAGIC **Test B – the real weakness**
# MAGIC
# MAGIC - Final model beats the earlier model in 110 of 115 cells. All five exceptions are **NRA** (20.0% against 19.2%; Part 1 alone 30.4%).
# MAGIC - With NRA held out nothing in the fitting data resembles it, so the model extrapolates.
# MAGIC - STIP periods: STIP2 4.3%, STIP1 7.3%, STIP5 7.6%.
# MAGIC - DP 1 is next weakest (13.2%, 23% within ±5%), against 6.9% (DP 13) and 9.2% (DP 52).
# MAGIC - For a benefit period not in the fitting runs expect 5–8% typical error, and about 20% for a design unlike any in the data.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6.4 Guaranteed against Reviewable and RP against NLP – are the gaps reproduced?
# MAGIC
# MAGIC **Question:** Reviewable capital is below Guaranteed (by deferred period and time to expiry); NLP is close to RP (exploratory Charts 5 and 7). Does the proxy reproduce these without a deferred period input?
# MAGIC
# MAGIC - Actual against predicted ratios on matched pairs, using Test B predictions so that every pair is available.
# MAGIC
# MAGIC **Look for:** predicted close to actual in every deferred period.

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
for lab, nm in [("Before", BEFORE), ("Part 1", MID), ("After", AFTER)]:
    for title, col, num, den in [("Reviewable ÷ Guaranteed", "Contract_Type", "Reviewable", "Guaranteed"), ("NLP ÷ RP", "Premium Segment", "NLP", "RP")]:
        for dp, row in pair_ratio(model_data, test_b_pred[nm], col, num, den).iterrows():
            ratio_rows.append({"Ratio": title, "Model": lab, "DefPeriod": dp, "Pairs": int(row["Pairs"]), "Median actual ratio": row["Actual ratio"],
                               "Median predicted ratio": row["Predicted ratio"]})
pair_ratios = pd.DataFrame(ratio_rows)
pair_ratios["Difference"] = pair_ratios["Median predicted ratio"] - pair_ratios["Median actual ratio"]
show(pair_ratios.round(4), "Median actual versus predicted ratios of matched pairs (Test B predictions)")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation**
# MAGIC
# MAGIC - Actual Reviewable ÷ Guaranteed: 0.867 (DP 1), 0.929 (DP 13), 0.941 (DP 52).
# MAGIC - Earlier model and Part 1 have no rating factors, so they predict 1.00 and miss the discount by 13, 7 and 6 points.
# MAGIC - Final model: 0.864, 0.921, 0.929, within 0.3, 0.8 and 1.2 points, without deferred period as an input.
# MAGIC - NLP ÷ RP: actual 0.994, 0.997, 0.998; final model 0.995, 1.002, 1.001.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6.5 Check: `ln(1 + VaR)` against `ln(VaR)` for the final model
# MAGIC
# MAGIC - Section 4.4 repeated for the final model, which is the one that matters.

# COMMAND ----------

def final_with_target(fit_df, val_df, transform):
    f = (np.log if transform == "log" else np.log1p)
    y = f(fit_df[TARGET_COL].to_numpy(float))
    m = Part1PlusTrees(FINAL_DEPTH).fit(fit_df, y)
    smear = float(np.mean(np.exp(y - m.predict_log(fit_df))))
    raw = np.exp(m.predict_log(val_df)) * smear
    return raw if transform == "log" else raw - 1.0


def _target_job(transform, which, g=None):
    with threadpool_limits(limits=1):
        if which == "A":
            return None, final_with_target(train_data, test_data, transform)
        f_, v_ = model_data[model_data["Run_Group"] != g].reset_index(drop=True), model_data[model_data["Run_Group"] == g].reset_index(drop=True)
        return model_data.index[model_data["Run_Group"] == g], final_with_target(f_, v_, transform)


jobs = [(tf, "A", None) for tf in ("log", "log1p")] + [(tf, "B", g) for tf in ("log", "log1p") for g in sorted(model_data["Run_Group"].unique())]
outs = Parallel(n_jobs=-1)(delayed(_target_job)(*j) for j in jobs)
pa, pb = {}, {"log": np.zeros(len(model_data)), "log1p": np.zeros(len(model_data))}
for (tf, which, g), (idx, p) in zip(jobs, outs):
    if which == "A":
        pa[tf] = p
    else:
        pb[tf][idx] = p
rows = []
for tf, lab in (("log", "ln(VaR)"), ("log1p", "ln(1+VaR)")):
    for tname, fr, p in ((TA, test_data, pa[tf]), (TB, model_data, pb[tf])):
        m_all, m_small, m_large, n_small = small_large_mape(fr, p)
        em = error_measures(fr, p)
        rows.append({"Target": lab, "Test": tname, "MAPE": m_all, "MAPE, VaR < 10": m_small, "MAPE, VaR ≥ 10": m_large,
                     "Rows with VaR < 10": n_small, "WAPE": em["WAPE"], "Within ±5%": em["Within ±5%"]})
target_check_final = pd.DataFrame(rows)
show(target_check_final.round(4), f"Final model (depth {FINAL_DEPTH}) fitted on ln(VaR) versus ln(1+VaR)")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation**
# MAGIC
# MAGIC - Mean error: 3.1% (`ln(VaR)`) against 3.2% (`ln(1+VaR)`) on A; 9.5% against 9.8% on B.
# MAGIC - VaR below 10: 5.7% against 5.4% on A; 36.6% against 37.5% on B.
# MAGIC - With Part 2 the choice changes accuracy by at most 0.3 points. `ln(1 + VaR)` is kept (Section 2.1).

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6.6 Pricing tests for the final model
# MAGIC
# MAGIC **Question:** after each run is rescaled to its stochastic PV of VaR, is the shape inside the run right? Tests (i) and (ii) of Section 3.4, on the 5-fold and Test B predictions.
# MAGIC
# MAGIC **Look for:**
# MAGIC
# MAGIC - Errors after rescaling against before.
# MAGIC - How many of the 928 cells are flagged.
# MAGIC - Whether flagged cells follow a run attribute or a factor level.

# COMMAND ----------

final_cv_pred = cv_fold_predictions(lambda: Part1PlusTrees(FINAL_DEPTH), model_data)
HELD_OUT = {"5-fold CV by policy": {AFTER: final_cv_pred}, "Test B – unseen pricing runs": {AFTER: test_b_pred[AFTER]}}
pricing_rows, cross_cells = [], {}
for held, preds in HELD_OUT.items():
    for nm, p in preds.items():
        raw = {f"{m} (not rescaled)": v for m, v in error_measures(model_data, p).items() if m in ("MAPE", "Median APE")}
        summ, cells = pricing_tests(model_data, p, nm)
        pricing_rows.append({"Held-out set": held, **summ, **raw})
        cross_cells[(held, nm)] = cells
pricing_final = pd.DataFrame(pricing_rows)
show(pricing_final.round(4), "Final model: test (i) errors after rescaling each run, and test (ii) cross-subsidy cells")

run_attr = model_data.groupby(RUN_COL)[["Contract_Type", "Premium Segment", "Benefit Type", "Benefit Period"]].first()
breach_tables = []
for (held, nm), cells in cross_cells.items():
    c_ = cells.join(run_attr, on=RUN_COL)
    by_factor = c_.groupby("Factor")["Breach"].sum().reindex(CROSS_FACTORS).rename(held)
    breach_tables.append(by_factor)
show(pd.concat(breach_tables, axis=1).reset_index(), "Flagged cells by factor")
for (held, nm), cells in cross_cells.items():
    c_ = cells.join(run_attr, on=RUN_COL)
    piv = c_.groupby(["Factor", "Level", "Benefit Period"])["Ratio"].median().unstack("Benefit Period")
    piv["Flagged cells"] = c_.groupby(["Factor", "Level"])["Breach"].sum()
    show(piv.reindex(CROSS_FACTORS, level=0).round(3).reset_index(), f"{held}: median ratio (rescaled predicted ÷ actual PV) over runs, by benefit period", n=40)
    show(c_.groupby(["Contract_Type", "Premium Segment", "Benefit Type"])["Breach"].sum().rename("Flagged cells").reset_index(), f"{held}: flagged cells by run attribute")
    show(c_[c_["Breach"]].assign(Dev=(c_["Ratio"] - 1).abs()).sort_values("Dev", ascending=False).drop(columns="Dev").head(10).round(3), f"{held}: largest flagged cells")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 7 – Cross-subsidy map: rescaled predicted ÷ actual PV of VaR, every run and level
# MAGIC
# MAGIC **Look for:** white cells (close to 1). Red: charged too much; blue: too little; × marks a flagged cell. Runs are sorted by benefit period.

# COMMAND ----------

level_order = [(f, l) for f in CROSS_FACTORS for l in (TR_BAND_LABELS if f == "TR band" else TERM_TR_LEVELS if f == "Term × TR band" else sorted(model_data[f].astype(str).unique(), key=lambda v: (len(v), v)))]
run_sorted = run_attr.sort_values(["Benefit Period", "Premium Segment", "Benefit Type", "Contract_Type"]).index
fig, axes = plt.subplots(1, 2, figsize=(22, 10), sharey=True)
for ax, ((held, nm), cells) in zip(axes, cross_cells.items()):
    m_ = cells.set_index([RUN_COL, "Factor", "Level"])
    grid = np.array([[m_.loc[(r_, f, l), "Ratio"] for f, l in level_order] for r_ in run_sorted])
    flag = np.array([[m_.loc[(r_, f, l), "Breach"] for f, l in level_order] for r_ in run_sorted])
    im = ax.imshow(grid, cmap="RdBu_r", vmin=0.85, vmax=1.15, aspect="auto")
    ys, xs = np.where(flag)
    ax.scatter(xs, ys, marker="x", s=25, color="black", lw=1)
    ax.set_xticks(range(len(level_order)))
    ax.set_xticklabels([f"{f} {l}" for f, l in level_order], rotation=90, fontsize=8)
    ax.set_yticks(range(len(run_sorted)))
    ax.set_yticklabels([f"{r_} {run_attr.loc[r_, 'Benefit Period']} {run_attr.loc[r_, 'Premium Segment']} {run_attr.loc[r_, 'Benefit Type'][:3]} {run_attr.loc[r_, 'Contract_Type'][:3]}" for r_ in run_sorted], fontsize=7)
    ax.set_title(held)
fig.colorbar(im, ax=axes, shrink=0.6, label="Rescaled predicted ÷ actual PV of VaR (clipped at 0.85 and 1.15)")
fig.suptitle("Chart 7 – Cross-subsidy inside each run after the run multiplier (× = flagged)", y=0.98)
save_chart(fig, "cross_subsidy_map")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation**
# MAGIC
# MAGIC **Known runs (5-fold split by policy)**
# MAGIC
# MAGIC - After rescaling: mean error 3.5% (3.2% before), median 2.8%, 76.8% within ±5%.
# MAGIC - Rescaling fixes the run total but not row errors. Run multipliers 0.969 to 1.051, set mainly by the large deferred-1, long-term cells.
# MAGIC - 55 of 928 cells flagged. Largest capital moved within one factor of a run: 1.1% of run PV (average 0.4%).
# MAGIC - Most flags hold very little capital:
# MAGIC   - 48 are term remaining cells; 34 of these are final-year cells with 0.2% of run PV or less. The largest ratio, 1.122, is one of them.
# MAGIC - Flags that carry money:
# MAGIC   - Deferred 13 in the six STIP1 runs (median 1.071, about 5% of run PV each).
# MAGIC   - 6–10 years in one STIP1 run (1.056, 15% of run PV); age 55 in one STIP1 run (1.050, 13%).
# MAGIC   - A few 2–5 and 6–10 year cells for term 10 (0.93 to 1.07, 3% to 10% of run PV).
# MAGIC - By benefit period: STIP1 26, NRA 15, STIP5 9, STIP2 5.
# MAGIC - Reviewable 34 against Guaranteed 21, all of the difference in final-year cells (23 against 11).
# MAGIC - On known runs the pooled model reproduces most shapes. It misses mainly the end of the term, where little capital is held.
# MAGIC
# MAGIC **Unseen benefit period (Test B) – the weak point**
# MAGIC
# MAGIC - After rescaling: mean error 12.5% (9.8% before); 240 cells flagged; up to 3.6% of run PV moved within one factor (average 1.0%).
# MAGIC - Flags come in blocks by benefit period: NRA 103, STIP5 69, STIP1 43, STIP2 25. Spread evenly over the other attributes (25 to 33 each).
# MAGIC   - **NRA:** too much at deferred 52 (median 1.226), 13 (1.122), age 55 (1.118) and the final year (1.36 to 1.99); too little at 2–10 years left for term 25 (0.789, 0.840) and 11–25 years for term 40 (0.895). The model gives NRA a STIP-like shape.
# MAGIC   - **STIP1:** too much at deferred 13 (1.202) and 52 (1.079).
# MAGIC   - **STIP5:** too little at deferred 13 and 52 (about 0.92) and in the last 5 years (0.89 to 0.93).
# MAGIC   - **STIP2** (middle of the range) is predicted best.
# MAGIC - Hypothesis: the cashflow fields do not carry enough about the benefit period to rebuild its shape, so the model uses the shape of the benefit periods it has seen.
# MAGIC
# MAGIC **Tolerance in practice**
# MAGIC
# MAGIC - Standard errors are small: known runs 0.1 to 8.8 points (median 0.7); Test B 0.2 to 21.9 (median 1.6).
# MAGIC - The two-standard-error rule removes 2 of 57 cells (known runs) and 19 of 259 (Test B), mostly final-year cells.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6.7 Alternatives where the shape differs between runs – built beside the final model
# MAGIC
# MAGIC **Why:** the shape inside a run differs between runs (exploratory Chart 4), and the Reviewable discount depends on deferred period and time to expiry (exploratory Charts 5 and 6).
# MAGIC
# MAGIC - Where a difference above 5% follows a usable run attribute, a separate treatment might reduce cross-subsidy.
# MAGIC - Benefit period cannot be used: it is not an input, and Test B checks the rules do not depend on it.
# MAGIC - Each alternative uses the same settings and the same test data. The final model is not changed.
# MAGIC
# MAGIC | Alternative | What changes |
# MAGIC |---|---|
# MAGIC | Separate by contract type | One model for Guaranteed runs, one for Reviewable |
# MAGIC | Separate by benefit type | One model for Level, one for Escalating (age shapes differ most) |
# MAGIC | Separate by premium segment | One model for RP, one for NLP (shapes the same; for completeness) |
# MAGIC | Guaranteed model + Reviewable discount | Final model fitted to Guaranteed runs; Reviewable = Guaranteed × `exp(d)`, with `d` a small tree model (depth 3, 150 trees) on `ln(1 + VaR_R) − ln(1 + VaR_G)`. Inputs: `ln(Term Remaining)` and the six ratios |
# MAGIC | Ratio inputs to the trees | Final model with the six ratios (Section 2.2) added to the tree inputs |

# COMMAND ----------

class SeparateModels:
    """One Part 1 + trees model per level of a run attribute."""
    kind = "separate"

    def __init__(self, col, depth):
        self.col, self.depth = col, depth

    def fit(self, df, y_log):
        self.models_ = {lev: Part1PlusTrees(self.depth).fit(df[df[self.col].eq(lev)].reset_index(drop=True), y_log[df[self.col].eq(lev).to_numpy()])
                        for lev in sorted(df[self.col].unique())}
        return self

    def predict_log(self, df):
        out = np.zeros(len(df))
        for lev, m in self.models_.items():
            sel = df[self.col].eq(lev).to_numpy()
            if sel.any():
                out[sel] = m.predict_log(df[sel].reset_index(drop=True))
        return out


class Part1PlusTreesRatios(Part1PlusTrees):
    """The final model with the scale-free ratios added to the tree inputs."""
    def fit(self, df, y_log):
        self.part1_ = Part1(self.k).fit(df, y_log)
        resid = y_log - self.part1_.predict_log(df)
        self.gb_ = GradientBoostingRegressor(loss="squared_error", n_estimators=self.n_trees, learning_rate=self.learning_rate,
                                             max_depth=self.depth, min_samples_leaf=self.min_leaf, subsample=1.0, max_features=None,
                                             init="zero", random_state=TREE_SEED).fit(df[TREE_FEATURES + RATIO_FEATURES].to_numpy(float), resid)
        return self

    def predict_log(self, df):
        return self.part1_.predict_log(df) + self.gb_.predict(df[TREE_FEATURES + RATIO_FEATURES].to_numpy(float))


class GuaranteedPlusDiscount:
    """Final model structure on Guaranteed runs; Reviewable = Guaranteed prediction + a fitted log discount."""
    kind = "g_plus_discount"

    def __init__(self, depth, disc_depth=DISCOUNT_DEPTH, disc_trees=DISCOUNT_TREES):
        self.depth, self.disc_depth, self.disc_trees = depth, disc_depth, disc_trees

    def fit(self, df, y_log):
        g = df["Contract_Type"].eq("Guaranteed").to_numpy()
        self.g_ = Part1PlusTrees(self.depth).fit(df[g].reset_index(drop=True), y_log[g])
        pair = [PRICING_RUN_COL, MP_COL, YEAR_COL]
        j = (df[g][pair + DISCOUNT_FEATURES + [TARGET_COL]]
             .merge(df[~g][pair + [TARGET_COL]], on=pair, suffixes=("_G", "_R")))
        target = np.log1p(j[f"{TARGET_COL}_R"]) - np.log1p(j[f"{TARGET_COL}_G"])
        self.d_ = GradientBoostingRegressor(loss="squared_error", n_estimators=self.disc_trees, learning_rate=TREE_LEARNING_RATE,
                                            max_depth=self.disc_depth, min_samples_leaf=TREE_MIN_LEAF, subsample=1.0,
                                            init="zero", random_state=TREE_SEED).fit(j[DISCOUNT_FEATURES].to_numpy(float), target)
        return self

    def predict_log(self, df):
        d = np.where(df["Contract_Type"].eq("Reviewable"), self.d_.predict(df[DISCOUNT_FEATURES].to_numpy(float)), 0.0)
        return self.g_.predict_log(df) + d


ALTERNATIVES = {
    "Separate by contract type": lambda: SeparateModels("Contract_Type", FINAL_DEPTH),
    "Separate by benefit type": lambda: SeparateModels("Benefit Type", FINAL_DEPTH),
    "Separate by premium segment": lambda: SeparateModels("Premium Segment", FINAL_DEPTH),
    "Guaranteed model + Reviewable discount": lambda: GuaranteedPlusDiscount(FINAL_DEPTH),
    "Ratio inputs to the trees": lambda: Part1PlusTreesRatios(FINAL_DEPTH),
}
alt_rows, alt_cells = [], {}
for held, preds in HELD_OUT.items():
    summ, cells = pricing_tests(model_data, preds[AFTER], f"Final model ({AFTER})")
    alt_rows.append({"Held-out set": held, **summ})
    alt_cells[(held, "Final model")] = cells
for nm, make in ALTERNATIVES.items():
    p_cv = cv_fold_predictions(make, model_data)
    p_b = cv_group_predictions(make, model_data)
    for held, p in (("5-fold CV by policy", p_cv), ("Test B – unseen pricing runs", p_b)):
        summ, cells = pricing_tests(model_data, p, nm)
        alt_rows.append({"Held-out set": held, **summ})
        alt_cells[(held, nm)] = cells
    print("  evaluated:", nm, flush=True)
alternatives = pd.DataFrame(alt_rows)
for held in HELD_OUT:
    show(alternatives[alternatives["Held-out set"].eq(held)].drop(columns="Held-out set").round(4), f"{held}: final model and alternatives after rescaling")
alt_bp = pd.DataFrame({nm: cells.join(run_attr, on=RUN_COL).groupby("Benefit Period")["Breach"].sum()
                       for (held, nm), cells in alt_cells.items() if held.startswith("Test B")})
show(alt_bp.reset_index(), "Test B: flagged cells by benefit period of the held-out runs")
alt_ct = pd.DataFrame({nm: cells.join(run_attr, on=RUN_COL).groupby("Contract_Type")["Breach"].sum()
                       for (held, nm), cells in alt_cells.items() if held.startswith("5-fold")})
show(alt_ct.reset_index(), "5-fold CV: flagged cells by contract type")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation**
# MAGIC
# MAGIC - **Separate by contract type:** 48 flagged cells against 55 (known runs), 225 against 240 (Test B). Mean error 3.4% against 3.5% (known), 12.9% against 12.5% (Test B). Most capital moved: same on known runs (1.1%), higher on Test B (4.3% against 3.6%). Small gain; not worth two models.
# MAGIC - **Guaranteed model + Reviewable discount:** 53 and 242 flagged against 55 and 240; up to 1.6% moved against 1.1%. No gain. The trees already capture the discount (Section 6.4).
# MAGIC - **Separate by premium segment:** worse (98 flagged, mean error 5.0% against 3.5%). Each model sees half the data.
# MAGIC - **Separate by benefit type:** a little better on counts (43 against 55; 196 against 240; Test B mean error 11.3% against 12.5%) but more capital moved (1.2% against 1.1%; 3.9% against 3.6%). Mixed.
# MAGIC - **Ratio inputs to the trees:** clearly better on known runs.
# MAGIC   - Mean error after rescaling 2.3% against 3.5%; 90.5% within ±5% against 76.8%.
# MAGIC   - 28 flagged against 55, all final-year cells with 0.2% of run PV or less. Most moved 0.7% against 1.1%. Run multipliers 0.982 to 1.019.
# MAGIC   - Test B: mean error 10.7% against 12.5%, median 5.3% against 7.9%, 162 flagged against 240 (STIP5 1 against 69, STIP2 7 against 25, STIP1 30 against 43).
# MAGIC   - But NRA is worse (124 against 103) and most moved is higher (4.0% against 3.6%).
# MAGIC   - Hypothesis: the ratios give the trees deferred period almost directly, but say nothing about an unseen long benefit period.
# MAGIC
# MAGIC **On splitting by run attribute**
# MAGIC
# MAGIC - The model's errors after rescaling do not follow contract type, premium segment or benefit type.
# MAGIC - They follow benefit period, which cannot be used. Splitting removes little cross-subsidy.
# MAGIC
# MAGIC **Decision**
# MAGIC
# MAGIC - The final model is unchanged here, so both can be compared on the same tests.
# MAGIC - The ratio-input model is the only alternative that wins on both test sets in total. It needs six extra columns, each the difference of two existing driver columns, so it stays reproducible in Excel.
# MAGIC - Recommended as the next final model, subject to building its Excel calculator and accepting the NRA result on Test B.
# MAGIC - Separate models and the explicit Reviewable discount are not recommended.

# COMMAND ----------

# MAGIC %md
# MAGIC # 7. Final model and Excel replication
# MAGIC
# MAGIC ## 7.1 The final model, fitted on all data
# MAGIC
# MAGIC - Part 1 terms re-chosen and trees re-grown on all 57,600 rows, at the depth set in Section 5.3.
# MAGIC - For one model point and year:
# MAGIC   1. `zᵢ = LN(1 + MAX(xᵢ, 0))` for the seven drivers.
# MAGIC   2. **Part 1:** `η₁ = β₀ + Σ βⱼ · termⱼ`, five terms, each a driver or a product of two.
# MAGIC   3. **Part 2:** code the rating factors (Section 5.1); each tree follows its `IF` rules to a leaf value `vₜ`; `η₂ = learning rate × Σₜ vₜ`.
# MAGIC   4. **Prediction:** `VaR = EXP(η₁ + η₂) × S − 1`.
# MAGIC - Fixed and repeatable: no random sampling; every coefficient, threshold and leaf value is frozen and exported.
# MAGIC - Excel uses only arithmetic, `LN`, `EXP`, `IF`, `SUM`, `SUMPRODUCT`.
# MAGIC - The next cell rebuilds the model **from the exported tables only** and checks it reproduces the predictions.

# COMMAND ----------

final_pred_all, SMEARING_FACTOR, final_model = fit_and_predict(lambda: Part1PlusTrees(FINAL_DEPTH), model_data, model_data)
part1_final = final_model.part1_
part1_terms = part1_final.term_table()
part1_terms["Source_Field_Var1"] = part1_terms["Var1"].map(LOG1P_FEATURES).fillna("")
part1_terms["Source_Field_Var2"] = part1_terms["Var2"].map(LOG1P_FEATURES).fillna("")
tree_nodes = final_model.tree_table()
final_parameters = pd.DataFrame([
    {"Parameter": "Model", "Value": FINAL_NAME},
    {"Parameter": "Part 1 terms (excluding intercept)", "Value": PART1_TERMS},
    {"Parameter": "Part 1 intercept (beta_0)", "Value": part1_final.intercept_},
    {"Parameter": "Number of trees", "Value": N_TREES},
    {"Parameter": "Tree depth", "Value": FINAL_DEPTH},
    {"Parameter": "Learning rate", "Value": TREE_LEARNING_RATE},
    {"Parameter": "Rules (leaves) in total", "Value": final_model.n_rules()},
    {"Parameter": "Smearing factor (S)", "Value": SMEARING_FACTOR},
    {"Parameter": "Driver transform", "Value": "z = LN(1 + MAX(x, 0))"},
    {"Parameter": "Target", "Value": "ln(1 + VaR); VaR = EXP(eta) * S - 1"},
])


def score_from_specification(frame, p1_terms, nodes, intercept, learning_rate, smear):
    """Re-implement the proxy from the exported tables only (no use of the fitted model objects)."""
    z = {v: np.log1p(pd.to_numeric(frame[src], errors="coerce").clip(lower=0).to_numpy(float)) for v, src in LOG1P_FEATURES.items()}
    feats = dict(z)
    for c, coding in FACTOR_CODING.items():
        col = frame[c].astype(str).str.strip()
        feats[f"code_{c}"] = pd.to_numeric(col).to_numpy(float) if coding is None else (col.to_numpy() == coding[1]).astype(float)
    eta1 = np.full(len(frame), intercept)
    for _, t in p1_terms[p1_terms["Type"] != "intercept"].iterrows():
        eta1 += t["Coefficient"] * (z[t["Var1"]] if t["Type"] == "linear" else z[t["Var1"]] * z[t["Var2"]])
    total = np.zeros(len(frame))
    for _, g in nodes.groupby("Tree"):
        g = g.set_index("Node")
        n_nodes = int(g.index.max()) + 1
        feat = np.array([g.loc[i, "Feature"] for i in range(n_nodes)], dtype=object)
        thr = g["Threshold"].reindex(range(n_nodes)).to_numpy(float)
        left = g["Left_Node"].reindex(range(n_nodes)).to_numpy(int)
        right = g["Right_Node"].reindex(range(n_nodes)).to_numpy(int)
        val = g["Leaf_Value"].reindex(range(n_nodes)).to_numpy(float)
        idx = np.zeros(len(frame), dtype=int)
        for _ in range(64):
            active = left[idx] != -1
            if not active.any():
                break
            go_left = np.zeros(len(frame), bool)
            for f in np.unique(feat[idx[active]]):
                m = active & (feat[idx] == f)
                go_left[m] = feats[f][m] <= thr[idx[m]]
            idx = np.where(active, np.where(go_left, left[idx], right[idx]), idx)
        total += val[idx]
    return np.exp(eta1 + learning_rate * total) * smear - 1.0


spec_check = score_from_specification(model_data, part1_terms, tree_nodes, part1_final.intercept_, TREE_LEARNING_RATE, SMEARING_FACTOR)
rel = np.abs(spec_check / final_pred_all - 1)
SPEC_MAX_REL_DIFF = float(rel.max())
SPEC_ROWS_DIFFERING = int((rel > 1e-9).sum())
if SPEC_MAX_REL_DIFF > 1e-6:
    raise AssertionError(f"Exported specification does not reproduce the model (max rel diff {SPEC_MAX_REL_DIFF:.2e}, {SPEC_ROWS_DIFFERING} rows).")
print(f"Independent re-implementation from the exported tables reproduces all {len(model_data):,} predictions; "
      f"max relative difference {SPEC_MAX_REL_DIFF:.2e}; rows differing by more than 1e-9: {SPEC_ROWS_DIFFERING}.")
show(final_parameters, "Model parameters")
show(part1_terms[["Order selected", "Term", "Coefficient"]].round(6), "Part 1 – final formula")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7.2 Excel calculator
# MAGIC
# MAGIC - `ERC_Excel_Calculator.xlsx`: 192 sample rows (every scenario × years 1, 10, 11, 25, 26, 40).
# MAGIC - Each row: inputs, drivers `z`, coded rating factors, the five Part 1 terms, one nested `IF` column per tree, then `Prediction = EXP(η₁ + learning rate × SUM(trees)) × S − 1`.
# MAGIC - Sheets `Parameters`, `Part1` and `Trees` hold the full specification.
# MAGIC - `Python_Prediction` and `Check` compare Excel with this notebook.
# MAGIC - Copy the calculator rows down to score more model points.

# COMMAND ----------

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter


def build_excel_calculator(path, sample):
    _L = get_column_letter
    wb = Workbook()
    ws_readme = wb.active
    ws_readme.title = "README"
    for i, line in enumerate([
        f"Income Protection ERC proxy – Excel calculator ({FINAL_NAME}): a {PART1_TERMS}-term stepwise regression plus {N_TREES} boosted trees of depth {FINAL_DEPTH}.",
        "Calculator: one row per model-point-year. Inputs, then z = LN(1+MAX(x,0)), then the coded rating factors, then the Part 1 terms (coefficient in row 2),",
        "then one column per tree. Each tree column is a nested IF that reads thresholds and leaf values from the Trees sheet.",
        "Eta = Part 1 intercept + SUMPRODUCT(coefficients, terms) + learning rate × SUM(trees).  Prediction = EXP(Eta) × smearing − 1.",
        "Sheets Parameters, Part1 and Trees hold the complete specification. Python_Prediction is the notebook's value; Check = relative difference.",
        "Deferred Period, Benefit Period, Term, Year, Weight and Count are not predictors; Year and Term are shown only to identify the row.",
    ], start=1):
        ws_readme.cell(row=i, column=1, value=line)

    ws_p = wb.create_sheet("Parameters")
    ws_p.append(["Parameter", "Value"])
    ws_p.append(["Part 1 intercept", float(part1_final.intercept_)])      # B2
    ws_p.append(["Smearing", float(SMEARING_FACTOR)])                      # B3
    ws_p.append(["Learning rate", float(TREE_LEARNING_RATE)])              # B4
    ws_p.append(["Tree depth", int(FINAL_DEPTH)])
    ws_p.append(["Number of trees", int(N_TREES)])
    ws_1 = wb.create_sheet("Part1")
    ws_1.append(list(part1_terms.columns))
    for _, row in part1_terms.iterrows():
        ws_1.append([None if (isinstance(val, float) and np.isnan(val)) else val for val in row.tolist()])
    ws_t = wb.create_sheet("Trees")
    ws_t.append(list(tree_nodes.columns))
    for _, row in tree_nodes.iterrows():
        ws_t.append([None if (isinstance(val, float) and np.isnan(val)) else (bool(val) if isinstance(val, (bool, np.bool_)) else val) for val in row.tolist()])
    t_col = {c: _L(i + 1) for i, c in enumerate(tree_nodes.columns)}      # Feature, Threshold, Left_Node, Right_Node, Leaf_Value
    node_row = {(int(r.Tree), int(r.Node)): i + 2 for i, r in enumerate(tree_nodes.itertuples())}

    ws = wb.create_sheet("Calculator", 1)
    id_cols = [RUN_COL, YEAR_COL, TERM_COL, MP_COL]
    raw_cols = list(LOG1P_FEATURES.values())
    headers = id_cols + raw_cols + RATING_FACTORS
    col_of = {h: _L(i + 1) for i, h in enumerate(headers)}
    feat_col = {}
    for zname in LOG1P_FEATURES:
        feat_col[zname] = _L(len(headers) + 1)
        headers.append(zname)
    for c in RATING_FACTORS:
        feat_col[f"code_{c}"] = _L(len(headers) + 1)
        headers.append(f"code_{c}")
    term_rows = part1_terms[part1_terms["Type"] != "intercept"].reset_index(drop=True)
    tc0 = len(headers) + 1
    term_cols = [_L(tc0 + j) for j in range(len(term_rows))]
    headers += list(term_rows["Term"])
    eta1_col = _L(len(headers) + 1)
    headers.append("Eta_Part1")
    tree_ids = sorted(tree_nodes["Tree"].unique())
    tree_cols = {}
    for t_no in tree_ids:
        tree_cols[t_no] = _L(len(headers) + 1)
        headers.append(f"Tree_{t_no}")
    out_names = ["Trees_Sum", "Correction", "Linear_Predictor", "Prediction", "Python_Prediction", "Check"]
    oc = {n: _L(len(headers) + 1 + i) for i, n in enumerate(out_names)}
    headers += out_names
    ws.cell(row=1, column=1, value="Coefficient row (row 2) applies to the Part 1 term column below it")
    for j, (_, t) in enumerate(term_rows.iterrows()):
        ws.cell(row=2, column=tc0 + j, value=float(t["Coefficient"]))
    for i, h in enumerate(headers, start=1):
        c = ws.cell(row=3, column=i, value=h)
        c.font = Font(bold=True)
        c.alignment = Alignment(wrap_text=True)

    # One formula template per tree (built once; "{r}" is replaced by the row number)
    tree_template = {}
    for t_no, g in tree_nodes.groupby("Tree"):
        info = {int(r.Node): r for r in g.itertuples()}

        def expr(n, info=info, t_no=t_no):
            nd = info[n]
            row = node_row[(t_no, n)]
            if nd.Is_Leaf:
                return f"Trees!${t_col['Leaf_Value']}${row}"
            return f"IF({feat_col[nd.Feature]}{{r}}<=Trees!${t_col['Threshold']}${row},{expr(int(nd.Left_Node))},{expr(int(nd.Right_Node))})"
        tree_template[t_no] = "=" + expr(0)

    first_term, last_term = term_cols[0], term_cols[-1]
    for r_i, (_, row) in enumerate(sample.iterrows(), start=4):
        for h in id_cols + raw_cols:
            val = row[h]
            ws[f"{col_of[h]}{r_i}"] = int(val) if h in (YEAR_COL, TERM_COL) else (str(val) if h in (RUN_COL, MP_COL) else float(val))
        for c in RATING_FACTORS:
            ws[f"{col_of[c]}{r_i}"] = float(row[c]) if FACTOR_CODING[c] is None else str(row[c])
        for zname, src in LOG1P_FEATURES.items():
            ws[f"{feat_col[zname]}{r_i}"] = f"=LN(1+MAX({col_of[src]}{r_i},0))"
        for c, coding in FACTOR_CODING.items():
            ws[f"{feat_col[f'code_{c}']}{r_i}"] = (f"={col_of[c]}{r_i}" if coding is None else f'=IF(TRIM({col_of[c]}{r_i}&"")="{coding[1]}",1,0)')
        for j, (_, t) in enumerate(term_rows.iterrows()):
            f = f"={feat_col[t['Var1']]}{r_i}" if t["Type"] == "linear" else f"={feat_col[t['Var1']]}{r_i}*{feat_col[t['Var2']]}{r_i}"
            ws[f"{term_cols[j]}{r_i}"] = f
        ws[f"{eta1_col}{r_i}"] = f"=Parameters!$B$2+SUMPRODUCT(${first_term}$2:${last_term}$2,{first_term}{r_i}:{last_term}{r_i})"
        for t_no in tree_ids:
            ws[f"{tree_cols[t_no]}{r_i}"] = tree_template[t_no].replace("{r}", str(r_i))
        ws[f"{oc['Trees_Sum']}{r_i}"] = f"=SUM({tree_cols[tree_ids[0]]}{r_i}:{tree_cols[tree_ids[-1]]}{r_i})"
        ws[f"{oc['Correction']}{r_i}"] = f"={oc['Trees_Sum']}{r_i}*Parameters!$B$4"
        ws[f"{oc['Linear_Predictor']}{r_i}"] = f"={eta1_col}{r_i}+{oc['Correction']}{r_i}"
        ws[f"{oc['Prediction']}{r_i}"] = f"=EXP({oc['Linear_Predictor']}{r_i})*Parameters!$B$3-1"
        ws[f"{oc['Python_Prediction']}{r_i}"] = float(row["Python_Prediction"])
        ws[f"{oc['Check']}{r_i}"] = f"=ABS({oc['Prediction']}{r_i}/{oc['Python_Prediction']}{r_i}-1)"
    ws.freeze_panes = "E4"
    for c in oc.values():
        ws[f"{c}3"].fill = PatternFill("solid", fgColor="FCE4D6")
    wb.save(path)


sample_years = [1, 10, 11, 25, 26, 40]      # first and last year of each cohort window
model_data["Python_Prediction"] = final_pred_all
calc_sample = (model_data.loc[model_data[YEAR_COL].isin(sample_years)].sample(frac=1.0, random_state=RANDOM_STATE)
               .drop_duplicates([RUN_COL, YEAR_COL]).sort_values([RUN_COL, YEAR_COL, TERM_COL]).reset_index(drop=True))
calc_path = out_path("ERC_Excel_Calculator.xlsx")
build_excel_calculator(calc_path, calc_sample)
_publish(calc_path, "ERC_Excel_Calculator.xlsx")
OUTPUT_FILES.append("ERC_Excel_Calculator.xlsx")
print(f"Excel calculator written with {len(calc_sample)} model-point-years and {N_TREES} tree columns.")

# COMMAND ----------

# MAGIC %md
# MAGIC # 8. Repeated 80/20 check of the final model
# MAGIC
# MAGIC **Why:** Test A is one split. A single split can be lucky.
# MAGIC
# MAGIC - Fit on 80% of policies, test on 20%, repeated 10 times with different splits.
# MAGIC - Each repeat re-does the whole fit: Part 1 terms, trees, correction factor.
# MAGIC - Split by policy and balanced by deferred period. Seeds fixed.
# MAGIC - Test sets of different repeats overlap; fine for judging the spread.
# MAGIC
# MAGIC **Look for:** a mean error close to Test A, with a small spread.

# COMMAND ----------

CV_REPEATS = 10
CV_TEST_SIZE = 0.2


def _cv_repeat(i):
    with threadpool_limits(limits=1):
        tr_pol, te_pol = train_test_split(policy_table, test_size=CV_TEST_SIZE, stratify=policy_table["DefPeriod"], random_state=RANDOM_STATE + i)
        fit_df = model_data[model_data["Policy_ID"].isin(tr_pol["Policy_ID"])].reset_index(drop=True)
        val_df = model_data[model_data["Policy_ID"].isin(te_pol["Policy_ID"])].reset_index(drop=True)
        p, _, m = fit_and_predict(lambda: Part1PlusTrees(FINAL_DEPTH), fit_df, val_df)
        return i, val_df, p, [pool_name(POOL[j]) for j in m.part1_.selected_]


cv_out = Parallel(n_jobs=-1)(delayed(_cv_repeat)(i) for i in range(CV_REPEATS))
cv_rows, cv_seg_rows = [], []
for i, val_df, p, selected in cv_out:
    em = error_measures(val_df, p)
    cv_rows.append({"Repeat": i + 1, "Seed": RANDOM_STATE + i, "Test policies": val_df["Policy_ID"].nunique(), **em,
                    "Part 1 terms selected": ", ".join(sorted(selected))})
    a = val_df[TARGET_COL].to_numpy(float)
    ape = np.abs(p - a) / a
    for cut in ["DefPeriod", "Benefit Period", "Contract_Type", "Premium Segment"]:
        for seg, idx in val_df.groupby(cut).indices.items():
            cv_seg_rows.append({"Repeat": i + 1, "Cut": cut, "Segment": seg, "MAPE": float(ape[idx].mean()), "Within ±5%": float((ape[idx] <= 0.05).mean())})
cv_results = pd.DataFrame(cv_rows)
show(cv_results.drop(columns=["Part 1 terms selected"]).round(4), f"{CV_REPEATS} repeats: fit on 80% of policies, test on 20% (final model: {FINAL_NAME})")
cv_summary = cv_results[MEASURE_COLS].agg(["mean", "std", "min", "max"]).T.reset_index(names="Measure")
show(cv_summary.round(4), "Across the repeats")
cv_segments = (pd.DataFrame(cv_seg_rows).groupby(["Cut", "Segment"])[["MAPE", "Within ±5%"]].agg(["mean", "std", "max"]).round(4))
cv_segments.columns = [f"{a} – {b}" for a, b in cv_segments.columns]
cv_segments = cv_segments.reset_index()
show(cv_segments, "Mean error by segment across the repeats")
term_sets = cv_results["Part 1 terms selected"].value_counts().rename_axis("Part 1 terms selected").reset_index(name="Repeats")
final_set = ", ".join(sorted(part1_terms.loc[part1_terms["Type"] != "intercept", "Term"]))
term_sets["Same as final model"] = term_sets["Part 1 terms selected"].eq(final_set)
show(term_sets, "Which five Part 1 terms were selected in the repeats")

# COMMAND ----------

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
x = np.arange(1, CV_REPEATS + 1)
axes[0].bar(x, cv_results["MAPE"] * 100, color="#c8c8c8")
axes[0].axhline(cv_results["MAPE"].mean() * 100, color=C_INK, lw=2, label=f"mean {cv_results['MAPE'].mean():.1%}")
axes[0].set(xlabel="Repeat", ylabel="MAPE (%)", title="Mean error per repeat")
axes[0].set_xticks(x)
axes[0].legend()
axes[1].bar(x, cv_results["Within ±5%"] * 100, color="#c8c8c8")
axes[1].axhline(cv_results["Within ±5%"].mean() * 100, color=C_INK, lw=2, label=f"mean {cv_results['Within ±5%'].mean():.1%}")
axes[1].set(xlabel="Repeat", ylabel="Within ±5% (%)", title="Share of projections within ±5% per repeat")
axes[1].set_xticks(x)
axes[1].set_ylim(0, 100)
axes[1].legend(loc="upper right")
fig.suptitle("Chart 8 – Final model, ten repeats of fit-on-80% / test-on-20%", y=1.02)
save_chart(fig, "cv_repeats")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation**
# MAGIC
# MAGIC - Over the ten splits: mean error **3.2%** (3.0% to 3.6%, standard deviation 0.2 points), median 2.3%, WAPE 4.0% (3.6% to 4.7%), PV error 2.1%.
# MAGIC - **79.9% within ±5%** (77.2% to 82.0%). Test A (3.2%, 79.5%) sits in the middle: not a lucky split.
# MAGIC - Segment pattern unchanged:
# MAGIC   - DP 1 weakest (4.4%, at most 5.1%), DP 52 strongest (2.5%).
# MAGIC   - NRA 3.5%, STIP1 3.2%, STIP2 2.8%, STIP5 3.4%.
# MAGIC   - Guaranteed 3.1%, Reviewable 3.3%; RP and NLP 3.2%.
# MAGIC   - Every segment's worst repeat is below 5.2%.
# MAGIC - **Part 1 terms are not identical in every repeat.**
# MAGIC   - PV Commuted × PV Claims and Sick Recovery² in all ten; PV Claims and PV Commuted Claims in nine.
# MAGIC   - The fifth term varies (the final set in 3 of 10, a SAR Sick² variant in 5).
# MAGIC   - Accuracy barely moves: the trees absorb it. Do not over-read the fifth term.
# MAGIC - Like Test A, this tests unseen model points in known runs. For new product designs Test B (9.8%) is the guide.

# COMMAND ----------

# MAGIC %md
# MAGIC # 9. Outputs and summary
# MAGIC
# MAGIC - All outputs go to the output sub-folder printed in Section 0. Nothing existing is overwritten.

# COMMAND ----------

tables = {
    "01_results_both_tests": results, "02_stepwise_path": stepwise_table, "03_tree_depth_comparison": depth_table,
    "04_target_check_part1": target_check, "05_target_check_final": target_check_final, "06_split_summary": split_summary,
    "07_segments_testA": seg_A, "08_segments_testB": seg_B, "09_pair_ratios": pair_ratios,
    "10_final_parameters": final_parameters, "11_part1_terms": part1_terms,
    "13_cv_repeats": cv_results, "14_cv_summary": cv_summary, "15_cv_segments": cv_segments, "16_cv_part1_term_sets": term_sets,
    "17_pricing_tests_final": pricing_final, "18_alternatives": alternatives,
    "20_cross_subsidy_cells": pd.concat([c.assign(**{"Held-out set": h, "Model": n}) for (h, n), c in alt_cells.items()], ignore_index=True),
}
for name, frame in tables.items():
    save_csv(frame, name)
save_csv(tree_nodes, "12_tree_rules")
pred_out = model_data[[RUN_COL, PRICING_RUN_COL, MP_COL, YEAR_COL, "Contract_Type", "Premium Segment", "Benefit Type", "Benefit Period", "DefPeriod",
                       "Age", "OccClass", "Sex", "Smoker", TARGET_COL]].copy()
for nm in (BEFORE, MID, AFTER):
    pred_out["TestB_" + nm] = test_b_pred[nm]
pred_out["CV5_" + AFTER] = final_cv_pred
pred_out["Final_model_fitted_all_data"] = final_pred_all
save_csv(pred_out, "projection_level_predictions")

summary_path = out_path("ERC_Model_Summary.xlsx")
with pd.ExcelWriter(summary_path, engine="openpyxl") as xw:
    for name, frame in tables.items():
        frame.to_excel(xw, sheet_name=name[:31], index=False)
_publish(summary_path, "ERC_Model_Summary.xlsx")
OUTPUT_FILES.append("ERC_Model_Summary.xlsx")
model_file = out_path("erc_final_model.joblib")
joblib.dump({"model": final_model, "smearing": SMEARING_FACTOR}, model_file)
_publish(model_file, model_file.name)
meta_path = out_path("erc_model_metadata.json")
meta_path.write_text(json.dumps({
    "final_model": FINAL_NAME, "tree_depth": FINAL_DEPTH, "tree_depth_source": depth_source, "best_earlier_work_model": BEFORE,
    "target": "ln(1 + var_stochastic)", "part1_terms": PART1_TERMS, "n_trees": N_TREES, "learning_rate": TREE_LEARNING_RATE,
    "drivers": LOG1P_FEATURES, "rating_factors_part2_only": RATING_FACTORS, "not_predictors_reporting_only": REPORT_ONLY,
    "weights_in_fit": "none (unweighted)", "test_a": "policy-level 75/25 split stratified by DefPeriod, seed 42",
    "test_b": "4 groups of pricing runs, model re-fitted (terms re-selected, trees re-grown) on the other 12",
    "smearing_factor": SMEARING_FACTOR, "rules_total": final_model.n_rules(), "spec_reimplementation_max_rel_diff": SPEC_MAX_REL_DIFF,
    "created_utc": datetime.now(timezone.utc).isoformat(), "versions": {"pandas": pd.__version__, "numpy": np.__version__, "scikit-learn": sklearn.__version__},
}, indent=2, default=str))
_publish(meta_path, meta_path.name)
OUTPUT_FILES += [model_file.name, meta_path.name]
print(f"{len(OUTPUT_FILES)} output files written to {OUTPUT_DIR}")

# COMMAND ----------

r = results.set_index(["Model", "Test"])


def trio(metric, test, fmt=pct):
    return f"{fmt(r.loc[(BEFORE, test), metric])} → {fmt(r.loc[(MID, test), metric])} → {fmt(r.loc[(AFTER, test), metric])}"


worse = seg_A[(seg_A["Cut"].ne("(all rows)")) & (seg_A["MAPE After"] >= seg_A["MAPE Before"])]
exec_summary = pd.DataFrame([
    ("Final model", f"{FINAL_NAME} ({depth_source})"), ("Part 1", part1_final.formula()),
    ("Best earlier-work model (the 'before')", BEFORE),
    ("Not used as predictors", "Deferred Period, Benefit Period, Term, Year, Term Remaining, Weight, Count, RP-only fields"),
    ("Fit", "unweighted; ln(1+VaR) target with smearing"),
    ("Format of the next rows", "before → Part 1 alone → final model"),
    ("Test A  MAPE", trio("MAPE", TA)), ("Test A  Median APE", trio("Median APE", TA)), ("Test A  WAPE", trio("WAPE", TA)),
    ("Test A  Within ±5%", trio("Within ±5%", TA)), ("Test A  PV VaR MAPE", trio("PV VaR MAPE", TA)),
    ("Test B  MAPE", trio("MAPE", TB)), ("Test B  Median APE", trio("Median APE", TB)), ("Test B  WAPE", trio("WAPE", TB)),
    ("Test B  Within ±5%", trio("Within ±5%", TB)), ("Test B  PV VaR MAPE", trio("PV VaR MAPE", TB)),
    ("Segments (all scopes, Test A) where 'after' is not better than 'before'", f"{len(worse)} of {int((seg_A['Cut'].ne('(all rows)')).sum())}"),
    ("Cross-subsidy tolerance", f"{PRICING_TOL:.0%} per run × level cell (rescaled predicted ÷ actual PV of VaR), flagged only if also beyond 2 standard errors"),
    *[(f"Flagged cells, {r_['Held-out set']}", f"{r_['Breaches']} of {r_['Cells']} (largest |R − 1| {r_['Largest |R − 1|']:.1%})") for _, r_ in pricing_final.iterrows()],
    ("Rules in the final model", f"{final_model.n_rules():,} leaves in {N_TREES} trees"),
    ("Excel specification reproduces Python (max rel. diff.)", f"{SPEC_MAX_REL_DIFF:.1e}"),
], columns=["Item", "Result"])
save_csv(exec_summary, "00_executive_summary")
show(exec_summary, "EXECUTIVE SUMMARY – figures from this run")
print("Outputs:", OUTPUT_DIR)
