# Databricks notebook source
# MAGIC %md
# MAGIC # Income Protection ERC Proxy – a short regression formula plus boosted trees, tested on the shape inside each run
# MAGIC
# MAGIC ## What this notebook does
# MAGIC
# MAGIC It builds a proxy for the stochastic ERC capital (`var_stochastic`, "VaR") that is accurate for **each projection** (model point × year), not only in aggregate, and that can be reproduced with plain Excel formulas.
# MAGIC
# MAGIC The proxy has **two parts**:
# MAGIC
# MAGIC 1. **Part 1 – a short regression formula.** Five terms and an intercept, picked by forward stepwise selection from the cashflow drivers and their products. It is easy to read, to explain and to review.
# MAGIC 2. **Part 2 – a boosted-tree correction.** A set of small decision trees that learn what Part 1 gets wrong, using the cashflow drivers and the rating factors. Every tree is a handful of `IF` rules, so the whole model stays in Excel. **The depth of the trees is a setting that you choose** (Section 6.3) after seeing results for depths 1 to 6.
# MAGIC
# MAGIC ## How the proxy is used, and what that means for testing
# MAGIC
# MAGIC Scaling is not part of the proxy. In pricing the proxy is compared with the stochastic model for each `ERC_Run`, a multiplier is set on the present value of VaR, and that multiplier is applied outside the model. The level of a run is therefore not important; what matters is the **shape inside a run**: relative capital across model points (deferred period, age, occupation class, sex, smoker) and across projection years. Any error in that shape moves capital between policyholders in the same run (a cross-subsidy).
# MAGIC
# MAGIC Each `ERC_Run` is one combination of contract type (Guaranteed/Reviewable), premium segment (RP/NLP), benefit type and benefit period; deferred period, age, term, occupation class, sex, smoker and year vary inside it (Section 1.4). So the notebook:
# MAGIC
# MAGIC - looks at the shape of capital inside each run on a common scale (Chart 3a), as well as the pooled views;
# MAGIC - tests the model after rescaling each run to the stochastic PV of VaR, and checks the cross-subsidy by run and by each factor that varies inside a run, against a stated tolerance (Section 4.4, results in Section 7.6);
# MAGIC - builds separate treatments only where a shape difference larger than the tolerance follows a run attribute, beside the final model, and compares them on the same tests (Section 7.7). Rules are by run attribute, never by individual run; Test B (unseen benefit period) checks this.
# MAGIC
# MAGIC ## Rules the model follows
# MAGIC
# MAGIC - The fit is **unweighted**; `Weight` and `Count` are not used anywhere.
# MAGIC - The target is **`ln(1 + VaR)`** (Section 3.1 explains why this rather than `VaR` or `ln(VaR)`).
# MAGIC - **Deferred Period and Benefit Period are not predictors.** They are used only to *report* accuracy by segment. `Term` and `Year` are never predictors. `Term Remaining` is not a predictor of the final model; it is allowed only as an input to a Reviewable discount (tested as an alternative in Section 7.7). Entry `Age` is allowed.
# MAGIC - The RP-only fields (`Premium scalar`, `commuted_claims`, `pv_commuted_claims`) are not used. If they are still in the input files they are dropped on load, and missing values are never treated as zero.
# MAGIC - The pricing `Run` is shared by a Guaranteed and a Reviewable scenario, so it is **not** used as an identifier of a scenario. `ERC_Run` identifies the scenario; `Run` is used only to keep the two paired scenarios together when data are split.
# MAGIC - Models are chosen on several measures together, never on the lowest WAPE alone.
# MAGIC - The final model is deterministic: fixed settings, no random sampling, frozen coefficients and tree rules.
# MAGIC
# MAGIC ## How to run
# MAGIC
# MAGIC Upload this file to the data-lake folder that holds the input files, attach it to a cluster with `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `openpyxl` and `joblib`, and run all. The input folder is inferred from the notebook location, or set in `INPUT_DIR_OVERRIDE` (Section 0). Outputs are written to a new sub-folder (`OUTPUT_SUBFOLDER`); nothing existing is overwritten. Run time on a 4-core node: roughly 20–30 minutes.
# MAGIC
# MAGIC **One choice is left to you:** in Section 6.3 set `CHOSEN_TREE_DEPTH`. If you leave it as `None`, the notebook uses the depth recommended by the stated rule.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 0. Configuration and helpers
# MAGIC
# MAGIC All settings that a reviewer may want to change are here and are printed.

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
OUTPUT_SUBFOLDER = "outputs_v6_within_run_shape"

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
PART1_TERMS = 5                    # number of terms (plus an intercept); Section 5.2 shows why 5
STEPWISE_PATH = [1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 35]    # sizes shown in the stepwise table

# ---- Part 2: boosted trees --------------------------------------------------------
TREE_DEPTHS = [1, 2, 3, 4, 5, 6]   # depths compared in Section 6.2
N_TREES = 200                      # number of trees
TREE_LEARNING_RATE = 0.1           # each tree is added with this weight
TREE_MIN_LEAF = 20                 # rows needed in every leaf
TREE_SEED = 0                      # fixed: the fit is deterministic
# The depth that is carried into the final model is set in Section 6.3 (CHOSEN_TREE_DEPTH).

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
# MAGIC ## 1.1 Loading the datasets
# MAGIC
# MAGIC The RP and NLP fitting files are stacked into one table. The RP-only fields (`Premium scalar`, `commuted_claims`, `pv_commuted_claims`) are **not used**; if they are still present in the files they are dropped here, so nothing downstream can depend on them. Nothing is ever filled with zero.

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

# MAGIC %md
# MAGIC ## 1.2 Identifiers, schema and run-mapping validation
# MAGIC
# MAGIC `ERC_Run` is the unique ERC scenario (32 of them). `Run` is the pricing run (16), shared by one Guaranteed and one Reviewable scenario. Every scenario must agree with `ERC_Run_Mapping.csv`. Any failure stops the notebook before modelling.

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
# MAGIC ## 1.3 Data quality and scenario coverage
# MAGIC
# MAGIC **Why:** before any modelling we confirm that each scenario contains the same model-point grid, and how the number of model points in force changes over the projection (policies expire at the end of their term).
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
    {"Projection years": lab, "Model points per scenario-year":
        f"{coverage.loc[coverage[YEAR_COL].between(a, b), 'min'].min()}-{coverage.loc[coverage[YEAR_COL].between(a, b), 'max'].max()}"}
    for lab, a, b in [("1-10", 1, 10), ("11-25", 11, 25), ("26-40", 26, 40)]])
risk_factor_profile = pd.DataFrame([
    {"Field": c, "Values": ", ".join(sorted(data[c].astype(str).unique()))}
    for c in ["Contract_Type", "Premium Segment", "Benefit Type", "Benefit Period", "ClaimBenefitPeriod",
              "DefPeriod", "Age", "Term", "OccClass", "Sex", "Smoker", "Lapse Basis", "NRA"] if c in data
])
negative_inputs = pd.DataFrame([{"Field": c, "Negative_rows": int((data[c] < 0).sum()), "Zero_rows": int((data[c] == 0).sum())}
                                for c in ["PV Commuted Claims", "PV Claims", "PV Premiums",
                                          "Annual Sum at Risk Active Lives EOY", "Annual Sum at Risk Sick Lives EOY",
                                          "Movement: Active Sick", "Movement: Sick Recovery"]])
show(data_quality, "Data quality")
show(coverage_bands, "Model points per scenario-year")
show(risk_factor_profile, "Risk-factor values")
show(negative_inputs, "Negative / zero values in model inputs")
zero_rows = pd.concat([
    data.loc[data[c] == 0].assign(Field=c).groupby(["Field", "DefPeriod"])
        .agg(Rows=(TARGET_COL, "size"),
             Term_remaining=("Term Remaining", lambda v: ", ".join(str(int(x)) for x in sorted(v.unique()))),
             Projection_year=(YEAR_COL, lambda v: ", ".join(str(int(x)) for x in sorted(v.unique()))),
             VaR_min=(TARGET_COL, "min"), VaR_max=(TARGET_COL, "max")).reset_index()
    for c in ["PV Commuted Claims", "PV Premiums", "Movement: Sick Recovery"]])
dp52_final = int((data["DefPeriod"].astype(str).eq("52") & data["Term Remaining"].eq(1)).sum())
show(zero_rows.round(2), "Where the zero values sit")
print(f"Deferred-52 rows in the final policy year (Term Remaining = 1): {dp52_final}")


# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** There are no missing targets, duplicates or negative inputs. PV Commuted Claims and PV Premiums are zero on 768 rows each. The table shows these are exactly the 768 deferred-52 rows in the final policy year (Term Remaining = 1, which is projection year 10, 25 or 40 for terms 10, 25 and 40). With a 52-week deferred period a claim starting in the final year cannot come into payment before the term ends, so there is nothing left to commute and no premium left to collect. VaR on these rows is small but not zero (1.29 to 25.54). Hypothesis: this is capital on claims already in payment, which are still in PV Claims; PV Claims has no zero rows. `Movement: Sick Recovery` is zero on a different set of 768 rows: all are deferred 52 in projection year 1 (Term Remaining 10, 25 or 40). Hypothesis: with a 52-week deferral no claim is in payment during the first year, so nobody can recover. VaR on those rows is 17.39 to 1,226.45. All these zeros are genuine and are kept; the `ln(1 + x)` transform handles them without special treatment. `ClaimBenefitPeriod`, `Lapse Basis` and `NRA` take a single value in the whole data and so cannot be predictors.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1.4 What varies inside an ERC_Run
# MAGIC
# MAGIC **Why:** in pricing the proxy is compared with the stochastic model for each `ERC_Run` and a multiplier is applied to the present value of VaR outside the model. The level of each run is therefore set by pricing, and what the proxy must get right is the shape of capital inside a run. We check which fields are fixed within a run and which vary.
# MAGIC
# MAGIC **What to look for:** contract type, premium segment, benefit type and benefit period constant inside each run, with each of the 32 runs a different combination of the four; the same 72 model points in every run.

# COMMAND ----------

RUN_ATTRS = ["Contract_Type", "Premium Segment", "Benefit Type", "Benefit Period"]
WITHIN_FIELDS = ["DefPeriod", "Age", "Term", "OccClass", "Sex", "Smoker", YEAR_COL, "BenefitAmount", "Lapse Basis", "NRA", "ClaimBenefitPeriod"]
run_structure = pd.DataFrame([
    {"Field": c, "Role": "run attribute" if c in RUN_ATTRS else "",
     "Max distinct values inside one run": int(data.groupby(RUN_COL)[c].nunique().max()),
     "Distinct values over all runs": int(data[c].nunique())}
    for c in RUN_ATTRS + [c for c in WITHIN_FIELDS if c in data]])
combos = data.groupby(RUN_ATTRS)[RUN_COL].nunique()
mp_grid = data.groupby(RUN_COL).apply(lambda g: tuple(sorted(g[MP_COL].unique())))
age_term = pd.crosstab(data["Age"], data["Term"])
mp_cells = data[data[RUN_COL].eq(data[RUN_COL].iloc[0])].drop_duplicates(MP_COL)
show(run_structure, "Fields fixed and varying inside an ERC_Run")
print(f"Combinations of the four run attributes: {len(combos)} (runs per combination: {combos.min()}-{combos.max()})")
print(f"Model-point grid identical in every run: {mp_grid.nunique() == 1}")
show(age_term.reset_index(), "Rows by entry age and term (all runs)")
show(pd.crosstab([mp_cells["DefPeriod"]], mp_cells["Term"]).reset_index(), "Model points per deferred period and term, one run")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** The reading of the runs is confirmed. Contract type, premium segment, benefit type and benefit period are fixed inside each run, and the 32 runs are the 32 combinations of the four, one run each. Inside every run, deferred period (3 values), entry age (3), term (3), occupation class (2), sex (2), smoker (2) and year (40) vary, on the same 72-model-point grid (8 model points for each deferred period and term). `BenefitAmount` takes 6 values inside a run (24 over all runs).
# MAGIC
# MAGIC Entry age and term are one-to-one: age 25 always has term 40, age 40 term 25, and age 55 term 10. In this data the effect of age cannot be separated from the effect of term. Any age effect in the model is also a term effect, and the model should not be relied on for other age and term combinations.
# MAGIC
# MAGIC Consequence for the rest of the notebook: the run multiplier absorbs any error common to a run, including the level effect of contract type, premium segment, benefit type and benefit period. These attributes matter only through their effect on the shape inside a run. Deferred period, age/term, occupation class, sex, smoker and time to expiry are where cross-subsidy can arise.

# COMMAND ----------

# MAGIC %md
# MAGIC # 2. Exploration of VaR relationships
# MAGIC
# MAGIC Before building any model we look at the data: how capital is distributed, which cashflow drivers it follows, and how it differs between segments, between Guaranteed and Reviewable business, and between RP and NLP. All charts use `ln(1 + VaR)`, the scale that is modelled (Section 3.1).
# MAGIC
# MAGIC Pricing sets a multiplier per `ERC_Run`, so the level of a run does not matter; the shape inside a run does. Charts 1 to 3 are pooled over all runs and mix the two. Chart 3a puts every run on a common scale and compares the shapes inside runs, which is the view that matters for pricing. `Year`, `Term` and `Term Remaining` are used here as diagnostics only.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 1 – Distribution of ln(1+VaR)
# MAGIC
# MAGIC **Why / question:** is VaR heavily skewed, and does a log scale give a regular distribution suitable for a log-linear (multiplicative) model?
# MAGIC **Look for:** a roughly unimodal log distribution; separate humps would point to a factor that shifts the level of capital for part of the data. The right-hand panel splits the log distribution by deferred period to test whether that is the cause.

# COMMAND ----------

eda = data.copy()
eda["log_VaR"] = np.log1p(eda[TARGET_COL])
fig, axes = plt.subplots(1, 3, figsize=(17, 4.2))
axes[0].hist(eda[TARGET_COL], bins=80, color=C_GREY)
axes[0].set(title="VaR (capital scale)", xlabel="var_stochastic", ylabel="Rows")
axes[1].hist(eda["log_VaR"], bins=60, color=C_GREY)
axes[1].set(title="ln(1+VaR)", xlabel="ln(1+var_stochastic)", ylabel="Rows")
bins = np.linspace(eda["log_VaR"].min(), eda["log_VaR"].max(), 61)
for dp, colr in DP_COLOURS.items():
    axes[2].hist(eda.loc[eda["DefPeriod"].astype(str).eq(dp), "log_VaR"], bins=bins, histtype="step", lw=2, color=colr, label=f"DefPeriod {dp}")
axes[2].set(title="ln(1+VaR) by deferred period", xlabel="ln(1+var_stochastic)", ylabel="Rows")
axes[2].legend()
fig.suptitle("Chart 1 – Distribution of stochastic VaR", y=1.02)
save_chart(fig, "var_distribution")
print(eda[TARGET_COL].describe().to_string())
show(eda.groupby(eda["DefPeriod"].astype(str))["log_VaR"].describe()[["count", "25%", "50%", "75%"]].reset_index(), "ln(1+VaR) by deferred period")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** On the capital scale VaR is extremely right-skewed (median 207, maximum 13,358). On the log scale it shows two overlapping humps, and the right-hand panel shows they are deferred period. The 1-week deferred rows form the upper hump (median ln(1+VaR) 7.31). The 13-week and 52-week rows overlap and form the lower hump (medians 4.97 and 4.63). The gap of about 2.3 to 2.7 on the log scale means median capital for 1-week deferral is about ten times that for the longer deferred periods. Hypothesis: with a 1-week deferral nearly every sickness becomes a claim, so claims in payment and their run-off risk are much larger. Within each deferred period the log distribution is regular. This supports modelling `ln(1+VaR)` and treating effects as multiplicative (Section 3.1). Deferred period is not a model input, so the drivers have to carry this difference; Chart 4a and Section 7.3 check whether they do.
# MAGIC
# MAGIC The skew also means that a few large model points dominate any £-weighted error measure such as WAPE, while the median absolute percentage error describes the typical model point. Both are reported throughout.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 2 – ln(1+VaR) against the main cashflow drivers
# MAGIC
# MAGIC **Why / question:** how strongly does VaR follow the present values of commuted claims, claims in payment and premiums, and is the relationship straight on the log–log scale? The commuted-claims panel uses `PV Commuted Claims`, the field common to RP and NLP; the RP-only commuted fields were dropped on load.
# MAGIC **Look for:** tight bands (strong driver), curvature (needs splines), and separate RP/NLP bands (needs premium-segment effects).

# COMMAND ----------

sample = eda.sample(n=min(8000, len(eda)), random_state=RANDOM_STATE)   # rows in random order, so neither segment hides the other
drivers = [("PV Commuted Claims", "ln(1 + PV Commuted Claims)"), ("PV Claims", "ln(1 + PV Claims)"),
           ("PV Premiums", "ln(1 + PV Premiums)")]
seg_colour = np.where(sample["Premium Segment"].eq("RP"), C_RP, C_NLP)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
for ax, (col, lab) in zip(axes, drivers):
    ax.scatter(np.log1p(sample[col].clip(lower=0)), sample["log_VaR"], s=5, alpha=0.25, c=seg_colour)
    ax.set(xlabel=lab, title=col)
axes[0].set_ylabel("ln(1+VaR)")
for seg, colr in (("RP", C_RP), ("NLP", C_NLP)):
    axes[0].scatter([], [], s=15, color=colr, label=seg)
axes[0].legend()
fig.suptitle("Chart 2 – ln(1+VaR) against the main cashflow drivers (8,000-row sample, plotted in random order)", y=1.02)
save_chart(fig, "drivers_scatter")
driver_corr = pd.DataFrame([{"Driver": c, "Correlation with ln(1+VaR)":
                             np.corrcoef(np.log1p(eda[c].clip(lower=0)), eda["log_VaR"])[0, 1],
                             "Rows with zero value": int((eda[c] == 0).sum()),
                             "VaR on those rows (min-max)": (f"{eda.loc[eda[c] == 0, TARGET_COL].min():.2f}-{eda.loc[eda[c] == 0, TARGET_COL].max():.2f}"
                                                             if (eda[c] == 0).any() else "")}
                            for c, _ in drivers + [("Annual Sum at Risk Sick Lives EOY", ""),
                                                   ("Movement: Active Sick", ""), ("Movement: Sick Recovery", "")]])
show(driver_corr, "Correlation of ln(1 + driver) with ln(1+VaR)")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** All three present values are strongly related to ln(1+VaR): correlations 0.94 for PV Claims, 0.94 for PV Commuted Claims and 0.93 for PV Premiums (0.9427, 0.9352 and 0.9269 in the table). The points are drawn in random order, so neither segment hides the other. RP and NLP overlap closely against PV Commuted Claims and PV Claims. Against PV Premiums the NLP points sit slightly above the RP points for the same premium value. The bands are curved and widen at low values, so a straight line on one driver is not enough.
# MAGIC
# MAGIC The column of points at zero in the first and third panels is the 768 rows where PV Commuted Claims and PV Premiums are zero. Section 1.3 shows these are all the deferred-52 rows in the final policy year, with VaR from 1.29 to 25.54. PV Claims has no zero rows. The commuted-claims panel uses `PV Commuted Claims`, the field common to RP and NLP.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 3 – ln(1+VaR) by business segment (pooled over runs)
# MAGIC
# MAGIC **Why / question:** do contract, premium and benefit design shift the level of capital, and by how much relative to the spread within a segment?
# MAGIC **Look for:** differences in medians and in spread. These are pooled marginal views: differences in level between runs (removed by the pricing multiplier) are mixed with differences in shape inside runs, and part of each pattern can be mix. Chart 3a separates the two.

# COMMAND ----------

seg_cols = ["Premium Segment", "Contract_Type", "Benefit Type", "Benefit Period", "DefPeriod"]
fig, axes = plt.subplots(1, len(seg_cols), figsize=(17, 4.2), sharey=True)
for ax, c in zip(axes, seg_cols):
    levels = sorted(eda[c].astype(str).unique(), key=lambda v: (len(v), v))
    ax.boxplot([eda.loc[eda[c].astype(str).eq(l), "log_VaR"] for l in levels], showfliers=False,
               medianprops=dict(color=C_INK, linewidth=2))
    ax.set_xticks(range(1, len(levels) + 1))
    ax.set_xticklabels(levels, rotation=20)
    ax.set_title(c)
axes[0].set_ylabel("ln(1+VaR)")
fig.suptitle("Chart 3 – ln(1+VaR) by business segment, pooled over runs (line = median, box = interquartile range, whiskers = 1.5 × IQR)", y=1.02)
save_chart(fig, "segments_boxplot")
show(pd.concat([eda.groupby(c)["log_VaR"].median().rename("Median ln(1+VaR)").reset_index().rename(columns={c: "Level"}).assign(Field=c) for c in seg_cols])[["Field", "Level", "Median ln(1+VaR)"]].round(2), "Median ln(1+VaR) by level")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** Medians of ln(1+VaR), pooled over runs: deferred period 7.31 (1 week), 4.97 (13) and 4.63 (52). Benefit period NRA 5.90, STIP5 5.57, STIP2 5.06 and STIP1 4.66, so capital rises with the length of the benefit period. Hypothesis: a longer benefit period means longer claim payments and more exposure to recovery and mortality risk. Benefit type: Escalating 5.61, Level 4.99. Contract type: Guaranteed 5.38, Reviewable 5.29. Premium segment: 5.34 for both.
# MAGIC
# MAGIC These are pooled marginal views. Contract type, premium segment, benefit type and benefit period are fixed inside a run (Section 1.4). The differences between them are mostly differences in the level of runs, which the pricing multiplier removes, plus any difference in the mix behind each box. They tell us little about the shape inside a run, which is what matters. Deferred period does vary inside a run, so its difference is a shape effect. Chart 3a looks at the shape directly.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 3a – Shape of capital inside each run
# MAGIC
# MAGIC **Why / question:** pricing compares the proxy with the stochastic model for each `ERC_Run` and applies a multiplier to the present value of VaR, so only the relative capital inside a run matters. Does that shape (relative capital by deferred period, age, occupation class, sex, smoker status and time to expiry) differ between runs, and if so does it follow a run attribute (contract type, premium segment, benefit type, benefit period)?
# MAGIC **Look for:** in each column, one attribute: whether its group lines lie together (one shape fits all its groups) or separate. Each line is the average relative capital over the runs in that group, so each panel has two to four lines. The spread between individual runs is in the tables below the chart. Each run is put on a common scale: for each level we take its share of the run's PV of VaR and divide by the average share across the 32 runs, so 1.00 means the run has the average shape for that level.
# MAGIC
# MAGIC PV of VaR here uses the same definition as the PV VaR MAPE in Section 4 (mid-year VaR discounted with `Interest Rate` along each scenario path). Term remaining is banded 1, 2–5, 6–10, 11–25 and 26–40 years. Age and term are one-to-one in this data (Section 1.4), so the age panel is also the term panel.

# COMMAND ----------

SHAPE_ATTRS = ["Contract_Type", "Premium Segment", "Benefit Type", "Benefit Period"]
SHAPE_FACTORS = ["DefPeriod", "Age", "OccClass", "Sex", "Smoker", "TR band"]
TR_BAND_EDGES, TR_BAND_LABELS = [0, 1, 5, 10, 25, 40], ["1", "2-5", "6-10", "11-25", "26-40"]

def add_row_pv(frame, value_col, out_col):
    # PV contribution of each row: mid-year VaR discounted along its scenario path (same basis as error_measures)
    t = frame.sort_values([RUN_COL, MP_COL, YEAR_COL])
    g = t.groupby([RUN_COL, MP_COL], sort=False)
    mid = 0.5 * t[value_col] + 0.5 * g[value_col].shift(-1).fillna(0)
    disc = g["Interest Rate"].transform(lambda s: ((1 + s / 100) ** -1).cumprod())
    frame[out_col] = (mid * disc).reindex(frame.index)
    return frame

shape_df = add_row_pv(data.copy(), TARGET_COL, "pv_row")
shape_df["TR band"] = pd.cut(shape_df["Term Remaining"], TR_BAND_EDGES, labels=TR_BAND_LABELS).astype(str)
shape_tables = {}
for f in SHAPE_FACTORS:
    t = shape_df.groupby([RUN_COL] + SHAPE_ATTRS + [f])["pv_row"].sum().reset_index()
    t["Share"] = t["pv_row"] / t.groupby(RUN_COL)["pv_row"].transform("sum")
    t["Relative capital"] = t["Share"] / t.groupby(f)["Share"].transform("mean")
    t[f] = t[f].astype(str)
    shape_tables[f] = t

# One attribute per panel column: each line is the average over the runs in one group of that attribute,
# so a panel never shows more than four lines. The spread between individual runs is in the tables below.
BENEFIT_PERIODS = sorted(shape_df["Benefit Period"].astype(str).unique())
ATTR_ORDER = ["Benefit Period", "Benefit Type", "Contract_Type", "Premium Segment"]
ATTR_NAMES = {"Benefit Period": "benefit period", "Benefit Type": "benefit type", "Contract_Type": "contract type", "Premium Segment": "premium segment"}
ATTR_GROUP_COLOURS = {"Benefit Period": BP_COLOURS,
                      "Benefit Type": {"Escalating": C_ESC, "Level": C_LEV},
                      "Contract_Type": {"Guaranteed": C_GUAR, "Reviewable": C_REV},
                      "Premium Segment": {"RP": C_RP, "NLP": C_NLP}}


def plot_group_means(ax, frame, attr, x_col, x_levels=None, marker="o"):
    m = frame.groupby([x_col, attr])["Relative capital"].mean().unstack(attr)
    if x_levels is not None:
        m = m.reindex(x_levels)
    for grp, colr in ATTR_GROUP_COLOURS[attr].items():
        if grp in m.columns:
            x = range(len(m)) if x_levels is not None else m.index
            ax.plot(x, m[grp], color=colr, lw=2, marker=marker, ms=4 if marker else 0, label=grp)
    ax.axhline(1, color=C_GREY, lw=1, ls=":")


fig, axes = plt.subplots(len(SHAPE_FACTORS), len(ATTR_ORDER), figsize=(16, 2.9 * len(SHAPE_FACTORS)), sharey="row")
for i, f in enumerate(SHAPE_FACTORS):
    t = shape_tables[f]
    levels = TR_BAND_LABELS if f == "TR band" else sorted(t[f].unique(), key=lambda v: float(v) if v.replace(".", "").isdigit() else v)
    for j, a in enumerate(ATTR_ORDER):
        ax = axes[i, j]
        plot_group_means(ax, t.assign(**{a: t[a].astype(str)}), a, f, levels)
        ax.set_xticks(range(len(levels)))
        ax.set_xticklabels(levels)
        if i == 0:
            ax.set_title(f"By {ATTR_NAMES[a]}")
            ax.legend(fontsize=8)
        if j == 0:
            ax.set_ylabel(f"{f}\nrelative capital")
fig.suptitle("Chart 3a – Relative capital inside each run (share of run PV of VaR ÷ average share over the 32 runs).\n"
             "Each line is the average over the runs in one group; one attribute per column", y=1.0)
fig.tight_layout()
save_chart(fig, "within_run_shape")

shape_gap_rows = []
for f, t in shape_tables.items():
    rng = t.groupby(f)["Relative capital"].agg(["min", "max"])
    for a in SHAPE_ATTRS:
        m = t.groupby([f, a])["Relative capital"].mean().unstack()
        for lev in m.index:
            shape_gap_rows.append({"Factor": f, "Level": lev, "Attribute": a,
                                   "Group means": "; ".join(f"{c} {m.loc[lev, c]:.3f}" for c in m.columns),
                                   "Gap (max/min − 1)": m.loc[lev].max() / m.loc[lev].min() - 1,
                                   "Run range": f"{rng.loc[lev, 'min']:.3f}–{rng.loc[lev, 'max']:.3f}"})
shape_gaps = pd.DataFrame(shape_gap_rows)
shape_gap_summary = (shape_gaps.assign(Above_tol=shape_gaps["Gap (max/min − 1)"] > 0.05)
                     .groupby("Attribute").agg(Levels=("Level", "size"), Above_5pct=("Above_tol", "sum"),
                                               Largest_gap=("Gap (max/min − 1)", "max")).reindex(SHAPE_ATTRS).reset_index())
show(shape_gap_summary.round(3), "Shape gaps between attribute groups: factor levels with a gap above 5%")
show(shape_gaps.sort_values("Gap (max/min − 1)", ascending=False).head(15).round(3), "Largest shape gaps between attribute groups")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** The shape of capital inside a run is not the same in every run. The table counts, for each attribute, the factor levels where the average relative capital differs between the attribute's groups by more than 5%.
# MAGIC
# MAGIC - **Premium segment: no level above 5%** (largest gap 1.2%). RP and NLP runs have the same shape, so a separate treatment by premium segment is not indicated.
# MAGIC - **Benefit period: 13 of 17 levels above 5%,** the largest of all. Deferred-13 and deferred-52 capital relative to deferred 1 is much lower in STIP1 runs (0.636 and 0.602) than in NRA (1.156, 1.181) and STIP5 (1.235, 1.272) runs. The final-year band is 0.526 for NRA against 1.047 to 1.258 for the STIP periods. Males have relatively less capital in NRA runs (0.796) and more in STIP1 and STIP2 runs (1.124, 1.108). Hypothesis: the benefit period limits how long a claim is paid. That matters most where claims start late in the term or are short in duration, so it changes the weight of the longer deferred periods, the final years and the sexes. Benefit period cannot be used to split the model; this is the hardest part of the shape for the model, and Test B checks it.
# MAGIC - **Benefit type: 9 of 17 levels above 5%.** Age 55 (term 10) is 0.828 in Escalating runs against 1.172 in Level runs, and age 25 (term 40) is 1.121 against 0.879. Occupation class also separates by benefit type (gaps of 7.2% and 9.4%). Hypothesis: escalation increases benefits along the term, so long-term policies carry relatively more capital.
# MAGIC - **Contract type: 4 of 17 levels above 5%:** the final-year band (Guaranteed 0.912, Reviewable 1.088), the 2–5 year band (12.6%), and deferred 13 and 52 (8.4% and 10.3%). These are the Reviewable discount of Chart 4: it is smallest in the final years and for the longer deferred periods, so Reviewable capital is relatively larger there.
# MAGIC
# MAGIC In the chart, each column shows one attribute and each line is the average over the runs in one group. The benefit period column has the largest differences, the benefit type column shows the age and occupation class gaps, and in the contract type column the Reviewable line sits above the Guaranteed line at deferred 13 and 52 and in the final-year band. The premium segment lines lie on top of each other in every row. The averages do not show how the attributes combine within a run; the spread between individual runs is given below and in the tables.
# MAGIC
# MAGIC Run to run, relative capital ranges from 0.555 to 1.399 for deferred 52, 0.674 to 1.324 for age 55 and 0.443 to 1.397 for the final-year band. Occupation class and smoker stay within about ±7% and ±3%. A difference in the actual shape between groups of runs does not by itself mean a separate model is needed: the pooled model has the rating factors and drivers and may reproduce these shapes already. What matters is whether the model's errors after rescaling follow an attribute (Section 7.6). Separate models by contract type, benefit type and premium segment are built and tested in Section 7.7.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 3b – Shape of capital by term remaining inside each run
# MAGIC
# MAGIC **Why / question:** entry age and term are one-to-one (Section 1.4), so the age row of Chart 3a only compares the three term cohorts with each other. The shape over the life of a policy, which the run multiplier does not correct, is relative capital by term remaining. Does it differ between runs, and does the difference follow a run attribute?
# MAGIC **Look for:** in each row, one attribute: whether its group lines lie together or separate as term remaining falls. Each line is the average over the runs in that group. Each term cohort is treated separately, so the comparison is not mixed up with the age/term effect: for each run and term we take each year's share of that cohort's PV of VaR, divided by the average share across the 32 runs.

# COMMAND ----------

TERMS = sorted(shape_df["Term"].astype(int).unique())
tr_t = shape_df.assign(Term=shape_df["Term"].astype(int), TR=shape_df["Term Remaining"].astype(int))
tr_t = tr_t.groupby([RUN_COL] + SHAPE_ATTRS + ["Term", "TR"])["pv_row"].sum().reset_index()
tr_t["Share"] = tr_t["pv_row"] / tr_t.groupby([RUN_COL, "Term"])["pv_row"].transform("sum")
tr_t["Relative capital"] = tr_t["Share"] / tr_t.groupby(["Term", "TR"])["Share"].transform("mean")
y_lo, y_hi = tr_t["Relative capital"].quantile([0.002, 0.998])
fig, axes = plt.subplots(len(ATTR_ORDER), len(TERMS), figsize=(16, 3.3 * len(ATTR_ORDER)), sharey=True, squeeze=False)
for i, a in enumerate(ATTR_ORDER):
    for j, term in enumerate(TERMS):
        ax = axes[i, j]
        sub = tr_t[tr_t["Term"].eq(term)]
        plot_group_means(ax, sub.assign(**{a: sub[a].astype(str)}), a, "TR", marker=None)
        ax.set_xlim(term + 0.5, 0.5)                    # time runs left to right: term remaining falls to 1
        ax.set_ylim(y_lo, y_hi)
        if i == 0:
            ax.set_title(f"Term {term} (entry age {int(shape_df.loc[shape_df['Term'].astype(int).eq(term), 'Age'].iloc[0])})")
        if i == len(ATTR_ORDER) - 1:
            ax.set_xlabel("Term remaining (years)")
        if j == 0:
            ax.set_ylabel(f"By {ATTR_NAMES[a]}\nrelative capital")
            ax.legend(fontsize=8, loc="upper left")
fig.suptitle("Chart 3b – Relative capital by term remaining within each term cohort.\n"
             "Each line is the average over the runs in one group; one attribute per row", y=1.0)
fig.tight_layout()
save_chart(fig, "within_run_shape_tr")

tr_t["TR band"] = pd.cut(tr_t["TR"], TR_BAND_EDGES, labels=TR_BAND_LABELS).astype(str)
tr_band = tr_t.groupby([RUN_COL] + SHAPE_ATTRS + ["Term", "TR band"])["Share"].sum().reset_index()
tr_band["Relative capital"] = tr_band["Share"] / tr_band.groupby(["Term", "TR band"])["Share"].transform("mean")
tr_gap_rows = []
for a in SHAPE_ATTRS:
    m = tr_band.groupby(["Term", "TR band", a])["Relative capital"].mean().unstack(a)
    rng = tr_band.groupby(["Term", "TR band"])["Relative capital"].agg(["min", "max"])
    for (term, band) in m.index:
        row = m.loc[(term, band)]
        tr_gap_rows.append({"Term": term, "TR band": band, "Attribute": a,
                            "Group means": "; ".join(f"{c} {row[c]:.3f}" for c in m.columns),
                            "Gap (max/min − 1)": row.max() / row.min() - 1,
                            "Run range": f"{rng.loc[(term, band), 'min']:.3f}–{rng.loc[(term, band), 'max']:.3f}"})
tr_shape_gaps = pd.DataFrame(tr_gap_rows)
tr_shape_gaps["TR band"] = pd.Categorical(tr_shape_gaps["TR band"], TR_BAND_LABELS, ordered=True)
tr_gap_summary = (tr_shape_gaps.assign(Above_tol=tr_shape_gaps["Gap (max/min − 1)"] > 0.05)
                  .groupby("Attribute").agg(Cells=("TR band", "size"), Above_5pct=("Above_tol", "sum"),
                                            Largest_gap=("Gap (max/min − 1)", "max")).reindex(SHAPE_ATTRS).reset_index())
show(tr_gap_summary.round(3), "Term remaining shape, by term cohort: band × term cells with a gap above 5% between attribute groups")
show(tr_shape_gaps.sort_values(["Attribute", "Term", "TR band"]).round(3), "Relative capital by term remaining band within each term cohort, by attribute group", n=60)

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** Within a term cohort the shape over term remaining differs clearly between runs, and three of the four attributes explain much of it. The summary table counts the 12 term × band cells (3 bands for term 10, 4 for term 25, 5 for term 40) where the group averages differ by more than 5%.
# MAGIC
# MAGIC - **Premium segment: none of the 12 cells** (largest gap 2.4%). RP and NLP runs have the same shape over the term.
# MAGIC - **Benefit type: 10 of 12.** Escalating runs carry relatively more of their capital late in the term, and Level runs relatively less. For term 40 the final year is 1.242 against 0.758, and 2–5 years left is 1.203 against 0.797. For term 10 the gaps are small (at most 11.8%). Hypothesis: escalation raises the benefit each year, so the sum at risk, and with it the capital, grows towards the end of the term instead of falling.
# MAGIC - **Benefit period: 10 of 12, and the largest gaps.** NRA runs have a different shape from the STIP runs. Their relative capital rises to a peak about 10 to 15 years before expiry (1.096 at 11–25 years for term 40) and then falls steeply: the final year is 0.409 to 0.645 against 0.963 to 1.290 for the STIP runs. STIP runs carry relatively more at the end of the term, most of all STIP1 and STIP2. Hypothesis: under NRA a claim late in the term pays only until expiry, so a policy close to expiry carries little claim run-off risk. Under STIP cover the benefit period is short whatever the time left, so the late years lose less.
# MAGIC - **Contract type: 8 of 12, all in the last 10 years.** Reviewable runs carry relatively more capital close to expiry: the final year is 1.075 to 1.103 against 0.897 to 0.925, and 2–5 years is 1.045 to 1.066. This is the Reviewable discount fading as fewer reviews remain (Chart 4).
# MAGIC
# MAGIC In the chart, each row shows one attribute and each line is the average over the runs in one group. In the benefit period row the NRA line falls steeply in the last 5 years while the STIP1 and STIP2 lines rise. In the benefit type row the Escalating line rises steadily towards expiry and the Level line falls, and the gap widens with the term. In the contract type row the Reviewable line moves above the Guaranteed line in the last years. In the premium segment row the RP and NLP lines lie on top of each other.
# MAGIC
# MAGIC Run to run, relative capital in the final year ranges from 0.297 to 1.723 for term 40 and 0.573 to 1.441 for term 10. These final years hold only a small share of a run's PV of VaR (Section 7.6), so a large relative error there moves little capital. The bands 2–5 and 6–10 years carry more, and they also differ by benefit type and benefit period. The cross-subsidy test in Section 4.4 therefore includes term remaining bands within each term cohort as a factor.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 3c – Each rating factor over the remaining term, run by run
# MAGIC
# MAGIC **Why / question:** Charts 3a and 3b average over groups of runs. Here we follow each rating factor over the remaining term, with all its levels on one chart, so we can see directly where its shape differs between runs. The measure is VaR per unit of benefit: for each level and year of term remaining, Σ VaR ÷ Σ BenefitAmount over the model points in force at that term remaining.
# MAGIC
# MAGIC We divide by benefit amount because the amounts are not set the same way in every run (table below): they depend on age and occupation class, and the scale differs by benefit type and between NRA and the STIP periods. Without this, part of what looks like a different risk shape would only be a different benefit amount. Charts 3a and 3b include the benefit amounts, because pricing allocates capital, not capital per unit of benefit.
# MAGIC
# MAGIC **Look for:** there is one figure per factor. Rows are benefit period; columns are benefit type and contract type, so each panel is one pair of runs (RP and NLP, added together, because their shapes are the same in Charts 3a and 3b). Each line is one level of the factor, base level in black. The vertical axis is on a log scale, so the vertical gap between two lines is their ratio: where the gap stays the same along the term the factor's relativity is constant; where it widens or narrows the relativity changes. Compare the gaps across panels to see which run attributes change the shape. Entry age and term are one-to-one, so age 40 appears only in the last 25 years and age 55 in the last 10. The steps at 25 and 10 years remaining are where the term-25 and term-10 policies join; the mix of policies is the same in every run, so the steps do not affect comparisons between panels.

# COMMAND ----------

ba_tab = (data.groupby(["Benefit Type", np.where(data["Benefit Period"].astype(str).eq("NRA"), "NRA", "STIP"), "Age", "OccClass"])["BenefitAmount"]
          .first().unstack(["Age", "OccClass"]))
ba_tab.index.names = ["Benefit Type", "Benefit period"]
ba_tab.columns = [f"Age {a}, Occ {o}" for a, o in ba_tab.columns]
show(ba_tab.round(0).reset_index(), "Benefit amount by benefit type, benefit period, entry age and occupation class (the same for both contract types and premium segments)")
ba_rel = ba_tab.copy()
for a in sorted(data["Age"].astype(int).unique()):
    ba_rel[f"Occ 4 ÷ Occ 1, age {a}"] = ba_tab[f"Age {a}, Occ 4"] / ba_tab[f"Age {a}, Occ 1"]
for a in sorted(data["Age"].astype(int).unique())[1:]:
    ba_rel[f"Age {a} ÷ age 25, Occ 1"] = ba_tab[f"Age {a}, Occ 1"] / ba_tab["Age 25, Occ 1"]
show(ba_rel[[c for c in ba_rel.columns if "÷" in c]].round(3).reset_index(), "Benefit amount relativities built into the model points")

REL_FACTORS = {"DefPeriod": "1", "Age": "25", "OccClass": "1", "Sex": "F", "Smoker": "N"}
LEVEL_COLOURS = ["#1f1f1f", "#2b8cbe", "#e6550d"]              # base level black, then blue and orange-red
rel_df = shape_df.assign(TR=shape_df["Term Remaining"].astype(int), BA=shape_df["BenefitAmount"])
for f in REL_FACTORS:
    rel_df[f] = rel_df[f].astype(str)
BT_ORDER, CT_ORDER = ["Escalating", "Level"], ["Guaranteed", "Reviewable"]
for k_, (f, base) in enumerate(REL_FACTORS.items(), start=1):
    levels = sorted(rel_df[f].unique(), key=lambda v: (v != base, float(v) if v.replace(".", "").isdigit() else v))
    g = rel_df.groupby(["Benefit Period", "Benefit Type", "Contract_Type", f, "TR"], observed=True)[[TARGET_COL, "BA"]].sum()
    unit = (g[TARGET_COL] / g["BA"]).rename("per_unit").reset_index()
    fig, axes = plt.subplots(len(BENEFIT_PERIODS), len(BT_ORDER) * len(CT_ORDER), figsize=(17, 2.7 * len(BENEFIT_PERIODS)),
                             sharex=True, sharey=True, squeeze=False)
    for i, bp in enumerate(BENEFIT_PERIODS):
        for j, (bt, ct) in enumerate([(b_, c_) for b_ in BT_ORDER for c_ in CT_ORDER]):
            ax = axes[i, j]
            panel = unit[unit["Benefit Period"].astype(str).eq(bp) & unit["Benefit Type"].astype(str).eq(bt) & unit["Contract_Type"].astype(str).eq(ct)]
            for lev, colr in zip(levels, LEVEL_COLOURS):
                d = panel[panel[f].eq(lev)].sort_values("TR")
                ax.plot(d["TR"], d["per_unit"], color=colr, lw=2, label=f"{f} {lev}")
            ax.set_yscale("log")
            ax.set_xlim(int(unit["TR"].max()) + 0.5, 0.5)
            if i == 0:
                ax.set_title(f"{bt}, {ct}")
            if j == 0:
                ax.set_ylabel(f"{bp}\nVaR per unit of benefit")
            if i == len(BENEFIT_PERIODS) - 1:
                ax.set_xlabel("Term remaining (years)")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Chart 3c.{k_} – {f}: VaR per unit of benefit by term remaining (log scale), all levels on one chart\n"
                 "rows = benefit period, columns = benefit type and contract type; RP and NLP runs added together", y=1.0)
    fig.tight_layout()
    save_chart(fig, f"per_unit_{f}")

# Relativities behind the charts: VaR per unit of benefit of each level ÷ the base level, run by run
rel_tables = {}
for f, base in REL_FACTORS.items():
    g = rel_df.groupby([RUN_COL] + SHAPE_ATTRS + [f, "TR"], observed=True)[[TARGET_COL, "BA"]].sum()
    per_unit = (g[TARGET_COL] / g["BA"]).unstack(f)
    rel = per_unit.div(per_unit[base], axis=0).drop(columns=base)
    for lev in rel.columns:
        rel_tables[(f, lev)] = rel[lev].dropna().reset_index()

# Where the shapes differ: relativity by term remaining band, range over the 32 runs and the runs at each end
rel_rows = []
for (f, lev), r_ in rel_tables.items():
    r_ = r_.assign(**{"TR band": pd.cut(r_["TR"], TR_BAND_EDGES, labels=TR_BAND_LABELS).astype(str)})
    by_run = r_.groupby([RUN_COL] + SHAPE_ATTRS + ["TR band"])[lev].mean().reset_index()
    for band, d in by_run.groupby("TR band"):
        lo, hi = d.loc[d[lev].idxmin()], d.loc[d[lev].idxmax()]
        lab = lambda z: f"{z['Benefit Period']} {z['Benefit Type']} {z['Contract_Type']} {z['Premium Segment']}"
        rel_rows.append({"Relativity": f"{f} {lev} ÷ {REL_FACTORS[f]}", "TR band": band, "Median over runs": d[lev].median(),
                         "Lowest": d[lev].min(), "Lowest run": lab(lo), "Highest": d[lev].max(), "Highest run": lab(hi),
                         "Spread (highest ÷ lowest − 1)": d[lev].max() / d[lev].min() - 1})
rel_summary = pd.DataFrame(rel_rows)
rel_summary["TR band"] = pd.Categorical(rel_summary["TR band"], TR_BAND_LABELS, ordered=True)
rel_summary = rel_summary.sort_values(["Relativity", "TR band"])
show(rel_summary.round(3), "Relativity by term remaining band (mean over the years in the band): spread over the 32 runs", n=40)
rel_attr = []
for (f, lev), r_ in rel_tables.items():
    r_ = r_.assign(**{"TR band": pd.cut(r_["TR"], TR_BAND_EDGES, labels=TR_BAND_LABELS).astype(str)})
    for a in SHAPE_ATTRS:
        m = r_.groupby(["TR band", a])[lev].mean().unstack(a)
        for band in m.index:
            rel_attr.append({"Relativity": f"{f} {lev}", "TR band": band, "Attribute": a,
                             "Group means": "; ".join(f"{c} {m.loc[band, c]:.3f}" for c in m.columns),
                             "Gap (max/min − 1)": m.loc[band].max() / m.loc[band].min() - 1})
rel_attr = pd.DataFrame(rel_attr)
show(rel_attr.assign(Above_5pct=rel_attr["Gap (max/min − 1)"] > 0.05).groupby("Attribute")
     .agg(Cells=("TR band", "size"), Above_5pct=("Above_5pct", "sum"), Largest_gap=("Gap (max/min − 1)", "max"))
     .reindex(SHAPE_ATTRS).round(3).reset_index(), "Relativity gaps between attribute groups: factor × band cells above 5%")
show(rel_attr.sort_values(["Relativity", "Attribute", "TR band"]).round(3), "Relativity by term remaining band and attribute group", n=200)

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** **Benefit amounts.** The model points do not carry the same benefit amounts in every run. Occupation class 4 has half the benefit of class 1 in Level runs but 0.435 of it in Escalating runs. Age 40 and age 55 have 1.612 and 1.626 times the benefit of age 25 in NRA runs, but only 1.298 and 1.180 times in the STIP runs. Contract type and premium segment do not change the amounts.
# MAGIC
# MAGIC **Reading the charts.** In every panel the lines for one factor fall together towards expiry, so most of the shape over the remaining term is common to all levels. What differs between panels is the gap between the lines, which on the log scale is the relativity. The tables give that relativity run by run, averaged over term remaining bands.
# MAGIC
# MAGIC **Benefit period changes the gaps for almost every factor.** 30 of the 32 factor × band cells differ by more than 5% between benefit periods.
# MAGIC
# MAGIC - **Deferred period** (Chart 3c.1) differs most. In the NRA row the deferred 13 and 52 lines run parallel to deferred 1 until the last few years. In the STIP rows they sit much further below deferred 1 long before expiry and close up towards it. At 26–40 years remaining the deferred-52 relativity is 0.030 in STIP1 runs against 0.051 (STIP2), 0.085 (STIP5) and 0.090 (NRA). Deferred 13 follows the same pattern (0.045 for STIP1 against 0.121 for NRA). In the final year the benefit periods are close (deferred 13: 0.098 to 0.113).
# MAGIC - **Sex** (Chart 3c.4): the male line sits well below the female line only in the NRA row, and to a lesser extent STIP5. At 26–40 years remaining the male relativity is 0.467 in NRA runs against 0.939 (STIP1), 0.914 (STIP2) and 0.783 (STIP5). In the final year all benefit periods are between 0.896 and 0.954.
# MAGIC - **Smoker** (Chart 3c.5) is about 1.21 to 1.24 in STIP1 and STIP2 runs and 1.30 to 1.32 in STIP5 runs throughout. In NRA runs it falls from 1.366 at 26–40 years to 1.108 in the final year.
# MAGIC - **Age** (Chart 3c.2): at 6–10 years remaining the age-55 relativity is 1.630 in NRA runs against 2.477 to 2.634 in the STIP runs.
# MAGIC
# MAGIC **Benefit type matters mainly for age.** In the Escalating NRA panels the three age lines lie almost on top of each other; in the Level panels the older ages sit clearly above age 25. Age 40 is 1.100 to 1.200 times age 25 per unit of benefit in Escalating runs against 1.810 to 1.905 in Level runs, and age 55 is 1.288 to 1.425 against 3.384 to 3.694. Hypothesis: `BenefitAmount` is the starting benefit and does not change over the projection. In an Escalating run, a 25-year-old with a given term remaining is 15 to 30 years further into the policy than a 55-year-old, so their benefit has escalated further. VaR per unit of starting benefit then overstates the young ages relative to the old. Benefit type also moves deferred period long before expiry (deferred 52 at 26–40 years: 0.069 Escalating against 0.059 Level) and occupation class 4 at 26–40 years (1.981 against 2.145, a gap of 8.3%). For sex and smoker the benefit-type gap is below 5% in every band.
# MAGIC
# MAGIC **Contract type moves the gaps a little, more so far from expiry.** Reviewable runs have higher deferred-period relativities than Guaranteed runs (deferred 52: 0.079 against 0.071 at 11–25 years, 0.098 against 0.087 at 6–10) and a lower occupation relativity long before expiry (occupation 4 at 26–40 years: 2.009 against 2.116). 11 of the 32 cells differ by more than 5%, the largest by 12.3%. In the final year both contract types are the same.
# MAGIC
# MAGIC **Premium segment** makes no difference: no cell differs by more than 3.3%, which is why RP and NLP are added together in the charts.
# MAGIC
# MAGIC So for contract type, premium segment and, apart from age, benefit type the factors keep much the same gaps over the remaining term. The gaps differ by benefit period, above all for deferred period and sex. Benefit period is not a model input, and Test B (Section 7.6) shows that this is where the proxy moves capital between policies when a benefit period has not been seen.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 4 – Reviewable-to-Guaranteed capital ratio (diagnostic)
# MAGIC
# MAGIC **Why / question:** the Guaranteed and Reviewable scenarios of a pricing run share the same cashflow inputs; capital differs only because of how the pricing mechanism lets the insurer respond. Is the ratio of their capital constant (so a single `Contract_Type` effect would do), or does it vary systematically?
# MAGIC **Look for:** whether the ratio moves with deferred period and with the time left to expiry (`Term Remaining = Term − Year + 1`). The ratio is calculated row by row (same pricing run, model point and year) and summarised by its median; it is not a ratio of sums. Reviewable cover lets the insurer reprice, so the ratio should not exceed 1.

# COMMAND ----------

g_side = data[data["Contract_Type"].eq("Guaranteed")].set_index(["Run", MP_COL, YEAR_COL]).sort_index()
r_side = data[data["Contract_Type"].eq("Reviewable")].set_index(["Run", MP_COL, YEAR_COL]).sort_index()
gr_ratio = r_side[TARGET_COL] / g_side[TARGET_COL]
ratio_df = gr_ratio.rename("R_over_G").reset_index().merge(
    g_side.reset_index()[["Run", MP_COL, YEAR_COL, "DefPeriod", "Term", "Premium Segment"]],
    on=["Run", MP_COL, YEAR_COL])
ratio_df["Term Remaining"] = ratio_df["Term"] - ratio_df[YEAR_COL] + 1
tr_bands = [0, 1, 2, 3, 5, 10, 15, 20, 30, 40]
ratio_df["TR band"] = pd.cut(ratio_df["Term Remaining"], tr_bands)
ratio_summary = (ratio_df.groupby(["DefPeriod", "TR band"], observed=True)["R_over_G"].median().unstack("DefPeriod"))
fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
for dp in sorted(ratio_df["DefPeriod"].unique()):
    axes[0].plot(range(len(ratio_summary)), ratio_summary[dp], marker="o", lw=2, color=DP_COLOURS[str(dp)], label=f"DefPeriod {dp}")
axes[0].set_xticks(range(len(ratio_summary)))
axes[0].set_xticklabels([str(b) for b in ratio_summary.index], rotation=30)
axes[0].set(xlabel="Term remaining band (years) – diagnostic only", ylabel="Median VaR ratio R / G",
            title="R/G ratio by time to expiry and deferred period")
axes[0].legend()
axes[1].hist(ratio_df["R_over_G"], bins=60, color="#c8c8c8")
axes[1].axvline(ratio_df["R_over_G"].mean(), color=C_INK, lw=2, label=f"mean {ratio_df['R_over_G'].mean():.3f}")
axes[1].set(xlabel="VaR ratio R / G (same pricing run, model point, year)", ylabel="Rows",
            title="Spread of the R/G ratio")
axes[1].legend()
fig.suptitle("Chart 4 – Reviewable versus Guaranteed capital on identical inputs", y=1.02)
save_chart(fig, "reviewable_guaranteed_ratio")
rg = ratio_df["R_over_G"]
show(pd.DataFrame([{"Rows": len(rg), "Mean": rg.mean(), "Median": rg.median(), "Min": rg.min(), "Max": rg.max(),
                    "Rows above 1": int((rg > 1).sum()), "Rows above 1.001": int((rg > 1.001).sum()),
                    "Final year (Term Remaining = 1): min": rg[ratio_df["Term Remaining"].eq(1)].min(),
                    "Final year: max": rg[ratio_df["Term Remaining"].eq(1)].max()}]).round(4), "R/G ratio, row by row")
show(ratio_summary.round(3).reset_index().astype({"TR band": str}), "Median R/G by term remaining band and deferred period")
# What a Guaranteed shape would do to a Reviewable run once the run multiplier is applied (PV basis, as in pricing)
pair_key = ["Run", MP_COL, YEAR_COL]
g_pv = shape_df[shape_df["Contract_Type"].eq("Guaranteed")].set_index(pair_key)["pv_row"]
r_pv = shape_df[shape_df["Contract_Type"].eq("Reviewable")].set_index(pair_key)[["pv_row", "DefPeriod", "TR band"]]
gshape = r_pv.join(g_pv.rename("pv_G"))
k_run = gshape.groupby(level="Run")["pv_row"].sum() / gshape.groupby(level="Run")["pv_G"].sum()
gshape["charge"] = gshape["pv_G"] * gshape.index.get_level_values("Run").map(k_run)
gcell = gshape.groupby([gshape.index.get_level_values("Run"), "DefPeriod", "TR band"])[["charge", "pv_row"]].sum()
gcell["Ratio"] = gcell["charge"] / gcell["pv_row"]
gshape_tab = gcell["Ratio"].groupby(["DefPeriod", "TR band"]).agg(["min", "median", "max"]).unstack("TR band").swaplevel(axis=1)[TR_BAND_LABELS]
show(gshape_tab.round(3).reset_index(), "Reviewable runs given the Guaranteed shape, rescaled to the run's PV of VaR: charged ÷ actual PV by deferred period and term remaining band (min, median, max over the 16 Reviewable runs)")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** The ratio is calculated row by row. Its mean is 0.910 and its median 0.917, from 0.626 to 1.007. It is not quite capped at 1: 193 of 28,800 rows are above 1, but only 30 are above 1.001, and the maximum is 1.007. In the final year (Term Remaining = 1) the ratio is 1.000 to 1.0004. Hypothesis: the small excesses are simulation noise between the two stochastic runs and not a real extra cost of reviewability; this should be checked with the owner of the stochastic model.
# MAGIC
# MAGIC The discount is largest for 1-week deferral and grows with time to expiry. For deferred 1 the median falls from 0.950 with 1–2 years left to 0.833 at 15–20 years; for deferred 13 from 0.987 to 0.907; for deferred 52 from 0.994 to 0.921. Beyond about 15 to 20 years it stops growing and turns slightly back (0.842, 0.902 and 0.918 at 30–40 years). In the final year the ratio is 1. Hypothesis: the insurer can respond to bad experience at each review, so more time left means more reviews and a larger discount. Beyond 15 to 20 years extra reviews add little, because capital is driven by the earlier years.
# MAGIC
# MAGIC **What a Guaranteed shape would do to Reviewable runs.** The last table gives each Reviewable run the Guaranteed shape, rescales it to the run's actual PV of VaR as pricing does, and compares the charge with the actual PV. The run multiplier is set mostly by the large deferred-1, long-term cells, so these are only mildly over-charged (median 1.042 at 11–25 years, at most 1.061). The cells that lose are those with little discount: the final year and short times to expiry. The final-year band is charged 0.821 to 0.854 of its capital, and deferred 13 and 52 with 2–5 years left about 0.85. Measured on PV after the run multiplier, the cross-subsidy from ignoring the Reviewable shape is up to about 18% too little capital on short-term, longer-deferred cells, and up to about 6% too much on deferred-1, long-term cells.
# MAGIC
# MAGIC The final model does not use a single Contract_Type multiplier. Its trees combine `Contract_Type` with the drivers, which change with time to expiry (PV Premiums and PV Commuted Claims run off) and with deferred period (Chart 4a). Section 7.4 shows how well it reproduces the ratio, and Section 7.6 tests the Reviewable runs for cross-subsidy. A discount using Term Remaining directly is built and tested as an alternative in Section 7.7.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 4a – Can the cashflow fields stand in for deferred period in the Reviewable discount?
# MAGIC
# MAGIC **Why / question:** deferred period is not a model input, but Chart 4 shows the Reviewable discount depends on it. If a field available to the proxy moves with deferred period, the model can pick up the discount through that field. We look at PV Claims and PV Commuted Claims (scale-dependent) and at the incidence ratio, `Movement: Active Sick ÷ Annual Sum at Risk Active Lives EOY`, which does not depend on the size of the policy.
# MAGIC **Look for:** within each decile of the field, do the deferred-period lines come together (the field explains the deferred-period effect) or stay apart (it does not)? Also where each deferred period sits along the field.

# COMMAND ----------

rg_x = g_side.reset_index().merge(r_side.reset_index()[["Run", MP_COL, YEAR_COL, TARGET_COL]],
                                  on=["Run", MP_COL, YEAR_COL], suffixes=("_G", "_R"))
rg_x["R_over_G"] = rg_x[f"{TARGET_COL}_R"] / rg_x[f"{TARGET_COL}_G"]
rg_x["Incidence ratio"] = rg_x["Movement: Active Sick"] / rg_x["Annual Sum at Risk Active Lives EOY"].where(rg_x["Annual Sum at Risk Active Lives EOY"] > 0)
rg_x["ln(1+PV Claims)"] = np.log1p(rg_x["PV Claims"].clip(lower=0))
rg_x["ln(1+PV Commuted Claims)"] = np.log1p(rg_x["PV Commuted Claims"].clip(lower=0))
rg_x["TR band"] = pd.cut(rg_x["Term Remaining"], TR_BAND_EDGES, labels=TR_BAND_LABELS).astype(str)
proxy_cols = ["ln(1+PV Claims)", "ln(1+PV Commuted Claims)", "Incidence ratio"]
fig, axes = plt.subplots(1, 3, figsize=(17, 4.3), sharey=True)
proxy_tables = {}
for ax, c in zip(axes, proxy_cols):
    ok = rg_x[c].notna()
    dec = pd.qcut(rg_x.loc[ok, c], 10, labels=False, duplicates="drop") + 1
    tab = rg_x.loc[ok].assign(Decile=dec).groupby(["Decile", "DefPeriod"])["R_over_G"].median().unstack("DefPeriod")
    proxy_tables[c] = tab
    for dp, colr in DP_COLOURS.items():
        col_ = [k for k in tab.columns if str(k) == dp][0]
        ax.plot(tab.index, tab[col_], marker="o", lw=2, color=colr, label=f"DefPeriod {dp}")
    ax.set(xlabel=f"Decile of {c}", title=c)
axes[0].set_ylabel("Median R / G")
axes[0].legend()
fig.suptitle("Chart 4a – Median R/G by decile of each field, by deferred period", y=1.02)
save_chart(fig, "rg_by_dp_proxy")
show(proxy_tables["ln(1+PV Claims)"].round(3).reset_index(), "Median R/G by decile of ln(1+PV Claims) (blank = no rows of that deferred period in the decile)")
show(proxy_tables["Incidence ratio"].round(3).reset_index(), "Median R/G by decile of the incidence ratio")
show(rg_x.groupby("DefPeriod")[proxy_cols].median().round(3).reset_index(), "Median of each field by deferred period")
dp_rank = (rg_x.groupby(["Run", YEAR_COL])
           .apply(lambda g_: pd.Series({c: g_[c].corr(g_["DefPeriod"].astype(float), method="spearman") for c in proxy_cols}))
           .mean())
show(dp_rank.rename("Mean rank correlation with deferred period").round(3).reset_index().rename(columns={"index": "Field"}),
     "How well each field ranks deferred period inside a pricing run and year")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** **PV Claims.** Deferred 1 sits at higher values (median ln(1+PV Claims) 8.91 against 7.01 and 6.79). The lines are not close at the lowest values: in the bottom decile deferred 1 has almost no discount (1.000) against 0.970 and 0.957. They come within about 2 to 3 points of each other in deciles 4 and 5 and cross between deciles 5 and 6. At high values deferred 1 falls to 0.829, while deferred 13 stays at 0.925 to 0.934 from decile 6 upwards. Deferred 52 has no rows in the top decile and sits at 0.937 to 0.945 in deciles 4 to 9. So for the same PV Claims the discount still depends on deferred period. PV Claims is a partial proxy only: it separates deferred 1 by size, but much of its range is shared by all three.
# MAGIC
# MAGIC **Incidence ratio.** This separates deferred period almost completely. Deciles 1 to 3 hold no deferred-1 rows and deciles 8 to 10 only deferred-1 rows, so in the chart the deferred-1 line and the other two hardly share a decile. Inside each pricing run and year its rank correlation with deferred period is −0.80, against −0.79 for PV Commuted Claims and −0.78 for PV Claims. Unlike the PVs, it does not depend on the size of the policy. Hypothesis: with a short deferral more sickness turns into claims, so new claims are a much larger share of the active sum at risk.
# MAGIC
# MAGIC So a scale-free ratio is a better proxy for deferred period than the PVs. The trees can split on the drivers it is built from (`ln_Active_Sick_Move` and `ln_SAR_Active`), but only in combination. Section 7.7 tests whether giving the ratios to the model directly reduces cross-subsidy. If no proxy were good enough, the fallback would be a numeric deferred period used only in the Reviewable discount, smooth in the number of weeks. With only three deferred periods in the data (1, 13, 52) that is limited, and it should not be used outside 1 to 52 weeks.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 4b – Does the Reviewable discount depend on the run attributes?
# MAGIC
# MAGIC **Why / question:** each pricing run has one premium segment, benefit type and benefit period, and its Guaranteed and Reviewable runs share the same inputs. If the discount pattern differs by one of these attributes, a single Contract_Type treatment would move capital between model points inside the Reviewable runs of that attribute. The ratio is already a within-run comparison (same pricing run, model point and year); here each panel shows one attribute, with the median ratio for each of its groups. The last panel splits premium segment by NRA against the STIP benefit periods, to see whether the two attributes act together. The spread of the run medians in each group is in the table below.
# MAGIC **Look for:** lines in a panel that separate by more than a few points at the same time to expiry.

# COMMAND ----------

rg_attrs = ["Benefit Type", "Premium Segment", "Benefit Period"]
rg_x["PS × BP"] = rg_x["Premium Segment"].astype(str) + ", " + np.where(rg_x["Benefit Period"].astype(str).eq("NRA"), "NRA", "STIP")
PSBP_STYLE = {"RP, STIP": (C_RP, "-"), "RP, NRA": (C_RP, "--"), "NLP, STIP": (C_NLP, "-"), "NLP, NRA": (C_NLP, "--")}
panels = [("Benefit Type", ATTR_GROUP_COLOURS["Benefit Type"], None), ("Premium Segment", ATTR_GROUP_COLOURS["Premium Segment"], None),
          ("Benefit Period", ATTR_GROUP_COLOURS["Benefit Period"], None), ("PS × BP", {k: v[0] for k, v in PSBP_STYLE.items()}, PSBP_STYLE)]
fig, axes = plt.subplots(1, len(panels), figsize=(18, 4.3), sharey=True)
for ax, (a, colours, styles) in zip(axes, panels):
    m_ = rg_x.assign(**{a: rg_x[a].astype(str)}).groupby(["TR band", a])["R_over_G"].median().unstack(a).reindex(TR_BAND_LABELS)
    for grp, colr in colours.items():
        ax.plot(range(len(TR_BAND_LABELS)), m_[grp], color=colr, ls=styles[grp][1] if styles else "-", marker="o", ms=4, lw=2, label=grp)
    ax.set_xticks(range(len(TR_BAND_LABELS)))
    ax.set_xticklabels(TR_BAND_LABELS)
    ax.set(xlabel="Term remaining band (years)",
           title="Premium segment and benefit period together" if a == "PS × BP" else f"By {ATTR_NAMES[a]}")
    ax.legend(fontsize=8)
axes[0].set_ylabel("Median R / G")
fig.suptitle("Chart 4b – Reviewable / Guaranteed capital by time to expiry, by run attribute (median over rows in each group)", y=1.02)
save_chart(fig, "rg_by_attribute")
rg_attr_tables = {a: rg_x.groupby(["TR band", a])["R_over_G"].median().unstack(a).reindex(TR_BAND_LABELS) for a in rg_attrs + ["PS × BP"]}
for a in rg_attrs + ["PS × BP"]:
    show(rg_attr_tables[a].round(3).reset_index(), f"Median R/G by term remaining band and {a}")
rg_run = rg_x.groupby(["PS × BP", "Run", "TR band"])["R_over_G"].median().unstack("TR band")[TR_BAND_LABELS]
show(rg_run.groupby("PS × BP").agg(["min", "max"]).round(3).reset_index(), "Spread of the run medians within each premium segment × benefit period group")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** **Benefit type has no effect on the discount.** The medians differ by at most 0.4 points in any band (for example 0.898 against 0.902 at 11–25 years), and the Escalating and Level lines lie on top of each other.
# MAGIC
# MAGIC **Premium segment and benefit period work together, and the pooled medians hide this.** Pooled, RP and NLP are equal up to 10 years (0.981 against 0.978 at 2–5, 0.936 against 0.941 at 6–10). Beyond 10 years RP has the larger discount: 0.883 against 0.912 at 11–25 years and 0.882 against 0.915 at 26–40, about 3 points. So the gap opens beyond about 10 years, not 5. Pooled, NRA has a smaller discount than the STIP periods from 2–5 years on: 0.985 against 0.976–0.980, 0.956 against 0.917–0.942 at 6–10, and 0.920 against 0.888–0.893 at 26–40.
# MAGIC
# MAGIC The last panel, which splits premium segment by NRA against STIP, shows this is one effect, not two. RP runs with a STIP benefit period drop to a median of 0.874 at 11–25 years and 0.875 at 26–40 (run medians 0.868–0.885). RP NRA runs stay with the NLP runs (run medians 0.908–0.924), and the NLP runs are close together (0.905–0.927), with NLP NRA only 1 to 2 points above NLP STIP. The extra discount is a feature of **RP with a limited benefit period**. Hypothesis: under risk premiums the premium rises with age, so a review late in the term acts on a larger premium and gives more room to respond. Under NRA cover, long claim durations and waiver of premium while in claim may leave less of the capital open to repricing at review (to be confirmed with the pricing team).
# MAGIC
# MAGIC **Deferred period** remains the clearest separator (Chart 4: 0.833 against 0.907 and 0.921 at 15–20 years).
# MAGIC
# MAGIC These patterns are within pricing runs, so they are not mix. Premium segment is a rating factor in the trees. Benefit period is not, so the difference between RP NRA and RP STIP runs has to come through the drivers; Test B, where NRA and STIP1 are predicted unseen, checks whether it does.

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
axes[0].scatter(rp_nlp[f"{TARGET_COL}_RP"], rp_nlp[f"{TARGET_COL}_NLP"], s=4, alpha=0.2, color=C_MID, label="Matched pair")
lim = [rp_nlp[[f"{TARGET_COL}_RP", f"{TARGET_COL}_NLP"]].min().min(), rp_nlp[[f"{TARGET_COL}_RP", f"{TARGET_COL}_NLP"]].max().max()]
axes[0].plot(lim, lim, ls="--", color=C_INK, lw=1.2, label="NLP = RP")
axes[0].set(xscale="log", yscale="log", xlabel="RP VaR", ylabel="NLP VaR", title="Matched RP and NLP model-point-years")
axes[0].legend(loc="upper left", markerscale=3)
for dp in sorted(rp_nlp["DefPeriod"].unique()):
    axes[1].hist(rp_nlp.loc[rp_nlp["DefPeriod"].eq(dp), "NLP_over_RP"], bins=60, histtype="step", lw=2, color=DP_COLOURS[str(dp)], label=f"DefPeriod {dp}")
axes[1].set(xlabel="NLP VaR / RP VaR", ylabel="Rows", title="Ratio by deferred period")
axes[1].legend()
fig.suptitle("Chart 5 – RP versus NLP capital on matched contract, benefit, model point and year", y=1.02)
save_chart(fig, "rp_vs_nlp")
print(rp_nlp["NLP_over_RP"].describe().to_string())

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** RP and NLP capital for the same model point and year lie close to the 45° line. The NLP/RP ratio is centred near 1 with a spread that depends on deferred period. The two premium structures change the *level and slope* of the capital relationship, not its basic shape. This points towards one pooled model with premium segment as an input, rather than two separate models fitted on half the data each. Section 7 reports accuracy for RP and NLP separately to confirm that the pooled model serves both.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 6 – Run-off by projection year (diagnostic only)
# MAGIC
# MAGIC **Why / question:** how does total capital, and the population behind it, change over the projection?
# MAGIC **Look for:** steps where policy cohorts expire (after years 10 and 25), which change the mix behind each scenario-year aggregate.

# COMMAND ----------

runoff = (data.groupby([YEAR_COL, "Contract_Type"]).agg(Total_VaR=(TARGET_COL, "sum"), Model_points=(MP_COL, "nunique")).reset_index())
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for ct, colr in (("Guaranteed", C_GUAR), ("Reviewable", C_REV)):
    s_ = runoff[runoff["Contract_Type"].eq(ct)]
    axes[0].plot(s_[YEAR_COL], s_["Total_VaR"], lw=2, color=colr, label=ct)
s_ = runoff[runoff["Contract_Type"].eq("Guaranteed")]
axes[1].step(s_[YEAR_COL], s_["Model_points"], where="mid", lw=2, color=C_GREY)
axes[0].set(title="Σ VaR over all scenarios", xlabel="Projection year", ylabel="Total VaR")
axes[1].set(title="Model points in force per scenario", xlabel="Projection year", ylabel="Model points")
axes[0].legend()
fig.suptitle("Chart 6 – Run-off of capital by projection year (diagnostic, not a predictor)", y=1.02)
save_chart(fig, "runoff")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** Total capital runs off within each cohort window and steps down when the term-10 and term-25 cohorts expire. The same projection year therefore represents a different mix of model points at different durations, which is why `Year` is not used as a predictor: the cashflow drivers already carry the information about where a policy is in its run-off.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2.7 The two key relationships in the earlier exploratory work
# MAGIC
# MAGIC **Why / question:** the earlier exploratory work concluded that (i) PV of Claims alone is a weak predictor of VaR, (ii) PV of Commuted Claims is a strong, almost linear predictor on the log scale, and (iii) what is left over is separated by deferred period and by how many years remain. We check that these hold in this data, because they are the reason a short regression formula can be a good Part 1.
# MAGIC
# MAGIC **What to look for:** Chart 7 should show a wide, curved cloud with projection year as the main source of spread. Chart 8 should show a tight, straight band; the three deferred periods lie on slightly different levels, with the 1-week period (DP1) visibly apart. The right-hand streaks in Chart 8 are the effect of outstanding term.

# COMMAND ----------

model_view = data.assign(**{"Term Remaining": data[TERM_COL] - data[YEAR_COL] + 1})
model_view["DefPeriod"] = model_view["DefPeriod"].astype(str)
_s = model_view.sample(n=min(20000, len(model_view)), random_state=RANDOM_STATE)
fig, ax = plt.subplots(figsize=(7.5, 5))
year_norm = matplotlib.colors.Normalize(vmin=1, vmax=int(model_view[YEAR_COL].max()))
ax.scatter(np.log1p(_s["PV Claims"].clip(lower=0)), np.log1p(_s[TARGET_COL]), c=_s[YEAR_COL], s=4, alpha=0.35, cmap="viridis", norm=year_norm)
ax.set(xlabel="ln(1 + PV Claims)", ylabel="ln(1+VaR)", title="Chart 7 – ln(1+VaR) against ln(1 + PV Claims), coloured by projection year")
fig.colorbar(matplotlib.cm.ScalarMappable(norm=year_norm, cmap="viridis"), ax=ax, label="Projection year")   # opaque scale, same colours as the points
save_chart(fig, "log_var_vs_pv_claims")

# COMMAND ----------

tr_norm = matplotlib.colors.Normalize(vmin=1, vmax=int(model_view["Term Remaining"].max()))
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True)
for ax, dp in zip(axes, sorted(model_view["DefPeriod"].astype(str).unique(), key=int)):
    d = model_view[model_view["DefPeriod"].astype(str).eq(dp)].sample(n=6000, random_state=RANDOM_STATE, replace=False) if (model_view["DefPeriod"].astype(str).eq(dp)).sum() > 6000 else model_view[model_view["DefPeriod"].astype(str).eq(dp)]
    sc = ax.scatter(np.log1p(d["PV Commuted Claims"].clip(lower=0)), np.log1p(d[TARGET_COL]), c=d["Term Remaining"], s=4, alpha=0.4, cmap="turbo", norm=tr_norm)
    ax.set(xlabel="ln(1 + PV Commuted Claims)", title=f"Deferred period {dp}")
axes[0].set_ylabel("ln(1+VaR)")
fig.colorbar(matplotlib.cm.ScalarMappable(norm=tr_norm, cmap="turbo"), ax=list(axes), label="Term remaining (years)", fraction=0.02)
fig.suptitle("Chart 8 – ln(1+VaR) against ln(1 + PV Commuted Claims) by deferred period, coloured by term remaining", y=1.02)
save_chart(fig, "log_var_vs_pv_commuted")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** The picture matches the earlier exploratory work. PV of Claims alone gives a wide, fanned cloud in which projection year drives the spread. PV of Commuted Claims gives a close-to-linear relationship on the log scale, with a level shift between deferred periods and "streaks" that follow the outstanding term. The earlier conclusion therefore stands: PV of Commuted Claims is the main driver, and a second variable (PV of Claims, the movements) is needed to separate new incidence from older claims. This is the starting point for Part 1 (Section 5).

# COMMAND ----------

# MAGIC %md
# MAGIC # 3. The modelled quantity and the features
# MAGIC
# MAGIC ## 3.1 The modelled quantity is `ln(1 + VaR)` – why not `VaR` or `ln(VaR)`
# MAGIC
# MAGIC Everything in this notebook – the exploration in Section 2 and the models from Section 5 – uses **`ln(1 + VaR)`**, the same `ln(1 + x)` transform that is applied to the cashflow drivers. A prediction is converted back to capital with `VaR = EXP(prediction) × S − 1`, where `S` is a smearing factor (Section 4.3).
# MAGIC
# MAGIC **Why not model VaR directly?**
# MAGIC - VaR is extremely right-skewed (Chart 1). A model fitted on the capital scale is dominated by the few largest values and fits the small ones poorly, whereas the measure that matters here – the percentage error of each projection – treats every projection alike.
# MAGIC - The relationship between VaR and its drivers is multiplicative: Charts 2, 7 and 8 show straight bands on the log scale and fans on the raw scale. On the raw scale a formula would need many interaction terms to imitate this.
# MAGIC - A formula on the raw scale can predict a **negative** capital value for some inputs. A formula on the log scale cannot.
# MAGIC
# MAGIC **Why `ln(1 + VaR)` and not `ln(VaR)`, which the earlier work used?** In this data every VaR is positive, so `ln(VaR)` can be computed, and we test it directly (Sections 5.4 and 7.5). The honest result is that **accuracy does not decide the question**: `ln(VaR)` is marginally more accurate overall (about 0.1–0.3 percentage points of MAPE for the final model, up to about 0.7 for Part 1 alone), and on the few rows with VaR below 10 it is clearly better for Part 1 alone (mean error about 40% against 50% on Test A) but about equal for the final model (5.7% against 5.4%). We moved to `ln(1 + VaR)` for robustness and consistency, at that small cost:
# MAGIC 1. **It is defined for every VaR ≥ 0.** `ln(VaR)` is undefined at zero and extreme for a very small value. A single scenario or year with no capital in future data would stop a `ln(VaR)` model, or distort the fit. Here the smallest VaR is 1.29, so the data give no warning of this, but a proxy meant to be re-run on new data should not depend on it.
# MAGIC 2. **It is consistent with the drivers.** Every driver already enters as `ln(1 + max(x, 0))` because the drivers contain genuine zeros. Using the same transform for the target keeps all formulas uniform, and in Excel it is the same `LN(1 + …)` and `EXP(…) − 1` pattern everywhere.
# MAGIC 3. **It slightly reduces the leverage of very small capital values.** A 1% change in VaR moves `ln(VaR)` by 0.01 whatever the size, but moves `ln(1 + VaR)` by `0.01 × VaR / (1 + VaR)` – a little less for the smallest values (table below). Projections with a VaR below 10 are only 1.4% of rows and about 0.01% of total capital, so this matters little financially; it is also the reason the small-value accuracy can differ slightly between the two targets.
# MAGIC
# MAGIC For all but the smallest values the two transforms are practically identical. Accuracy for low-capital projections is reported separately in Sections 5.4 and 7.5 so that the effect of the choice is visible.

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
# MAGIC ## 3.2 Drivers and rating factors
# MAGIC
# MAGIC **Drivers.** Seven cashflow and exposure measures enter as `ln(1 + max(x, 0))`. The sums at risk are the **end-of-year (EOY)** values, and the log keeps genuine zeros, so no row needs special handling.
# MAGIC
# MAGIC | Feature | Source field |
# MAGIC |---|---|
# MAGIC | `ln_PV_Commuted` | PV Commuted Claims |
# MAGIC | `ln_PV_Claims` | PV Claims |
# MAGIC | `ln_PV_Premiums` | PV Premiums |
# MAGIC | `ln_SAR_Active` | Annual Sum at Risk Active Lives EOY |
# MAGIC | `ln_SAR_Sick` | Annual Sum at Risk Sick Lives EOY |
# MAGIC | `ln_Active_Sick_Move` | Movement: Active Sick |
# MAGIC | `ln_Sick_Recovery` | Movement: Sick Recovery |
# MAGIC
# MAGIC **Rating factors (used by Part 2 only, never by Part 1):** Contract_Type, Premium Segment (RP/NLP), Benefit Type, entry Age, OccClass, Sex, Smoker. The five two-level factors are coded 0/1 and Age and OccClass enter as numbers, so each tree split is a simple comparison. The coding is listed in Section 6.1.
# MAGIC
# MAGIC **Not predictors of the final model:** Deferred Period and Benefit Period (reporting only), Term, Year, Term Remaining, attained age, `Weight`, `Count`.
# MAGIC
# MAGIC **Inputs used only by the alternatives in Section 7.7.**
# MAGIC
# MAGIC - `Term Remaining = Term − Year + 1`, used as `ln(Term Remaining)` and **only** as an input to the Reviewable discount. The discount is a feature of the time left for the insurer to reprice (Chart 4), and Term Remaining measures that directly. Term and Year are not used, even there.
# MAGIC - Six scale-free ratios of the drivers, each the difference of two `ln(1 + x)` drivers, so they do not depend on the size of the policy. They stand in for deferred period, which is not an input (Chart 4a):
# MAGIC
# MAGIC | Feature | Definition | What it measures |
# MAGIC |---|---|---|
# MAGIC | `r_inc` | `ln_Active_Sick_Move − ln_SAR_Active` | new claims relative to the active sum at risk (incidence) |
# MAGIC | `r_sick_act` | `ln_SAR_Sick − ln_SAR_Active` | claims in payment relative to active exposure |
# MAGIC | `r_rec` | `ln_Sick_Recovery − ln_SAR_Sick` | recoveries relative to claims in payment |
# MAGIC | `r_clm_prem` | `ln_PV_Claims − ln_PV_Premiums` | future claims relative to future premiums |
# MAGIC | `r_cc_clm` | `ln_PV_Commuted − ln_PV_Claims` | commuted claims relative to claims |
# MAGIC | `r_cc_prem` | `ln_PV_Commuted − ln_PV_Premiums` | commuted claims relative to premiums |
# MAGIC
# MAGIC **Policy and scenario identifiers.** A *policy* is a pricing `Run` + `MP_ID`. The Guaranteed and Reviewable scenarios of the same pricing run have identical inputs, so they always stay together when the data are split. A *scenario path* is `ERC_Run` + `MP_ID` (one row per projection year); it is the unit for the present-value measure in Section 4.1.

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
DISCOUNT_FEATURES = ["ln_TR"] + RATIO_FEATURES      # Section 7.7 alternatives only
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
# MAGIC # 4. How the models are tested
# MAGIC
# MAGIC ## 4.1 How accuracy is measured – read this first
# MAGIC
# MAGIC Every model is judged **out of sample**: on policies (or pricing runs) that were not used to fit it. Only five measures are used. All are errors of the **VaR itself** (not of its logarithm), because that is what has a financial meaning.
# MAGIC
# MAGIC | Measure | What it is | Why we look at it | How to read it |
# MAGIC |---|---|---|---|
# MAGIC | **MAPE** – mean absolute percentage error | For each projection, `|predicted − actual| / actual`; then the average over all projections | The main measure, Every projection counts equally, whether its capital is large or small | 5% means a typical projection is out by 5% of its own value. Lower is better |
# MAGIC | **Median APE** | The middle value of the same percentage errors | Shows the *typical* projection and is not pulled up by a few bad ones | If the median is much lower than MAPE, a minority of projections carry large errors |
# MAGIC | **WAPE** – weighted absolute percentage error | `Σ |predicted − actual| / Σ actual`, i.e. total absolute error divided by total capital | Measures the error **in money**: a miss on a large capital value counts more than the same percentage miss on a small one. It answers "how much capital is mis-stated, relative to the capital held" | If WAPE is far below MAPE, the model is accurate where the capital is large and weaker on small values. If it is above MAPE, the largest values are the worst predicted |
# MAGIC | **Within ±5%** | Share of projections whose percentage error is at most 5% | An easy-to-communicate tolerance test | 90% means nine projections in ten are within 5% of the stochastic result. Higher is better |
# MAGIC | **PV VaR MAPE** | For each scenario path (one policy, one scenario, all years) the VaR is discounted and added up over the projection (mid-year average, discounted with `Interest Rate`, as in the earlier work); then `|predicted − actual| / actual` is averaged over paths | The present-value view used in the earlier work: year-by-year errors partly cancel over a path, so this shows the error that matters if the path total is used | Lower than MAPE is expected, because over- and under-prediction in different years offset. It must **not** be read as projection-level accuracy |
# MAGIC
# MAGIC **Worked example.** Two projections: actual 100 and 1,000. Predicted 110 and 1,000. Percentage errors are 10% and 0%, so MAPE = 5% and the median is 5%. WAPE = (10 + 0) / 1,100 = 0.9%, because the miss is on the small value. Within ±5% = 50%.
# MAGIC
# MAGIC These five measures look at each projection on its own. In pricing the proxy is not used on its own level: a multiplier is set for each `ERC_Run` so that the proxy's PV of VaR matches the stochastic model, and only the shape inside the run is relied on. Section 4.4 adds two tests on that basis. They answer the questions that matter in use; the five measures above remain the general accuracy check.
# MAGIC
# MAGIC ## 4.2 Two tests
# MAGIC
# MAGIC 1. **Test A – unseen model points (primary).** 75% of policies are used to fit, 25% to test, stratified by deferred period (seed 42), with each policy kept whole, so no projection year of a test policy is seen in fitting. This tests how well the proxy predicts model points it has not seen, for pricing runs it has seen.
# MAGIC 2. **Test B – unseen pricing runs (stricter).** The 16 pricing runs are placed into four groups of four; each group is predicted by a model fitted on the other twelve (including re-selecting the Part 1 terms and re-growing the trees). The groups are built by sorting the runs by premium segment, benefit type and benefit period, so each group contains the four runs of one benefit period (NRA, STIP1, STIP2 or STIP5). The model therefore faces a benefit period it has never seen. Because Benefit Period is not a predictor, only the drivers and rating factors can tell it about a new configuration.
# MAGIC
# MAGIC **What to look for:** a model that does better on both tests. A model that is much better on Test A than on Test B is relying on having seen similar products.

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
# MAGIC ## 4.3 Converting a prediction back to capital
# MAGIC
# MAGIC The models predict `ln(1 + VaR)`. Exponentiating a prediction of a log gives, on average, slightly too low a value (the average of `exp(error)` is not 1). The standard fix, **Duan's smearing factor** `S = average of exp(residual)` over the rows used to fit, corrects this with a single constant: `VaR = EXP(prediction) × S − 1`. In Excel it is one cell. The smearing factor is always calculated on the fitting rows only.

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
# MAGIC ## 4.4 The pricing tests: errors after the run multiplier, and cross-subsidy inside a run
# MAGIC
# MAGIC **Why.** Pricing compares the proxy with the stochastic model for each `ERC_Run`, sets a multiplier on the PV of VaR and applies it outside the model. A proxy that is 10% too high for every row of a run is therefore harmless; one that is right on average but 10% too high on deferred-52 lives and too low on deferred-1 lives moves capital from one group of policyholders to another inside the same run. That is the cross-subsidy we want to avoid.
# MAGIC
# MAGIC **Rescaling.** For each `ERC_Run` the multiplier is `k = Σ actual PV of VaR / Σ predicted PV of VaR` over the held-out rows of that run. The PV is the same as in the PV VaR MAPE: mid-year VaR (`0.5 × VaR_t + 0.5 × VaR_t+1`, zero after the last year) discounted with `Interest Rate` along each scenario path. Every prediction in the run is multiplied by `k`.
# MAGIC
# MAGIC **Test (i) – errors after rescaling.** The five measures of Section 4.1, recalculated on the rescaled predictions.
# MAGIC
# MAGIC **Test (ii) – cross-subsidy.** For each run and each level of a factor that varies inside the run (deferred period, entry age, occupation class, sex, smoker, and the term remaining band 1, 2–5, 6–10, 11–25, 26–40 years), the ratio `R = Σ rescaled predicted PV / Σ actual PV` over the rows of that level. `R = 1.03` means that level would be charged 3% more capital than the stochastic model gives it, paid for by the other levels of the run. Term remaining is tested in two ways: in bands over all policies of the run, and in bands within each term cohort (`Term × TR band`, 12 levels: term 10 has 3 bands, term 25 has 4 and term 40 has 5), so that the shape over the life of a policy is tested without mixing the cohorts. There are 29 levels per run and 32 runs, so 928 cells.
# MAGIC
# MAGIC **Tolerance.** A cell is flagged when `|R − 1| > 5%` **and** `|R − 1|` is more than two standard errors. 5% is the cross-subsidy we would accept between groups of policyholders in the same run: it is of the same order as the error of the proxy itself, and below it a separate treatment would add complexity for little benefit. The second condition allows for small counts. Each cell holds only the scenario paths of one run at one level (24 to 72 paths per cell), and capital inside a cell is concentrated in a few model points, so a ratio a few points away from 1 can come from one or two paths. The standard error is the usual ratio-estimator error over the paths in the cell, `SE = √(Σ (p_i − R·a_i)² × n/(n−1)) / Σ a_i`, where `p_i` and `a_i` are the predicted and actual PV of path `i`'s rows in the cell. A ratio outside ±5% that is within two standard errors is reported but not flagged.
# MAGIC
# MAGIC **Materiality.** A large ratio on a level that holds little of the run's capital moves little money. Each cell therefore also shows its share of the run's PV of VaR, and for each run and factor we report the capital moved, `½ × Σ |R − 1| × share` over the levels of the factor: the proportion of the run's PV of VaR charged to the wrong levels.
# MAGIC
# MAGIC **Held-out data only.** Both tests use predictions for rows the model has not seen:
# MAGIC
# MAGIC - **5-fold cross-validation by policy.** Policies are split into five folds stratified by deferred period (seed 42); each fold is predicted by a model fitted on the other four, so every row has one held-out prediction. This is Test A extended to the whole data, so that every run and level is tested.
# MAGIC - **Test B.** The pricing-run groups of Section 4.2: each benefit period is predicted by a model that has not seen it.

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
# MAGIC # 5. Part 1 – a short regression formula
# MAGIC
# MAGIC ## 5.1 Starting point: the models from the earlier work
# MAGIC
# MAGIC The earlier fitting work used unweighted regressions on the log of VaR with a few log cashflow drivers, leaving out rows where PV Commuted Claims is zero. We re-fit three of those models on this data (no Deferred Period or Benefit Period, no rating factors) as the **reference point** that any new proposal has to beat:
# MAGIC
# MAGIC | | Model | Form |
# MAGIC |---|---|---|
# MAGIC | **E1** | PV Commuted Claims only | `ln(1+VaR) = a + b·ln(PVCC)` |
# MAGIC | **E2** | The earlier final proposal | adds `ln(PV Claims)` |
# MAGIC | **E3** | The best linear model of the earlier improvement tests | adds Active→Sick, Sick Recovery and one interaction (`ln(SAR Sick EOY) × ln(Sick Recovery)`) |
# MAGIC
# MAGIC **What to look for:** coefficients of a similar size to the earlier work (about 0.6–0.7 on PV Commuted Claims and 0.2–0.5 on PV Claims), and errors that fall as variables are added.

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
# MAGIC ## 5.2 Stepwise selection: how many terms are worth having?
# MAGIC
# MAGIC **The idea.** The cashflow drivers can be combined into a pool of 35 candidate terms: the 7 drivers themselves and all 28 products of pairs of drivers (squares included). **Forward stepwise selection** builds the formula one term at a time: at each step it adds the one candidate that reduces the remaining squared error the most, and the coefficients are re-fitted by ordinary least squares. It is fitted on `ln(1+VaR)`, unweighted, with no rating factors.
# MAGIC
# MAGIC **How many terms?** More terms always fit the fitting data better, so the right size is judged **out of sample** (Test A and Test B; in Test B the terms are re-selected on each set of fitting runs, so the selection itself is tested). We look for the point where adding terms stops paying – the "80:20" point, where a small fraction of the candidate terms delivers most of the achievable improvement. The table shows the share of the improvement between a 1-term and a 35-term model that has been achieved.
# MAGIC
# MAGIC **What to look for:** a steep fall in error over the first few terms followed by a flat tail. The choice of `PART1_TERMS` (Section 0) should sit at the bend.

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
# MAGIC ### Chart 9 – Error against the number of terms
# MAGIC
# MAGIC **Why / question:** where is the bend in the curve – how many terms are worth having?
# MAGIC **Look for:** the steep part ending and the curve flattening; the horizontal dotted line is the best model from the earlier work (E3), so any point below it is already an improvement.

# COMMAND ----------

fig, ax = plt.subplots(figsize=(9.5, 4.8))
ax.plot(stepwise_table["Terms"], stepwise_table["MAPE – Test A"] * 100, marker="o", lw=2, color=C_INK, label="Test A – unseen model points")
ax.plot(stepwise_table["Terms"], stepwise_table["MAPE – Test B"] * 100, marker="s", ls="--", lw=2, color=C_MID, label="Test B – unseen pricing runs")
e3 = [r for r in result_rows if r["Model"].startswith("E3")]
for r_, colr, lab in zip(e3, [C_INK, C_MID], ["Test A", "Test B"]):
    ax.axhline(r_["MAPE"] * 100, color=colr, ls=":", lw=1.2, label=f"Best earlier-work model (E3), {lab}")
ax.axvline(PART1_TERMS, color=C_GREY, ls="--", lw=1)
ax.text(PART1_TERMS + 0.3, ax.get_ylim()[1] * 0.93, f"{PART1_TERMS} terms", color=C_GREY, fontsize=9)
ax.set(xlabel="Number of stepwise terms (plus intercept)", ylabel="MAPE (%)", title="Chart 9 – Error against number of Part 1 terms (dotted = best earlier-work model E3)")
ax.legend()
save_chart(fig, "stepwise_terms")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** The first few terms do most of the work. Going from 1 to 5 terms cuts the mean error from 27.2% to 13.5% on Test A and from 31.3% to 16.6% on Test B – about **78% and 81%** of the whole improvement available from the full 35-term pool, using 5 of the 35 candidate terms (the 80:20 pattern). After 5 terms the curve flattens: a sixth term gains only 0.4 points on Test A and 0.3 on Test B, ten terms gain a further 2.4 and 1.7 points, and even all 35 terms reach only 9.5% and 13.2%. The Test B line is not perfectly smooth (4 terms is slightly worse than 3) because the terms are re-selected on each set of fitting runs. **Five terms is therefore the bend**, and the 5-term formula is already better than E3 (16.4% and 17.8%). The first five terms selected are, in order, PV Commuted Claims × PV Claims, Sick Recovery², SAR Sick × Sick Recovery, PV Claims and PV Commuted Claims. What remains after Part 1 is mostly curvature and segment effects that cannot be reached by adding more product terms, which is the job of Part 2.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5.3 The Part 1 formula
# MAGIC
# MAGIC **Why / question:** the formula with the chosen number of terms, fitted on the Test A fitting policies, and how it compares with the earlier-work models on both tests. The final proxy is later re-fitted on all data (Section 8); coefficients move only slightly.
# MAGIC
# MAGIC **What to look for:** a formula short enough to write on one line, with every term having a clear meaning; and an error clearly below E3.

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
# MAGIC **Interpretation.** Part 1 improves on the best earlier-work model E3 on almost every measure, with a similar number of terms. On Test A the mean error falls from 16.4% to 13.4%, the median from 13.8% to 8.5%, the share within ±5% rises from 18.5% to 30.8% and the present-value error falls from 12.6% to 9.7%. On Test B the mean error is 16.6% against 17.8%, the median 9.7% against 15.1% and the share within ±5% 28.5% against 16.8%. **WAPE barely moves (18.3% against 19.2% on Test A) and is slightly worse on Test B (23.0% against 22.0%)**: Part 1 is better for the typical projection but no better for the largest capital values, so a minority of large projections carry large errors – which is also why the median is so much lower than the mean. Because the formula contains products of drivers, the coefficients are not elasticities; the effect of one driver depends on the level of the others, so the formula should be read as a whole.
# MAGIC
# MAGIC **Part 1 alone is still not accurate at projection level**: about 70% of projections are more than 5% out. It is a clear, auditable base, and Part 2 is what brings projection-level accuracy.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5.4 Check: `ln(1 + VaR)` versus `ln(VaR)`
# MAGIC
# MAGIC **Why / question:** Section 3.1 explained why the target is `ln(1 + VaR)`. Here is the direct test: the same stepwise Part 1 (same pool, same number of terms, same tests) fitted on `ln(VaR)` instead, with predictions converted back as `EXP(prediction) × S`. If the choice mattered for accuracy we would see it here, in particular on the projections with the smallest VaR.
# MAGIC
# MAGIC **What to look for:** nearly identical errors overall; any difference concentrated in the rows with VaR below 10.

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
# MAGIC **Interpretation.** Fitted on `ln(VaR)`, Part 1 is slightly more accurate than on `ln(1+VaR)`: 12.8% against 13.5% on Test A and 16.4% against 16.6% on Test B. The difference comes mostly from the projections with a VaR below 10 (218 rows in the Test A hold-out, 809 in Test B), where both are poor and `ln(VaR)` is clearly better (mean error 40% against 50% on Test A). On the other 98.6% of projections (VaR of 10 or more) the two are within 0.5 points (12.4% against 12.9% on Test A, 15.5% against 15.7% on Test B). So accuracy does **not** favour `ln(1+VaR)`; the reasons for using it are robustness to zero or very small capital and consistency with the driver transform (Section 3.1), and the cost is small. Section 7.5 repeats the comparison for the final model.

# COMMAND ----------

# MAGIC %md
# MAGIC # 6. Part 2 – boosted trees on what Part 1 misses
# MAGIC
# MAGIC ## 6.1 What Part 2 is
# MAGIC
# MAGIC **A decision tree** asks a short series of yes/no questions about a projection ("is `ln_PV_Commuted` ≤ 4.1? is it a Reviewable contract?") and ends in a *leaf* that holds a number. **Boosting** builds many small trees one after another: each new tree is fitted to the error that is left after Part 1 and all earlier trees, and its leaf values are added, scaled by a small learning rate. The final prediction is
# MAGIC
# MAGIC `ln(1+VaR) = Part 1 formula + learning rate × (tree 1 + tree 2 + … + tree N)`, then `VaR = EXP(·) × S − 1`.
# MAGIC
# MAGIC **Why this suits the task.**
# MAGIC - Each tree is a set of `IF` rules with a threshold, so it is as transparent as a lookup table and is written directly as an Excel `IF` formula. There are no hidden weights.
# MAGIC - Trees pick up curvature and interactions between drivers and rating factors automatically, which is what Part 1 cannot do with 5 terms.
# MAGIC - It is deterministic: no random sampling is used (every tree sees every row), the settings are fixed, and the seed only breaks exact ties.
# MAGIC
# MAGIC **Inputs to the trees.** The seven drivers `ln(1 + x)` and the seven rating factors coded as numbers (listed below). Deferred Period and Benefit Period are **not** inputs.
# MAGIC
# MAGIC **Settings (Section 0).** `N_TREES` trees, learning rate `TREE_LEARNING_RATE`, at least `TREE_MIN_LEAF` rows in every leaf, squared-error loss on `ln(1+VaR)`. The only setting varied is the **depth**: a tree of depth *d* asks up to *d* questions in a row and has up to `2^d` leaves, so depth controls how much interaction a single tree can capture – and how many rules you have to audit (`N_TREES × 2^d`).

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
# MAGIC ## 6.2 Comparing tree depths
# MAGIC
# MAGIC **Why / question:** how deep do the trees need to be? Deeper trees capture more interaction and fit Test A better, but they have more rules to audit and can over-fit product configurations that appear only in the fitting runs – which Test B is designed to expose.
# MAGIC
# MAGIC **What to look for:** the depth where Test B stops improving; a growing gap between Test A and Test B (over-fitting); and the number of rules. The rule that proposes a depth (Section 6.3) uses the *worse* of the two tests, so a depth cannot win on Test A alone.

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
# MAGIC ### Chart 10 – Error and number of rules by tree depth
# MAGIC
# MAGIC **Why / question:** one picture of the depth trade-off.
# MAGIC **Look for:** the Test A line falling steadily while the Test B line flattens (or rises); the grey bars are the number of rules to audit.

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
fig.suptitle("Chart 10 – Boosted-tree depth: accuracy and size", y=1.02)
save_chart(fig, "tree_depth")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** Both tests improve with every extra level, so there is no depth at which the trees clearly over-fit. On Test A the mean error falls from 9.9% (depth 1) to 3.2% (depth 6) and on Test B from 14.3% to 9.8%, against 13.5% and 16.6% for Part 1 alone. Even stumps (depth 1, 400 one-question rules) improve on Part 1, and the share of projections within ±5% rises from 31% to 42% (depth 1) and 80% (depth 6) on Test A, and from 29% to 35% and 45% on Test B.
# MAGIC
# MAGIC The gains shrink as depth increases: each extra level takes off 2.5, 1.4, 1.2, 1.0 and 0.6 points on Test A, but only 1.5, 1.3, 0.9, 0.7 and 0.3 points on Test B. Going from depth 5 to 6 adds 73% more rules (5,461 to 9,469) for 0.3 points on Test B. The **gap between the tests also widens** (4.4 points at depth 1, 6.6 at depth 6): deeper trees describe product configurations they have seen better than ones they have not, so Test B is the better guide to a new configuration.
# MAGIC
# MAGIC The recommendation rule (Section 6.3) proposes depth 6, because it has the lowest worse-of-two MAPE and depth 5 misses the 0.25-point tolerance by a hair (0.26 points). If the size of the rule set matters more to you than the last third of a point on Test B, depth 4 (about 2,950 rules) or 5 are reasonable alternatives; set `CHOSEN_TREE_DEPTH` accordingly.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6.3 Choose the tree depth  –  **your input**
# MAGIC
# MAGIC Set `CHOSEN_TREE_DEPTH` in the next cell to the depth you want in the final model. Everything after this cell – the segment results (Section 7), the final specification and the Excel calculator (Section 8) and the outputs (Section 9) – uses the depth you set.
# MAGIC
# MAGIC - Leave it as `None` to use the **recommended depth**: the one with the lowest worse-of-the-two-tests MAPE; if a shallower depth is within 0.25 percentage points of that, the shallower one is used (fewer rules to audit for the same accuracy). The recommendation is not made on WAPE alone, and Within ±5% and WAPE are shown for reference.
# MAGIC - Or set it to any depth in `TREE_DEPTHS` (for example `3`).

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
print("Best earlier-work model (the 'before' in Section 7):", BEST_EARLIER)

# COMMAND ----------

# MAGIC %md
# MAGIC # 7. Results of the chosen model in detail
# MAGIC
# MAGIC From here the comparison is between three models, all on **unseen** data: the **best earlier-work model** (the "before"), **Part 1 alone**, and the **final model** (Part 1 + trees at the chosen depth, the "after"). Tables are shown for Test A; the same tables for Test B are exported to CSV.
# MAGIC
# MAGIC ## 7.1 Overall accuracy of the final model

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
# MAGIC **Interpretation.** The three columns show what each step buys. **Test A (model points not seen in fitting):** mean error 16.4% (earlier-work E3) → 13.4% (Part 1) → **3.2%** (final); median 13.8% → 8.5% → 2.3%; WAPE 19.2% → 18.3% → 3.9%; within ±5% 18.5% → 30.8% → **79.5%**; present-value error 12.6% → 9.7% → 2.1%. Part 2 does almost all of the work at projection level.
# MAGIC
# MAGIC **Test B (pricing runs not seen at all) is the harder, more realistic test of a new product configuration:** mean error 17.8% → 16.6% → **9.8%**; median 15.1% → 9.7% → 5.9%; WAPE 22.0% → 23.0% → 13.4%; within ±5% 16.8% → 28.5% → 45.2%; present-value error 13.7% → 11.6% → 6.1%. The final model is better on every measure and on both tests, but for a genuinely new configuration a typical projection is about 6% out and fewer than half are within ±5%. Quote Test A for projections of model points like those in the fitting data, and Test B for new product configurations.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7.2 Where is the error? Predicted against actual, and error by projection year
# MAGIC
# MAGIC **Why / question:** do the models track the stochastic result across the whole range of values, and is any projection year worse than others (for example the last year before a policy ends)? Projection year is used here only to *look at* the errors; it is not a predictor.
# MAGIC
# MAGIC **What to look for:** in Chart 11, points hugging the diagonal; a fan or curve away from it means a size-dependent error. In Chart 12, a low, flat line; spikes mark years the model handles badly.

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
fig.suptitle("Chart 11 – Predicted against actual VaR, Test A (dashed line = perfect)", y=1.01)
save_chart(fig, "actual_vs_predicted")

fig, ax = plt.subplots(figsize=(9.5, 4.5))
for lab, p, colr, ls_ in [("Before: " + BEFORE, pred_A["Before"], "#b0b0b0", ":"), ("Part 1 alone", pred_A["Part 1"], C_MID, "--"), ("After: " + AFTER, pred_A["After"], C_INK, "-")]:
    ape = pd.Series(np.abs(p - test_data[TARGET_COL].to_numpy()) / test_data[TARGET_COL].to_numpy()).groupby(test_data[YEAR_COL].to_numpy()).mean() * 100
    ax.plot(ape.index, ape.values, lw=2, color=colr, ls=ls_, label=lab)
ax.set(xlabel="Projection year", ylabel="MAPE (%)", title="Chart 12 – Mean absolute % error by projection year, Test A")
ax.legend()
save_chart(fig, "error_by_year")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** **Chart 11.** The earlier-work model scatters widely around the diagonal. Part 1 is tighter through the middle of the range but fans out for the smallest values (below about 30), where it over-predicts. The final model hugs the diagonal over the whole range, from a VaR of about 2 up to about 11,000, with no curve or fan. **Chart 12.** The earlier-work model and Part 1 both spike in years 10, 25 and 40 (mean error up to 23%, 27% and about 50%): these are the final years of the term-10, term-25 and term-40 cohorts, when capital is small and the cashflow drivers are close to zero. The final model has no such spikes: its mean error stays between about 2.6% and 4.7% in every year up to 39, and rises to 6.2% only in year 40, which is still its worst year. Both are Test A; on pricing runs the model has not seen (Test B) the mean error is 9.8% rather than 3.2% (Section 7.1), so treat Test A as the best case.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7.3 Accuracy by Deferred Period, Benefit Period and other levels – for every group
# MAGIC
# MAGIC **Why / question:** an average can hide segments that are badly predicted. Because Deferred Period and Benefit Period are not predictors, this table is the test of whether the drivers and rating factors alone capture their effects. The same split is shown for the whole book, for **Guaranteed** and **Reviewable** separately, and for **RP** and **NLP** separately.
# MAGIC
# MAGIC **What to look for:** *After* lower than *Before* in every cell; any segment where it is not; and whether Guaranteed and Reviewable (or RP and NLP) differ from each other – a systematic difference would mean that the contract type or premium segment needs its own treatment. Cells with few rows are noisy; the row count is shown.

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
# MAGIC ### Chart 13 – Deferred Period and Benefit Period results: Guaranteed vs Reviewable, and RP vs NLP
# MAGIC
# MAGIC **Why / question:** the two splits (Guaranteed vs Reviewable, RP vs NLP) side by side. Light bars are the earlier-work model, solid bars the final model; colours separate the two groups being compared.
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
fig.suptitle("Chart 13 – MAPE by Deferred Period and Benefit Period, before and after, Test A", y=1.0)
fig.tight_layout()
save_chart(fig, "dp_bp_by_group")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 14 – Map of the final model's error for every group and level
# MAGIC
# MAGIC **Why / question:** an overview of the whole of Section 7.3 for the final model.
# MAGIC **What to look for:** a uniformly light map. Dark cells are the places to investigate; a dark row would mean one group (for example Reviewable) is systematically worse.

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
ax.set_title("Chart 14 – MAPE of the final model by group and level, Test A (cells with < 50 rows left blank)")
save_chart(fig, "error_map")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** **Test A – no segment is worse than before.** The final model beats the earlier-work model in all 115 level-by-group cells (Section 7.3), and every cell is between about 2% and 4.5% mean error. The two splits compared are very similar: Guaranteed 3.1% and Reviewable 3.3% overall, RP 3.2% and NLP 3.2%. By Deferred Period the mean error is 4.4% for DP 1, 3.0% for DP 13 and 2.3% for DP 52; by Benefit Period it is 3.8% for NRA, 3.0% for STIP1, 2.9% for STIP2 and 3.3% for STIP5. The weakest cells are DP 1 (about 4.4%, 65% within ±5%, and 4.5% for Reviewable and for NLP), entry age 55 (4.1%, 72% within ±5%), the first projection year (4.1%) and Benefit Period NRA (3.8%). These are the places to review first. Reviewable is slightly less accurate than Guaranteed in most cells, so the Reviewable discount remains the hardest effect to capture, but the gap is only 0.2 points overall.
# MAGIC
# MAGIC **Part 1 alone is not uniformly better than the earlier-work model:** it is clearly better for most levels but worse for Benefit Period NRA (21.9% against 16.8%) and in the last years of the projection. Part 2 corrects this.
# MAGIC
# MAGIC **Test B (new pricing runs) – the one real weakness.** Test B holds out one benefit period at a time: each group of four pricing runs is the four runs of NRA, STIP1, STIP2 or STIP5, so the model is asked to predict a benefit period that is absent from its fitting data. The final model beats the earlier-work model in 110 of the 115 cells, and the five exceptions are all **Benefit Period NRA** (20.0% against 19.2% for All business; Part 1 alone is much worse at 30.4%). NRA differs from the three STIP periods, so with it held out nothing in the fitting data resembles it and the model has to extrapolate. The three STIP periods are predicted far better: STIP2 4.3%, STIP1 7.3%, STIP5 7.6%. DP 1 is the next weakest on Test B (13.2%, only 23% within ±5%), against 6.9% for DP 13 and 9.2% for DP 52. For a product whose benefit period is not represented in the fitting runs, a typical error of 5–8% is the appropriate expectation, and 20% for a benefit design unlike any in the data.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7.4 Guaranteed versus Reviewable and RP versus NLP – do the models reproduce the gaps?
# MAGIC
# MAGIC **Why / question:** Reviewable capital is below Guaranteed (by an amount that depends on deferred period and term remaining) and NLP capital is close to RP capital for otherwise identical business (Charts 4 and 5). A proxy with no deferred-period or benefit-period input should still reproduce these gaps. The table compares **actual** and **predicted** ratios for every matched pair (Reviewable and Guaranteed of the same pricing run, model point and year; NLP and RP of the same benefit type, benefit period, contract type, model point and year). It uses the Test B predictions, in which each pricing run is predicted by a model that has not seen it, so that every pair is available.
# MAGIC
# MAGIC **What to look for:** predicted ratios close to actual ratios in every deferred period; the model with the rating factors should be closer.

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
# MAGIC **Interpretation.** Actual Reviewable ÷ Guaranteed capital is 0.867, 0.929 and 0.941 for deferred periods 1, 13 and 52. The earlier-work model and Part 1 have no rating factors, so they predict a ratio of exactly 1.00 and miss the Reviewable discount by 13, 7 and 6 percentage points. The final model, which has the rating factors through its trees, predicts 0.864, 0.921 and 0.929 – within 0.3, 0.8 and 1.2 points – without being given the deferred period. For NLP ÷ RP the actual ratios are all within 0.6 points of 1 (0.994, 0.997, 0.998), and the final model predicts 0.995, 1.002 and 1.001. So the drivers and rating factors carry these effects even though Deferred Period is not an input.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7.5 Check: does the choice of `ln(1 + VaR)` hold for the final model?
# MAGIC
# MAGIC Section 5.4 compared the two targets for Part 1. This repeats the comparison for the **final model** (Part 1 + trees at the chosen depth), which is the one that matters.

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
# MAGIC **Interpretation.** For the final model the two targets are almost indistinguishable: mean error 3.1% (`ln(VaR)`) against 3.2% (`ln(1+VaR)`) on Test A and 9.5% against 9.8% on Test B; on projections with VaR below 10 the errors are 5.7% against 5.4% on Test A and 36.6% against 37.5% on Test B. Once Part 2 is added, the choice of target changes accuracy by at most 0.3 points, so `ln(1+VaR)` is kept for its robustness and consistency (Section 3.1).

# COMMAND ----------


# MAGIC %md
# MAGIC ## 7.6 The pricing tests: the final model after the run multiplier
# MAGIC
# MAGIC **Why / question:** in use each run is rescaled to the stochastic PV of VaR, so the question is whether the final model gets the shape inside each run right. This applies test (i) and test (ii) of Section 4.4 to held-out predictions from 5-fold cross-validation by policy and from Test B.
# MAGIC
# MAGIC **What to look for:** errors after rescaling compared with before; how many of the 928 run × level cells are outside the 5% tolerance and beyond two standard errors; and whether the flagged cells follow a run attribute or a factor level.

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
# MAGIC ### Chart 15 – Cross-subsidy map: rescaled predicted ÷ actual PV of VaR for every run and level
# MAGIC
# MAGIC **Why / question:** where inside the runs does the proxy move capital between policyholders once the run multiplier is applied?
# MAGIC **What to look for:** white cells (ratio close to 1). Red cells are charged too much and blue too little; a cross marks a flagged cell (outside ±5% and beyond two standard errors). Runs are sorted by benefit period so that patterns by run attribute show as blocks.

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
fig.suptitle("Chart 15 – Cross-subsidy inside each run after the run multiplier (× = flagged)", y=0.98)
save_chart(fig, "cross_subsidy_map")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** **Known runs (5-fold cross-validation by policy).** After each run is rescaled to its stochastic PV of VaR, the mean error per projection is 3.5% (3.2% before rescaling), with a median of 2.8% and 76.8% within ±5%. Rescaling sets the run total right but does not reduce row errors, because the multiplier (0.969 to 1.051) is driven by the large deferred-1, long-term cells. 55 of the 928 cells are flagged. The most capital charged to the wrong levels of one factor in any run is 1.1% of the run's PV of VaR (0.4% on average).
# MAGIC
# MAGIC Most of the flagged cells hold very little capital. 37 are term × term remaining cells and 11 are term remaining bands, and 34 of these 48 are the final year of a term cohort or the final-year band, which hold 0.2% of run PV or less. The largest ratio, 1.122, is one of these. The flags that carry money are the six deferred-13 cells in STIP1 runs (median ratio 1.071, about 5% of run PV each), the 6–10 year band of one STIP1 run (1.056, 15% of run PV), age 55 in one STIP1 run (1.050, 13% of run PV) and a few 2–5 and 6–10 year cells for term 10 in STIP1, STIP2 and STIP5 runs (ratios 0.93 to 1.07, 3% to 10% of run PV).
# MAGIC
# MAGIC By benefit period, STIP1 runs have 26 flagged cells, NRA 15, STIP5 9 and STIP2 5. Every combination of contract type, premium segment and benefit type has some (3 to 12 each). Reviewable runs have more than Guaranteed runs (34 against 21), but the difference is all in the final-year cells (23 against 11); in the other cells the counts are 11 and 10. So on known runs the pooled model reproduces most of the shapes in Charts 3a and 3b. What it misses is mainly the end of the term, where little capital is held.
# MAGIC
# MAGIC **Unseen benefit period (Test B).** This is where the proxy is weak. After rescaling, the mean error is 12.5% (9.8% before), 240 cells are flagged, and up to 3.6% of a run's PV of VaR is charged to the wrong levels of one factor (1.0% on average). The flags come in blocks by benefit period (Chart 15): NRA 103, STIP5 69, STIP1 43, STIP2 25. They are spread evenly over contract type, premium segment and benefit type (25 to 33 in each combination).
# MAGIC
# MAGIC - **NRA runs** are charged too much at deferred 52 (median 1.226) and 13 (1.122), at age 55 (1.118) and in the final year (1.36 to 1.99 by term), and too little at 6–10 and 2–5 years left for term 25 (0.789 and 0.840) and 11–25 years for term 40 (0.895). In other words the model gives NRA runs a STIP-like shape over the term, without the NRA fall-off close to expiry in Chart 3b.
# MAGIC - **STIP1 runs** are charged too much at deferred 13 (1.202) and 52 (1.079).
# MAGIC - **STIP5 runs** are charged too little at deferred 13 and 52 (about 0.92) and in the last 5 years of the term (0.89 to 0.93).
# MAGIC - **STIP2**, the benefit period in the middle of the range, is predicted best.
# MAGIC
# MAGIC NRA, STIP1 and STIP5 lie at or near the edges of the shapes in Charts 3a and 3b. Hypothesis: the drivers do not carry enough information about the benefit period to rebuild its shape over deferred period and term remaining, so the model takes something close to the shape of the benefit periods it has seen.
# MAGIC
# MAGIC **Tolerance.** 5% per run × level cell, flagged only if also beyond two standard errors. With 24 to 72 scenario paths in every cell the standard errors are small: on known runs 0.1 to 8.8 points (median 0.7), on Test B 0.2 to 21.9 points (median 1.6). The noise rule removes 2 of 57 cells on known runs and 19 of 259 on Test B. The largest standard errors are in the final-year cells, so the rule matters most there.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7.7 Separate treatments where the shape differs between runs – built beside the final model
# MAGIC
# MAGIC **Why / question:** Chart 3a shows that the shape of capital inside a run differs between runs, and Charts 4 to 4b show that the Reviewable discount depends on deferred period and time to expiry. Where a difference larger than the 5% tolerance follows a run attribute that the model may use, a separate treatment for that attribute could reduce cross-subsidy. Benefit period cannot be used (it is not a model input, and Test B is the check that the rules do not depend on it), so the candidates follow contract type, benefit type and premium segment. Each alternative is fitted with the same settings as the final model and tested on the same held-out data; the final model is not changed.
# MAGIC
# MAGIC | Alternative | What changes |
# MAGIC |---|---|
# MAGIC | Separate by contract type | One Part 1 + trees model for Guaranteed runs and one for Reviewable runs |
# MAGIC | Separate by benefit type | One model for Level and one for Escalating runs (Chart 3a: largest gaps by benefit type at ages 25 and 55) |
# MAGIC | Separate by premium segment | One model for RP and one for NLP (Chart 3a: gaps below 5%, included for completeness) |
# MAGIC | Guaranteed model + Reviewable discount | The final model structure fitted to Guaranteed runs only; Reviewable capital is the Guaranteed prediction times a discount `exp(d)`, where `d` is a small boosted-tree model (depth 3, 150 trees) fitted to `ln(1 + VaR_R) − ln(1 + VaR_G)` on paired rows. Its inputs are `ln(Term Remaining)` and the scale-free ratios of Section 3.2, which stand in for deferred period (Chart 4a) |
# MAGIC | Ratio inputs to the trees | The final model with the six scale-free ratios added to the tree inputs |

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
# MAGIC **Interpretation.** Separate treatment by an attribute gives at most a modest gain, and only one alternative improves the tests materially.
# MAGIC
# MAGIC - **Separate by contract type:** 48 flagged cells on known runs against 55, and 225 against 240 on Test B, with a mean error of 3.4% against 3.5% on known runs and 12.9% against 12.5% on Test B. On known runs the split evens out the flags between Guaranteed and Reviewable runs (25 and 23 against 21 and 34), but the most capital moved in a run is the same (1.1%) and on Test B it is higher (4.3% against 3.6%). A small gain, not enough to justify two models.
# MAGIC - **Guaranteed model + Reviewable discount** (with `ln(Term Remaining)` and the ratios): 53 and 242 flagged cells against 55 and 240, and up to 1.6% of run PV moved on known runs against 1.1%. No gain. The trees already pick up the discount through `Contract_Type` and the drivers (Section 7.4), so the explicit Term Remaining input is not needed.
# MAGIC - **Separate by premium segment:** clearly worse on known runs (98 flagged, mean error 5.0% against 3.5%), because each model sees only half the data. This agrees with Charts 3a and 3b, where RP and NLP runs have the same shape.
# MAGIC - **Separate by benefit type:** a little better on both sets. On known runs 43 cells are flagged against 55 (mean error 3.4%); on Test B 196 against 240 (mean error 11.3% against 12.5%, NRA 73 against 103). But the most capital moved in a run is higher on both (1.2% against 1.1%, and 3.9% against 3.6%), and STIP1 on Test B is slightly worse (46 against 43). A mixed result, not a clear win.
# MAGIC - **Ratio inputs to the trees:** clearly better on known runs. Mean error after rescaling is 2.3% against 3.5%, 90.5% of projections are within ±5% against 76.8%, 28 cells are flagged against 55, the most capital moved is 0.7% of run PV against 1.1%, and the run multipliers are tighter (0.982 to 1.019). All 28 flagged cells are final-year cells holding 0.2% of run PV or less; the deferred-13 and 2–10 year flags of the final model are gone. On Test B it is better overall: mean error 10.7% against 12.5%, median 5.3% against 7.9%, 162 cells flagged against 240, STIP5 1 against 69, STIP2 7 against 25 and STIP1 30 against 43. NRA is worse (124 against 103) and the most capital moved is higher (4.0% against 3.6%). Hypothesis: the ratios give the trees deferred period almost directly (Chart 4a), which fixes most of the deferred-13 and term-remaining errors on known runs, but they do not tell the model about an unseen long benefit period.
# MAGIC
# MAGIC **On splitting where the shape differs.** The shape inside a run does differ between runs (Charts 3a and 3b). But the model's errors after rescaling do not follow contract type, premium segment or benefit type, which are the attributes a split can use. They follow benefit period, which cannot be used and which Test B holds out. Splitting by the usable attributes therefore removes little of the cross-subsidy. The remaining weakness, unseen NRA shapes in particular, can only be fixed by information that identifies the benefit period's effect; the ratios help for STIP1, STIP2 and STIP5 but not NRA.
# MAGIC
# MAGIC **Decision.** The final model is unchanged in this notebook, so the two can be compared on the same tests. The ratio-input model is the one alternative that wins on both held-out sets in total. It needs only six more input columns, each the difference of two driver columns already in the calculator, so it stays reproducible in Excel with the same settings and seed. It is recommended as the next final model, subject to building and checking its Excel calculator and accepting the NRA result on Test B. Separate models by contract type, benefit type or premium segment, and the explicit Reviewable discount, are not recommended.

# COMMAND ----------

# MAGIC %md
# MAGIC # 8. Final model specification and Excel replication
# MAGIC
# MAGIC ## 8.1 The final model, fitted on all data
# MAGIC
# MAGIC The Part 1 terms are re-selected and the trees re-grown on **all** 57,600 rows (no hold-out), at the depth chosen in Section 6.3. For a model-point-year with raw inputs `x₁…x₇` and rating factors:
# MAGIC
# MAGIC 1. `zᵢ = LN(1 + MAX(xᵢ, 0))` for the seven drivers.
# MAGIC 2. **Part 1:** `η₁ = β₀ + Σ βⱼ · termⱼ` – five terms, each a driver or a product of two drivers.
# MAGIC 3. **Part 2:** the rating factors are coded as in Section 6.1. Each of the trees reads the drivers and the coded factors, follows its `IF` rules to a leaf and returns the leaf value `vₜ`. `η₂ = learning rate × Σₜ vₜ`.
# MAGIC 4. **Prediction:** `VaR = EXP(η₁ + η₂) × S − 1`, with `S` the smearing factor of Section 4.3.
# MAGIC
# MAGIC **Deterministic and reproducible.** The settings are fixed, no random sampling is used, and after fitting every coefficient, threshold and leaf value is frozen and exported. The Excel workbook contains only arithmetic, `LN`, `EXP`, `IF`, `SUM` and `SUMPRODUCT`; nothing is random or iterative. The next cell re-implements the whole model **from the exported tables only** and checks that it reproduces the fitted predictions.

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
# MAGIC ## 8.2 Excel calculator workbook with live formulas
# MAGIC
# MAGIC `ERC_Excel_Calculator.xlsx` contains one row per model-point-year for a sample of 192 rows (every ERC scenario × the first and last projection year of each cohort window: years 1, 10, 11, 25, 26, 40). Each row holds its inputs, the drivers `z`, the coded rating factors, the five Part 1 terms (with the coefficients in row 2), one column per tree – a visible nested `IF` that reads its thresholds and leaf values from the `Trees` sheet – and then `Prediction = EXP(η₁ + learning rate × SUM(trees)) × S − 1`. Sheets `Parameters`, `Part1` and `Trees` hold the complete specification. `Python_Prediction` and `Check` compare the Excel result with the notebook (differences about 1e-13 or smaller). Copy the calculator rows down to score more model points.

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
# MAGIC # 9. Repeated 80/20 cross-validation of the final model
# MAGIC
# MAGIC **Why / question:** Test A used one 75/25 split and Test B held out whole benefit periods. A single split can be lucky or unlucky, so here the final model is checked again with the classic scheme: **fit on 4/5 of the policies, test on the other 1/5, and repeat 10 times with a different random split each time.** Every repeat re-does the whole fit – Part 1 terms re-selected, trees re-grown at the chosen depth, smearing factor recalculated – on the 80% only.
# MAGIC
# MAGIC - The split is by **policy** (pricing run + model point), so the Guaranteed and Reviewable scenarios of a policy, and all its projection years, are always on the same side.
# MAGIC - Each split is stratified by deferred period, as in Test A. Seeds are fixed, so the result is reproducible.
# MAGIC - The test sets of different repeats overlap (this is repeated random splitting, not 10-fold), which is fine for judging how much the accuracy moves from split to split.
# MAGIC
# MAGIC **What to look for:** a mean error close to Test A's, and a small spread between repeats. A wide spread would mean the result depends on which policies happen to be in the test set.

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
fig.suptitle("Chart 16 – Final model, ten repeats of fit-on-80% / test-on-20%", y=1.02)
save_chart(fig, "cv_repeats")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation.** Across the ten 80/20 splits the final model's mean error is **3.2%** (range 3.0% to 3.6%, standard deviation 0.2 points), median 2.3%, WAPE 4.0% (3.6% to 4.7%), present-value error 2.1%, and **79.9% of projections are within ±5%** (77.2% to 82.0%). Test A (3.2% and 79.5%) sits in the middle of this range, so the Test A result was not a lucky split. The pattern by segment is the same as before: Deferred Period 1 is weakest (4.4% on average, at most 5.1%, 66% within ±5%) and Deferred Period 52 strongest (2.5%); Benefit Period NRA 3.5%, STIP1 3.2%, STIP2 2.8%, STIP5 3.4%; Guaranteed 3.1% against Reviewable 3.3%; RP 3.2% against NLP 3.2%. Every segment's worst repeat stays below 5.2%.
# MAGIC
# MAGIC **The five Part 1 terms are not identical in every repeat.** The product of PV Commuted Claims and PV Claims and Sick Recovery² were selected in all ten, PV Claims and PV Commuted Claims in nine, and the fifth term varies (the final model's set appeared in 3 of 10, a variant with SAR Sick² in 5, and in one repeat a different set that uses PV Premiums). Accuracy barely moved in those repeats because the trees absorb whatever the last Part 1 term would have explained. It does mean the exact fifth term should not be over-interpreted; the first four are the stable core of Part 1.
# MAGIC
# MAGIC **What this test does and does not show.** The repeats split by policy within pricing runs the model has seen, so, like Test A, they measure accuracy on model points not used for fitting. They do not test new product configurations; for that, Test B (9.8% mean error with a whole benefit period held out) remains the guide.

# COMMAND ----------

# MAGIC %md
# MAGIC # 10. Outputs and summary
# MAGIC
# MAGIC All outputs go to the output sub-folder printed in Section 0. Nothing existing is overwritten.

# COMMAND ----------

tables = {
    "01_results_both_tests": results, "02_stepwise_path": stepwise_table, "03_tree_depth_comparison": depth_table,
    "04_target_check_part1": target_check, "05_target_check_final": target_check_final, "06_split_summary": split_summary,
    "07_segments_testA": seg_A, "08_segments_testB": seg_B, "09_pair_ratios": pair_ratios,
    "10_final_parameters": final_parameters, "11_part1_terms": part1_terms,
    "13_cv_repeats": cv_results, "14_cv_summary": cv_summary, "15_cv_segments": cv_segments, "16_cv_part1_term_sets": term_sets,
    "17_pricing_tests_final": pricing_final, "18_alternatives": alternatives, "19_within_run_shape_gaps": shape_gaps,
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
