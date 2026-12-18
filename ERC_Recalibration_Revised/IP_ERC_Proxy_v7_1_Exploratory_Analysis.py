# Databricks notebook source
# MAGIC %md
# MAGIC # Income Protection ERC proxy – exploratory analysis
# MAGIC
# MAGIC **Purpose**
# MAGIC
# MAGIC - Look at the stochastic ERC capital (`var_stochastic`, "VaR") before any model is fitted.
# MAGIC - Find which fields drive capital, and how the shape of capital inside a run differs between runs.
# MAGIC - Feed the model fitting notebook, which picks up from the choice of `ln(1 + VaR)` as the modelled quantity.
# MAGIC
# MAGIC **How the proxy is used in pricing**
# MAGIC
# MAGIC - Each `ERC_Run` is rescaled to the stochastic PV of VaR by a multiplier, outside the proxy.
# MAGIC - So the level of a run does not matter. The shape inside a run does: relative capital by deferred period, age, occupation class, sex, smoker and year.
# MAGIC - A wrong shape moves capital between policyholders in the same run (cross-subsidy).
# MAGIC
# MAGIC **Data rules**
# MAGIC
# MAGIC - `Weight` and `Count` are not used.
# MAGIC - RP-only fields (`Premium scalar`, `commuted_claims`, `pv_commuted_claims`) are dropped on load. Missing values are never set to zero.
# MAGIC - `ERC_Run` identifies a scenario. The pricing `Run` is shared by a Guaranteed and a Reviewable scenario.
# MAGIC - `Term`, `Year` and `Term Remaining` are used here to look at the data only.
# MAGIC
# MAGIC **How to run**
# MAGIC
# MAGIC - Upload to the data-lake folder that holds the input files and run all. Needs `numpy`, `pandas`, `matplotlib`.
# MAGIC - The input folder is found from the notebook location, or set `INPUT_DIR_OVERRIDE` (Section 0).
# MAGIC - Outputs go to a new sub-folder (`OUTPUT_SUBFOLDER`). Nothing existing is overwritten.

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


warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 60)
pd.set_option("display.float_format", lambda v: f"{v:,.4f}")

# ---- Locations --------------------------------------------------------------
INPUT_DIR_OVERRIDE = None          # e.g. "/Volumes/catalog/schema/erc/ERC Recalibration"
OUTPUT_SUBFOLDER = "outputs_v7_exploratory_analysis"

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

RANDOM_STATE = 42                  # fixed seed for chart samples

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

print("pandas", pd.__version__, "| numpy", np.__version__, "| matplotlib", matplotlib.__version__)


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
# MAGIC - RP and NLP files are stacked into one table.
# MAGIC - RP-only fields are dropped here, so nothing later can use them.
# MAGIC - Nothing is filled with zero.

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
# MAGIC ## 1.2 Identifiers and run mapping
# MAGIC
# MAGIC - `ERC_Run`: the ERC scenario (32).
# MAGIC - `Run`: the pricing run (16), shared by one Guaranteed and one Reviewable scenario.
# MAGIC - Every scenario must agree with `ERC_Run_Mapping.csv`. Any failure stops the notebook.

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
# MAGIC ## 1.3 Data quality and coverage
# MAGIC
# MAGIC **Question:** does each scenario hold the same model-point grid, and how does the number in force change over the projection?
# MAGIC
# MAGIC **Look for:**
# MAGIC
# MAGIC - 1,800 rows and 72 model points per scenario.
# MAGIC - 72 model points in years 1–10, 48 in years 11–25 (term 10 expired), 24 in years 26–40 (term 40 only).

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
# MAGIC **Interpretation**
# MAGIC
# MAGIC - No missing targets, duplicates or negative inputs.
# MAGIC - PV Commuted Claims and PV Premiums are zero on 768 rows each: all deferred-52 rows in the final policy year.
# MAGIC   - A 52-week deferral cannot start paying before the term ends, so there is nothing to commute and no premium left.
# MAGIC   - VaR on these rows is small but not zero (1.29 to 25.54). Hypothesis: capital on claims already in payment, which are still in PV Claims.
# MAGIC - `Movement: Sick Recovery` is zero on 768 other rows: deferred 52 in projection year 1. Hypothesis: no claim is in payment in the first year, so nobody can recover.
# MAGIC - These zeros are genuine and are kept. `ln(1 + x)` handles them.
# MAGIC - `ClaimBenefitPeriod`, `Lapse Basis` and `NRA` take one value only, so they cannot be rating factors.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1.4 What varies inside an ERC_Run
# MAGIC
# MAGIC **Question:** which fields are fixed inside a run and which vary?
# MAGIC
# MAGIC **Look for:** contract type, premium segment, benefit type and benefit period fixed in each run; the same 72 model points in every run.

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
# MAGIC **Interpretation**
# MAGIC
# MAGIC - Contract type, premium segment, benefit type and benefit period are fixed inside a run. The 32 runs are the 32 combinations, one run each.
# MAGIC - Inside every run the following vary on the same 72-model-point grid: deferred period (3), entry age (3), term (3), occupation class (2), sex (2), smoker (2) and year (40).
# MAGIC - `BenefitAmount` takes 6 values inside a run (24 over all runs).
# MAGIC - Entry age and term are one-to-one: age 25 has term 40, age 40 term 25, age 55 term 10. Age and term effects cannot be separated.
# MAGIC - Consequence:
# MAGIC   - The run multiplier absorbs any level effect of the four run attributes.
# MAGIC   - They matter only through the shape inside a run.
# MAGIC   - Cross-subsidy can arise by deferred period, age/term, occupation class, sex, smoker and time to expiry.

# COMMAND ----------

# MAGIC %md
# MAGIC # 2. Level of capital and its drivers
# MAGIC
# MAGIC - All charts use `ln(1 + VaR)`.
# MAGIC - Charts 1 to 3 pool all runs, so differences in run level and in shape inside a run are mixed.
# MAGIC - Section 3 looks at the shape inside a run.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 1 – Distribution of ln(1 + VaR)
# MAGIC
# MAGIC **Question:** is VaR heavily skewed, and is the log scale more regular?
# MAGIC
# MAGIC **Look for:** separate humps on the log scale, and whether deferred period explains them (right-hand panel).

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
# MAGIC **Interpretation**
# MAGIC
# MAGIC - VaR is very right-skewed: median 207, maximum 13,358.
# MAGIC - On the log scale there are two humps, and they are deferred period.
# MAGIC   - Deferred 1 forms the upper hump (median ln(1 + VaR) 7.31).
# MAGIC   - Deferred 13 and 52 overlap in the lower hump (4.97 and 4.63).
# MAGIC   - The gap means median capital for a 1-week deferral is about ten times that of the longer deferrals.
# MAGIC - Hypothesis: with a 1-week deferral nearly every sickness becomes a claim, so there are far more claims in payment.
# MAGIC - Within each deferred period the log distribution is regular. This supports working on the log scale.
# MAGIC - Deferred period is not a model input, so the cashflow fields have to carry this difference.
# MAGIC - A few large model points dominate any £-weighted error, so the model notebook reports both £-weighted and per-row errors.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 2 – ln(1 + VaR) against the main cashflow fields
# MAGIC
# MAGIC **Question:** how closely does VaR follow PV Commuted Claims, PV Claims and PV Premiums on the log scale?
# MAGIC
# MAGIC **Look for:** tight bands (strong driver), curvature, and separate RP and NLP bands.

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
# MAGIC **Interpretation**
# MAGIC
# MAGIC - All three present values follow ln(1 + VaR) closely: correlations 0.94 (PV Claims), 0.94 (PV Commuted Claims), 0.93 (PV Premiums).
# MAGIC - RP and NLP overlap against PV Commuted Claims and PV Claims. Against PV Premiums, NLP sits slightly above RP.
# MAGIC - The bands curve and widen at low values, so one straight line on one field is not enough.
# MAGIC - The column of points at zero is the 768 deferred-52 final-year rows (Section 1.3).

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 3 – ln(1 + VaR) by business segment (all runs pooled)
# MAGIC
# MAGIC **Question:** how much do contract, premium and benefit design move the level of capital?
# MAGIC
# MAGIC **Look for:** differences in medians against the spread within each segment.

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
# MAGIC **Interpretation**
# MAGIC
# MAGIC - Median ln(1 + VaR):
# MAGIC   - Deferred period: 7.31 (1 week), 4.97 (13), 4.63 (52).
# MAGIC   - Benefit period: NRA 5.90, STIP5 5.57, STIP2 5.06, STIP1 4.66. Capital rises with the length of the benefit period. Hypothesis: longer claim payments mean more exposure to recovery and mortality risk.
# MAGIC   - Benefit type: Escalating 5.61, Level 4.99.
# MAGIC   - Contract type: Guaranteed 5.38, Reviewable 5.29.
# MAGIC   - Premium segment: 5.34 for both.
# MAGIC - The four run attributes are fixed in a run. Their differences here are mostly run level, which the pricing multiplier removes.
# MAGIC - Deferred period varies inside a run, so its difference is a shape effect.

# COMMAND ----------

# MAGIC %md
# MAGIC # 3. Shape of each rating factor inside a run
# MAGIC
# MAGIC ### Chart 4 – VaR per unit of benefit by term remaining, all levels of a factor on one chart
# MAGIC
# MAGIC **Question:** does the shape of each rating factor over the remaining term differ between runs, and does it follow a run attribute?
# MAGIC
# MAGIC **Measure:** for each level and year of term remaining, Σ VaR ÷ Σ BenefitAmount over the model points in force.
# MAGIC
# MAGIC - Dividing by benefit amount removes the different benefit amounts set in each run (first two tables).
# MAGIC - Pricing allocates capital, not capital per unit of benefit. This view is for comparing risk shapes.
# MAGIC
# MAGIC **Layout**
# MAGIC
# MAGIC - One chart per factor (4.1 deferred period, 4.2 age, 4.3 occupation class, 4.4 sex, 4.5 smoker).
# MAGIC - Rows: benefit period. Columns: benefit type × contract type.
# MAGIC - RP and NLP are added together: their shapes are the same (tables below).
# MAGIC - Each line is one level of the factor; the base level is black.
# MAGIC
# MAGIC **Look for**
# MAGIC
# MAGIC - Log scale: the vertical gap between two lines is their ratio (the relativity).
# MAGIC - A gap that stays the same along the term means a constant relativity.
# MAGIC - Gaps that differ between panels show which run attribute changes the shape.
# MAGIC - Age 40 appears only in the last 25 years and age 55 in the last 10 (age and term are one-to-one).
# MAGIC - Steps at 25 and 10 years remaining are where term-25 and term-10 policies join. The mix is the same in every run.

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

BENEFIT_PERIODS = sorted(shape_df["Benefit Period"].astype(str).unique())
ATTR_ORDER = ["Benefit Period", "Benefit Type", "Contract_Type", "Premium Segment"]
ATTR_NAMES = {"Benefit Period": "benefit period", "Benefit Type": "benefit type", "Contract_Type": "contract type", "Premium Segment": "premium segment"}
ATTR_GROUP_COLOURS = {"Benefit Period": BP_COLOURS,
                      "Benefit Type": {"Escalating": C_ESC, "Level": C_LEV},
                      "Contract_Type": {"Guaranteed": C_GUAR, "Reviewable": C_REV},
                      "Premium Segment": {"RP": C_RP, "NLP": C_NLP}}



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
    fig.suptitle(f"Chart 4.{k_} – {f}: VaR per unit of benefit by term remaining (log scale), all levels on one chart\n"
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
# MAGIC **Interpretation**
# MAGIC
# MAGIC **Benefit amounts**
# MAGIC
# MAGIC - Occupation class 4 has 0.500 of the class 1 benefit in Level runs and 0.435 in Escalating runs.
# MAGIC - Age 40 and age 55 have 1.612 and 1.626 times the age 25 benefit in NRA runs, but 1.298 and 1.180 in STIP runs.
# MAGIC - Contract type and premium segment do not change the amounts.
# MAGIC
# MAGIC **Overall**
# MAGIC
# MAGIC - In every panel the lines of one factor fall together towards expiry. Most of the shape over the term is common to all levels.
# MAGIC - What differs between panels is the gap between lines (the relativity). The tables give it run by run, by term remaining band.
# MAGIC
# MAGIC **Benefit period changes the gaps for almost every factor (30 of 32 factor × band cells differ by more than 5%)**
# MAGIC
# MAGIC - Deferred period (Chart 4.1) differs most.
# MAGIC   - NRA: deferred 13 and 52 run roughly parallel to deferred 1 until the last few years.
# MAGIC   - STIP: they sit much further below deferred 1 long before expiry and close up towards it.
# MAGIC   - Deferred 52 ÷ 1 at 26–40 years remaining: STIP1 0.030, STIP2 0.051, STIP5 0.085, NRA 0.090.
# MAGIC   - Deferred 13 ÷ 1 at 26–40 years: STIP1 0.045, NRA 0.121.
# MAGIC   - Final year: close across benefit periods (deferred 13: 0.098 to 0.113).
# MAGIC - Sex (Chart 4.4): male capital is well below female only in NRA runs, and less so in STIP5.
# MAGIC   - Male ÷ female at 26–40 years: NRA 0.467, STIP1 0.939, STIP2 0.914, STIP5 0.783.
# MAGIC   - Final year: 0.896 to 0.954 for all benefit periods.
# MAGIC - Smoker (Chart 4.5): about 1.21 to 1.24 in STIP1 and STIP2 and 1.29 to 1.32 in STIP5 throughout. NRA falls from 1.366 (26–40 years) to 1.108 (final year).
# MAGIC - Age (Chart 4.2): age 55 ÷ 25 at 6–10 years is 1.630 in NRA runs against 2.477 to 2.634 in STIP runs.
# MAGIC
# MAGIC **Benefit type matters mainly for age**
# MAGIC
# MAGIC - Escalating NRA: the three age lines lie almost on top of each other. Level: older ages sit clearly above age 25.
# MAGIC - Age 40 ÷ 25: Escalating 1.100 to 1.200, Level 1.810 to 1.905.
# MAGIC - Age 55 ÷ 25: Escalating 1.288 to 1.425, Level 3.384 to 3.694.
# MAGIC - Hypothesis: `BenefitAmount` is the starting benefit. A young life with the same term remaining is further into an escalating policy, so its benefit has grown more. Per unit of starting benefit the young ages then look heavier.
# MAGIC - Benefit type also moves deferred 52 at 26–40 years (Escalating 0.069, Level 0.059) and occupation class 4 at 26–40 years (1.981 against 2.145).
# MAGIC - Sex and smoker: below 5% in every band.
# MAGIC
# MAGIC **Contract type moves the gaps a little, more so far from expiry**
# MAGIC
# MAGIC - Reviewable has higher deferred-period relativities: deferred 52 0.079 against 0.071 (11–25 years), 0.098 against 0.087 (6–10 years).
# MAGIC - Reviewable has a lower occupation relativity long before expiry: class 4 at 26–40 years 2.009 against 2.116.
# MAGIC - 11 of 32 cells differ by more than 5%, the largest by 12.3%. In the final year the two are the same.
# MAGIC
# MAGIC **Premium segment makes no difference:** no cell differs by more than 3.3%.
# MAGIC
# MAGIC **Conclusion**
# MAGIC
# MAGIC - Contract type, premium segment and (apart from age) benefit type keep much the same gaps over the term.
# MAGIC - The gaps differ by benefit period, above all for deferred period and sex.
# MAGIC - Benefit period is not a model input. The model notebook tests whether the proxy gets these shapes right for a benefit period it has not seen.

# COMMAND ----------

# MAGIC %md
# MAGIC # 4. Guaranteed and Reviewable
# MAGIC
# MAGIC ### Chart 5 – Reviewable ÷ Guaranteed capital
# MAGIC
# MAGIC **Question:** the two scenarios of a pricing run share the same cashflow inputs. Is their capital ratio constant, or does it move with deferred period and time to expiry?
# MAGIC
# MAGIC **Look for:**
# MAGIC
# MAGIC - How the ratio moves with deferred period and term remaining.
# MAGIC - The ratio is row by row (same pricing run, model point and year) and summarised by its median.
# MAGIC - Reviewable lets the insurer reprice, so the ratio should not exceed 1.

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
fig.suptitle("Chart 5 – Reviewable versus Guaranteed capital on identical inputs", y=1.02)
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
# MAGIC **Interpretation**
# MAGIC
# MAGIC - Row-by-row ratio: mean 0.910, median 0.917, range 0.626 to 1.007.
# MAGIC - 193 of 28,800 rows are above 1, only 30 above 1.001. Final year: 1.000 to 1.0004.
# MAGIC   - Hypothesis: simulation noise between the two stochastic runs. To confirm with the owner of the stochastic model.
# MAGIC - The discount is largest for deferred 1 and grows with time to expiry:
# MAGIC   - Deferred 1: 0.950 with 1–2 years left, 0.833 at 15–20 years.
# MAGIC   - Deferred 13: 0.987 to 0.907. Deferred 52: 0.994 to 0.921.
# MAGIC   - Beyond 15–20 years it turns slightly back (0.842, 0.902, 0.918 at 30–40 years).
# MAGIC - Hypothesis: more time left means more reviews, so more room to respond. Beyond 15–20 years extra reviews add little.
# MAGIC - **If Reviewable runs were given the Guaranteed shape** and rescaled to their own PV of VaR (last table):
# MAGIC   - Deferred 1, long-term cells: mildly over-charged (median 1.042 at 11–25 years, at most 1.061).
# MAGIC   - Final year: charged 0.821 to 0.854 of its capital. Deferred 13 and 52 with 2–5 years left: about 0.85.
# MAGIC   - So ignoring the Reviewable shape would move up to about 18% on short-term, longer-deferred cells.
# MAGIC - The model has to capture the discount through `Contract_Type` and the cashflow fields.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 6 – Does the Reviewable discount depend on the run attributes?
# MAGIC
# MAGIC **Question:** if the discount differs by premium segment, benefit type or benefit period, one contract type treatment would move capital inside the Reviewable runs.
# MAGIC
# MAGIC **Layout:** one panel per attribute, median ratio by term remaining band. The last panel combines premium segment with NRA against STIP.
# MAGIC
# MAGIC **Look for:** lines in a panel that separate by more than a few points at the same time to expiry.

# COMMAND ----------


rg_x = g_side.reset_index().merge(r_side.reset_index()[["Run", MP_COL, YEAR_COL, TARGET_COL]],
                                  on=["Run", MP_COL, YEAR_COL], suffixes=("_G", "_R"))
rg_x["R_over_G"] = rg_x[f"{TARGET_COL}_R"] / rg_x[f"{TARGET_COL}_G"]
rg_x["TR band"] = pd.cut(rg_x["Term Remaining"], TR_BAND_EDGES, labels=TR_BAND_LABELS).astype(str)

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
fig.suptitle("Chart 6 – Reviewable / Guaranteed capital by time to expiry, by run attribute (median over rows in each group)", y=1.02)
save_chart(fig, "rg_by_attribute")
rg_attr_tables = {a: rg_x.groupby(["TR band", a])["R_over_G"].median().unstack(a).reindex(TR_BAND_LABELS) for a in rg_attrs + ["PS × BP"]}
for a in rg_attrs + ["PS × BP"]:
    show(rg_attr_tables[a].round(3).reset_index(), f"Median R/G by term remaining band and {a}")
rg_run = rg_x.groupby(["PS × BP", "Run", "TR band"])["R_over_G"].median().unstack("TR band")[TR_BAND_LABELS]
show(rg_run.groupby("PS × BP").agg(["min", "max"]).round(3).reset_index(), "Spread of the run medians within each premium segment × benefit period group")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation**
# MAGIC
# MAGIC - **Benefit type: no effect.** At most 0.4 points apart (for example 0.898 against 0.902 at 11–25 years).
# MAGIC - **Premium segment and benefit period act together.**
# MAGIC   - Pooled RP and NLP are equal up to 10 years (0.981 against 0.978 at 2–5; 0.936 against 0.941 at 6–10).
# MAGIC   - Beyond 10 years RP has the larger discount: 0.883 against 0.912 at 11–25 years, 0.882 against 0.915 at 26–40.
# MAGIC   - Pooled NRA has a smaller discount than STIP from 2–5 years on (0.920 against 0.888–0.893 at 26–40 years).
# MAGIC - The last panel shows this is one effect:
# MAGIC   - RP with a STIP benefit period: 0.874 at 11–25 years and 0.875 at 26–40 (run medians 0.868–0.885).
# MAGIC   - RP NRA stays with NLP (run medians 0.908–0.924). NLP runs are close together (0.905–0.927).
# MAGIC   - The extra discount belongs to **RP with a limited benefit period**.
# MAGIC - Hypothesis: under risk premiums the premium rises with age, so a late review acts on a larger premium. To confirm with the pricing team.
# MAGIC - Deferred period is still the clearest separator (Chart 5).
# MAGIC - These are within pricing runs, so they are not mix. Premium segment is a rating factor; benefit period is not.

# COMMAND ----------

# MAGIC %md
# MAGIC # 5. RP and NLP
# MAGIC
# MAGIC ### Chart 7 – RP against NLP capital for the same business
# MAGIC
# MAGIC **Question:** is NLP capital a smooth function of RP capital for the same product, model point and year, or does it need its own model?
# MAGIC
# MAGIC **Look for:** points close to the 45° line, and the spread of the NLP ÷ RP ratio by deferred period.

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
fig.suptitle("Chart 7 – RP versus NLP capital on matched contract, benefit, model point and year", y=1.02)
save_chart(fig, "rp_vs_nlp")
print(rp_nlp["NLP_over_RP"].describe().to_string())

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation**
# MAGIC
# MAGIC - Matched RP and NLP capital lies close to the 45° line.
# MAGIC - The NLP ÷ RP ratio is centred near 1, with a spread that depends on deferred period.
# MAGIC - The premium basis changes the level a little, not the basic shape.
# MAGIC - This points to one pooled model with premium segment as a rating factor, not two models on half the data each.

# COMMAND ----------

# MAGIC %md
# MAGIC # 6. Drivers of the pre-recalibration model
# MAGIC
# MAGIC **Question:** the pre-recalibration model uses PV Commuted Claims and PV Claims. How do they relate to VaR in the current data?
# MAGIC
# MAGIC **Hypothesis**
# MAGIC
# MAGIC - PV Claims alone is a weak predictor of VaR.
# MAGIC - PV Commuted Claims is a strong, almost straight-line predictor on the log scale.
# MAGIC - What is left is separated by deferred period and by time to expiry.
# MAGIC
# MAGIC **Look for:**
# MAGIC
# MAGIC - Chart 8: a wide, curved cloud, spread mainly by projection year.
# MAGIC - Chart 9: a tight, straight band; deferred 1 apart from 13 and 52; streaks that follow term remaining.

# COMMAND ----------

model_view = data.assign(**{"Term Remaining": data[TERM_COL] - data[YEAR_COL] + 1})
model_view["DefPeriod"] = model_view["DefPeriod"].astype(str)
_s = model_view.sample(n=min(20000, len(model_view)), random_state=RANDOM_STATE)
fig, ax = plt.subplots(figsize=(7.5, 5))
year_norm = matplotlib.colors.Normalize(vmin=1, vmax=int(model_view[YEAR_COL].max()))
ax.scatter(np.log1p(_s["PV Claims"].clip(lower=0)), np.log1p(_s[TARGET_COL]), c=_s[YEAR_COL], s=4, alpha=0.35, cmap="viridis", norm=year_norm)
ax.set(xlabel="ln(1 + PV Claims)", ylabel="ln(1+VaR)", title="Chart 8 – ln(1+VaR) against ln(1 + PV Claims), coloured by projection year")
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
fig.suptitle("Chart 9 – ln(1+VaR) against ln(1 + PV Commuted Claims) by deferred period, coloured by term remaining", y=1.02)
save_chart(fig, "log_var_vs_pv_commuted")

# COMMAND ----------

# MAGIC %md
# MAGIC **Interpretation**
# MAGIC
# MAGIC - PV Claims alone gives a wide, fanned cloud, spread by projection year.
# MAGIC - PV Commuted Claims gives a near-straight line on the log scale, with a level shift by deferred period and streaks by term remaining.
# MAGIC - So PV Commuted Claims is the main driver. A second field (PV Claims, the movements) is needed to separate new claims from older ones.
# MAGIC - This is the starting point for the regression formula in the model fitting notebook.

# COMMAND ----------

# MAGIC %md
# MAGIC # 7. Summary for the model fitting notebook
# MAGIC
# MAGIC - **Scale:** VaR is very skewed and its relationship with the cashflow fields is multiplicative. Model on the log scale.
# MAGIC - **Main driver:** PV Commuted Claims, with PV Claims and the movements as second fields.
# MAGIC - **Deferred period:** the largest single effect (about ten times the capital for 1-week deferral). It is not a model input, so the cashflow fields must carry it.
# MAGIC - **Shape inside a run:**
# MAGIC   - Benefit period changes the relativities of deferred period, sex, smoker and age over the term.
# MAGIC   - Benefit type changes the age relativity (largely through the starting benefit).
# MAGIC   - Contract type changes them a little; premium segment does not.
# MAGIC - **Reviewable discount:** depends on deferred period, time to expiry, and RP with a STIP benefit period.
# MAGIC - **RP and NLP:** one pooled model with premium segment as a rating factor.
# MAGIC - **Key risk for the proxy:** benefit period is not an input, yet it changes the shape most. The model notebook tests this with a benefit period held out.
# MAGIC
# MAGIC Charts and tables are saved in the output sub-folder.

# COMMAND ----------

# Tables behind the charts, for the model fitting notebook and review
for name, frame in {
    "01_run_structure": run_structure, "02_benefit_amounts": ba_tab.reset_index(),
    "03_relativity_gaps_by_attribute": rel_attr, "04_reviewable_guaranteed_by_dp_and_tr": ratio_summary.reset_index().astype({"TR band": str}),
    "05_reviewable_guaranteed_by_attribute": pd.concat([t.reset_index().melt(id_vars="TR band", var_name="Group", value_name="Median R/G").assign(Attribute=a)
                                                        for a, t in rg_attr_tables.items()], ignore_index=True),
}.items():
    save_csv(frame, name)
print("Outputs:", OUTPUT_DIR)
