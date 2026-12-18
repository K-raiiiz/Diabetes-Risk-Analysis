import json
import warnings
import pandas as pd
import numpy as np
from scipy import stats as _stats

warnings.filterwarnings("ignore")

# 1. Load & Clean Pima Indians Diabetes Dataset
raw = pd.read_csv("diabetes.csv")
clean = raw.copy()
zero_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
zero_counts = {c: int((raw[c] == 0).sum()) for c in zero_cols}

for c in zero_cols:
    clean[c] = clean[c].replace(0, np.nan)
    clean[c] = clean[c].fillna(clean[c].median())

# ── cleaning_summary: before vs. after ────────────────────────────────────
cleaning_summary = {
    "nulls_before":      int(raw.isnull().sum().sum()),
    "nulls_after":       int(clean.isnull().sum().sum()),
    "duplicates_before": int(raw.duplicated().sum()),
    "duplicates_after":  int(clean.duplicated().sum()),
    "zeros": {
        c: {
            "before": int((raw[c] == 0).sum()),
            "after":  int((clean[c] == 0).sum()),
        }
        for c in zero_cols
    },
    "means": {
        c: {
            "before": round(float(raw[c].mean()), 2),
            "after":  round(float(clean[c].mean()), 2),
        }
        for c in zero_cols
    },
    "medians": {
        c: round(float(raw[c].replace(0, np.nan).median()), 2)
        for c in zero_cols
    },
    "total_imputed": sum(int((raw[c] == 0).sum()) for c in zero_cols),
    "valid_zeros": {
        "Pregnancies": int((raw["Pregnancies"] == 0).sum()),
        "Outcome":     int((raw["Outcome"] == 0).sum()),
    },
}

# ── Data Profile & Column Audit ───────────────────────────────────────────
_all_cols = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
             "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"]

_classification = {
    "Pregnancies":              "Numeric Discrete",
    "Glucose":                  "Numeric Continuous",
    "BloodPressure":            "Numeric Continuous",
    "SkinThickness":            "Numeric Continuous",
    "Insulin":                  "Numeric Continuous",
    "BMI":                      "Numeric Continuous",
    "DiabetesPedigreeFunction": "Numeric Continuous",
    "Age":                      "Numeric Discrete",
    "Outcome":                  "Categorical Nominal",
}
_units = {
    "Pregnancies":              "count • valid zeros: 111",
    "Glucose":                  "mg/dL • 5 impossible zeros",
    "BloodPressure":            "mm Hg • 35 impossible zeros",
    "SkinThickness":            "mm • 227 impossible zeros",
    "Insulin":                  "mu U/ml • 374 impossible zeros",
    "BMI":                      "kg/m² • 11 impossible zeros",
    "DiabetesPedigreeFunction": "score • no zeros",
    "Age":                      "years • no zeros",
    "Outcome":                  "0/1 label • valid zeros: 500",
}

df_info = {
    "rows":        int(raw.shape[0]),
    "cols":        int(raw.shape[1]),
    "memory_kb":   round(float(raw.memory_usage(deep=True).sum() / 1024), 2),
    "duplicates":  int(raw.duplicated().sum()),
    "total_nulls": int(raw.isnull().sum().sum()),
}

_zero_missing_cols = {"Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"}
profile_table = []
for c in _all_cols:
    hidden_zero = int((raw[c] == 0).sum()) if c in _zero_missing_cols else 0
    hidden_pct  = round(hidden_zero / len(raw) * 100, 1) if c in _zero_missing_cols else 0.0
    vc          = raw[c].value_counts()
    profile_table.append({
        "col":             c,
        "dtype":           str(raw[c].dtype),
        "class":           _classification[c],
        "non_null":        int(raw[c].notnull().sum()),
        "hidden_zero":     hidden_zero,
        "hidden_pct":      hidden_pct,
        "unique":          int(raw[c].nunique()),
        "example":         str(raw[c].iloc[0]),
        "min":             round(float(raw[c].min()), 2) if c != "Outcome" else None,
        "max":             round(float(raw[c].max()), 2) if c != "Outcome" else None,
        "top_val":         str(vc.index[0]) if c == "Outcome" else None,
        "top_freq":        int(vc.iloc[0])  if c == "Outcome" else None,
        "unit_note":       _units[c],
        "impossible_zero": c in _zero_missing_cols,
    })

desc_raw = raw.describe().T.round(2)
describe_table = []
for c in desc_raw.index:
    row = {k: round(float(v), 2) for k, v in desc_raw.loc[c].items()}
    row["col"] = c
    row["flag_min"] = (c in _zero_missing_cols and row.get("min", 1) == 0.0)
    describe_table.append(row)

categorical_summary = {
    "Outcome": {
        "0": {"count": int((raw["Outcome"] == 0).sum()),
              "pct":   round((raw["Outcome"] == 0).sum() / len(raw) * 100, 1),
              "label": "Non-Diabetic"},
        "1": {"count": int((raw["Outcome"] == 1).sum()),
              "pct":   round((raw["Outcome"] == 1).sum() / len(raw) * 100, 1),
              "label": "Diabetic"},
    }
}

# Prepare JSON payloads for JavaScript
raw_records = raw.to_dict(orient="records")
clean_records = clean.to_dict(orient="records")

# --- Manipulation — AgeBand & BMICat ---
manip = clean.copy()
manip["AgeBand"] = pd.cut(
    manip["Age"],
    bins=[0, 29, 39, 49, 200],
    labels=["<30", "30-40", "40-50", "50+"],
)
manip["BMICat"] = pd.cut(
    manip["BMI"],
    bins=[0, 18.5, 24.9, 29.9, 999],
    labels=["Underweight <18.5", "Normal 18.5-24.9", "Overweight 25-29.9", "Obese >=30"],
)

bmi_group = (
    manip.groupby("BMICat", observed=True)
    .agg(
        Count=("Outcome", "count"),
        Diabetic_pct=("Outcome", lambda x: round(x.mean() * 100, 1)),
        Avg_Glucose=("Glucose", lambda x: round(x.mean(), 1)),
    )
    .reset_index()
)
bmi_groupby_data = bmi_group.to_dict(orient="records")

pivot_raw = (
    manip.groupby(["AgeBand", "BMICat"], observed=True)["Outcome"]
    .mean().mul(100).round(1).reset_index()
)
pivot_data = pivot_raw.to_dict(orient="records")
age_bands  = ["<30", "30-40", "40-50", "50+"]
bmi_cats   = ["Underweight <18.5", "Normal 18.5-24.9", "Overweight 25-29.9", "Obese >=30"]

# --- Distribution shape table ---
_num_cols = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
             "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
shape_rows = []
for c in _num_cols:
    s = clean[c]
    q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
    iqr = q3 - q1
    skew = round(float(s.skew()), 3)
    kurt = round(float(s.kurtosis()), 3)
    if abs(skew) < 0.5:
        skew_lbl = "Symmetric"
    elif skew > 0:
        skew_lbl = "Right-skewed"
    else:
        skew_lbl = "Left-skewed"
    try:
        _, norm_p = _stats.normaltest(s)
        norm_p = round(float(norm_p), 5)
    except Exception:
        norm_p = None
    outliers = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
    shape_rows.append({
        "col": c,
        "mean":     round(float(s.mean()), 2),
        "median":   round(float(s.median()), 2),
        "sd":       round(float(s.std()), 2),
        "iqr":      round(iqr, 2),
        "skew":     skew,
        "skew_lbl": skew_lbl,
        "kurt":     kurt,
        "norm_p":   norm_p,
        "outliers": outliers,
    })

# --- Statistical tests ---
def _cohens_d(a, b):
    na, nb = len(a), len(b)
    pooled = np.sqrt(((na - 1) * a.std() ** 2 + (nb - 1) * b.std() ** 2) / (na + nb - 2))
    return round(float((a.mean() - b.mean()) / pooled), 3) if pooled else 0

g0_glu = clean[clean["Outcome"] == 0]["Glucose"]
g1_glu = clean[clean["Outcome"] == 1]["Glucose"]
t_glu, p_glu = _stats.ttest_ind(g1_glu, g0_glu, equal_var=False)

def _ci95(s):
    n, m, se = len(s), s.mean(), _stats.sem(s)
    lo, hi = _stats.t.interval(0.95, df=n - 1, loc=m, scale=se)
    return round(float(lo), 2), round(float(hi), 2)

ci_all = _ci95(clean["Glucose"])
ci_d   = _ci95(g1_glu)
ci_nd  = _ci95(g0_glu)

ct = pd.crosstab(manip["BMICat"], manip["Outcome"])
chi2, p_chi, _, _ = _stats.chi2_contingency(ct)
n_chi = ct.values.sum()
cramers_v = round(float(np.sqrt(chi2 / (n_chi * (min(ct.shape) - 1)))), 3)

g0_bp = clean[clean["Outcome"] == 0]["BloodPressure"]
g1_bp = clean[clean["Outcome"] == 1]["BloodPressure"]
t_bp, p_bp = _stats.ttest_ind(g1_bp, g0_bp, equal_var=False)

# --- Pure-NumPy Logistic Regression (avoids Windows sklearn DLL block) ---
try:
    _feats = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
              "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
    X = clean[_feats].values.astype(float)
    y = clean["Outcome"].values.astype(float)

    rng = np.random.default_rng(42)
    idx = rng.permutation(len(X))
    split = int(0.8 * len(X))
    tr, te = idx[:split], idx[split:]
    X_tr, X_te = X[tr], X[te]
    y_tr, y_te = y[tr], y[te]

    sc_mean = X_tr.mean(axis=0)
    sc_scale = X_tr.std(axis=0) + 1e-8
    X_tr_s = (X_tr - sc_mean) / sc_scale
    X_te_s = (X_te - sc_mean) / sc_scale

    w = np.zeros(len(_feats))
    b = 0.0
    for _ in range(1500):
        z = np.clip(X_tr_s @ w + b, -50, 50)
        p = 1.0 / (1.0 + np.exp(-z))
        err = p - y_tr
        w -= 0.1 * (X_tr_s.T @ err) / len(y_tr)
        b -= 0.1 * err.mean()

    probs = 1.0 / (1.0 + np.exp(-np.clip(X_te_s @ w + b, -50, 50)))
    preds = (probs >= 0.5).astype(int)
    lr_acc = round(float((preds == y_te).mean() * 100), 1)

    pos = probs[y_te == 1]
    neg = probs[y_te == 0]
    lr_auc = round(float(np.mean((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :]))), 3)

    lr_avail = True
    lr_model = {
        "feats":     list(_feats),
        "means":     [round(float(v), 4) for v in sc_mean],
        "scales":    [round(float(v), 4) for v in sc_scale],
        "coef":      [round(float(v), 4) for v in w],
        "intercept": round(float(b), 4),
        "accuracy":  lr_acc,
        "roc_auc":   lr_auc,
    }
    print(f"Pure-NumPy Logistic Regression ready! Accuracy: {lr_acc}% | ROC-AUC: {lr_auc}")
except Exception as e:
    print("LR ERROR:", e)
    lr_acc, lr_auc, lr_avail = None, None, False
    lr_model = {
        "feats": [], "means": [], "scales": [], "coef": [],
        "intercept": 0, "accuracy": None, "roc_auc": None,
    }

stats_data = {
    "t_glucose": {
        "t": round(float(t_glu), 3),
        "p": round(float(p_glu), 6),
        "cohens_d": _cohens_d(g1_glu, g0_glu),
        "decision": "Reject H₀ — highly significant" if p_glu < 0.001 else "Reject H₀" if p_glu < 0.05 else "Fail to reject H₀",
    },
    "ci_glucose": {
        "all":  {"lo": ci_all[0], "hi": ci_all[1], "mean": round(float(clean["Glucose"].mean()), 2)},
        "diab": {"lo": ci_d[0],   "hi": ci_d[1],   "mean": round(float(g1_glu.mean()), 2)},
        "nond": {"lo": ci_nd[0],  "hi": ci_nd[1],  "mean": round(float(g0_glu.mean()), 2)},
    },
    "chi_bmicat": {
        "chi2": round(float(chi2), 3),
        "p": round(float(p_chi), 6),
        "cramers_v": cramers_v,
        "decision": "Significant association" if p_chi < 0.05 else "No significant association",
    },
    "t_bp": {
        "t": round(float(t_bp), 3),
        "p": round(float(p_bp), 5),
        "decision": "Not significant (p>{:.2f}) — BP alone is a poor diabetes predictor.".format(round(float(p_bp), 2)) if p_bp >= 0.05 else "Significant",
    },
    "logistic": {
        "available": lr_avail,
        "accuracy": lr_acc,
        "roc_auc": lr_auc,
    },
}

# --- Stage 7-9 extra Python data ---
_all9 = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
         "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"]
_spearman_mat = {}
for c1 in _all9:
    _spearman_mat[c1] = {}
    for c2 in _all9:
        r, _ = _stats.spearmanr(clean[c1], clean[c2])
        _spearman_mat[c1][c2] = round(float(r), 3)

_pearson_mat = {}
for c1 in _all9:
    _pearson_mat[c1] = {}
    for c2 in _all9:
        r, _ = _stats.pearsonr(clean[c1], clean[c2])
        _pearson_mat[c1][c2] = round(float(r), 3)

_all_pairs = []
for i, c1 in enumerate(_all9):
    for j, c2 in enumerate(_all9):
        if i >= j:
            continue
        pr = _pearson_mat[c1][c2]
        sr = _spearman_mat[c1][c2]
        abs_r = abs(pr)
        strength = "Strong" if abs_r >= 0.5 else "Moderate" if abs_r >= 0.3 else "Weak"
        _cause_note = {
            frozenset(["Age", "Pregnancies"]): "correlation, not causation — older patients have had more time to become pregnant, but age does not directly cause pregnancies",
            frozenset(["Glucose", "Outcome"]): "correlation, not causation — high glucose is a diagnostic marker, not independently proven to 'cause' the Outcome label assignment",
            frozenset(["BMI", "SkinThickness"]): "correlation, not causation — both measure body fat from different angles; a third factor (diet/genetics) may drive both",
            frozenset(["Glucose", "Insulin"]): "correlation, not causation — elevated glucose triggers insulin response physiologically, but other metabolic factors also affect insulin levels",
            frozenset(["BMI", "Outcome"]): "correlation, not causation — higher BMI is associated with insulin resistance, but many obese patients remain non-diabetic",
        }
        note = _cause_note.get(
            frozenset([c1, c2]),
            "correlation, not causation — a confounding variable (e.g., age, genetics) may explain the relationship without direct causation",
        )
        _all_pairs.append({
            "a": c1, "b": c2, "pearson": pr, "spearman": sr,
            "abs_r": abs_r, "strength": strength, "note": note,
        })

_all_pairs.sort(key=lambda x: -x["abs_r"])
top_pairs = _all_pairs[:8]

_feat_cols = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
              "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
_multicoll_pairs = []
for i, c1 in enumerate(_feat_cols):
    for c2 in _feat_cols[i + 1:]:
        r = _pearson_mat[c1][c2]
        if abs(r) > 0.8:
            _multicoll_pairs.append(f"{c1}↔{c2} (r={r})")
multicoll_ok = len(_multicoll_pairs) == 0

ageband_rates = (
    manip.groupby("AgeBand", observed=True)["Outcome"]
    .mean().mul(100).round(1).reset_index()
    .rename(columns={"Outcome": "diabetic_pct"})
)
ageband_rates_data = ageband_rates.to_dict(orient="records")

_sm_cols = ["Glucose", "BMI", "Age"]
small_multiples = {
    c: {
        "diabetic":    round(float(clean[clean["Outcome"] == 1][c].mean()), 2),
        "nondiabetic": round(float(clean[clean["Outcome"] == 0][c].mean()), 2),
    }
    for c in _sm_cols
}

bmi_outcome_counts = (
    manip.groupby(["BMICat", "Outcome"], observed=True)
    .size().reset_index(name="count")
)
bmi_outcome_data = bmi_outcome_counts.to_dict(orient="records")

_glu_mean_diab = round(float(g1_glu.mean()), 1)
_glu_mean_nd   = round(float(g0_glu.mean()), 1)
_glu_gap       = round(_glu_mean_diab - _glu_mean_nd, 1)
_bmi_d         = round(float(clean[clean["Outcome"] == 1]["BMI"].mean()), 1)
_bmi_nd        = round(float(clean[clean["Outcome"] == 0]["BMI"].mean()), 1)
_age_d         = round(float(clean[clean["Outcome"] == 1]["Age"].mean()), 1)
_age_nd        = round(float(clean[clean["Outcome"] == 0]["Age"].mean()), 1)
_preg_d        = round(float(clean[clean["Outcome"] == 1]["Pregnancies"].mean()), 1)
_preg_nd       = round(float(clean[clean["Outcome"] == 0]["Pregnancies"].mean()), 1)
_dpf_d         = round(float(clean[clean["Outcome"] == 1]["DiabetesPedigreeFunction"].mean()), 3)
_dpf_nd        = round(float(clean[clean["Outcome"] == 0]["DiabetesPedigreeFunction"].mean()), 3)

insights_data = {
    "glucose_gap":       _glu_gap,
    "glucose_diab_mean": _glu_mean_diab,
    "glucose_nd_mean":   _glu_mean_nd,
    "glucose_r":         _pearson_mat["Glucose"]["Outcome"],
    "glucose_p":         round(float(p_glu), 8),
    "glucose_cd":        _cohens_d(g1_glu, g0_glu),
    "glucose_ci_d":      list(ci_d),
    "glucose_ci_nd":     list(ci_nd),
    "bmi_diab":  _bmi_d,  "bmi_nd":  _bmi_nd,
    "age_diab":  _age_d,  "age_nd":  _age_nd,
    "preg_diab": _preg_d, "preg_nd": _preg_nd,
    "dpf_diab":  _dpf_d,  "dpf_nd":  _dpf_nd,
    "n":      int(len(clean)),
    "n_diab": int((clean["Outcome"] == 1).sum()),
    "n_nd":   int((clean["Outcome"] == 0).sum()),
    "lr_acc": lr_acc, "lr_auc": lr_auc, "lr_avail": lr_avail,
}

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>P43: Diabetes Risk Storyboard</title>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root {{
      --bg: #070b14;
      --panel: rgba(15, 23, 42, 0.78);
      --card: rgba(18, 28, 52, 0.85);
      --border: rgba(148, 163, 184, 0.14);
      --text: #f1f5f9;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --accent2: #818cf8;
      --diabetic: #fb7185;
      --healthy: #34d399;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: 'Inter', sans-serif;
      background:
        radial-gradient(circle at 15% 15%, rgba(56, 189, 248, 0.10), transparent 35%),
        radial-gradient(circle at 85% 20%, rgba(129, 140, 248, 0.10), transparent 35%),
        var(--bg);
      color: var(--text);
      height: 100vh;
      overflow: hidden;
      display: grid;
      grid-template-columns: 20% 60% 20%;
    }}

    /* Scrollbars */
    ::-webkit-scrollbar {{ width: 6px; height: 6px; }}
    ::-webkit-scrollbar-track {{ background: transparent; }}
    ::-webkit-scrollbar-thumb {{ background: rgba(148, 163, 184, 0.28); border-radius: 10px; }}

    /* Side Panels */
    .left-panel, .right-panel {{
      height: 100vh;
      overflow-y: auto;
      background: var(--panel);
      backdrop-filter: blur(16px);
      padding: 24px 18px;
      border-right: 1px solid var(--border);
    }}
    .right-panel {{
      border-right: none;
      border-left: 1px solid var(--border);
    }}

    .brand {{
      display: flex;
      align-items: center;
      gap: 10px;
      margin-bottom: 6px;
    }}
    .badge {{
      background: linear-gradient(135deg, var(--accent), var(--accent2));
      color: #070b14;
      font-weight: 800;
      font-size: 11px;
      padding: 3px 8px;
      border-radius: 6px;
      letter-spacing: 0.5px;
    }}
    .subtitle {{
      color: var(--muted);
      font-size: 12px;
      margin-bottom: 22px;
    }}

    /* Nav Buttons */
    .nav-btn {{
      display: flex;
      align-items: center;
      gap: 10px;
      width: 100%;
      padding: 11px 14px;
      margin-bottom: 8px;
      border-radius: 10px;
      border: 1px solid transparent;
      background: rgba(30, 41, 59, 0.45);
      color: var(--muted);
      text-decoration: none;
      font-size: 13.5px;
      font-weight: 500;
      transition: all 0.22s ease;
      cursor: pointer;
    }}
    .nav-btn:hover {{
      color: var(--text);
      border-color: rgba(56, 189, 248, 0.4);
      transform: translateX(4px);
    }}
    .nav-btn.active {{
      background: linear-gradient(135deg, rgba(56, 189, 248, 0.2), rgba(129, 140, 248, 0.16));
      color: var(--text);
      border-color: var(--accent);
      box-shadow: 0 0 18px rgba(56, 189, 248, 0.16);
    }}

    /* Center Stage */
    .center-panel {{
      height: 100vh;
      overflow-y: auto;
      scroll-behavior: smooth;
      padding: 28px 32px 60px 32px;
    }}
    .hero-title {{
      font-size: 26px;
      font-weight: 800;
      letter-spacing: -0.5px;
      background: linear-gradient(90deg, #f8fafc, #38bdf8, #818cf8);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      margin-bottom: 6px;
    }}
    .hero-sub {{ color: var(--muted); font-size: 13.5px; margin-bottom: 20px; }}

    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 14px;
      margin-bottom: 26px;
    }}
    .kpi-card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 16px;
      backdrop-filter: blur(10px);
    }}
    .kpi-label {{ color: var(--muted); font-size: 11.5px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.6px; }}
    .kpi-val {{ font-size: 24px; font-weight: 800; margin-top: 6px; color: #f8fafc; }}

    /* Dedicated KPI Section Cards */
    .kpi-section-grid {{
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 14px;
      margin-bottom: 20px;
    }}
    .kpi-detail-card {{
      background: rgba(7, 11, 20, 0.55);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px;
      display: flex;
      flex-direction: column;
      gap: 6px;
    }}
    .kpi-detail-card .k-title {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.6px; color: var(--muted); font-weight: 700; }}
    .kpi-detail-card .k-val {{ font-size: 26px; font-weight: 800; color: #f8fafc; line-height: 1.1; }}
    .kpi-detail-card .k-sub {{ font-size: 11.5px; color: #94a3b8; line-height: 1.4; }}

    .section-card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 22px 24px;
      margin-bottom: 26px;
      box-shadow: 0 12px 32px rgba(0, 0, 0, 0.25);
    }}
    .section-card h2 {{ font-size: 18px; font-weight: 700; margin-bottom: 6px; }}
    .section-card p.desc {{ color: var(--muted); font-size: 13px; margin-bottom: 16px; }}

    /* Controls */
    .ctrl-title {{ font-size: 12px; text-transform: uppercase; letter-spacing: 0.8px; color: var(--accent); font-weight: 700; margin-bottom: 14px; }}
    .ctrl-group {{ margin-bottom: 18px; }}
    .ctrl-group label {{ display: block; font-size: 12.5px; color: var(--muted); margin-bottom: 6px; font-weight: 500; }}
    select, input[type=range] {{
      width: 100%;
      background: #0f172a;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 9px 10px;
      font-size: 13px;
      outline: none;
    }}
    select:focus {{ border-color: var(--accent); }}
    input[type=range] {{ padding: 4px 0; accent-color: var(--accent); cursor: pointer; }}

    .takeaway {{
      background: rgba(56, 189, 248, 0.08);
      border: 1px solid rgba(56, 189, 248, 0.25);
      border-left: 4px solid var(--accent);
      border-radius: 10px;
      padding: 14px;
      font-size: 12.8px;
      line-height: 1.55;
      color: #e2e8f0;
      margin-top: 10px;
    }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 8px; }}
    th, td {{ padding: 10px 12px; text-align: left; border-bottom: 1px solid var(--border); }}
    th {{ color: var(--accent); font-weight: 600; }}
    .pos {{ color: var(--diabetic); font-weight: 600; }}

    /* About Data Section */
    .legend-row {{
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
      margin: 10px 0 14px 0;
    }}
    .type-badge {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-size: 11.5px;
      font-weight: 600;
      padding: 4px 10px;
      border-radius: 999px;
      border: 1px solid transparent;
    }}
    .col-unique {{
      background: rgba(167, 139, 250, 0.16);
      color: #c4b5fd;
      border-color: rgba(167, 139, 250, 0.45);
    }}
    .col-num {{
      background: rgba(56, 189, 248, 0.16);
      color: #7dd3fc;
      border-color: rgba(56, 189, 248, 0.45);
    }}
    .col-cat {{
      background: rgba(251, 113, 133, 0.16);
      color: #fda4af;
      border-color: rgba(251, 113, 133, 0.45);
    }}

    /* Scrollable Data Table (7 rows visible) */
    .data-table-wrap {{
      max-height: 295px;
      overflow-y: auto;
      overflow-x: auto;
      border: 1px solid var(--border);
      border-radius: 12px;
      background: rgba(7, 11, 20, 0.55);
      margin-bottom: 18px;
    }}
    .data-table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 12.5px;
      margin-top: 0;
    }}
    .data-table thead th {{
      position: sticky;
      top: 0;
      z-index: 2;
      background: #0f172a;
      padding: 10px 10px;
      white-space: nowrap;
      border-bottom: 2px solid var(--border);
    }}
    .data-table tbody td {{
      padding: 9px 10px;
      border-bottom: 1px solid rgba(148, 163, 184, 0.08);
      white-space: nowrap;
    }}
    .data-table tbody tr:hover {{
      background: rgba(56, 189, 248, 0.06);
    }}

    /* Column Descriptions Grid */
    .col-desc-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
      gap: 10px;
      margin-top: 10px;
    }}
    .col-desc-item {{
      background: rgba(15, 23, 42, 0.65);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 12px;
      font-size: 12.2px;
      line-height: 1.4;
    }}
    .col-desc-item strong {{
      display: inline-block;
      margin-bottom: 3px;
      font-size: 12.5px;
    }}

    /* AI Analysis (Groq BYOK) */
    .groq-key-bar {{
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
      align-items: center;
      background: rgba(7, 11, 20, 0.55);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 12px;
      margin-bottom: 12px;
    }}
    .groq-key-bar input {{
      flex: 1;
      min-width: 220px;
      background: #0f172a;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px 10px;
      font-size: 12.5px;
      outline: none;
    }}
    .groq-key-bar select {{
      width: auto;
      min-width: 190px;
      padding: 8px 10px;
      font-size: 12.5px;
    }}
    .groq-status {{ font-size: 11.5px; color: #94a3b8; margin-bottom: 10px; }}
    .groq-connect-btn {{
      background: rgba(56, 189, 248, 0.16);
      color: #7dd3fc;
      border: 1px solid rgba(56, 189, 248, 0.4);
      border-radius: 8px;
      padding: 8px 14px;
      font-size: 12px;
      font-weight: 700;
      cursor: pointer;
      white-space: nowrap;
      transition: 0.2s;
    }}
    .groq-connect-btn:hover {{ background: rgba(56, 189, 248, 0.28); }}
    .groq-connect-btn.connected {{
      background: rgba(52, 211, 153, 0.16);
      color: #34d399;
      border-color: rgba(52, 211, 153, 0.45);
    }}
    .groq-connect-btn.error {{
      background: rgba(251, 113, 133, 0.16);
      color: #fda4af;
      border-color: rgba(251, 113, 133, 0.45);
    }}
    .groq-chat-box {{
      height: 340px;
      overflow-y: auto;
      background: rgba(7, 11, 20, 0.55);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 14px;
      display: flex;
      flex-direction: column;
      gap: 10px;
      margin-bottom: 12px;
    }}
    .g-msg {{ max-width: 90%; padding: 10px 14px; border-radius: 12px; font-size: 13px; line-height: 1.55; white-space: pre-wrap; }}
    .g-msg.user {{ align-self: flex-end; background: rgba(56, 189, 248, 0.22); border: 1px solid rgba(56, 189, 248, 0.45); }}
    .g-msg.bot {{ align-self: flex-start; background: rgba(30, 41, 59, 0.85); border: 1px solid var(--border); color: #e2e8f0; }}
    .g-msg.err {{ align-self: flex-start; background: rgba(251, 113, 133, 0.14); border: 1px solid rgba(251, 113, 133, 0.4); color: #fda4af; }}
    .groq-input-row {{ display: flex; gap: 10px; }}
    .groq-input-row input {{
      flex: 1;
      background: #0f172a;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 14px;
      font-size: 13px;
      outline: none;
    }}
    .groq-input-row input:focus {{ border-color: var(--accent); }}
    .groq-input-row button {{
      background: linear-gradient(135deg, var(--accent), var(--accent2));
      color: #070b14;
      border: none;
      border-radius: 10px;
      padding: 10px 18px;
      font-weight: 700;
      font-size: 13px;
      cursor: pointer;
    }}
    .groq-input-row button:disabled {{ opacity: 0.55; cursor: not-allowed; }}
    .groq-chips {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; }}
    .groq-chip {{
      background: rgba(129, 140, 248, 0.12);
      color: #c4b5fd;
      border: 1px solid rgba(129, 140, 248, 0.35);
      border-radius: 999px;
      padding: 5px 11px;
      font-size: 11.5px;
      cursor: pointer;
    }}
    .groq-chip:hover {{ background: rgba(129, 140, 248, 0.25); }}
    /* ── Mobile Responsive Layout ── */
    @media (max-width: 900px) {{
      body {{
        display: flex;
        flex-direction: column;
        height: auto;
        min-height: 100vh;
        overflow-y: auto;
        overflow-x: hidden;
      }}

      .left-panel, .center-panel, .right-panel {{
        width: 100%;
        height: auto;
        overflow: visible;
        border: none;
        padding: 16px;
      }}

      /* Compact horizontal scrollable nav bar on phones */
      .left-panel {{
        display: flex;
        flex-direction: row;
        flex-wrap: nowrap;
        align-items: center;
        gap: 8px;
        overflow-x: auto;
        padding: 12px 14px;
        border-bottom: 1px solid var(--border);
        position: sticky;
        top: 0;
        z-index: 50;
      }}
      .left-panel .subtitle,
      .left-panel > div:last-child {{
        display: none;
      }}
      .brand {{
        margin-bottom: 0;
        flex-shrink: 0;
      }}
      .nav-btn {{
        width: auto;
        flex-shrink: 0;
        margin-bottom: 0;
        padding: 8px 12px;
        font-size: 12.5px;
        white-space: nowrap;
      }}
      .nav-btn:hover {{ transform: none; }}

      /* Stack KPI cards nicely */
      .kpi-grid {{
        grid-template-columns: repeat(2, 1fr);
        gap: 10px;
      }}
      .kpi-section-grid {{
        grid-template-columns: 1fr;
        gap: 10px;
      }}

      /* Stack 2-column inline grids inside sections */
      .section-card div[style*="grid-template-columns:1fr 1fr"] {{
        grid-template-columns: 1fr !important;
      }}

      .center-panel {{
        padding: 18px 14px 28px 14px;
      }}
      .section-card {{
        padding: 16px 14px;
        margin-bottom: 18px;
      }}
      .hero-title {{ font-size: 21px; }}
      .kpi-val {{ font-size: 20px; }}

      /* Controls & Groq chat full width */
      .right-panel {{
        border-top: 1px solid var(--border);
      }}
      .groq-key-bar {{
        flex-direction: column;
        align-items: stretch;
      }}
      .groq-key-bar select {{
        width: 100%;
      }}
      .groq-chat-box {{
        height: 280px;
      }}
    }}
  </style>
</head>
<body>

  <!-- LEFT PANEL (20%): NAVIGATION -->
  <aside class="left-panel">
    <div class="brand">
      <span class="badge">P43</span>
      <strong>Diabetes Story</strong>
    </div>
    <div class="subtitle">Pima Indians Dataset • 768 × 9</div>

    <a class="nav-btn active" href="#sec-about">🗂️ 0. About Data</a>
    <a class="nav-btn" href="#sec-kpi">🎯 KPI Summary</a>
    <a class="nav-btn" href="#sec-overview">📊 1. Overview</a>
    <a class="nav-btn" href="#sec-zeros">🧹 2. Data Cleaning</a>
    <a class="nav-btn" href="#sec-dist">📈 3. Distributions</a>
    <a class="nav-btn" href="#sec-corr">🔗 4. Correlations</a>
    <a class="nav-btn" href="#sec-visuals">📊 5. Visualisation</a>
    <a class="nav-btn" href="#sec-manipulation">🔧 7. Manipulation</a>
    <a class="nav-btn" href="#sec-stats">🧪 8. Statistics</a>
    <a class="nav-btn" href="#sec-insights">💡 9. Insights</a>
    <a class="nav-btn" href="#sec-extras">🩺 Risk Checker</a>
    <a class="nav-btn" href="#sec-ai">🤖 AI Analysis</a>

    <div style="margin-top: 28px; font-size: 12px; color: var(--muted);">
      Active Filter: <strong id="match-count" style="color: var(--text);">768</strong> patients
    </div>
  </aside>

  <!-- CENTER PANEL (60%): SCROLLABLE STORY -->
  <main class="center-panel" id="centerStage">
    <h1 class="hero-title">Diabetes Risk: Reading Medical Measurements</h1>
    <p class="hero-sub">Which clinical measurements separate diabetic from non-diabetic patients best?</p>

    <div class="kpi-grid">
      <div class="kpi-card"><div class="kpi-label">Patients</div><div class="kpi-val" id="kpi-n">768</div></div>
      <div class="kpi-card"><div class="kpi-label">Diabetic Share</div><div class="kpi-val" id="kpi-pct" style="color:var(--diabetic)">34.9%</div></div>
      <div class="kpi-card"><div class="kpi-label">Avg Glucose</div><div class="kpi-val" id="kpi-glu" style="color:var(--accent)">121.7</div></div>
      <div class="kpi-card"><div class="kpi-label">Avg BMI</div><div class="kpi-val" id="kpi-bmi" style="color:var(--healthy)">32.5</div></div>
    </div>

    <section id="sec-about" class="section-card">
      <h2>0. About Data: Pima Indians Diabetes Dataset</h2>
      <p class="desc">
        Clinical health measurements for 768 female patients (21+ years old) from the Pima Indian heritage, used to study which everyday medical readings separate diabetic from non-diabetic patients. Showing <strong>7 rows fixed</strong>—scroll inside the table to browse the rest.
      </p>
      <p style="font-size:12px;color:#94a3b8;margin-top:-8px;margin-bottom:12px;font-style:italic;">One row = one female patient (age 21+) with clinical health measurements.</p>

      <div class="legend-row">
        <span class="type-badge col-unique">● Unique (Row ID)</span>
        <span class="type-badge col-num">● Numerical (Continuous / Count)</span>
        <span class="type-badge col-cat">● Categorical (Target Label)</span>
      </div>

      <div style="margin-bottom:8px;">
        <input id="about-search" type="text" placeholder="🔍  Filter rows by any value…"
          oninput="filterAboutTable(this.value)"
          style="width:100%;padding:8px 12px;background:rgba(15,23,42,0.7);border:1px solid var(--border);
                 border-radius:8px;color:#e2e8f0;font-size:12.5px;outline:none;font-family:inherit;
                 transition:border .18s;"
          onfocus="this.style.borderColor='var(--accent)'"
          onblur="this.style.borderColor='var(--border)'" />
      </div>

      <div class="data-table-wrap">
        <table class="data-table" id="about-data-table"></table>
      </div>

      <h3 style="font-size:14px; font-weight:700; margin-bottom:6px; color:#e2e8f0;">Column Dictionary</h3>
      <div class="col-desc-grid" id="col-desc-grid"></div>

      <div style="margin-top:24px;">
        <h3 style="font-size:15px;font-weight:700;color:#e2e8f0;margin-bottom:4px;">Data Profile &amp; Column Audit</h3>
        <p style="font-size:12.5px;color:var(--muted);margin-bottom:14px;line-height:1.5;">
          Full structural audit of the raw dataset — data types, Day-1 classifications, missing/impossible-zero counts, value ranges, and descriptive statistics.
        </p>

        <div id="profile-info-badges" style="display:flex;flex-wrap:wrap;gap:8px;margin-bottom:18px;"></div>

        <div style="font-size:11px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:.6px;margin-bottom:6px;">Column-by-Column Profile</div>
        <div id="profile-col-table" style="overflow-x:auto;border:1px solid var(--border);border-radius:12px;background:rgba(7,11,20,0.55);margin-bottom:20px;"></div>

        <div style="font-size:11px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:.6px;margin-bottom:6px;">Descriptive Statistics (raw.describe())</div>
        <div id="profile-describe-table" style="overflow-x:auto;border:1px solid var(--border);border-radius:12px;background:rgba(7,11,20,0.55);margin-bottom:20px;"></div>

        <div style="font-size:11px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:.6px;margin-bottom:6px;">Outcome — Categorical Summary</div>
        <div id="profile-cat-summary" style="display:flex;gap:14px;flex-wrap:wrap;"></div>
      </div>
    </section>

    <!-- ── DEDICATED KPI SECTION ── -->
    <section id="sec-kpi" class="section-card">
      <h2>🎯 Key Performance Indicators (KPI Summary)</h2>
      <p class="desc">Executive health metrics dynamically calculated for the currently filtered cohort, comparing diabetic vs. non-diabetic patient averages side by side.</p>

      <div class="kpi-section-grid" id="kpi-detail-grid"></div>

      <div style="font-size:11px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:.6px;margin-bottom:8px;">Cohort KPI Benchmark Table</div>
      <div id="kpi-benchmark-table" style="overflow-x:auto;border:1px solid var(--border);border-radius:12px;background:rgba(7,11,20,0.55);"></div>
    </section>

    <section id="sec-overview" class="section-card">
      <h2>1. Overview: Diabetic vs. Non-Diabetic Breakdown</h2>
      <p class="desc">Baseline split of patients across the filtered cohort.</p>
      <div id="chart-pie" style="height:320px;"></div>
    </section>

    <section id="sec-zeros" class="section-card">
      <h2>2. Data Cleaning: Impossible Zeros Detected</h2>
      <p class="desc">Zeros in Glucose, BP, SkinThickness, Insulin, and BMI are medically impossible and imputed with medians in Cleaned mode.</p>
      <div id="chart-zeros" style="height:310px;"></div>

      <div id="cleaning-summary-wrap" style="margin-top:20px;">
        <h3 style="font-size:14px;font-weight:700;color:#e2e8f0;margin-bottom:8px;">Before vs. After Cleaning</h3>

        <div style="display:flex;flex-wrap:wrap;gap:8px;margin-bottom:14px;align-items:center;">
          <span style="font-size:11px;font-weight:700;color:#34d399;text-transform:uppercase;letter-spacing:.6px;margin-right:4px;">Data Quality Checks Passed</span>
          <span style="display:inline-flex;align-items:center;gap:5px;background:rgba(52,211,153,0.12);border:1px solid rgba(52,211,153,0.35);color:#34d399;font-size:11.5px;font-weight:600;padding:4px 10px;border-radius:999px;">&#10003; Missing/Null Values: {cleaning_summary['nulls_after']}</span>
          <span style="display:inline-flex;align-items:center;gap:5px;background:rgba(52,211,153,0.12);border:1px solid rgba(52,211,153,0.35);color:#34d399;font-size:11.5px;font-weight:600;padding:4px 10px;border-radius:999px;">&#10003; Duplicate Rows: {cleaning_summary['duplicates_after']}</span>
          <span style="display:inline-flex;align-items:center;gap:5px;background:rgba(56,189,248,0.12);border:1px solid rgba(56,189,248,0.35);color:#7dd3fc;font-size:11.5px;font-weight:600;padding:4px 10px;border-radius:999px;">&#8635; Total Imputed: {cleaning_summary['total_imputed']} / {len(raw) * len(zero_cols):,} cells ({cleaning_summary['total_imputed'] / (len(raw) * len(zero_cols)) * 100:.1f}%)</span>
          <span style="display:inline-flex;align-items:center;gap:5px;background:rgba(167,139,250,0.12);border:1px solid rgba(167,139,250,0.35);color:#c4b5fd;font-size:11.5px;font-weight:600;padding:4px 10px;border-radius:999px;">&#9679; Valid Zeros Kept: Pregnancies ({cleaning_summary['valid_zeros']['Pregnancies']}), Outcome ({cleaning_summary['valid_zeros']['Outcome']})</span>
          <span style="display:inline-flex;align-items:center;gap:5px;background:rgba(251,191,36,0.10);border:1px solid rgba(251,191,36,0.3);color:#fcd34d;font-size:11.5px;font-weight:600;padding:4px 10px;border-radius:999px;">&#126; Medians Used &mdash; {'  |  '.join(f'{c}: {cleaning_summary["medians"][c]}' for c in zero_cols)}</span>
        </div>

        <p style="font-size:12.5px;color:var(--muted);line-height:1.6;margin-bottom:12px;">
          Biologically impossible zeros in Glucose, BloodPressure, SkinThickness, Insulin, and BMI were replaced with <code style="background:rgba(56,189,248,0.12);padding:1px 5px;border-radius:4px;color:#7dd3fc;">NaN</code>, then imputed using each column&rsquo;s <strong>median</strong> (robust to outliers).
          Zeros in <strong>Pregnancies</strong> and <strong>Outcome</strong> are clinically valid and were left unchanged.
          {f'No pre-existing null values or duplicate rows were found in the raw dataset.' if cleaning_summary['nulls_before'] == 0 and cleaning_summary['duplicates_before'] == 0 else f"Raw dataset had {cleaning_summary['nulls_before']} null(s) and {cleaning_summary['duplicates_before']} duplicate row(s) — both resolved after cleaning."}
        </p>
        <div style="overflow-x:auto;border:1px solid var(--border);border-radius:12px;background:rgba(7,11,20,0.55);">
          <table style="width:100%;border-collapse:collapse;font-size:12.5px;margin-top:0;">
            <thead>
              <tr>
                <th style="padding:9px 12px;color:var(--accent);font-weight:600;border-bottom:1px solid var(--border);text-align:left;">Metric</th>
                <th style="padding:9px 12px;color:var(--accent);font-weight:600;border-bottom:1px solid var(--border);text-align:center;">Before</th>
                <th style="padding:9px 12px;color:var(--accent);font-weight:600;border-bottom:1px solid var(--border);text-align:center;">After</th>
                <th style="padding:9px 12px;color:var(--accent);font-weight:600;border-bottom:1px solid var(--border);text-align:center;">Change</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td style="padding:8px 12px;border-bottom:1px solid rgba(148,163,184,0.08);">Null / NaN values</td>
                <td style="padding:8px 12px;border-bottom:1px solid rgba(148,163,184,0.08);text-align:center;color:#fb7185;font-weight:600;">{cleaning_summary['nulls_before']}</td>
                <td style="padding:8px 12px;border-bottom:1px solid rgba(148,163,184,0.08);text-align:center;color:#34d399;font-weight:600;">{cleaning_summary['nulls_after']}</td>
                <td style="padding:8px 12px;border-bottom:1px solid rgba(148,163,184,0.08);text-align:center;color:#94a3b8;">{cleaning_summary['nulls_before'] - cleaning_summary['nulls_after']:+d}</td>
              </tr>
              <tr>
                <td style="padding:8px 12px;border-bottom:1px solid rgba(148,163,184,0.08);">Duplicate rows</td>
                <td style="padding:8px 12px;border-bottom:1px solid rgba(148,163,184,0.08);text-align:center;color:#fb7185;font-weight:600;">{cleaning_summary['duplicates_before']}</td>
                <td style="padding:8px 12px;border-bottom:1px solid rgba(148,163,184,0.08);text-align:center;color:#34d399;font-weight:600;">{cleaning_summary['duplicates_after']}</td>
                <td style="padding:8px 12px;border-bottom:1px solid rgba(148,163,184,0.08);text-align:center;color:#94a3b8;">{cleaning_summary['duplicates_before'] - cleaning_summary['duplicates_after']:+d}</td>
              </tr>
              {''.join(
                f'''<tr>
                  <td style="padding:8px 12px;border-bottom:1px solid rgba(148,163,184,0.08);">{c} — impossible zeros</td>
                  <td style="padding:8px 12px;border-bottom:1px solid rgba(148,163,184,0.08);text-align:center;color:#fb7185;font-weight:600;">{cleaning_summary['zeros'][c]['before']}</td>
                  <td style="padding:8px 12px;border-bottom:1px solid rgba(148,163,184,0.08);text-align:center;color:#34d399;font-weight:600;">{cleaning_summary['zeros'][c]['after']}</td>
                  <td style="padding:8px 12px;border-bottom:1px solid rgba(148,163,184,0.08);text-align:center;color:#34d399;font-weight:600;">{cleaning_summary['zeros'][c]['after'] - cleaning_summary['zeros'][c]['before']:+d}</td>
                </tr>'''
                for c in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
              )}
              {''.join(
                f'''<tr>
                  <td style="padding:8px 12px;border-bottom:1px solid rgba(148,163,184,0.08);">{c} — mean (raw vs clean)</td>
                  <td style="padding:8px 12px;border-bottom:1px solid rgba(148,163,184,0.08);text-align:center;color:#94a3b8;">{cleaning_summary['means'][c]['before']}</td>
                  <td style="padding:8px 12px;border-bottom:1px solid rgba(148,163,184,0.08);text-align:center;color:#38bdf8;font-weight:600;">{cleaning_summary['means'][c]['after']}</td>
                  <td style="padding:8px 12px;border-bottom:1px solid rgba(148,163,184,0.08);text-align:center;color:#94a3b8;">{cleaning_summary['means'][c]['after'] - cleaning_summary['means'][c]['before']:+.2f}</td>
                </tr>'''
                for c in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
              )}
            </tbody>
          </table>
        </div>
      </div>

      <div style="margin-top:22px;">
        <div style="font-size:11px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:.6px;margin-bottom:8px;">Cleaning Log &amp; Audit</div>
        <div style="overflow-x:auto;border:1px solid var(--border);border-radius:10px;background:rgba(7,11,20,0.5);">
          <table style="width:100%;border-collapse:collapse;font-size:12px;">
            <thead><tr>
              <th style="padding:8px 12px;color:var(--accent);font-weight:600;border-bottom:1px solid var(--border);">Problem Detected</th>
              <th style="padding:8px 12px;color:var(--accent);font-weight:600;border-bottom:1px solid var(--border);">Fix Applied</th>
              <th style="padding:8px 12px;color:var(--accent);font-weight:600;border-bottom:1px solid var(--border);text-align:center;">Rows Affected</th>
            </tr></thead>
            <tbody>
              <tr style="border-bottom:1px solid rgba(148,163,184,0.07);">
                <td style="padding:8px 12px;color:#fda4af;">Impossible zeros in Glucose, BP, SkinThickness, Insulin, BMI</td>
                <td style="padding:8px 12px;color:#34d399;">Replaced with NaN → imputed with column median</td>
                <td style="padding:8px 12px;text-align:center;color:#fcd34d;font-weight:700;">{cleaning_summary['total_imputed']}</td>
              </tr>
              <tr style="border-bottom:1px solid rgba(148,163,184,0.07);">
                <td style="padding:8px 12px;color:#94a3b8;">Pre-existing null / NaN values</td>
                <td style="padding:8px 12px;color:#34d399;">None found — no action needed</td>
                <td style="padding:8px 12px;text-align:center;color:#34d399;font-weight:700;">0</td>
              </tr>
              <tr>
                <td style="padding:8px 12px;color:#94a3b8;">Duplicate rows</td>
                <td style="padding:8px 12px;color:#34d399;">None found — no action needed</td>
                <td style="padding:8px 12px;text-align:center;color:#34d399;font-weight:700;">0</td>
              </tr>
            </tbody>
          </table>
        </div>
        <div style="margin-top:12px;background:rgba(129,140,248,0.07);border-left:3px solid var(--accent2);border-radius:0 8px 8px 0;padding:11px 14px;font-size:12px;color:#cbd5e1;line-height:1.6;">
          <strong style="color:#c4b5fd;">Age range 21–81 is clinically valid</strong> — no Age values were modified. Extreme Insulin (max 846 mu U/ml) and BMI (max 67.1) outliers are <em>retained</em> as genuine clinical measurements; removing them would bias the analysis.
          <br><strong style="color:#fb7185;">⚠ ML Leakage Note:</strong> Imputing with the overall column median is safe for EDA but introduces data leakage if used before a train/test split in machine learning — use <code style="background:rgba(255,255,255,0.08);padding:1px 5px;border-radius:3px;">median-by-train-set</code> imputation in a pipeline instead.
        </div>
      </div>
    </section>

    <section id="sec-dist" class="section-card">
      <h2>3. Data Distribution: Shape of Each Column</h2>
      <p class="desc">Select any column below to see its histogram (frequency distribution) and boxplot (spread &amp; outliers), split by outcome. The insight card explains the shape of that column's distribution.</p>

      <div id="dist-col-pills" style="display:flex;flex-wrap:wrap;gap:7px;margin-bottom:18px;"></div>

      <div style="display:grid;grid-template-columns:1fr 1fr;gap:16px;">
        <div>
          <div style="font-size:11.5px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:.6px;margin-bottom:4px;">Histogram — Frequency</div>
          <div id="chart-hist" style="height:300px;"></div>
        </div>
        <div>
          <div style="font-size:11.5px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:.6px;margin-bottom:4px;">Boxplot — Spread &amp; Outliers</div>
          <div id="chart-box" style="height:300px;"></div>
        </div>
      </div>

      <div id="dist-insight" style="margin-top:14px;background:rgba(56,189,248,0.07);border:1px solid rgba(56,189,248,0.22);border-left:4px solid var(--accent);border-radius:10px;padding:14px 16px;font-size:12.8px;line-height:1.6;color:#e2e8f0;"></div>

      <div style="margin-top:22px;">
        <div style="font-size:11px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:.6px;margin-bottom:8px;">Centre, Spread &amp; Shape — All 8 Numeric Columns</div>
        <div style="overflow-x:auto;border:1px solid var(--border);border-radius:10px;background:rgba(7,11,20,0.5);">
          <table style="width:100%;border-collapse:collapse;font-size:11.5px;">
            <thead><tr>
              {''.join(f'<th style="padding:7px 10px;color:var(--accent);font-weight:600;border-bottom:1px solid var(--border);white-space:nowrap;">{h}</th>'
                for h in ["Column","Mean","Median","SD","IQR","Skewness","Shape","Kurtosis","Normality p","IQR Outliers"])}
            </tr></thead>
            <tbody>
              {''.join(f"""<tr style="border-bottom:1px solid rgba(148,163,184,0.07);">
                <td style="padding:6px 10px;font-weight:700;color:#e2e8f0;white-space:nowrap;">{r['col']}</td>
                <td style="padding:6px 10px;text-align:center;">{r['mean']}</td>
                <td style="padding:6px 10px;text-align:center;">{r['median']}</td>
                <td style="padding:6px 10px;text-align:center;">{r['sd']}</td>
                <td style="padding:6px 10px;text-align:center;">{r['iqr']}</td>
                <td style="padding:6px 10px;text-align:center;{'color:#fb7185;' if abs(r['skew'])>=1 else 'color:#fcd34d;' if abs(r['skew'])>=0.5 else ''}">{r['skew']}</td>
                <td style="padding:6px 10px;white-space:nowrap;">
                  <span style="padding:2px 7px;border-radius:999px;font-size:10.5px;font-weight:600;
                    {'background:rgba(52,211,153,0.15);color:#34d399;' if r['skew_lbl']=='Symmetric' else 'background:rgba(251,191,36,0.12);color:#fcd34d;'}">{r['skew_lbl']}</span>
                </td>
                <td style="padding:6px 10px;text-align:center;">{r['kurt']}</td>
                <td style="padding:6px 10px;text-align:center;{'color:#fb7185;font-weight:600;' if (r['norm_p'] or 1) < 0.05 else 'color:#34d399;'}">{r['norm_p'] if r['norm_p'] is not None else '—'}</td>
                <td style="padding:6px 10px;text-align:center;{'color:#fb7185;font-weight:600;' if r['outliers']>20 else 'color:#fcd34d;' if r['outliers']>5 else 'color:#34d399;'}">{r['outliers']}</td>
              </tr>""" for r in shape_rows)}
            </tbody>
          </table>
        </div>
      </div>
    </section>

    <section id="sec-corr" class="section-card">
      <h2>4. Correlations: Which Measurements Move Together?</h2>
      <p class="desc">Pearson measures linear relationships; Spearman measures monotonic rank relationships. Toggle to compare both. All r values are shown on the heatmap cells.</p>

      <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:12px;">
        <div style="font-size:11px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:.6px;">Correlation Method:</div>
        <button id="corrToggleBtn" onclick="toggleCorrMethod()"
          style="cursor:pointer;padding:5px 16px;border-radius:999px;border:1px solid rgba(56,189,248,0.4);background:rgba(56,189,248,0.1);color:#7dd3fc;font-size:12px;font-weight:700;font-family:inherit;">
          Pearson &nbsp;↔&nbsp; Spearman
        </button>
        <span id="corr-method-label" style="font-size:12px;color:#fcd34d;font-weight:600;">Currently: Pearson</span>
        <span id="multicoll-badge" style="display:inline-flex;align-items:center;gap:5px;padding:4px 12px;border-radius:999px;font-size:11.5px;font-weight:600;
          background:{'rgba(52,211,153,0.12)' if multicoll_ok else 'rgba(251,113,133,0.15)'};
          border:1px solid {'rgba(52,211,153,0.35)' if multicoll_ok else 'rgba(251,113,133,0.4)'};
          color:{'#34d399' if multicoll_ok else '#fb7185'};">
          {'✓ No multicollinearity (no pair |r| > 0.8)' if multicoll_ok else '⚠ Multicollinearity: ' + ', '.join(_multicoll_pairs)}
        </span>
      </div>

      <div style="font-size:11px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:.6px;margin-bottom:4px;" id="corr-heatmap-label">Full Pearson Correlation Matrix</div>
      <div id="chart-corr" style="height:360px;"></div>

      <div style="display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:20px;">
        <div>
          <div style="font-size:11.5px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:.6px;margin-bottom:8px;">Pick a Column → See Its Correlations</div>
          <div id="corr-col-pills" style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:12px;"></div>
          <div id="chart-corr-bar" style="height:260px;"></div>
        </div>
        <div>
          <div style="font-size:11.5px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:.6px;margin-bottom:8px;">Scatter + Trend Line</div>
          <div style="display:flex;gap:8px;margin-bottom:10px;">
            <select id="scatter-x" style="flex:1;background:#0f172a;color:var(--text);border:1px solid var(--border);border-radius:8px;padding:7px 9px;font-size:12px;outline:none;"></select>
            <select id="scatter-y" style="flex:1;background:#0f172a;color:var(--text);border:1px solid var(--border);border-radius:8px;padding:7px 9px;font-size:12px;outline:none;"></select>
          </div>
          <div id="chart-corr-scatter" style="height:250px;"></div>
        </div>
      </div>

      <div style="margin-top:20px;">
        <div style="font-size:11px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:.6px;margin-bottom:6px;">Glucose (mg/dL) by Outcome — Box Plot</div>
        <div id="chart-corr-boxplot" style="height:260px;"></div>
      </div>

      <div style="margin-top:20px;">
        <div style="font-size:11px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:.6px;margin-bottom:8px;">Top Strongest Pairs — Pearson r, Spearman ρ &amp; Causation Note</div>
        <div id="corr-pairs-table"></div>
      </div>

      <div id="corr-insight" style="margin-top:14px;background:rgba(129,140,248,0.07);border:1px solid rgba(129,140,248,0.22);border-left:4px solid var(--accent2);border-radius:10px;padding:14px 16px;font-size:12.8px;line-height:1.6;color:#e2e8f0;"></div>
    </section>

    <section id="sec-visuals" class="section-card">
      <h2>5. Visualisation: Finding-Driven Charts</h2>
      <p class="desc">Every chart starts at y=0, has labelled axes with units, and carries a title that states the finding — not just the variable name.</p>

      <div style="font-size:11px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:.6px;margin-bottom:4px;">Chart 1 — Diabetes Rate rises sharply after age 40</div>
      <div id="chart-vis-agebar" style="height:280px;margin-bottom:24px;"></div>

      <div style="font-size:11px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:.6px;margin-bottom:4px;">Chart 2 — Diabetic patients score higher on all three key measures</div>
      <div id="chart-vis-small" style="height:300px;margin-bottom:24px;"></div>

      <div style="font-size:11px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:.6px;margin-bottom:4px;">Chart 3 — Diabetic share grows with every BMI category step</div>
      <div id="chart-vis-bmistack" style="height:300px;"></div>
    </section>

    <section id="sec-manipulation" class="section-card">
      <h2>7. Data Manipulation: Engineered Features &amp; Group Summaries</h2>
      <p class="desc">Two new categorical features — <strong>AgeBand</strong> and <strong>BMICat</strong> — are derived from Age and BMI to enable group-level analysis. The tables below show how diabetes risk and glucose levels vary across these groups.</p>

      <div style="display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-top:4px;">
        <div>
          <div style="font-size:11px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:.6px;margin-bottom:8px;">GroupBy: BMI Category</div>
          <div id="manip-bmi-table" style="border:1px solid var(--border);border-radius:10px;overflow:hidden;background:rgba(7,11,20,0.5);"></div>
        </div>
        <div>
          <div style="font-size:11px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:.6px;margin-bottom:8px;">Pivot Table: AgeBand × BMICat → Diabetic %</div>
          <div id="manip-pivot-table" style="border:1px solid var(--border);border-radius:10px;overflow:hidden;background:rgba(7,11,20,0.5);"></div>
        </div>
      </div>

      <div style="margin-top:16px;background:rgba(56,189,248,0.07);border-left:3px solid var(--accent);border-radius:0 8px 8px 0;padding:11px 14px;font-size:12px;color:#cbd5e1;line-height:1.6;">
        <strong style="color:#7dd3fc;">Key finding:</strong> Diabetic % rises sharply as BMI increases — from near 0% in Underweight patients to over 50% in Obese patients. Combined with age (50+), the Obese group is the highest-risk cohort in the dataset.
      </div>
    </section>

    <section id="sec-stats" class="section-card">
      <h2>8. Hypothesis Tests &amp; Statistical Decisions</h2>
      <p class="desc">Formal statistical tests computed in Python using <code style="background:rgba(255,255,255,0.07);padding:1px 6px;border-radius:4px;color:#7dd3fc;">scipy.stats</code>. Each test states the hypothesis, result, and a plain-English decision.</p>

      <div id="stats-tests-table" style="overflow-x:auto;border:1px solid var(--border);border-radius:10px;background:rgba(7,11,20,0.5);margin-bottom:18px;"></div>

      <div style="font-size:11px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:.6px;margin-bottom:8px;">95% Confidence Intervals — Mean Glucose</div>
      <div id="stats-ci-block" style="display:flex;gap:12px;flex-wrap:wrap;margin-bottom:18px;"></div>

      <div id="stats-lr-block"></div>
    </section>

    <section id="sec-insights" class="section-card">
      <h2>9. Insights &amp; Conclusion</h2>
      <p class="desc"><em>Which measurements separate diabetic from non-diabetic patients best?</em></p>

      <div style="background:rgba(56,189,248,0.07);border-left:4px solid var(--accent);border-radius:0 10px 10px 0;padding:14px 16px;margin-bottom:20px;font-size:13px;color:#cbd5e1;line-height:1.65;">
        <strong style="color:#7dd3fc;">Direct Answer:</strong>
        Glucose is the single most powerful separator (r = {_pearson_mat['Glucose']['Outcome']}, mean gap = {_glu_gap} mg/dL, p &lt; 0.0001), followed by BMI and Age.
        Together these three measurements explain the majority of diabetic risk in this dataset, while BloodPressure and SkinThickness add little separating power on their own.
        No single measurement is sufficient — high-risk patients typically show elevated levels across <em>all three</em> simultaneously.
      </div>

      <div style="background:linear-gradient(135deg,rgba(56,189,248,0.12),rgba(129,140,248,0.08));border:1px solid rgba(56,189,248,0.3);border-radius:14px;padding:18px 20px;margin-bottom:22px;display:flex;flex-wrap:wrap;gap:20px;align-items:center;">
        <div>
          <div style="font-size:11px;text-transform:uppercase;letter-spacing:.6px;color:#94a3b8;">Single Most Important Factor</div>
          <div style="font-size:30px;font-weight:900;color:#38bdf8;line-height:1.1;margin:4px 0;">Glucose</div>
          <div style="font-size:11.5px;color:#94a3b8;">Plasma glucose (mg/dL)</div>
        </div>
        <div style="display:flex;flex-wrap:wrap;gap:14px;">
          <div style="text-align:center;"><div style="font-size:11px;color:#94a3b8;">Mean Gap</div><div style="font-size:22px;font-weight:800;color:#fcd34d;">+{_glu_gap}</div><div style="font-size:10px;color:#94a3b8;">mg/dL</div></div>
          <div style="text-align:center;"><div style="font-size:11px;color:#94a3b8;">Pearson r</div><div style="font-size:22px;font-weight:800;color:#34d399;">{_pearson_mat['Glucose']['Outcome']}</div></div>
          <div style="text-align:center;"><div style="font-size:11px;color:#94a3b8;">Cohen's d</div><div style="font-size:22px;font-weight:800;color:#c4b5fd;">{_cohens_d(g1_glu, g0_glu)}</div><div style="font-size:10px;color:#94a3b8;">(large)</div></div>
          <div style="text-align:center;"><div style="font-size:11px;color:#94a3b8;">p-value</div><div style="font-size:22px;font-weight:800;color:#34d399;">&lt; 0.0001</div></div>
          <div style="text-align:center;"><div style="font-size:11px;color:#94a3b8;">Diabetic 95% CI</div><div style="font-size:14px;font-weight:700;color:#7dd3fc;">[{ci_d[0]}, {ci_d[1]}]</div></div>
          <div style="text-align:center;"><div style="font-size:11px;color:#94a3b8;">Non-Diabetic 95% CI</div><div style="font-size:14px;font-weight:700;color:#34d399;">[{ci_nd[0]}, {ci_nd[1]}]</div></div>
        </div>
      </div>

      <div style="font-size:11px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:.6px;margin-bottom:10px;">5 Ranked Insights (n = 768)</div>
      <div style="display:flex;flex-direction:column;gap:10px;margin-bottom:22px;" id="insights-cards"></div>

      <div style="display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-bottom:22px;">
        <div style="background:rgba(52,211,153,0.07);border:1px solid rgba(52,211,153,0.25);border-radius:12px;padding:14px 16px;">
          <div style="font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.6px;color:#34d399;margin-bottom:8px;">✓ What This Data Shows</div>
          <ul style="font-size:12px;color:#cbd5e1;line-height:1.7;padding-left:16px;margin:0;">
            <li>Glucose and BMI are statistically higher in diabetic patients (p &lt; 0.001)</li>
            <li>Obese patients (BMI ≥ 30) have {round(float(bmi_group[bmi_group['BMICat']=='Obese >=30']['Diabetic_pct'].values[0]),1) if len(bmi_group[bmi_group['BMICat']=='Obese >=30']) else '~50'}% diabetic rate</li>
            <li>Diabetes rate increases monotonically with age band</li>
            <li>Logistic Regression confirms all 8 features carry predictive signal</li>
          </ul>
        </div>
        <div style="background:rgba(251,191,36,0.06);border:1px solid rgba(251,191,36,0.25);border-radius:12px;padding:14px 16px;">
          <div style="font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.6px;color:#fcd34d;margin-bottom:8px;">⚠ What This Data Does NOT Show</div>
          <ul style="font-size:12px;color:#cbd5e1;line-height:1.7;padding-left:16px;margin:0;">
            <li>That high glucose <em>causes</em> diabetes — it is both a symptom and a diagnostic criterion</li>
            <li>That these patterns hold for other ethnicities, males, or patients under 21</li>
            <li>That a patient with high BMI <em>will</em> become diabetic — many do not</li>
            <li>That the imputed Insulin/SkinThickness values are reliable for causal inference</li>
          </ul>
        </div>
      </div>

      <div style="font-size:11px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:.6px;margin-bottom:10px;">2 Concrete Recommendations for Clinicians</div>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-bottom:22px;">
        <div style="background:rgba(129,140,248,0.08);border:1px solid rgba(129,140,248,0.25);border-radius:12px;padding:14px 16px;">
          <div style="font-size:13px;font-weight:700;color:#c4b5fd;margin-bottom:6px;">① Screen early for patients with Glucose &gt; 140 mg/dL</div>
          <div style="font-size:12px;color:#94a3b8;line-height:1.6;">This dataset shows the diabetic group's glucose CI starts at {ci_d[0]} mg/dL, well above the non-diabetic upper bound of {ci_nd[1]} mg/dL. A glucose reading above 140 is a strong early warning signal even without other indicators.</div>
        </div>
        <div style="background:rgba(129,140,248,0.08);border:1px solid rgba(129,140,248,0.25);border-radius:12px;padding:14px 16px;">
          <div style="font-size:13px;font-weight:700;color:#c4b5fd;margin-bottom:6px;">② Target high-BMI + age 40+ patients for preventive intervention</div>
          <div style="font-size:12px;color:#94a3b8;line-height:1.6;">Obese patients aged 40–50 and 50+ show the highest diabetic concentration. Prioritising weight management and metabolic monitoring in this group directly addresses the two strongest demographic risk factors identified in this analysis.</div>
        </div>
      </div>

      <div style="background:rgba(148,163,184,0.06);border:1px solid var(--border);border-radius:12px;padding:14px 16px;">
        <div style="font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.6px;color:#94a3b8;margin-bottom:8px;">Limitations &amp; Next Steps</div>
        <ul style="font-size:12px;color:#94a3b8;line-height:1.7;padding-left:16px;margin:0;">
          <li><strong style="color:#fcd34d;">Hidden zeros / imputation:</strong> Insulin (374 zeros, 48.7%) and SkinThickness (227 zeros, 29.6%) were heavily imputed with medians — these columns should be treated with caution in any downstream model.</li>
          <li><strong style="color:#fcd34d;">Cohort bias:</strong> All 768 patients are female, aged 21–81, from the Pima Indian heritage. Findings may not generalise to other populations, males, or younger patients.</li>
          <li><strong style="color:#fcd34d;">Single-gender sample:</strong> Diabetes risk factors and hormonal profiles differ significantly between males and females; a mixed-gender study may yield different predictor rankings.</li>
          <li><strong style="color:#fcd34d;">Next steps:</strong> (1) Re-run with SMOTE to address the 65/35 class imbalance. (2) Try a Random Forest to rank feature importances beyond linear correlation. (3) Collect real Insulin values to replace the 374 imputed rows.</li>
        </ul>
      </div>
    </section>

    <section id="sec-extras" class="section-card">
      <h2>🩺 Risk Checker &amp; Model Summary</h2>
      <p class="desc">Educational demo using the Logistic Regression model trained on this dataset. <strong style="color:#fb7185;">Not medical advice.</strong></p>

      <div style="display:grid;grid-template-columns:1fr 1fr;gap:20px;align-items:start;">
        <div style="background:rgba(7,11,20,0.5);border:1px solid var(--border);border-radius:12px;padding:18px 20px;">
          <div style="font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.6px;color:var(--accent);margin-bottom:14px;">Estimated Risk Calculator</div>
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:14px;">
            <div>
              <label for="rc-glucose" style="font-size:11px;color:#94a3b8;display:block;margin-bottom:3px;">Glucose (mg/dL)</label>
              <input id="rc-glucose" type="number" value="120" min="0" max="300"
                style="width:100%;padding:7px 10px;background:#0f172a;border:1px solid var(--border);border-radius:7px;color:#e2e8f0;font-size:13px;outline:none;font-family:inherit;" />
            </div>
            <div>
              <label for="rc-bmi" style="font-size:11px;color:#94a3b8;display:block;margin-bottom:3px;">BMI (kg/m²)</label>
              <input id="rc-bmi" type="number" value="28" min="10" max="70" step="0.1"
                style="width:100%;padding:7px 10px;background:#0f172a;border:1px solid var(--border);border-radius:7px;color:#e2e8f0;font-size:13px;outline:none;font-family:inherit;" />
            </div>
            <div>
              <label for="rc-age" style="font-size:11px;color:#94a3b8;display:block;margin-bottom:3px;">Age (years)</label>
              <input id="rc-age" type="number" value="30" min="21" max="81"
                style="width:100%;padding:7px 10px;background:#0f172a;border:1px solid var(--border);border-radius:7px;color:#e2e8f0;font-size:13px;outline:none;font-family:inherit;" />
            </div>
            <div>
              <label for="rc-preg" style="font-size:11px;color:#94a3b8;display:block;margin-bottom:3px;">Pregnancies</label>
              <input id="rc-preg" type="number" value="1" min="0" max="17"
                style="width:100%;padding:7px 10px;background:#0f172a;border:1px solid var(--border);border-radius:7px;color:#e2e8f0;font-size:13px;outline:none;font-family:inherit;" />
            </div>
          </div>
          <button onclick="runRiskCheck()"
            style="width:100%;padding:9px;background:rgba(56,189,248,0.15);border:1px solid rgba(56,189,248,0.4);border-radius:8px;
                   color:#7dd3fc;font-size:13px;font-weight:700;cursor:pointer;font-family:inherit;transition:background .18s;"
            onmouseover="this.style.background='rgba(56,189,248,0.28)'"
            onmouseout="this.style.background='rgba(56,189,248,0.15)'">
            Check Estimate
          </button>
          <div id="rc-result" style="margin-top:14px;min-height:50px;"></div>
          <div style="margin-top:10px;font-size:10.5px;color:#64748b;line-height:1.5;border-top:1px solid rgba(148,163,184,0.1);padding-top:8px;">
            ⚠ <strong>Educational demo only — not medical advice.</strong> This model was trained on 614 Pima Indian female patients. It has not been validated for clinical use and should never replace professional medical assessment.
          </div>
        </div>

        <div id="extras-model-card" style="background:rgba(7,11,20,0.5);border:1px solid var(--border);border-radius:12px;padding:18px 20px;"></div>
      </div>

      <div style="margin-top:18px;text-align:right;">
        <button onclick="downloadCleanCSV()"
          style="padding:9px 20px;background:rgba(52,211,153,0.12);border:1px solid rgba(52,211,153,0.35);border-radius:8px;
                 color:#34d399;font-size:12.5px;font-weight:700;cursor:pointer;font-family:inherit;transition:background .18s;"
          onmouseover="this.style.background='rgba(52,211,153,0.25)'"
          onmouseout="this.style.background='rgba(52,211,153,0.12)'">
          ⬇ Download Cleaned CSV
        </button>
      </div>
    </section>

    <!-- ── AI ANALYSIS (GROQ BYOK) ── -->
    <section id="sec-ai" class="section-card">
      <h2>🤖 AI Analysis (Bring Your Own Groq API Key)</h2>
      <p class="desc">Enter your own Groq API key below to ask any question about this dataset, statistics, correlations, or clinical insights. Your key stays strictly in your browser and is not saved to the file.</p>

      <div class="groq-key-bar">
        <input type="password" id="groqApiKey" placeholder="Paste your Groq API key (gsk_...)" autocomplete="off" />
        <select id="groqModel">
          <option value="openai/gpt-oss-120b">GPT-OSS 120B (openai/gpt-oss-120b)</option>
          <option value="openai/gpt-oss-20b">GPT-OSS 20B (openai/gpt-oss-20b)</option>
          <option value="llama-3.3-70b-versatile">Llama 3.3 70B Versatile</option>
          <option value="llama-3.1-8b-instant">Llama 3.1 8B Instant</option>
        </select>
        <button type="button" id="groqConnectBtn" class="groq-connect-btn" onclick="testGroqConnection()">Connect</button>
        <button type="button" onclick="clearGroqChat()" style="background:rgba(148,163,184,0.14);color:#cbd5e1;border:1px solid var(--border);border-radius:8px;padding:8px 12px;font-size:12px;cursor:pointer;">Clear Chat</button>
      </div>
      <div class="groq-status" id="groqStatus">Need a key? Create one in Groq Console, paste it above, and click Connect.</div>

      <div class="groq-chips">
        <button class="groq-chip" type="button" onclick="askGroqQuick('Summarize the top 3 findings from this dataset in plain English.')">Summarize top 3 findings</button>
        <button class="groq-chip" type="button" onclick="askGroqQuick('Which clinical measurement separates diabetic from non-diabetic patients best and why?')">Best separating feature</button>
        <button class="groq-chip" type="button" onclick="askGroqQuick('Explain the statistical tests (Welch t-test, Chi-square, BloodPressure) for a non-technical reader.')">Explain the statistics</button>
        <button class="groq-chip" type="button" onclick="askGroqQuick('What are the main limitations of this dataset and what should be done next?')">Limitations &amp; next steps</button>
      </div>

      <div class="groq-chat-box" id="groqChatBox">
        <div class="g-msg bot">Hello! Enter your Groq API key above, click Connect, and ask me anything about the Pima Indians Diabetes dataset, cleaning audit, KPIs, correlations, statistical tests, or Logistic Regression model.</div>
      </div>

      <div class="groq-input-row">
        <input type="text" id="groqPromptInput" placeholder="Ask any question about the data or analysis..." />
        <button type="button" id="groqSendBtn" onclick="sendGroqMessage()">Send</button>
      </div>
    </section>
  </main>

  <!-- RIGHT PANEL (20%): CONTROLS & TAKEAWAYS -->
  <aside class="right-panel">
    <div style="margin-bottom:22px;padding-bottom:18px;border-bottom:1px solid var(--border);">
      <div style="font-size:10px;text-transform:uppercase;letter-spacing:.8px;color:var(--accent);font-weight:700;margin-bottom:10px;">Student Details</div>
      <div style="display:flex;flex-direction:column;gap:5px;font-size:12px;">
        <div style="display:flex;justify-content:space-between;gap:8px;">
          <span style="color:var(--muted);">Roll No.</span>
          <span style="color:#e2e8f0;font-weight:600;">26250148</span>
        </div>
        <div style="display:flex;justify-content:space-between;gap:8px;">
          <span style="color:var(--muted);">Branch</span>
          <span style="color:#e2e8f0;font-weight:600;">MCA</span>
        </div>
        <div style="display:flex;justify-content:space-between;gap:8px;">
          <span style="color:var(--muted);">Year</span>
          <span style="color:#e2e8f0;font-weight:600;">2026</span>
        </div>
        <div style="display:flex;justify-content:space-between;gap:8px;">
          <span style="color:var(--muted);flex-shrink:0;">College</span>
          <span style="color:#e2e8f0;font-weight:600;text-align:right;line-height:1.4;">St Aloysius (Deemed to be University)</span>
        </div>
        <div style="display:flex;justify-content:space-between;gap:8px;">
          <span style="color:var(--muted);">Date</span>
          <span style="color:#e2e8f0;font-weight:600;">19/12/2026</span>
        </div>
      </div>

      <div style="font-size:10px;text-transform:uppercase;letter-spacing:.8px;color:var(--accent2);font-weight:700;margin:14px 0 10px;">Project Details</div>
      <div style="display:flex;flex-direction:column;gap:6px;font-size:12px;">
        <div>
          <div style="color:var(--muted);font-size:10.5px;margin-bottom:2px;">Title</div>
          <div style="color:#e2e8f0;font-weight:700;font-size:13px;line-height:1.4;">Diabetes Risk Analysis</div>
        </div>
        <div>
          <div style="color:var(--muted);font-size:10.5px;margin-bottom:2px;">Description</div>
          <div style="color:#cbd5e1;font-size:11.5px;line-height:1.5;">
            Exploratory data analysis on the Pima Indians Diabetes dataset to identify key clinical risk factors — including data cleaning, distribution analysis, correlation study, and outcome profiling — using Python (pandas, numpy) and an interactive dashboard.
          </div>
        </div>
        <div style="margin-top:2px;">
          <div style="color:var(--muted);font-size:10.5px;margin-bottom:3px;">Data Source</div>
          <div style="color:#e2e8f0;font-weight:600;margin-bottom:3px;">Kaggle</div>
          <a href="https://www.kaggle.com/datasets/twentyfourts/pima-indians-diabetes/"
             target="_blank"
             style="font-size:10.5px;color:var(--accent);word-break:break-all;line-height:1.5;text-decoration:none;border-bottom:1px dotted rgba(56,189,248,0.4);">
            kaggle.com/datasets/twentyfourts/<wbr>pima-indians-diabetes
          </a>
        </div>
      </div>
    </div>

    <div class="ctrl-title">Live Controls</div>

    <div class="ctrl-group">
      <label for="outcomeFilter">Patient Group</label>
      <select id="outcomeFilter">
        <option value="all">All Patients</option>
        <option value="1">Diabetic (Outcome = 1)</option>
        <option value="0">Non-Diabetic (Outcome = 0)</option>
      </select>
    </div>

    <div class="ctrl-group">
      <label for="dataMode">Dataset Mode</label>
      <select id="dataMode">
        <option value="clean">Cleaned (Zero Fix)</option>
        <option value="raw">Raw (With Zeros)</option>
      </select>
    </div>

    <div class="ctrl-group">
      <label for="metricSelect">Distribution Metric</label>
      <select id="metricSelect">
        <option value="Glucose">Glucose</option>
        <option value="BMI">BMI</option>
        <option value="Age">Age</option>
        <option value="BloodPressure">BloodPressure</option>
        <option value="Insulin">Insulin</option>
        <option value="Pregnancies">Pregnancies</option>
        <option value="DiabetesPedigreeFunction">DiabetesPedigreeFunction</option>
        <option value="SkinThickness">SkinThickness</option>
      </select>
    </div>

    <div class="ctrl-group">
      <label for="ageRange">Max Age Filter: <strong id="ageLabel" style="color:var(--text)">81</strong></label>
      <input type="range" id="ageRange" min="21" max="81" value="81" />
    </div>

    <div class="ctrl-title" style="margin-top:24px;">Chapter Takeaway</div>
    <div class="takeaway" id="takeawayBox">
      768 patient records across 9 clinical columns. Note that Row_ID is unique, 7 features are numerical, and Outcome is categorical (0 = Non-Diabetic, 1 = Diabetic).
    </div>
  </aside>

  <script>
    const RAW_DATA         = {json.dumps(raw_records)};
    const CLEAN_DATA       = {json.dumps(clean_records)};
    const ZERO_COUNTS      = {json.dumps(zero_counts)};
    const CLEANING_SUMMARY = {json.dumps(cleaning_summary)};
    const DF_INFO          = {json.dumps(df_info)};
    const PROFILE_TABLE    = {json.dumps(profile_table)};
    const DESCRIBE_TABLE   = {json.dumps(describe_table)};
    const CAT_SUMMARY      = {json.dumps(categorical_summary)};
    const BMI_GROUPBY      = {json.dumps(bmi_groupby_data)};
    const PIVOT_DATA       = {json.dumps(pivot_data)};
    const AGE_BANDS        = {json.dumps(age_bands)};
    const BMI_CATS         = {json.dumps(bmi_cats)};
    const SHAPE_ROWS       = {json.dumps(shape_rows)};
    const STATS_DATA       = {json.dumps(stats_data)};
    const SPEARMAN_MAT     = {json.dumps(_spearman_mat)};
    const TOP_PAIRS        = {json.dumps(top_pairs)};
    const AGEBAND_RATES    = {json.dumps(ageband_rates_data)};
    const SMALL_MULTIPLES  = {json.dumps(small_multiples)};
    const BMI_OUTCOME      = {json.dumps(bmi_outcome_data)};
    const INSIGHTS_DATA    = {json.dumps(insights_data)};
    const LR_MODEL         = {json.dumps(lr_model)};

    let _corrMethod = "pearson";

    function toggleCorrMethod() {{
      _corrMethod = _corrMethod === "pearson" ? "spearman" : "pearson";
      document.getElementById("corr-method-label").textContent = "Currently: " + (_corrMethod === "pearson" ? "Pearson" : "Spearman");
      document.getElementById("corr-heatmap-label").textContent = "Full " + (_corrMethod === "pearson" ? "Pearson" : "Spearman") + " Correlation Matrix";
      const cols = ["Pregnancies","Glucose","BloodPressure","SkinThickness","Insulin","BMI","DiabetesPedigreeFunction","Age","Outcome"];
      const data = getFilteredData();
      const mat = _corrMethod === "pearson" ? {{}} : SPEARMAN_MAT;
      if (_corrMethod === "pearson") {{
        cols.forEach(c1 => {{
          mat[c1] = {{}};
          cols.forEach(c2 => mat[c1][c2] = pearson(data.map(r => r[c1]), data.map(r => r[c2])));
        }});
      }}
      const zM = cols.map(c1 => cols.map(c2 => mat[c1] ? mat[c1][c2] : 0));
      Plotly.newPlot("chart-corr", [{{
        z: zM, x: cols, y: cols, type: "heatmap",
        colorscale: "RdBu", zmin: -1, zmax: 1,
        text: zM.map(row => row.map(v => (v || 0).toFixed(2))),
        texttemplate: "%{{text}}", hovertemplate: "%{{y}} ↔ %{{x}}: <b>%{{text}}</b><extra></extra>"
      }}], {{ ...BASE_LAYOUT, margin: {{ l: 155, r: 20, t: 10, b: 110 }} }}, {{ displayModeBar: false, responsive: true }});
    }}

    const TAKEAWAYS = {{
      "sec-about": "768 patient records across 9 clinical columns. Note that Row_ID is unique, 7 features are numerical, and Outcome is categorical (0 = Non-Diabetic, 1 = Diabetic).",
      "sec-kpi": "Live executive KPIs for the filtered cohort. Glucose shows the largest gap between diabetic and non-diabetic averages, followed by BMI and Age.",
      "sec-overview": "Out of 768 patients, about 35% (268) are diabetic. Glucose, BMI, and Age stand out as the clearest everyday separators.",
      "sec-zeros": "Impossible zeros appear heavily in Insulin (374) and SkinThickness (227). Replacing them with medians prevents distorted averages.",
      "sec-dist": "Diabetic patients cluster at noticeably higher Glucose and BMI levels, with much less overlap on Glucose than other readings.",
      "sec-corr": "Glucose shows the strongest positive correlation with Outcome (Pearson r≈0.49, Spearman ρ≈0.47). No pair has |r|>0.8 — no multicollinearity concern.",
      "sec-visuals": "Age 40+ and BMI ≥30 (Obese) patients show sharply higher diabetes rates. All three key charts confirm the same pattern.",
      "sec-manipulation": "Obese patients (BMI ≥30) have the highest diabetic % — over 50%. The AgeBand × BMICat pivot confirms risk compounds with both age and body weight.",
      "sec-stats": "Glucose shows a highly significant difference (p<0.001, Cohen's d>1) between diabetic and non-diabetic groups. BloodPressure is not a significant standalone predictor.",
      "sec-insights": "Glucose (r=0.49, gap={_glu_gap} mg/dL, p<0.0001) is the top separator. BMI and Age follow. Screen patients with Glucose >140 and BMI ≥30 first.",
      "sec-extras": "Educational risk checker using Logistic Regression — not medical advice. Use the Download button to export the cleaned dataset as CSV.",
      "sec-ai": "Ask open-ended questions about the dataset and analysis using your own Groq API key. Exact summary stats are automatically attached as context."
    }};

    const COLUMN_META = [
      {{ name: "Row_ID", type: "unique", label: "Unique", desc: "Sequential patient identifier assigned to each record (1 to 768)." }},
      {{ name: "Pregnancies", type: "num", label: "Numerical", desc: "Number of times the patient has been pregnant." }},
      {{ name: "Glucose", type: "num", label: "Numerical", desc: "Plasma glucose concentration (mg/dL) from a 2-hour oral glucose test." }},
      {{ name: "BloodPressure", type: "num", label: "Numerical", desc: "Diastolic blood pressure measured in mm Hg." }},
      {{ name: "SkinThickness", type: "num", label: "Numerical", desc: "Triceps skin fold thickness measured in millimeters (mm)." }},
      {{ name: "Insulin", type: "num", label: "Numerical", desc: "2-hour serum insulin level measured in mu U/ml." }},
      {{ name: "BMI", type: "num", label: "Numerical", desc: "Body mass index calculated as weight (kg) / height (m)²." }},
      {{ name: "DiabetesPedigreeFunction", type: "num", label: "Numerical", desc: "Score estimating genetic diabetes risk from family history." }},
      {{ name: "Age", type: "num", label: "Numerical", desc: "Patient's age in years." }},
      {{ name: "Outcome", type: "cat", label: "Categorical", desc: "Target class: 0 = Non-Diabetic, 1 = Diabetic." }}
    ];

    const BASE_LAYOUT = {{
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      font: {{ color: "#cbd5e1", family: "Inter, sans-serif", size: 12 }},
      margin: {{ l: 45, r: 20, t: 20, b: 40 }}
    }};

    function getFilteredData() {{
      const mode = document.getElementById("dataMode").value;
      const outcome = document.getElementById("outcomeFilter").value;
      const maxAge = Number(document.getElementById("ageRange").value);
      document.getElementById("ageLabel").textContent = maxAge;
      const src = mode === "clean" ? CLEAN_DATA : RAW_DATA;
      return src.filter(r => (outcome === "all" || String(r.Outcome) === outcome) && r.Age <= maxAge);
    }}

    function avg(arr, key) {{
      if (!arr.length) return 0;
      return arr.reduce((s, r) => s + r[key], 0) / arr.length;
    }}

    function pearson(x, y) {{
      const n = x.length;
      if (!n) return 0;
      const mx = x.reduce((a, b) => a + b, 0) / n, my = y.reduce((a, b) => a + b, 0) / n;
      let num = 0, dx = 0, dy = 0;
      for (let i = 0; i < n; i++) {{
        const a = x[i] - mx, b = y[i] - my;
        num += a * b; dx += a * a; dy += b * b;
      }}
      return (dx * dy === 0) ? 0 : +(num / Math.sqrt(dx * dy)).toFixed(2);
    }}

    // ── renderKPIs: Dedicated live KPI section ───────────────────────────
    function renderKPIs(data) {{
      const d1 = data.filter(r => r.Outcome === 1);
      const d0 = data.filter(r => r.Outcome === 0);
      const total = data.length;
      const diabPct = total ? ((d1.length / total) * 100).toFixed(1) : "0.0";
      const nonDiabPct = total ? ((d0.length / total) * 100).toFixed(1) : "0.0";

      const gluAll = avg(data, "Glucose").toFixed(1);
      const gluGap = (d1.length && d0.length) ? (avg(d1, "Glucose") - avg(d0, "Glucose")).toFixed(1) : "—";
      const bmiAll = avg(data, "BMI").toFixed(1);
      const ageAll = avg(data, "Age").toFixed(1);

      const cards = [
        {{ title: "Total Patients", val: total, sub: `Filtered from 768 total records`, color: "#f8fafc" }},
        {{ title: "Diabetic Cases", val: `${{d1.length}} (${{diabPct}}%)`, sub: `Outcome = 1 positive cohort`, color: "#fb7185" }},
        {{ title: "Non-Diabetic Cases", val: `${{d0.length}} (${{nonDiabPct}}%)`, sub: `Outcome = 0 baseline cohort`, color: "#34d399" }},
        {{ title: "Avg Glucose (mg/dL)", val: gluAll, sub: gluGap === "—" ? "Select 'All Patients' for gap" : `Diabetic gap: +${{gluGap}} mg/dL`, color: "#38bdf8" }},
        {{ title: "Avg BMI (kg/m²)", val: bmiAll, sub: `Obesity threshold: ≥ 30.0`, color: "#c4b5fd" }},
        {{ title: "Avg Age (years)", val: ageAll, sub: `Cohort range: 21 – 81 years`, color: "#fcd34d" }},
      ];

      document.getElementById("kpi-detail-grid").innerHTML = cards.map(c => `
        <div class="kpi-detail-card">
          <div class="k-title">${{c.title}}</div>
          <div class="k-val" style="color:${{c.color}}">${{c.val}}</div>
          <div class="k-sub">${{c.sub}}</div>
        </div>
      `).join("");

      const metrics = [
        {{ col: "Glucose", unit: "mg/dL", flag: "Primary Separator" }},
        {{ col: "BMI", unit: "kg/m²", flag: "Strong Risk Factor" }},
        {{ col: "Age", unit: "years", flag: "Moderate Factor" }},
        {{ col: "Pregnancies", unit: "count", flag: "Moderate Factor" }},
        {{ col: "BloodPressure", unit: "mm Hg", flag: "Weak Standalone" }},
        {{ col: "Insulin", unit: "mu U/ml", flag: "Heavily Imputed" }},
        {{ col: "DiabetesPedigreeFunction", unit: "score", flag: "Genetic Risk" }},
      ];

      let html = `<table style="width:100%;border-collapse:collapse;font-size:12.5px;margin-top:0;">
        <thead><tr>
          <th style="padding:9px 12px;">KPI Metric</th>
          <th style="padding:9px 12px;text-align:center;">Overall Avg</th>
          <th style="padding:9px 12px;text-align:center;color:#34d399;">Non-Diabetic Avg</th>
          <th style="padding:9px 12px;text-align:center;color:#fb7185;">Diabetic Avg</th>
          <th style="padding:9px 12px;text-align:center;">Difference (D − ND)</th>
          <th style="padding:9px 12px;">Clinical Role</th>
        </tr></thead><tbody>`;

      metrics.forEach(m => {{
        const aAll = total ? avg(data, m.col).toFixed(2) : "—";
        const a0   = d0.length ? avg(d0, m.col).toFixed(2) : "—";
        const a1   = d1.length ? avg(d1, m.col).toFixed(2) : "—";
        const diff = (d1.length && d0.length) ? (avg(d1, m.col) - avg(d0, m.col)) : null;
        const diffStr = diff !== null ? `${{diff >= 0 ? "+" : ""}}${{diff.toFixed(2)}}` : "—";
        const diffCol = diff === null ? "#94a3b8" : diff > 0 ? "#fb7185" : "#34d399";
        html += `<tr style="border-bottom:1px solid rgba(148,163,184,0.08);">
          <td style="padding:8px 12px;font-weight:700;color:#e2e8f0;">${{m.col}} <span style="font-size:11px;font-weight:400;color:#94a3b8;">(${{m.unit}})</span></td>
          <td style="padding:8px 12px;text-align:center;">${{aAll}}</td>
          <td style="padding:8px 12px;text-align:center;color:#34d399;font-weight:600;">${{a0}}</td>
          <td style="padding:8px 12px;text-align:center;color:#fb7185;font-weight:600;">${{a1}}</td>
          <td style="padding:8px 12px;text-align:center;color:${{diffCol}};font-weight:700;">${{diffStr}}</td>
          <td style="padding:8px 12px;font-size:11.5px;color:#cbd5e1;">${{m.flag}}</td>
        </tr>`;
      }});

      html += "</tbody></table>";
      document.getElementById("kpi-benchmark-table").innerHTML = html;
    }}

    function renderAboutData(data) {{
      const thead = "<thead><tr>" + COLUMN_META.map(c => {{
        const cls = c.type === "unique" ? "col-unique" : (c.type === "cat" ? "col-cat" : "col-num");
        return `<th class="${{cls}}">${{c.name}}</th>`;
      }}).join("") + "</tr></thead>";

      const tbody = "<tbody>" + data.map((row, idx) => {{
        return "<tr>" + COLUMN_META.map(c => {{
          if (c.name === "Row_ID") return `<td style="color:#c4b5fd;font-weight:600;">#${{idx + 1}}</td>`;
          if (c.name === "Outcome") {{
            const txt = row.Outcome === 1 ? "1 (Diabetic)" : "0 (Non-Diabetic)";
            const color = row.Outcome === 1 ? "#fb7185" : "#34d399";
            return `<td style="color:${{color}};font-weight:600;">${{txt}}</td>`;
          }}
          return `<td>${{row[c.name]}}</td>`;
        }}).join("") + "</tr>";
      }}).join("") + "</tbody>";

      document.getElementById("about-data-table").innerHTML = thead + tbody;

      document.getElementById("col-desc-grid").innerHTML = COLUMN_META.map(c => {{
        const cls = c.type === "unique" ? "col-unique" : (c.type === "cat" ? "col-cat" : "col-num");
        return `<div class="col-desc-item">
          <span class="type-badge ${{cls}}" style="margin-bottom:6px;padding:2px 8px;font-size:10.5px;">${{c.label}}</span><br/>
          <strong>${{c.name}}</strong>
          <div style="color:#94a3b8;">${{c.desc}}</div>
        </div>`;
      }}).join("");
    }}

    function renderProfile() {{
      if (document.getElementById("profile-info-badges").dataset.built) return;
      document.getElementById("profile-info-badges").dataset.built = "1";

      const infoBadges = [
        {{ label:"Rows", val: DF_INFO.rows, bg:"rgba(56,189,248,0.12)", bc:"rgba(56,189,248,0.35)", fc:"#7dd3fc" }},
        {{ label:"Columns", val: DF_INFO.cols, bg:"rgba(129,140,248,0.12)", bc:"rgba(129,140,248,0.35)", fc:"#a5b4fc" }},
        {{ label:"Memory", val: DF_INFO.memory_kb + " KB", bg:"rgba(52,211,153,0.12)", bc:"rgba(52,211,153,0.35)", fc:"#34d399" }},
        {{ label:"Duplicate Rows", val: DF_INFO.duplicates, bg:"rgba(52,211,153,0.12)", bc:"rgba(52,211,153,0.35)", fc:"#34d399" }},
        {{ label:"Null Values", val: DF_INFO.total_nulls, bg:"rgba(52,211,153,0.12)", bc:"rgba(52,211,153,0.35)", fc:"#34d399" }},
      ];
      document.getElementById("profile-info-badges").innerHTML = infoBadges.map(b =>
        `<span style="display:inline-flex;align-items:center;gap:5px;background:${{b.bg}};border:1px solid ${{b.bc}};color:${{b.fc}};font-size:12px;font-weight:700;padding:5px 13px;border-radius:999px;">
           <span style="font-weight:400;color:#94a3b8;font-size:10.5px;">${{b.label}}</span>&nbsp;${{b.val}}
         </span>`
      ).join("");

      const pCols = ["Column","Type","Classification","Non-Null","Hidden Zeros","Missing %","Unique","Example","Min","Max","Unit / Note"];
      const classBg = {{ "Numeric Discrete":"rgba(56,189,248,0.14)", "Numeric Continuous":"rgba(129,140,248,0.14)", "Categorical Nominal":"rgba(251,113,133,0.14)" }};
      const classFc = {{ "Numeric Discrete":"#7dd3fc", "Numeric Continuous":"#c4b5fd", "Categorical Nominal":"#fda4af" }};
      let ptHtml = `<table style="width:100%;border-collapse:collapse;font-size:12px;">
        <thead><tr>${{pCols.map(h=>`<th style="padding:8px 10px;color:var(--accent);font-weight:600;border-bottom:1px solid var(--border);white-space:nowrap;text-align:left;">${{h}}</th>`).join("")}}</tr></thead>
        <tbody>`;
      PROFILE_TABLE.forEach(r => {{
        const impFlag = r.impossible_zero
          ? `<span style="color:#fb7185;font-weight:700;">${{r.hidden_zero}}</span>`
          : `<span style="color:#34d399;">0</span>`;
        const pctFlag = r.hidden_pct > 0
          ? `<span style="color:#fb7185;font-weight:700;">${{r.hidden_pct}}%</span>`
          : `<span style="color:#34d399;">0%</span>`;
        ptHtml += `<tr style="border-bottom:1px solid rgba(148,163,184,0.07);">
          <td style="padding:7px 10px;font-weight:700;color:#e2e8f0;white-space:nowrap;">${{r.col}}</td>
          <td style="padding:7px 10px;color:#94a3b8;white-space:nowrap;">${{r.dtype}}</td>
          <td style="padding:7px 10px;white-space:nowrap;">
            <span style="background:${{classBg[r.class]}};color:${{classFc[r.class]}};padding:2px 8px;border-radius:999px;font-size:11px;font-weight:600;">${{r.class}}</span>
          </td>
          <td style="padding:7px 10px;text-align:center;">${{r.non_null}}</td>
          <td style="padding:7px 10px;text-align:center;">${{impFlag}}</td>
          <td style="padding:7px 10px;text-align:center;">${{pctFlag}}</td>
          <td style="padding:7px 10px;text-align:center;">${{r.unique}}</td>
          <td style="padding:7px 10px;color:#94a3b8;">${{r.example}}</td>
          <td style="padding:7px 10px;text-align:center;">${{r.min !== null ? (r.impossible_zero && r.min===0 ? '<span style="color:#fb7185;font-weight:700;">0 ⚠</span>' : r.min) : "—"}}</td>
          <td style="padding:7px 10px;text-align:center;">${{r.max !== null ? r.max : "—"}}</td>
          <td style="padding:7px 10px;color:#94a3b8;white-space:nowrap;font-size:11px;">${{r.unit_note}}</td>
        </tr>`;
      }});
      ptHtml += "</tbody></table>";
      document.getElementById("profile-col-table").innerHTML = ptHtml;

      const dStats = ["count","mean","std","min","25%","50%","75%","max"];
      let dtHtml = `<table style="width:100%;border-collapse:collapse;font-size:12px;">
        <thead><tr>
          <th style="padding:8px 10px;color:var(--accent);font-weight:600;border-bottom:1px solid var(--border);text-align:left;">Column</th>
          ${{dStats.map(s=>`<th style="padding:8px 10px;color:var(--accent);font-weight:600;border-bottom:1px solid var(--border);text-align:center;white-space:nowrap;">${{s}}</th>`).join("")}}
        </tr></thead><tbody>`;
      DESCRIBE_TABLE.forEach(r => {{
        dtHtml += `<tr style="border-bottom:1px solid rgba(148,163,184,0.07);">
          <td style="padding:7px 10px;font-weight:700;color:#e2e8f0;white-space:nowrap;">${{r.col}}</td>`;
        dStats.forEach(s => {{
          const val = r[s] !== undefined ? r[s] : "—";
          const isMinZero = s === "min" && val === 0 && r.flag_min;
          dtHtml += `<td style="padding:7px 10px;text-align:center;${{isMinZero ? 'color:#fb7185;font-weight:700;' : ''}}">${{isMinZero ? val + " ⚠" : val}}</td>`;
        }});
        dtHtml += "</tr>";
      }});
      dtHtml += "</tbody></table>";
      document.getElementById("profile-describe-table").innerHTML = dtHtml;

      const oc = CAT_SUMMARY.Outcome;
      document.getElementById("profile-cat-summary").innerHTML = ["0","1"].map(k => {{
        const o = oc[k];
        const color = k === "1" ? "#fb7185" : "#34d399";
        const bg    = k === "1" ? "rgba(251,113,133,0.1)" : "rgba(52,211,153,0.1)";
        const bc    = k === "1" ? "rgba(251,113,133,0.35)" : "rgba(52,211,153,0.35)";
        return `<div style="flex:1;min-width:200px;background:${{bg}};border:1px solid ${{bc}};border-radius:12px;padding:16px 18px;">
          <div style="font-size:11px;text-transform:uppercase;letter-spacing:.5px;color:#94a3b8;margin-bottom:4px;">Outcome = ${{k}}</div>
          <div style="font-size:22px;font-weight:800;color:${{color}};">${{o.label}}</div>
          <div style="font-size:14px;font-weight:700;color:#e2e8f0;margin:6px 0 2px;">${{o.count}} patients &nbsp;<span style="font-size:12px;font-weight:400;color:#94a3b8;">(${{o.pct}}%)</span></div>
          <div style="background:rgba(0,0,0,0.3);border-radius:999px;height:7px;overflow:hidden;margin-top:8px;">
            <div style="width:${{o.pct}}%;height:100%;background:${{color}};border-radius:999px;"></div>
          </div>
        </div>`;
      }}).join("");
    }}

    function renderManipulation() {{
      if (document.getElementById("manip-bmi-table").dataset.built) return;
      document.getElementById("manip-bmi-table").dataset.built = "1";

      let gHtml = `<table style="width:100%;border-collapse:collapse;font-size:12px;">
        <thead><tr>
          <th style="padding:8px 10px;color:var(--accent);font-weight:600;border-bottom:1px solid var(--border);">BMI Category</th>
          <th style="padding:8px 10px;color:var(--accent);font-weight:600;border-bottom:1px solid var(--border);text-align:center;">Count</th>
          <th style="padding:8px 10px;color:var(--accent);font-weight:600;border-bottom:1px solid var(--border);text-align:center;">Diabetic %</th>
          <th style="padding:8px 10px;color:var(--accent);font-weight:600;border-bottom:1px solid var(--border);text-align:center;">Avg Glucose</th>
        </tr></thead><tbody>`;
      BMI_GROUPBY.forEach(r => {{
        const pct = r.Diabetic_pct;
        const pctColor = pct >= 50 ? "#fb7185" : pct >= 35 ? "#fcd34d" : "#34d399";
        gHtml += `<tr style="border-bottom:1px solid rgba(148,163,184,0.07);">
          <td style="padding:7px 10px;font-weight:600;color:#e2e8f0;">${{r.BMICat}}</td>
          <td style="padding:7px 10px;text-align:center;">${{r.Count}}</td>
          <td style="padding:7px 10px;text-align:center;">
            <span style="color:${{pctColor}};font-weight:700;">${{pct}}%</span>
            <div style="background:rgba(0,0,0,0.3);border-radius:999px;height:5px;margin-top:4px;">
              <div style="width:${{Math.round(pct)}}%;height:100%;background:${{pctColor}};border-radius:999px;"></div>
            </div>
          </td>
          <td style="padding:7px 10px;text-align:center;color:#7dd3fc;">${{r.Avg_Glucose}}</td>
        </tr>`;
      }});
      gHtml += "</tbody></table>";
      document.getElementById("manip-bmi-table").innerHTML = gHtml;

      const pivotMap = {{}};
      PIVOT_DATA.forEach(r => {{ pivotMap[r.AgeBand + "|" + r.BMICat] = r.Outcome; }});
      let pHtml = `<table style="width:100%;border-collapse:collapse;font-size:11.5px;">
        <thead><tr>
          <th style="padding:7px 9px;color:var(--accent2);font-weight:600;border-bottom:1px solid var(--border);">AgeBand</th>
          ${{BMI_CATS.map(b=>`<th style="padding:7px 9px;color:var(--accent2);font-weight:600;border-bottom:1px solid var(--border);text-align:center;white-space:nowrap;font-size:10.5px;">${{b}}</th>`).join("")}}
        </tr></thead><tbody>`;
      AGE_BANDS.forEach(ab => {{
        pHtml += `<tr style="border-bottom:1px solid rgba(148,163,184,0.07);">
          <td style="padding:6px 9px;font-weight:700;color:#e2e8f0;">${{ab}}</td>`;
        BMI_CATS.forEach(bc => {{
          const v = pivotMap[ab + "|" + bc];
          if (v === undefined) {{ pHtml += `<td style="padding:6px 9px;text-align:center;color:#334155;">—</td>`; return; }}
          const col = v >= 50 ? "#fb7185" : v >= 35 ? "#fcd34d" : "#34d399";
          const bg  = v >= 50 ? "rgba(251,113,133,0.12)" : v >= 35 ? "rgba(252,211,77,0.08)" : "rgba(52,211,153,0.08)";
          pHtml += `<td style="padding:6px 9px;text-align:center;background:${{bg}};color:${{col}};font-weight:700;">${{v}}%</td>`;
        }});
        pHtml += "</tr>";
      }});
      pHtml += "</tbody></table>";
      document.getElementById("manip-pivot-table").innerHTML = pHtml;
    }}

    function renderStats() {{
      if (document.getElementById("stats-tests-table").dataset.built) return;
      document.getElementById("stats-tests-table").dataset.built = "1";
      const SD = STATS_DATA;

      const rows = [
        {{
          test: "Welch t-test: Glucose (Diabetic vs Non-Diabetic)",
          h0:   "Mean Glucose is equal in both groups",
          stat: `t = ${{SD.t_glucose.t}}`,
          p:    SD.t_glucose.p,
          extra:`Cohen's d = ${{SD.t_glucose.cohens_d}} (large effect)`,
          dec:  SD.t_glucose.decision,
          sig:  SD.t_glucose.p < 0.05
        }},
        {{
          test: "Chi-square: BMICat × Outcome",
          h0:   "BMI category and Outcome are independent",
          stat: `χ² = ${{SD.chi_bmicat.chi2}}`,
          p:    SD.chi_bmicat.p,
          extra:`Cramér's V = ${{SD.chi_bmicat.cramers_v}}`,
          dec:  SD.chi_bmicat.decision,
          sig:  SD.chi_bmicat.p < 0.05
        }},
        {{
          test: "Welch t-test: BloodPressure (Diabetic vs Non-Diabetic)",
          h0:   "Mean BloodPressure is equal in both groups",
          stat: `t = ${{SD.t_bp.t}}`,
          p:    SD.t_bp.p,
          extra:"Non-significant result — p ≥ 0.05",
          dec:  SD.t_bp.decision,
          sig:  SD.t_bp.p < 0.05
        }}
      ];
      let tHtml = `<table style="width:100%;border-collapse:collapse;font-size:12px;">
        <thead><tr>
          ${{["Test","H₀ (Null Hypothesis)","Statistic","p-value","Effect Size","Decision"].map(h=>
            `<th style="padding:8px 10px;color:var(--accent);font-weight:600;border-bottom:1px solid var(--border);white-space:nowrap;">${{h}}</th>`
          ).join("")}}
        </tr></thead><tbody>`;
      rows.forEach(r => {{
        const pc  = r.sig ? "#34d399" : "#94a3b8";
        const dc  = r.sig ? "#34d399" : "#fb7185";
        tHtml += `<tr style="border-bottom:1px solid rgba(148,163,184,0.07);">
          <td style="padding:7px 10px;font-weight:600;color:#e2e8f0;white-space:nowrap;">${{r.test}}</td>
          <td style="padding:7px 10px;color:#94a3b8;font-size:11px;">${{r.h0}}</td>
          <td style="padding:7px 10px;text-align:center;font-weight:700;color:#7dd3fc;">${{r.stat}}</td>
          <td style="padding:7px 10px;text-align:center;font-weight:700;color:${{pc}};">${{r.p < 0.0001 ? "< 0.0001" : r.p}}</td>
          <td style="padding:7px 10px;color:#a5b4fc;font-size:11px;">${{r.extra}}</td>
          <td style="padding:7px 10px;font-weight:600;color:${{dc}};">${{r.dec}}</td>
        </tr>`;
      }});
      tHtml += "</tbody></table>";
      document.getElementById("stats-tests-table").innerHTML = tHtml;

      const ci = SD.ci_glucose;
      const ciGroups = [
        {{ label:"All Patients", mean: ci.all.mean, lo: ci.all.lo, hi: ci.all.hi, color:"#7dd3fc", bg:"rgba(56,189,248,0.1)", bc:"rgba(56,189,248,0.3)" }},
        {{ label:"Non-Diabetic", mean: ci.nond.mean, lo: ci.nond.lo, hi: ci.nond.hi, color:"#34d399", bg:"rgba(52,211,153,0.1)", bc:"rgba(52,211,153,0.3)" }},
        {{ label:"Diabetic",     mean: ci.diab.mean, lo: ci.diab.lo, hi: ci.diab.hi, color:"#fb7185", bg:"rgba(251,113,133,0.1)", bc:"rgba(251,113,133,0.3)" }},
      ];
      document.getElementById("stats-ci-block").innerHTML = ciGroups.map(g => `
        <div style="flex:1;min-width:180px;background:${{g.bg}};border:1px solid ${{g.bc}};border-radius:12px;padding:14px 16px;">
          <div style="font-size:10.5px;text-transform:uppercase;letter-spacing:.5px;color:#94a3b8;margin-bottom:4px;">${{g.label}}</div>
          <div style="font-size:20px;font-weight:800;color:${{g.color}};">${{g.mean}} <span style="font-size:11px;font-weight:400;color:#94a3b8;">mg/dL</span></div>
          <div style="font-size:11.5px;color:#cbd5e1;margin-top:5px;">95% CI: [${{g.lo}} , ${{g.hi}}]</div>
        </div>`
      ).join("");

      const lr = SD.logistic;
      document.getElementById("stats-lr-block").innerHTML = lr.available
        ? `<div style="background:rgba(129,140,248,0.08);border:1px solid rgba(129,140,248,0.25);border-radius:12px;padding:16px 18px;">
            <div style="font-size:11px;text-transform:uppercase;letter-spacing:.5px;color:var(--accent2);font-weight:700;margin-bottom:10px;">Logistic Regression — Quick Summary (80/20 split, Pure NumPy)</div>
            <div style="display:flex;gap:20px;flex-wrap:wrap;">
              <div><div style="font-size:11px;color:#94a3b8;">Accuracy</div><div style="font-size:24px;font-weight:800;color:#c4b5fd;">${{lr.accuracy}}%</div></div>
              <div><div style="font-size:11px;color:#94a3b8;">ROC-AUC</div><div style="font-size:24px;font-weight:800;color:#c4b5fd;">${{lr.roc_auc}}</div></div>
              <div style="flex:1;min-width:200px;font-size:12px;color:#94a3b8;line-height:1.6;padding-top:4px;">
                Glucose, BMI, and Age are the dominant predictors. ROC-AUC &gt; 0.80 indicates good discrimination between diabetic and non-diabetic patients.
              </div>
            </div>
          </div>`
        : `<div style="background:rgba(148,163,184,0.06);border:1px solid var(--border);border-radius:10px;padding:12px 14px;font-size:12px;color:#94a3b8;">
            Logistic Regression metrics unavailable.
          </div>`;
    }}

    function filterAboutTable(query) {{
      const q = query.toLowerCase().trim();
      const rows = document.querySelectorAll("#about-data-table tbody tr");
      let shown = 0;
      rows.forEach(tr => {{
        if (tr.id === "about-no-results") return;
        const text = tr.textContent.toLowerCase();
        const show = !q || text.includes(q);
        tr.style.display = show ? "" : "none";
        if (show) shown++;
      }});
      let noRes = document.getElementById("about-no-results");
      if (!noRes) {{
        noRes = document.createElement("tr");
        noRes.id = "about-no-results";
        noRes.innerHTML = `<td colspan="20" style="text-align:center;padding:14px;color:#94a3b8;font-style:italic;">No rows match "${{query}}"</td>`;
        document.querySelector("#about-data-table tbody")?.appendChild(noRes);
      }}
      noRes.style.display = (shown === 0 && q) ? "" : "none";
    }}

    function downloadCleanCSV() {{
      const cols = ["Pregnancies","Glucose","BloodPressure","SkinThickness",
                    "Insulin","BMI","DiabetesPedigreeFunction","Age","Outcome"];
      const header = cols.join(",");
      const rows = CLEAN_DATA.map(r => cols.map(c => r[c]).join(","));
      const csv = [header, ...rows].join("\\n");
      const blob = new Blob([csv], {{type: "text/csv"}});
      const url  = URL.createObjectURL(blob);
      const a    = document.createElement("a");
      a.href = url; a.download = "pima_diabetes_cleaned.csv";
      document.body.appendChild(a); a.click();
      document.body.removeChild(a); URL.revokeObjectURL(url);
    }}

    function runRiskCheck() {{
      if (!LR_MODEL.coef.length) {{
        document.getElementById("rc-result").innerHTML =
          `<div style="color:#fb7185;font-size:12px;">Model unavailable — re-run build_report.py.</div>`;
        return;
      }}
      const glucose = parseFloat(document.getElementById("rc-glucose").value) || 0;
      const bmi     = parseFloat(document.getElementById("rc-bmi").value)     || 0;
      const age     = parseFloat(document.getElementById("rc-age").value)     || 0;
      const preg    = parseFloat(document.getElementById("rc-preg").value)    || 0;
      const userInput = {{ Pregnancies: preg, Glucose: glucose, Age: age, BMI: bmi }};
      LR_MODEL.feats.forEach((f, i) => {{
        if (!(f in userInput)) userInput[f] = LR_MODEL.means[i];
      }});
      let logit = LR_MODEL.intercept;
      LR_MODEL.feats.forEach((f, i) => {{
        const z = (userInput[f] - LR_MODEL.means[i]) / (LR_MODEL.scales[i] || 1);
        logit += LR_MODEL.coef[i] * z;
      }});
      const prob = 1 / (1 + Math.exp(-logit));
      const pct  = (prob * 100).toFixed(1);
      const risk = prob >= 0.6 ? "High"   : prob >= 0.4 ? "Moderate" : "Lower";
      const col  = prob >= 0.6 ? "#fb7185": prob >= 0.4 ? "#fcd34d"  : "#34d399";
      const bg   = prob >= 0.6 ? "rgba(251,113,133,0.1)" : prob >= 0.4 ? "rgba(252,211,77,0.08)" : "rgba(52,211,153,0.08)";
      document.getElementById("rc-result").innerHTML = `
        <div style="background:${{bg}};border:1px solid ${{col}}44;border-radius:10px;padding:12px 14px;">
          <div style="font-size:11px;text-transform:uppercase;color:#94a3b8;letter-spacing:.5px;margin-bottom:4px;">Estimated Probability</div>
          <div style="font-size:28px;font-weight:900;color:${{col}};line-height:1.1;">${{pct}}%</div>
          <div style="font-size:13px;font-weight:700;color:${{col}};margin-top:3px;">${{risk}} Risk</div>
          <div style="font-size:11px;color:#94a3b8;margin-top:6px;">
            Inputs used: Glucose=${{glucose}}, BMI=${{bmi}}, Age=${{age}}, Preg=${{preg}}.<br>
            Other features set to training dataset defaults.
          </div>
        </div>`;
    }}

    function renderExtras() {{
      const card = document.getElementById("extras-model-card");
      if (!card || card.dataset.built) return;
      card.dataset.built = "1";
      if (!LR_MODEL.coef.length) {{
        card.innerHTML = `<div style="color:#94a3b8;font-size:12px;padding:4px;">Model summary unavailable. Re-run build_report.py.</div>`;
        return;
      }}
      const featsShort = {{"DiabetesPedigreeFunction":"DPF"}};
      const coeffPairs = LR_MODEL.feats.map((f,i) => [featsShort[f]||f, LR_MODEL.coef[i]]);
      coeffPairs.sort((a,b) => Math.abs(b[1])-Math.abs(a[1]));
      card.innerHTML = `
        <div style="font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.6px;color:var(--accent2);margin-bottom:12px;">Model Summary</div>
        <div style="display:flex;gap:18px;flex-wrap:wrap;margin-bottom:14px;">
          <div style="text-align:center;">
            <div style="font-size:10.5px;color:#94a3b8;">Algorithm</div>
            <div style="font-size:14px;font-weight:700;color:#e2e8f0;">Logistic Regression</div>
          </div>
          <div style="text-align:center;">
            <div style="font-size:10.5px;color:#94a3b8;">Train / Test</div>
            <div style="font-size:14px;font-weight:700;color:#e2e8f0;">80 / 20</div>
          </div>
          <div style="text-align:center;">
            <div style="font-size:10.5px;color:#94a3b8;">Accuracy</div>
            <div style="font-size:22px;font-weight:800;color:#c4b5fd;">${{LR_MODEL.accuracy}}%</div>
          </div>
          <div style="text-align:center;">
            <div style="font-size:10.5px;color:#94a3b8;">ROC-AUC</div>
            <div style="font-size:22px;font-weight:800;color:#c4b5fd;">${{LR_MODEL.roc_auc}}</div>
          </div>
        </div>
        <div style="font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.5px;color:#94a3b8;margin-bottom:6px;">Feature Coefficients (standardised, sorted)</div>
        <div style="display:flex;flex-direction:column;gap:4px;">
          ${{coeffPairs.map(([f,v]) => {{
            const col = v > 0 ? "#fb7185" : "#34d399";
            const w   = Math.min(Math.abs(v)*60, 90);
            return `<div style="display:flex;align-items:center;gap:8px;font-size:12px;">
              <span style="min-width:90px;color:#cbd5e1;">${{f}}</span>
              <span style="font-weight:700;color:${{col}};min-width:40px;text-align:right;">${{v > 0?"+":""}}${{v.toFixed(3)}}</span>
              <div style="flex:1;background:rgba(0,0,0,0.3);border-radius:999px;height:6px;overflow:hidden;">
                <div style="width:${{w}}%;height:100%;background:${{col}};border-radius:999px;"></div>
              </div>
            </div>`;
          }}).join("")}}
        </div>`;
    }}

    function renderAll() {{
      const data = getFilteredData();
      const metric = document.getElementById("metricSelect").value;
      const d1 = data.filter(r => r.Outcome === 1);
      const d0 = data.filter(r => r.Outcome === 0);

      document.getElementById("match-count").textContent = data.length;
      document.getElementById("kpi-n").textContent = data.length;
      document.getElementById("kpi-pct").textContent = data.length ? ((d1.length / data.length) * 100).toFixed(1) + "%" : "0%";
      document.getElementById("kpi-glu").textContent = avg(data, "Glucose").toFixed(1);
      document.getElementById("kpi-bmi").textContent = avg(data, "BMI").toFixed(1);

      renderAboutData(data);
      renderKPIs(data);
      renderProfile();
      renderManipulation();
      renderStats();
      renderVisuals();
      renderInsights();
      renderExtras();

      Plotly.newPlot("chart-pie", [{{
        values: [d0.length, d1.length],
        labels: ["Non-Diabetic", "Diabetic"],
        type: "pie",
        hole: 0.52,
        marker: {{ colors: ["#34d399", "#fb7185"] }},
        textinfo: "label+percent"
      }}], {{ ...BASE_LAYOUT, showlegend: false }}, {{ displayModeBar: false, responsive: true }});

      Plotly.newPlot("chart-zeros", [{{
        x: Object.keys(ZERO_COUNTS),
        y: Object.values(ZERO_COUNTS),
        type: "bar",
        text: Object.values(ZERO_COUNTS),
        textposition: "outside",
        marker: {{ color: ["#38bdf8", "#818cf8", "#fb7185", "#f59e0b", "#34d399"] }}
      }}], {{ ...BASE_LAYOUT, yaxis: {{ gridcolor: "rgba(148,163,184,0.1)" }} }}, {{ displayModeBar: false, responsive: true }});

      const DIST_INSIGHTS = {{
        "Pregnancies":              {{ shape: "Right-skewed", note: "Most patients have 0–3 pregnancies. A long right tail extends to 17. Diabetic patients tend to have more pregnancies on average." }},
        "Glucose":                  {{ shape: "Approximately Normal (slight right skew)", note: "Glucose is the strongest predictor of diabetes. Diabetic patients cluster at higher glucose values (140+), with very little overlap below 100." }},
        "BloodPressure":            {{ shape: "Approximately Normal", note: "Blood pressure follows a near bell-curve. The diabetic and non-diabetic groups overlap heavily here — BP alone is a weak separator." }},
        "SkinThickness":            {{ shape: "Right-skewed", note: "After imputation, values cluster around the median (29 mm). The right tail indicates some patients have significantly higher subcutaneous fat." }},
        "Insulin":                  {{ shape: "Heavily right-skewed", note: "Insulin has the most extreme skew — most values sit near the median (125) but outliers reach 846. Treat this column with caution." }},
        "BMI":                      {{ shape: "Approximately Normal (slight right skew)", note: "BMI is the second strongest predictor. Diabetic patients shift the distribution noticeably to the right, with more values above 35." }},
        "DiabetesPedigreeFunction": {{ shape: "Heavily right-skewed", note: "Most patients have a low genetic risk score (0.1–0.5). A minority with strong family history push the right tail well above 1.0." }},
        "Age":                      {{ shape: "Right-skewed", note: "The dataset skews younger (21–30). Older patients (50+) are proportionally more diabetic, making age a useful but non-linear predictor." }}
      }};

      if (!document.getElementById("dist-col-pills").dataset.built) {{
        const allCols = ["Pregnancies","Glucose","BloodPressure","SkinThickness","Insulin","BMI","DiabetesPedigreeFunction","Age"];
        allCols.forEach(col => {{
          const btn = document.createElement("button");
          btn.textContent = col;
          btn.dataset.col = col;
          btn.style.cssText = "cursor:pointer;padding:5px 13px;border-radius:999px;border:1px solid rgba(56,189,248,0.35);background:rgba(56,189,248,0.08);color:#7dd3fc;font-size:12px;font-weight:600;font-family:inherit;transition:all .18s;";
          btn.onmouseenter = () => {{ btn.style.background="rgba(56,189,248,0.22)"; }};
          btn.onmouseleave = () => {{ if(btn.dataset.col !== window._distCol) btn.style.background="rgba(56,189,248,0.08)"; }};
          btn.onclick = () => {{
            window._distCol = col;
            document.querySelectorAll("#dist-col-pills button").forEach(b => {{
              b.style.background = b.dataset.col === col ? "rgba(56,189,248,0.3)" : "rgba(56,189,248,0.08)";
              b.style.borderColor = b.dataset.col === col ? "#38bdf8" : "rgba(56,189,248,0.35)";
              b.style.color = b.dataset.col === col ? "#f0f9ff" : "#7dd3fc";
            }});
            renderDist(col);
          }};
          document.getElementById("dist-col-pills").appendChild(btn);
        }});
        document.getElementById("dist-col-pills").dataset.built = "1";
        const def = document.querySelector("#dist-col-pills button[data-col='" + metric + "']");
        if (def) def.click();
      }} else {{
        renderDist(window._distCol || metric);
      }}

      function renderDist(col) {{
        const src = document.getElementById("dataMode").value === "clean" ? CLEAN_DATA : RAW_DATA;
        const maxAge = Number(document.getElementById("ageRange").value);
        const outcome = document.getElementById("outcomeFilter").value;
        const filtered = src.filter(r => (outcome === "all" || String(r.Outcome) === outcome) && r.Age <= maxAge);
        const g0 = filtered.filter(r => r.Outcome === 0);
        const g1 = filtered.filter(r => r.Outcome === 1);

        Plotly.newPlot("chart-hist", [
          {{ x: g0.map(r => r[col]), name: "Non-Diabetic", type: "histogram", opacity: 0.65, marker: {{ color: "#34d399" }} }},
          {{ x: g1.map(r => r[col]), name: "Diabetic",     type: "histogram", opacity: 0.65, marker: {{ color: "#fb7185" }} }}
        ], {{
          ...BASE_LAYOUT,
          barmode: "overlay",
          xaxis: {{ title: col, gridcolor: "rgba(148,163,184,0.1)" }},
          yaxis: {{ title: "Count", gridcolor: "rgba(148,163,184,0.1)" }},
          legend: {{ orientation: "h", y: 1.14 }}
        }}, {{ displayModeBar: false, responsive: true }});

        Plotly.newPlot("chart-box", [
          {{ y: g0.map(r => r[col]), name: "Non-Diabetic", type: "box",
             marker: {{ color: "#34d399" }}, line: {{ color: "#34d399" }},
             fillcolor: "rgba(52,211,153,0.15)", boxpoints: "outliers", jitter: 0.3 }},
          {{ y: g1.map(r => r[col]), name: "Diabetic", type: "box",
             marker: {{ color: "#fb7185" }}, line: {{ color: "#fb7185" }},
             fillcolor: "rgba(251,113,133,0.15)", boxpoints: "outliers", jitter: 0.3 }}
        ], {{
          ...BASE_LAYOUT,
          yaxis: {{ title: col, gridcolor: "rgba(148,163,184,0.1)" }},
          legend: {{ orientation: "h", y: 1.14 }}
        }}, {{ displayModeBar: false, responsive: true }});

        const ins = DIST_INSIGHTS[col] || {{ shape: "—", note: "No insight available." }};
        document.getElementById("dist-insight").innerHTML =
          `<strong style="color:var(--accent);">${{col}}</strong> &nbsp;&#8212;&nbsp; ` +
          `<span style="color:#fcd34d;font-weight:600;">Distribution shape: ${{ins.shape}}</span><br>` +
          `<span style="color:#cbd5e1;">${{ins.note}}</span>`;
      }}

      const corrCols = ["Pregnancies","Glucose","BloodPressure","SkinThickness","Insulin","BMI","DiabetesPedigreeFunction","Age","Outcome"];
      const corrMatrix = {{}};
      corrCols.forEach(c1 => {{
        corrMatrix[c1] = {{}};
        corrCols.forEach(c2 => {{
          corrMatrix[c1][c2] = pearson(data.map(r=>r[c1]), data.map(r=>r[c2]));
        }});
      }});

      const zCorr = corrCols.map(c1 => corrCols.map(c2 => (_corrMethod === "pearson" ? corrMatrix : SPEARMAN_MAT)[c1][c2]));
      Plotly.newPlot("chart-corr", [{{
        z: zCorr, x: corrCols, y: corrCols, type: "heatmap",
        colorscale: "RdBu", zmin: -1, zmax: 1,
        text: zCorr.map(row => row.map(v => v.toFixed(2))),
        texttemplate: "%{{text}}", hovertemplate: "%{{y}} ↔ %{{x}}: <b>%{{text}}</b><extra></extra>"
      }}], {{ ...BASE_LAYOUT, margin: {{ l: 155, r: 20, t: 10, b: 110 }} }}, {{ displayModeBar: false, responsive: true }});

      const CORR_NOTES = {{
        "Pregnancies":              "Pregnancies has a moderate positive link with Age (r≈0.54) — older patients have had more pregnancies. Its correlation with Outcome (r≈0.22) is weak but significant.",
        "Glucose":                  "Glucose is the single strongest predictor of diabetes (r≈0.49 with Outcome). It also weakly correlates with BMI and Age, but the Outcome link dominates.",
        "BloodPressure":            "Blood pressure correlates moderately with Age and BMI but only weakly with Outcome (r≈0.17). It is a poor standalone predictor.",
        "SkinThickness":            "Skin thickness is strongly linked to BMI (r≈0.39) — both measure body fat. Its Outcome correlation is weak (r≈0.07).",
        "Insulin":                  "Insulin correlates most with Glucose (r≈0.33) — consistent with physiology. Its Outcome link (r≈0.13) is weaker due to the large imputation in this column.",
        "BMI":                      "BMI correlates with SkinThickness (r≈0.39) and has the second strongest Outcome link (r≈0.29). Higher BMI clearly raises diabetes risk.",
        "DiabetesPedigreeFunction": "The genetic risk score has a mild Outcome correlation (r≈0.17). It is largely independent of physical measurements — it encodes family history.",
        "Age":                      "Age correlates strongly with Pregnancies (r≈0.54) and moderately with Outcome (r≈0.24). Older patients are at higher risk.",
        "Outcome":                  "Outcome (the target label) is most strongly predicted by Glucose (r≈0.49), followed by BMI (r≈0.29), Age (r≈0.24), and Pregnancies (r≈0.22)."
      }};

      if (!document.getElementById("corr-col-pills").dataset.built) {{
        corrCols.forEach(col => {{
          const btn = document.createElement("button");
          btn.textContent = col === "DiabetesPedigreeFunction" ? "DPF" : col;
          btn.title = col;
          btn.dataset.col = col;
          btn.style.cssText = "cursor:pointer;padding:4px 11px;border-radius:999px;border:1px solid rgba(129,140,248,0.35);background:rgba(129,140,248,0.08);color:#a5b4fc;font-size:11.5px;font-weight:600;font-family:inherit;transition:all .18s;";
          btn.onmouseenter = () => {{ if(btn.dataset.col !== window._corrCol) btn.style.background="rgba(129,140,248,0.2)"; }};
          btn.onmouseleave = () => {{ if(btn.dataset.col !== window._corrCol) btn.style.background="rgba(129,140,248,0.08)"; }};
          btn.onclick = () => {{
            window._corrCol = col;
            document.querySelectorAll("#corr-col-pills button").forEach(b => {{
              const active = b.dataset.col === col;
              b.style.background   = active ? "rgba(129,140,248,0.3)" : "rgba(129,140,248,0.08)";
              b.style.borderColor  = active ? "#818cf8" : "rgba(129,140,248,0.35)";
              b.style.color        = active ? "#f0f0ff" : "#a5b4fc";
            }});
            renderCorrBar(col);
          }};
          document.getElementById("corr-col-pills").appendChild(btn);
        }});
        document.getElementById("corr-col-pills").dataset.built = "1";

        const sx = document.getElementById("scatter-x");
        const sy = document.getElementById("scatter-y");
        corrCols.filter(c=>c!=="Outcome").forEach((col,i) => {{
          sx.add(new Option(col, col, i===0, i===0));
          sy.add(new Option(col, col, i===1, i===1));
        }});
        sx.addEventListener("change", renderCorrScatter);
        sy.addEventListener("change", renderCorrScatter);

        document.querySelector("#corr-col-pills button[data-col='Glucose']").click();
        renderCorrScatter();
        renderCorrPairs();
      }} else {{
        renderCorrBar(window._corrCol || "Glucose");
        renderCorrScatter();
        renderCorrPairs();
      }}

      function renderCorrBar(col) {{
        const others = corrCols.filter(c => c !== col);
        const rVals  = others.map(c => corrMatrix[col][c]);
        const sorted = others.map((c,i) => [c, rVals[i]]).sort((a,b) => Math.abs(b[1])-Math.abs(a[1]));
        Plotly.newPlot("chart-corr-bar", [{{
          x: sorted.map(d=>d[0]),
          y: sorted.map(d=>d[1]),
          type: "bar",
          marker: {{ color: sorted.map(d => d[1]>=0 ? "rgba(129,140,248,0.8)" : "rgba(251,113,133,0.8)") }},
          text: sorted.map(d => d[1].toFixed(2)),
          textposition: "outside",
          hovertemplate: "%{{x}}: <b>%{{y:.2f}}</b><extra></extra>"
        }}], {{
          ...BASE_LAYOUT,
          xaxis: {{ tickangle: -35, gridcolor: "rgba(148,163,184,0.08)" }},
          yaxis: {{ range: [-1,1], gridcolor: "rgba(148,163,184,0.1)", zeroline: true, zerolinecolor: "rgba(148,163,184,0.3)" }},
          title: {{ text: `Correlations with ${{col}}`, font:{{size:13,color:"#cbd5e1"}} }}
        }}, {{ displayModeBar: false, responsive: true }});
        document.getElementById("corr-insight").innerHTML =
          `<strong style="color:var(--accent2);">${{col}}</strong> &nbsp;&#8212;&nbsp; ` +
          `<span style="color:#c4b5fd;">${{CORR_NOTES[col] || ""}}</span>`;
      }}

      function renderCorrScatter() {{
        const cx = document.getElementById("scatter-x").value;
        const cy = document.getElementById("scatter-y").value;
        const r  = corrMatrix[cx] ? corrMatrix[cx][cy] : 0;
        const allX = data.map(row=>row[cx]), allY = data.map(row=>row[cy]);
        const n = allX.length;
        const mx = allX.reduce((a,b)=>a+b,0)/n, my = allY.reduce((a,b)=>a+b,0)/n;
        let num=0,den=0; allX.forEach((x,i)=>{{num+=(x-mx)*(allY[i]-my);den+=(x-mx)**2;}});
        const slope = den ? num/den : 0, intercept = my - slope*mx;
        const xMin = Math.min(...allX), xMax = Math.max(...allX);
        Plotly.newPlot("chart-corr-scatter", [
          {{ x: d0.map(row=>row[cx]), y: d0.map(row=>row[cy]), mode:"markers", name:"Non-Diabetic",
             type:"scatter", marker:{{color:"#34d399",size:5,opacity:0.55}},
             hovertemplate:`${{cx}}: %{{x}}<br>${{cy}}: %{{y}}<extra>Non-Diabetic</extra>` }},
          {{ x: d1.map(row=>row[cx]), y: d1.map(row=>row[cy]), mode:"markers", name:"Diabetic",
             type:"scatter", marker:{{color:"#fb7185",size:5,opacity:0.55}},
             hovertemplate:`${{cx}}: %{{x}}<br>${{cy}}: %{{y}}<extra>Diabetic</extra>` }},
          {{ x:[xMin,xMax], y:[slope*xMin+intercept, slope*xMax+intercept],
             mode:"lines", name:"Trend", type:"scatter",
             line:{{color:"#fcd34d",width:2,dash:"dot"}},
             hoverinfo:"skip" }}
        ], {{
          ...BASE_LAYOUT,
          xaxis: {{ title: cx, gridcolor:"rgba(148,163,184,0.1)" }},
          yaxis: {{ title: cy, gridcolor:"rgba(148,163,184,0.1)" }},
          legend: {{ orientation:"h", y:1.14 }},
          title: {{ text:`r = ${{r.toFixed(2)}}`, font:{{size:12,color:"#fcd34d"}} }}
        }}, {{ displayModeBar: false, responsive: true }});
      }}

      if (!document.getElementById("chart-corr-boxplot").dataset.built) {{
        document.getElementById("chart-corr-boxplot").dataset.built="1";
        Plotly.newPlot("chart-corr-boxplot", [
          {{ y: d0.map(r=>r.Glucose), name:"Non-Diabetic (Outcome=0)", type:"box",
             marker:{{color:"#34d399"}}, line:{{color:"#34d399"}},
             fillcolor:"rgba(52,211,153,0.15)", boxpoints:"outliers" }},
          {{ y: d1.map(r=>r.Glucose), name:"Diabetic (Outcome=1)", type:"box",
             marker:{{color:"#fb7185"}}, line:{{color:"#fb7185"}},
             fillcolor:"rgba(251,113,133,0.15)", boxpoints:"outliers" }}
        ], {{
          ...BASE_LAYOUT,
          yaxis: {{ title:"Glucose (mg/dL)", gridcolor:"rgba(148,163,184,0.1)" }},
          legend: {{ orientation:"h", y:1.12 }}
        }}, {{ displayModeBar:false, responsive:true }});
      }}

      function renderCorrPairs() {{
        const pct = v => Math.min(Math.round(Math.abs(v)*100), 80);
        let html = `<div style="overflow-x:auto;border:1px solid var(--border);border-radius:10px;background:rgba(7,11,20,0.5);">
          <table style="width:100%;border-collapse:collapse;font-size:12px;">
            <thead><tr>
              <th style="padding:8px 10px;color:var(--accent2);font-weight:600;border-bottom:1px solid var(--border);">Pair</th>
              <th style="padding:8px 10px;color:var(--accent2);font-weight:600;border-bottom:1px solid var(--border);text-align:center;">Pearson r</th>
              <th style="padding:8px 10px;color:var(--accent2);font-weight:600;border-bottom:1px solid var(--border);text-align:center;">Spearman ρ</th>
              <th style="padding:8px 10px;color:var(--accent2);font-weight:600;border-bottom:1px solid var(--border);">Strength</th>
              <th style="padding:8px 10px;color:var(--accent2);font-weight:600;border-bottom:1px solid var(--border);">Causation Note</th>
            </tr></thead><tbody>`;
        TOP_PAIRS.forEach(p => {{
          const dcol = p.pearson >= 0 ? "#34d399" : "#fb7185";
          const lcol = p.abs_r >= 0.5 ? "#fcd34d" : p.abs_r >= 0.3 ? "#7dd3fc" : "#94a3b8";
          html += `<tr style="border-bottom:1px solid rgba(148,163,184,0.07);">
            <td style="padding:7px 10px;font-weight:600;color:#e2e8f0;white-space:nowrap;">${{p.a}} ↔ ${{p.b}}</td>
            <td style="padding:7px 10px;text-align:center;font-weight:700;color:${{dcol}};">${{p.pearson.toFixed(3)}}</td>
            <td style="padding:7px 10px;text-align:center;color:#a5b4fc;">${{p.spearman.toFixed(3)}}</td>
            <td style="padding:7px 10px;white-space:nowrap;">
              <span style="padding:2px 8px;border-radius:999px;font-size:11px;font-weight:700;color:${{lcol}};background:rgba(0,0,0,0.25);">${{p.strength}}</span>
              <div style="margin-top:3px;background:rgba(0,0,0,0.3);border-radius:999px;height:5px;width:${{pct(p.pearson)}}px;">
                <div style="width:100%;height:100%;background:${{dcol}};border-radius:999px;"></div>
              </div>
            </td>
            <td style="padding:7px 10px;font-size:11px;color:#94a3b8;line-height:1.5;">This is a ${{p.note}}</td>
          </tr>`;
        }});
        html += "</tbody></table></div>";
        document.getElementById("corr-pairs-table").innerHTML = html;
      }}
    }}

    function renderVisuals() {{
      if (document.getElementById("chart-vis-agebar").dataset.built) return;
      document.getElementById("chart-vis-agebar").dataset.built = "1";

      const abands = AGEBAND_RATES.map(r=>r.AgeBand);
      const arates = AGEBAND_RATES.map(r=>r.diabetic_pct);
      const maxRate = Math.max(...arates);
      const barColors = arates.map(v => v === maxRate ? "#38bdf8" : "rgba(148,163,184,0.35)");
      Plotly.newPlot("chart-vis-agebar", [{{
        x: abands, y: arates, type: "bar",
        marker: {{ color: barColors }},
        text: arates.map(v=>v+"%"), textposition:"outside",
        hovertemplate: "%{{x}}: <b>%{{y}}%</b> diabetic<extra></extra>"
      }}], {{
        ...BASE_LAYOUT,
        yaxis: {{ title:"Diabetes Rate (%)", range:[0, maxRate*1.25], gridcolor:"rgba(148,163,184,0.1)" }},
        xaxis: {{ title:"Age Band", gridcolor:"rgba(148,163,184,0.1)" }},
        title: {{ text:"Diabetes Rate (%) by Age Band — highest risk after 40", font:{{size:13,color:"#cbd5e1"}} }}
      }}, {{ displayModeBar:false, responsive:true }});

      const smCols  = ["Glucose","BMI","Age"];
      const smUnits = {{"Glucose":"mg/dL","BMI":"kg/m²","Age":"years"}};
      Plotly.newPlot("chart-vis-small", [
        {{ name:"Non-Diabetic", type:"bar", x:smCols.map(c=>c+" ("+smUnits[c]+")"),
           y:smCols.map(c=>SMALL_MULTIPLES[c].nondiabetic),
           marker:{{color:"#34d399",opacity:0.85}},
           text:smCols.map(c=>SMALL_MULTIPLES[c].nondiabetic), textposition:"outside",
           hovertemplate:"%{{x}}: <b>%{{y}}</b><extra>Non-Diabetic</extra>" }},
        {{ name:"Diabetic", type:"bar", x:smCols.map(c=>c+" ("+smUnits[c]+")"),
           y:smCols.map(c=>SMALL_MULTIPLES[c].diabetic),
           marker:{{color:"#fb7185",opacity:0.85}},
           text:smCols.map(c=>SMALL_MULTIPLES[c].diabetic), textposition:"outside",
           hovertemplate:"%{{x}}: <b>%{{y}}</b><extra>Diabetic</extra>" }}
      ], {{
        ...BASE_LAYOUT,
        barmode:"group",
        yaxis: {{ title:"Average Value", range:[0,180], gridcolor:"rgba(148,163,184,0.1)" }},
        xaxis: {{ gridcolor:"rgba(148,163,184,0.1)" }},
        legend: {{ orientation:"h", y:1.12 }},
        title: {{ text:"Average Glucose (mg/dL), BMI (kg/m²) & Age (yrs): Diabetic vs Non-Diabetic", font:{{size:12,color:"#cbd5e1"}} }}
      }}, {{ displayModeBar:false, responsive:true }});

      const bmiCatList = ["Underweight <18.5","Normal 18.5-24.9","Overweight 25-29.9","Obese >=30"];
      const bmiCount = {{}};
      bmiCatList.forEach(c => bmiCount[c] = {{0:0,1:0}});
      BMI_OUTCOME.forEach(r => {{
        if (bmiCount[r.BMICat]) bmiCount[r.BMICat][r.Outcome] = r.count;
      }});
      const nd_counts = bmiCatList.map(c => bmiCount[c][0]);
      const d_counts  = bmiCatList.map(c => bmiCount[c][1]);
      Plotly.newPlot("chart-vis-bmistack", [
        {{ name:"Non-Diabetic", type:"bar", x:bmiCatList, y:nd_counts,
           marker:{{color:"#34d399",opacity:0.8}},
           hovertemplate:"%{{x}}: <b>%{{y}}</b> Non-Diabetic<extra></extra>" }},
        {{ name:"Diabetic", type:"bar", x:bmiCatList, y:d_counts,
           marker:{{color:"#fb7185",opacity:0.8}},
           hovertemplate:"%{{x}}: <b>%{{y}}</b> Diabetic<extra></extra>",
           text:d_counts.map((d,i)=>{{const t=d+nd_counts[i]; return t?Math.round(d/t*100)+"%":"";}}),
           textposition:"inside",textfont:{{color:"#fff",size:11}} }}
      ], {{
        ...BASE_LAYOUT,
        barmode:"stack",
        yaxis: {{ title:"Patient Count", range:[0,500], gridcolor:"rgba(148,163,184,0.1)" }},
        xaxis: {{ title:"BMI Category", gridcolor:"rgba(148,163,184,0.1)" }},
        legend: {{ orientation:"h", y:1.12 }},
        title: {{ text:"BMI Category vs Outcome — Diabetic % grows with BMI", font:{{size:12,color:"#cbd5e1"}} }}
      }}, {{ displayModeBar:false, responsive:true }});
    }}

    function renderInsights() {{
      if (document.getElementById("insights-cards").dataset.built) return;
      document.getElementById("insights-cards").dataset.built = "1";
      const ID = INSIGHTS_DATA;
      const cards = [
        {{
          rank:1, col:"Glucose", color:"#38bdf8", chart:"Sec 4 Corr / Sec 5 Vis",
          stat:`Mean gap = +${{ID.glucose_gap}} mg/dL (Diabetic: ${{ID.glucose_diab_mean}}, Non-Diabetic: ${{ID.glucose_nd_mean}}), r = ${{ID.glucose_r}}, p < 0.0001, Cohen's d = ${{ID.glucose_cd}}, 95% CI: Diabetic [${{ID.glucose_ci_d[0]}}, ${{ID.glucose_ci_d[1]}}]`,
          sowhat:"Glucose is the most reliable single screening signal. Any patient with fasting or post-load glucose > 140 mg/dL should be flagged for follow-up regardless of other measurements."
        }},
        {{
          rank:2, col:"BMI (kg/m²)", color:"#c4b5fd", chart:"Sec 5 Chart 3",
          stat:`Diabetic avg = ${{ID.bmi_diab}} vs ${{ID.bmi_nd}} kg/m² (Non-Diabetic). Obese patients (BMI ≥ 30) have the highest diabetic rate in the dataset.`,
          sowhat:"Weight management programmes targeting BMI ≥ 30 patients directly address the second-strongest risk factor. Combining with Glucose screening doubles detection sensitivity."
        }},
        {{
          rank:3, col:"Age (years)", color:"#fcd34d", chart:"Sec 5 Chart 1",
          stat:`Diabetic avg age = ${{ID.age_diab}} yrs vs ${{ID.age_nd}} yrs. Diabetic rate rises from ~${{AGEBAND_RATES[0]?.diabetic_pct||"?"}}% (< 30) to ~${{AGEBAND_RATES[3]?.diabetic_pct||"?"}}% (50+).`,
          sowhat:"Age 40+ is a clear demographic cut-off. Routine glucose screening should increase in frequency for patients entering this age band."
        }},
        {{
          rank:4, col:"Pregnancies", color:"#34d399", chart:"Sec 4 Corr",
          stat:`Diabetic avg = ${{ID.preg_diab}} vs ${{ID.preg_nd}} pregnancies.`,
          sowhat:"Higher parity is associated with elevated risk, consistent with gestational diabetes history. Obstetric records are a low-cost risk flag for future diabetes screening."
        }},
        {{
          rank:5, col:"DiabetesPedigreeFunction", color:"#fb923c", chart:"Sec 3 Dist",
          stat:`Diabetic avg DPF = ${{ID.dpf_diab}} vs ${{ID.dpf_nd}} (Non-Diabetic). Heavily right-skewed — a small group carries high genetic risk.`,
          sowhat:"Family history (DPF score) adds independent signal beyond lifestyle factors. Including it in a composite risk score improves prediction even after accounting for Glucose and BMI."
        }}
      ];
      document.getElementById("insights-cards").innerHTML = cards.map(c => `
        <div style="display:flex;gap:14px;background:rgba(7,11,20,0.4);border:1px solid var(--border);border-left:4px solid ${{c.color}};border-radius:0 12px 12px 0;padding:14px 16px;align-items:flex-start;">
          <div style="min-width:28px;height:28px;border-radius:50%;background:${{c.color}};color:#0f172a;font-size:14px;font-weight:900;display:flex;align-items:center;justify-content:center;flex-shrink:0;">${{c.rank}}</div>
          <div style="flex:1;">
            <div style="font-size:14px;font-weight:800;color:${{c.color}};margin-bottom:3px;">${{c.col}}</div>
            <div style="font-size:11.5px;color:#94a3b8;margin-bottom:5px;">📊 ${{c.chart}}</div>
            <div style="font-size:12px;color:#cbd5e1;margin-bottom:6px;">${{c.stat}}</div>
            <div style="font-size:12px;background:rgba(0,0,0,0.3);border-radius:6px;padding:6px 10px;color:#e2e8f0;line-height:1.5;"><strong style="color:${{c.color}};">So what?</strong> ${{c.sowhat}}</div>
          </div>
        </div>`).join("");
    }}

    ["outcomeFilter", "dataMode", "metricSelect", "ageRange"].forEach(id => {{
      document.getElementById(id).addEventListener("input", renderAll);
    }});

    const stage = document.getElementById("centerStage");
    const sections = document.querySelectorAll("section.section-card");
    const navBtns = document.querySelectorAll(".nav-btn");
    stage.addEventListener("scroll", () => {{
      let current = "sec-about";
      sections.forEach(sec => {{
        if (stage.scrollTop >= sec.offsetTop - 180) current = sec.id;
      }});
      navBtns.forEach(btn => {{
        btn.classList.toggle("active", btn.getAttribute("href") === "#" + current);
      }});
      document.getElementById("takeawayBox").textContent = TAKEAWAYS[current] || "";
    }});

    // ── AI Analysis (Groq Chat Completions API — BYOK) ───────────────────
    const groqHistory = [];

    function buildGroqContext() {{
      const filtered = getFilteredData();
      const d1 = filtered.filter(r => r.Outcome === 1);
      const d0 = filtered.filter(r => r.Outcome === 0);
      const mode = document.getElementById("dataMode").value;
      const maxAge = document.getElementById("ageRange").value;
      return `You are a helpful data analyst assistant embedded inside the P43 Pima Indians Diabetes Risk Storyboard dashboard.
Answer accurately using ONLY the exact dataset context below. If a user asks for a number not in the context, state clearly what is available. Keep answers clear, concise, and easy to understand.

ACTIVE DASHBOARD FILTER:
- Mode: ${{mode}}
- Max Age filter: ${{maxAge}}
- Filtered rows: ${{filtered.length}} (Diabetic: ${{d1.length}}, Non-Diabetic: ${{d0.length}})
- Filtered Avg Glucose: ${{avg(filtered, "Glucose").toFixed(2)}} mg/dL (Diabetic: ${{avg(d1, "Glucose").toFixed(2)}}, Non-Diabetic: ${{avg(d0, "Glucose").toFixed(2)}})
- Filtered Avg BMI: ${{avg(filtered, "BMI").toFixed(2)}} kg/m² (Diabetic: ${{avg(d1, "BMI").toFixed(2)}}, Non-Diabetic: ${{avg(d0, "BMI").toFixed(2)}})
- Filtered Avg Age: ${{avg(filtered, "Age").toFixed(2)}} yrs

FULL CLEANED DATASET SUMMARY (n=768):
- Impossible zeros cleaned (replaced with column medians): ${{JSON.stringify(ZERO_COUNTS)}}
- Total imputed cells: ${{CLEANING_SUMMARY.total_imputed}}
- Medians used: ${{JSON.stringify(CLEANING_SUMMARY.medians)}}
- Duplicates: ${{DF_INFO.duplicates}}, Pre-existing nulls: ${{DF_INFO.total_nulls}}
- Statistical tests: ${{JSON.stringify(STATS_DATA)}}
- Top correlation pairs: ${{JSON.stringify(TOP_PAIRS.slice(0, 6).map(p => ({{ pair: p.a + " vs " + p.b, pearson: p.pearson, spearman: p.spearman, strength: p.strength }})))}}
- BMI GroupBy summary: ${{JSON.stringify(BMI_GROUPBY)}}
- AgeBand diabetes rates: ${{JSON.stringify(AGEBAND_RATES)}}
- Logistic Regression (Pure NumPy, 80/20 split): Accuracy=${{LR_MODEL.accuracy}}%, ROC-AUC=${{LR_MODEL.roc_auc}}
- Limitations: Insulin (374 zeros) and SkinThickness (227 zeros) heavily imputed; all 768 patients are female Pima Indian adults aged 21–81. Educational demo only — not medical advice.`;
    }}

    function appendGroqMsg(role, text) {{
      const box = document.getElementById("groqChatBox");
      const div = document.createElement("div");
      div.className = "g-msg " + role;
      div.textContent = text;
      box.appendChild(div);
      box.scrollTop = box.scrollHeight;
    }}

    async function testGroqConnection() {{
      const apiKey = document.getElementById("groqApiKey").value.trim();
      const btn = document.getElementById("groqConnectBtn");
      const statusEl = document.getElementById("groqStatus");

      if (!apiKey) {{
        btn.className = "groq-connect-btn error";
        btn.textContent = "No Key";
        statusEl.textContent = "Please paste your Groq API key (gsk_...) first.";
        statusEl.style.color = "#fda4af";
        return;
      }}

      btn.disabled = true;
      btn.className = "groq-connect-btn";
      btn.textContent = "Checking...";
      statusEl.textContent = "Verifying key with Groq...";
      statusEl.style.color = "#94a3b8";

      try {{
        const res = await fetch("https://api.groq.com/openai/v1/models", {{
          method: "GET",
          headers: {{ "Authorization": "Bearer " + apiKey }}
        }});

        if (!res.ok) {{
          const errData = await res.json().catch(() => ({{}}));
          throw new Error(errData?.error?.message || `HTTP ${{res.status}}`);
        }}

        btn.className = "groq-connect-btn connected";
        btn.textContent = "● Connected";
        statusEl.textContent = "API key verified and connected! You can now ask questions below.";
        statusEl.style.color = "#34d399";
      }} catch (err) {{
        btn.className = "groq-connect-btn error";
        btn.textContent = "● Invalid Key";
        statusEl.textContent = "Connection failed: " + err.message;
        statusEl.style.color = "#fda4af";
      }} finally {{
        btn.disabled = false;
      }}
    }}

    document.getElementById("groqApiKey").addEventListener("input", () => {{
      const btn = document.getElementById("groqConnectBtn");
      const statusEl = document.getElementById("groqStatus");
      btn.className = "groq-connect-btn";
      btn.textContent = "Connect";
      statusEl.textContent = "Key updated — click Connect to verify it.";
      statusEl.style.color = "#94a3b8";
    }});

    function clearGroqChat() {{
      groqHistory.length = 0;
      document.getElementById("groqChatBox").innerHTML =
        `<div class="g-msg bot">Chat cleared. Ask any question about the Pima Indians Diabetes dataset and analysis.</div>`;
    }}

    function askGroqQuick(text) {{
      document.getElementById("groqPromptInput").value = text;
      sendGroqMessage();
    }}

    async function sendGroqMessage() {{
      const apiKey = document.getElementById("groqApiKey").value.trim();
      const model = document.getElementById("groqModel").value;
      const input = document.getElementById("groqPromptInput");
      const sendBtn = document.getElementById("groqSendBtn");
      const statusEl = document.getElementById("groqStatus");
      const question = input.value.trim();

      if (!apiKey) {{
        appendGroqMsg("err", "Please enter your Groq API key (gsk_...) in the box above first.");
        return;
      }}
      if (!question) return;

      input.value = "";
      appendGroqMsg("user", question);
      groqHistory.push({{ role: "user", content: question }});

      sendBtn.disabled = true;
      sendBtn.textContent = "Thinking...";
      statusEl.textContent = `Calling ${{model}}...`;

      try {{
        const res = await fetch("https://api.groq.com/openai/v1/chat/completions", {{
          method: "POST",
          headers: {{
            "Content-Type": "application/json",
            "Authorization": "Bearer " + apiKey
          }},
          body: JSON.stringify({{
            model: model,
            messages: [
              {{ role: "system", content: buildGroqContext() }},
              ...groqHistory.slice(-8)
            ],
            temperature: 0.3,
            max_completion_tokens: 700
          }})
        }});

        const data = await res.json();
        if (!res.ok) {{
          const msg = data?.error?.message || `HTTP ${{res.status}}`;
          throw new Error(msg);
        }}

        const reply = data?.choices?.[0]?.message?.content?.trim() || "No response received.";
        groqHistory.push({{ role: "assistant", content: reply }});
        appendGroqMsg("bot", reply);
        statusEl.textContent = `Answered using ${{model}} (key stays only in your browser).`;
      }} catch (err) {{
        appendGroqMsg("err", "Groq API error: " + err.message);
        statusEl.textContent = "Request failed. Check your API key, selected model, or internet connection.";
      }} finally {{
        sendBtn.disabled = false;
        sendBtn.textContent = "Send";
      }}
    }}

    document.getElementById("groqPromptInput").addEventListener("keydown", (e) => {{
      if (e.key === "Enter") sendGroqMessage();
    }});

    renderAll();
  </script>
</body>
</html>
"""

with open("dashboard.html", "w", encoding="utf-8") as f:
    f.write(html)

print("Created dashboard.html successfully! Open it in your browser.")