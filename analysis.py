"""
Diabetes Dataset - Full Data Analysis
Reads, cleans, computes statistics, and produces charts.
Outputs JSON results + base64-encoded chart images for the HTML report.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import json, base64, io, warnings
warnings.filterwarnings("ignore")

# ── Styling ────────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="muted")
BLUE   = "#3b82d4"
PURPLE = "#7c5cd8"
COLORS = [BLUE, PURPLE]

WORKDIR = r"c:\Users\Lenovo\OneDrive\Desktop\IBM-project"

# ── Helper: figure → base64 PNG ────────────────────────────────────────────
def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode()
    plt.close(fig)
    return encoded

results = {}   # will be serialised to JSON

# ══════════════════════════════════════════════════════════════════════════
# 1. LOAD
# ══════════════════════════════════════════════════════════════════════════
df = pd.read_csv(f"{WORKDIR}/diabetes.csv")
results["shape_raw"] = {"rows": int(df.shape[0]), "cols": int(df.shape[1])}

# ══════════════════════════════════════════════════════════════════════════
# 2. CLEAN  — replace biologically impossible zeros with NaN
# ══════════════════════════════════════════════════════════════════════════
zero_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
for col in zero_cols:
    df[col] = df[col].replace(0, np.nan)

missing_before = df.isnull().sum().to_dict()
missing_before = {k: int(v) for k, v in missing_before.items()}

# Impute with median (robust to outliers)
for col in zero_cols:
    df[col].fillna(df[col].median(), inplace=True)

missing_after = {k: int(v) for k, v in df.isnull().sum().items()}

results["missing_before"] = missing_before
results["missing_after"]  = missing_after
results["shape_clean"]    = {"rows": int(df.shape[0]), "cols": int(df.shape[1])}

# ══════════════════════════════════════════════════════════════════════════
# 3. DESCRIPTIVE STATISTICS
# ══════════════════════════════════════════════════════════════════════════
desc = df.describe().round(2)
results["descriptive"] = desc.to_dict()

# Outcome distribution
outcome_counts = df["Outcome"].value_counts().to_dict()
results["outcome_counts"] = {int(k): int(v) for k, v in outcome_counts.items()}
results["outcome_pct"] = {
    "No Diabetes": round(outcome_counts[0] / len(df) * 100, 1),
    "Diabetes":    round(outcome_counts[1] / len(df) * 100, 1),
}

# ══════════════════════════════════════════════════════════════════════════
# 4. GROUP STATISTICS  (Diabetic vs Non-Diabetic)
# ══════════════════════════════════════════════════════════════════════════
numeric_cols = ["Pregnancies","Glucose","BloodPressure","SkinThickness",
                "Insulin","BMI","DiabetesPedigreeFunction","Age"]

group_stats = df.groupby("Outcome")[numeric_cols].mean().round(2)
results["group_means"] = group_stats.to_dict()

# ══════════════════════════════════════════════════════════════════════════
# 5. CORRELATION
# ══════════════════════════════════════════════════════════════════════════
corr_matrix = df[numeric_cols + ["Outcome"]].corr().round(3)
results["corr_with_outcome"] = corr_matrix["Outcome"].drop("Outcome").to_dict()

# ══════════════════════════════════════════════════════════════════════════
# 6. STATISTICAL TESTS  (independent t-test per feature)
# ══════════════════════════════════════════════════════════════════════════
test_results = {}
for col in numeric_cols:
    g0 = df[df["Outcome"] == 0][col]
    g1 = df[df["Outcome"] == 1][col]
    t, p = stats.ttest_ind(g0, g1)
    test_results[col] = {"t_stat": round(float(t), 3), "p_value": round(float(p), 5)}
results["t_tests"] = test_results

# ══════════════════════════════════════════════════════════════════════════
# 7. CHARTS
# ══════════════════════════════════════════════════════════════════════════
charts = {}

# --- 7a. Outcome Distribution (Pie) ----------------------------------------
fig, ax = plt.subplots(figsize=(5, 4))
labels = ["No Diabetes (0)", "Diabetes (1)"]
sizes  = [outcome_counts[0], outcome_counts[1]]
wedges, texts, autotexts = ax.pie(
    sizes, labels=labels, autopct="%1.1f%%",
    colors=COLORS, startangle=140,
    wedgeprops=dict(edgecolor="white", linewidth=2)
)
for at in autotexts:
    at.set_fontsize(12)
ax.set_title("Outcome Distribution", fontsize=14, fontweight="bold")
charts["pie_outcome"] = fig_to_b64(fig)

# --- 7b. Feature Means by Outcome (Grouped Bar) ----------------------------
fig, ax = plt.subplots(figsize=(10, 5))
gdf = group_stats[numeric_cols].T.reset_index()
gdf.columns = ["Feature", "No Diabetes", "Diabetes"]
x = np.arange(len(gdf))
w = 0.35
b1 = ax.bar(x - w/2, gdf["No Diabetes"], w, label="No Diabetes", color=BLUE,  alpha=0.85)
b2 = ax.bar(x + w/2, gdf["Diabetes"],    w, label="Diabetes",    color=PURPLE, alpha=0.85)
ax.set_xticks(x)
ax.set_xticklabels(gdf["Feature"], rotation=30, ha="right", fontsize=10)
ax.set_title("Mean Feature Values: Diabetic vs Non-Diabetic", fontsize=13, fontweight="bold")
ax.set_ylabel("Mean Value")
ax.legend()
fig.tight_layout()
charts["bar_group_means"] = fig_to_b64(fig)

# --- 7c. Correlation Heatmap -----------------------------------------------
fig, ax = plt.subplots(figsize=(9, 7))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".2f", ax=ax,
            cmap="coolwarm", center=0, linewidths=0.5,
            annot_kws={"size": 9})
ax.set_title("Feature Correlation Heatmap", fontsize=13, fontweight="bold")
fig.tight_layout()
charts["heatmap"] = fig_to_b64(fig)

# --- 7d. Glucose Distribution by Outcome (KDE) -----------------------------
fig, ax = plt.subplots(figsize=(8, 4))
for val, color, label in [(0, BLUE, "No Diabetes"), (1, PURPLE, "Diabetes")]:
    subset = df[df["Outcome"] == val]["Glucose"]
    subset.plot.kde(ax=ax, color=color, label=label, linewidth=2.5)
    ax.axvline(subset.mean(), color=color, linestyle="--", linewidth=1.2, alpha=0.7)
ax.set_title("Glucose Level Distribution by Outcome", fontsize=13, fontweight="bold")
ax.set_xlabel("Glucose")
ax.legend()
fig.tight_layout()
charts["kde_glucose"] = fig_to_b64(fig)

# --- 7e. BMI Distribution by Outcome (KDE) ---------------------------------
fig, ax = plt.subplots(figsize=(8, 4))
for val, color, label in [(0, BLUE, "No Diabetes"), (1, PURPLE, "Diabetes")]:
    subset = df[df["Outcome"] == val]["BMI"]
    subset.plot.kde(ax=ax, color=color, label=label, linewidth=2.5)
    ax.axvline(subset.mean(), color=color, linestyle="--", linewidth=1.2, alpha=0.7)
ax.set_title("BMI Distribution by Outcome", fontsize=13, fontweight="bold")
ax.set_xlabel("BMI")
ax.legend()
fig.tight_layout()
charts["kde_bmi"] = fig_to_b64(fig)

# --- 7f. Age Distribution (Histogram) --------------------------------------
fig, ax = plt.subplots(figsize=(8, 4))
for val, color, label in [(0, BLUE, "No Diabetes"), (1, PURPLE, "Diabetes")]:
    ax.hist(df[df["Outcome"] == val]["Age"], bins=20, alpha=0.6,
            color=color, label=label, edgecolor="white")
ax.set_title("Age Distribution by Outcome", fontsize=13, fontweight="bold")
ax.set_xlabel("Age")
ax.set_ylabel("Count")
ax.legend()
fig.tight_layout()
charts["hist_age"] = fig_to_b64(fig)

# --- 7g. Scatter: Glucose vs BMI -------------------------------------------
fig, ax = plt.subplots(figsize=(7, 5))
for val, color, label in [(0, BLUE, "No Diabetes"), (1, PURPLE, "Diabetes")]:
    sub = df[df["Outcome"] == val]
    ax.scatter(sub["Glucose"], sub["BMI"], c=color, label=label, alpha=0.5, s=25, edgecolors="none")
ax.set_xlabel("Glucose")
ax.set_ylabel("BMI")
ax.set_title("Glucose vs BMI", fontsize=13, fontweight="bold")
ax.legend()
fig.tight_layout()
charts["scatter_glucose_bmi"] = fig_to_b64(fig)

# --- 7h. Correlation with Outcome (Bar) ------------------------------------
fig, ax = plt.subplots(figsize=(8, 4))
corr_vals = pd.Series(results["corr_with_outcome"]).sort_values()
bar_colors = [PURPLE if v >= 0 else "#e57373" for v in corr_vals]
corr_vals.plot.bar(ax=ax, color=bar_colors, edgecolor="white")
ax.axhline(0, color="grey", linewidth=0.8)
ax.set_title("Feature Correlation with Outcome (Diabetes)", fontsize=13, fontweight="bold")
ax.set_ylabel("Pearson r")
ax.set_xticklabels(corr_vals.index, rotation=30, ha="right")
fig.tight_layout()
charts["bar_corr"] = fig_to_b64(fig)

results["charts"] = charts

# ══════════════════════════════════════════════════════════════════════════
# 8. SAVE RESULTS JSON
# ══════════════════════════════════════════════════════════════════════════
with open(f"{WORKDIR}/analysis_results.json", "w") as f:
    json.dump(results, f)

print("Analysis complete - results saved to analysis_results.json")
print(f"   Rows: {results['shape_raw']['rows']}  |  Columns: {results['shape_raw']['cols']}")
print(f"   Diabetic: {results['outcome_counts'][1]}  |  Non-diabetic: {results['outcome_counts'][0]}")
print(f"   Missing values replaced: Glucose={missing_before['Glucose']}, "
      f"BMI={missing_before['BMI']}, BP={missing_before['BloodPressure']}, "
      f"Insulin={missing_before['Insulin']}, Skin={missing_before['SkinThickness']}")
