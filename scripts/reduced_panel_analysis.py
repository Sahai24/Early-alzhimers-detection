"""5-marker panel vs full 35-marker panel (5-fold stratified CV, macro-F1) on both synthetic datasets.
Outputs reports/reduced_panel.json and reports/figures/reduced_panel.png.  Run: python scripts/reduced_panel_analysis.py"""
import os, json, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOP5 = ["ptau217_pgml", "ptau181_pgml", "ttau_pgml", "vilip1_pgml", "gfap_pgml"]
excl = {"patient_id","age","sex","education_years","bmi","apoe4_alleles","family_history_ad","hypertension","diabetes",
        "smoking_history","physical_activity","mmse","moca","cdr","diagnosis","diagnosis_code"}
cv = StratifiedKFold(5, shuffle=True, random_state=42)
out = {}
for tag, fn, key in [("Dataset v1", "alzheimers_synthetic_10k.csv", "revision_results.json"),
                     ("Dataset v2", "alzheimers_synthetic_v2_10k.csv", "revision_results_v2.json")]:
    df = pd.read_csv(os.path.join(ROOT, "data", fn), encoding="utf-8-sig")
    F = [c for c in df.columns if c not in excl]; y = df.diagnosis_code
    R = json.load(open(os.path.join(ROOT, "reports", key)))
    bp = R.get("xgb_best_params") or R.get("xgb_params")
    mk = lambda: xgb.XGBClassifier(**bp, objective="multi:softprob", random_state=42, eval_metric="mlogloss", n_jobs=1)
    lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    out[tag] = {}
    for mname, m in [("XGBoost", mk), ("Logistic Regression", lr)]:
        for pname, cols in [("35 markers", F), ("Top-5 markers", TOP5)]:
            s = cross_val_score(m(), df[cols], y, cv=cv, scoring="f1_macro", n_jobs=-1)
            out[tag][f"{mname} | {pname}"] = [float(s.mean()), float(s.std())]
            print(tag, mname, pname, round(s.mean(), 4), round(s.std(), 4), flush=True)
json.dump(out, open(os.path.join(ROOT, "reports", "reduced_panel.json"), "w"), indent=2)
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
for ax, (tag, d) in zip(axes, out.items()):
    xs = np.arange(2); w = .36
    for i, p in enumerate(["35 markers", "Top-5 markers"]):
        v = [d[f"XGBoost | {p}"], d[f"Logistic Regression | {p}"]]
        ax.bar(xs + (i - .5) * w, [a[0] for a in v], w, yerr=[a[1] for a in v], capsize=3,
               label=p, color=["#1F3A5F", "#2a9d8f"][i])
        for x, a in zip(xs + (i - .5) * w, v): ax.text(x, a[0] + .006, f"{a[0]:.3f}", ha="center", fontsize=8)
    ax.set_xticks(xs); ax.set_xticklabels(["XGBoost", "Logistic Reg."]); ax.set_title(tag); ax.set_ylim(.8, 1.02); ax.grid(axis="y", alpha=.3)
axes[0].set_ylabel("5-fold CV macro-F1"); axes[0].legend(loc="lower left", fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(ROOT, "reports", "figures", "reduced_panel.png"), dpi=170)
