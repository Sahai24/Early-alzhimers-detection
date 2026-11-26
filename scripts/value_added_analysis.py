"""Value added by the hybrid models over tuned XGBoost (v2 synthetic data).

Repeated stratified 5x3 CV gives paired per-fold macro-F1 scores. For each model we report the mean
difference to tuned XGBoost with a paired-bootstrap 95% CI and a corrected resampled t-test
(Nadeau-Bengio), so "value added" is only claimed when the interval excludes zero.
Outputs: reports/value_added.json, reports/figures/value_added.png
Run: python scripts/value_added_analysis.py
"""
import os, json, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import xgboost as xgb, lightgbm as lgb
from scipy import stats
from sklearn.base import clone
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED, N_SPLITS, N_REPEATS = 42, 5, 3
BASE = "XGBoost (tuned)"

df = pd.read_csv(os.path.join(ROOT, "data", "alzheimers_synthetic_v2_10k.csv"))
excl = {"patient_id", "age", "sex", "education_years", "bmi", "apoe4_alleles", "family_history_ad", "hypertension",
        "diabetes", "smoking_history", "physical_activity", "mmse", "moca", "cdr", "diagnosis", "diagnosis_code"}
F = [c for c in df.columns if c not in excl]
X, y = df[F], df["diagnosis_code"]
bp = json.load(open(os.path.join(ROOT, "reports", "revision_results_v2.json")))["xgb_params"]

mk = lambda: xgb.XGBClassifier(**bp, objective="multi:softprob", random_state=SEED, eval_metric="mlogloss", n_jobs=1)
lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
svm = lambda: make_pipeline(StandardScaler(), SVC(probability=True, random_state=SEED))
mlp = lambda: make_pipeline(StandardScaler(), MLPClassifier((64, 32), alpha=1e-2, max_iter=600, early_stopping=True, random_state=SEED))
lgbm = lambda: lgb.LGBMClassifier(random_state=SEED, verbose=-1, n_jobs=1, n_estimators=300, learning_rate=0.05, num_leaves=15)
models = {
    BASE: mk(),
    "Logistic Regression": lr(),
    "SVM (RBF)": svm(),
    "Soft Voting (XGB+LR+SVM)": VotingClassifier([("x", mk()), ("l", lr()), ("s", svm())], voting="soft"),
    "Stacking (XGB+LGBM+RF+SVM+MLP)": StackingClassifier(
        [("x", mk()), ("g", lgbm()), ("r", RandomForestClassifier(200, random_state=SEED, n_jobs=1)), ("s", svm()), ("m", mlp())],
        final_estimator=LogisticRegression(max_iter=2000), cv=5, stack_method="predict_proba", n_jobs=1),
}

cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
scores = {}
for n, m in models.items():
    s = cross_validate(clone(m), X, y, cv=cv, scoring="f1_macro", n_jobs=-1)["test_score"]
    scores[n] = s; print(f"{n:34s} macro-F1 {s.mean():.4f} +/- {s.std():.4f}", flush=True)

rng = np.random.default_rng(SEED)
k = N_SPLITS * N_REPEATS
out = {"cv": f"{N_SPLITS}-fold x {N_REPEATS} repeats", "metric": "macro_f1", "baseline": BASE,
       "baseline_mean": float(scores[BASE].mean()), "models": {}}
for n, s in scores.items():
    if n == BASE:
        continue
    d = s - scores[BASE]
    boot = rng.choice(d, (10000, k)).mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    # Nadeau-Bengio corrected variance: test/train size ratio = 1/(N_SPLITS-1)
    t = d.mean() / np.sqrt((1 / k + 1 / (N_SPLITS - 1)) * d.var(ddof=1)) if d.var(ddof=1) > 0 else 0.0
    p = float(2 * stats.t.sf(abs(t), k - 1))
    out["models"][n] = {"mean_f1": float(s.mean()), "delta": float(d.mean()), "ci95": [float(lo), float(hi)],
                        "p_corrected": p, "wins": int((d > 0).sum()), "folds": k, "significant": bool(p < 0.05)}
    print(f"{n:34s} delta {d.mean():+.4f}  CI [{lo:+.4f}, {hi:+.4f}]  p={p:.3f}  wins {int((d>0).sum())}/{k}")
json.dump(out, open(os.path.join(ROOT, "reports", "value_added.json"), "w"), indent=2)

# ---- figure: paired delta vs tuned XGBoost with 95% CI ----
names = list(out["models"])
order = sorted(names, key=lambda n: out["models"][n]["delta"])
fig, ax = plt.subplots(figsize=(9, 4.2))
for i, n in enumerate(order):
    r = out["models"][n]
    col = ("#2a7f62" if r["delta"] > 0 else "#c0392b") if r["significant"] else "#7f8c8d"
    ax.errorbar(r["delta"], i, xerr=[[r["delta"] - r["ci95"][0]], [r["ci95"][1] - r["delta"]]], fmt="o", color=col,
                capsize=4, lw=2, ms=7)
    ax.text(r["ci95"][1] + 0.0003, i, f"{r['delta']:+.4f}  (wins {r['wins']}/{r['folds']}, p={r['p_corrected']:.2f})", va="center", fontsize=8.5)
ax.axvline(0, color="black", lw=1, ls="--")
ax.set_yticks(range(len(order))); ax.set_yticklabels(order)
ax.set_xlabel(f"Macro-F1 difference vs {BASE}\npaired, {out['cv']}; bars = 95% bootstrap CI (optimistic)", fontsize=9)
ax.set_title("Value added over tuned XGBoost\n(green/red = significant at corrected p<0.05, grey = not distinguishable from 0)", fontsize=10)
ax.set_xlim(min(out["models"][n]["ci95"][0] for n in names) - 0.002, max(out["models"][n]["ci95"][1] for n in names) + 0.0045)
ax.grid(axis="x", alpha=.3)
plt.tight_layout()
os.makedirs(os.path.join(ROOT, "reports", "figures"), exist_ok=True)
plt.savefig(os.path.join(ROOT, "reports", "figures", "value_added.png"), dpi=150)
print("saved reports/figures/value_added.png")
