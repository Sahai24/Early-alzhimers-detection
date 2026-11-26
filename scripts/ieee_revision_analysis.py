"""Reproducible analysis for the IEEE revision: extra baselines, CV, error analysis,
noise-robustness, feature importance (gain / permutation / SHAP) and synthetic-data statistics.
Run:  .venv\\Scripts\\python.exe ieee_revision_analysis.py   ->  revision_results.json + figures/
"""
import json, os, warnings
import numpy as np, pandas as pd
import xgboost as xgb, lightgbm as lgb, shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score, confusion_matrix,
                             precision_recall_fscore_support)

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
REPORTS = os.path.join(ROOT, "reports")
SEED = 42
os.makedirs(os.path.join(REPORTS, "figures"), exist_ok=True)
CLASSES = ["CN", "MCI", "AD"]

df = pd.read_csv(os.path.join(DATA, "alzheimers_synthetic_10k.csv"), encoding="utf-8-sig")
excluded = {"age", "sex", "education_years", "bmi", "apoe4_alleles", "family_history_ad", "hypertension",
            "diabetes", "smoking_history", "physical_activity", "mmse", "moca", "cdr",
            "diagnosis", "diagnosis_code", "patient_id"}
FEATS = [c for c in df.columns if c not in excluded]
X, y = df[FEATS], df["diagnosis_code"]
R = {"n": len(df), "n_features": len(FEATS), "features": FEATS,
     "class_counts": df["diagnosis"].value_counts().reindex(CLASSES).to_dict()}

# ---------- 1. synthetic data statistics (per class mean, SD) ----------
stats = df.groupby("diagnosis")[FEATS].agg(["mean", "std"]).reindex(CLASSES)
R["class_stats"] = {f: {c: [float(stats.loc[c, (f, "mean")]), float(stats.loc[c, (f, "std")])]
                        for c in CLASSES} for f in FEATS}
# Cohen's d (CN vs MCI, MCI vs AD) : how separable is each feature by construction
def cohen_d(a, b):
    sp = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2); return float((b.mean() - a.mean()) / sp)
R["cohens_d"] = {f: {"CN_vs_MCI": cohen_d(df[df.diagnosis == "CN"][f], df[df.diagnosis == "MCI"][f]),
                     "MCI_vs_AD": cohen_d(df[df.diagnosis == "MCI"][f], df[df.diagnosis == "AD"][f])}
                 for f in FEATS}
corr = df[FEATS].corr().abs().to_numpy().copy(); np.fill_diagonal(corr, 0)
R["max_abs_feature_corr"] = float(corr.max())
R["missing_values"] = int(X.isna().sum().sum())

# ---------- 2. split ----------
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

# ---------- 3. tuned XGBoost (same grid as the notebook) ----------
grid = {"max_depth": [3, 4, 5], "learning_rate": [0.05, 0.1, 0.2], "n_estimators": [100, 200],
        "subsample": [0.8, 1.0], "colsample_bytree": [0.8, 1.0]}
gs = GridSearchCV(xgb.XGBClassifier(objective="multi:softprob", random_state=SEED, eval_metric="mlogloss"),
                  grid, scoring="f1_macro", cv=cv, n_jobs=-1)
gs.fit(X_tr, y_tr)
best_xgb = gs.best_estimator_
R["xgb_best_params"] = gs.best_params_
R["xgb_grid_cv_macro_f1"] = float(gs.best_score_)

models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=SEED)),
    "Decision Tree": DecisionTreeClassifier(random_state=SEED),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1),
    "SVM (RBF)": make_pipeline(StandardScaler(), SVC(probability=True, random_state=SEED)),
    "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
    "LightGBM": lgb.LGBMClassifier(random_state=SEED, verbose=-1, n_jobs=-1),
    "XGBoost (tuned)": xgb.XGBClassifier(**gs.best_params_, objective="multi:softprob",
                                         random_state=SEED, eval_metric="mlogloss"),
}

def evaluate(model, Xa, ya, Xb, yb):
    model.fit(Xa, ya)
    p, pr = model.predict(Xb), model.predict_proba(Xb)
    prec, rec, f1, _ = precision_recall_fscore_support(yb, p, labels=[0, 1, 2], zero_division=0)
    return dict(accuracy=accuracy_score(yb, p), macro_f1=f1_score(yb, p, average="macro"),
                weighted_f1=f1_score(yb, p, average="weighted"),
                roc_auc_ovr=roc_auc_score(yb, pr, multi_class="ovr", average="macro"),
                roc_auc_per_class=[float(roc_auc_score((yb == k).astype(int), pr[:, k])) for k in range(3)],
                precision=prec.tolist(), recall=rec.tolist(), f1=f1.tolist(),
                cm=confusion_matrix(yb, p, labels=[0, 1, 2]).tolist()), p, pr

R["test"], fitted = {}, {}
for name, m in models.items():
    res, p, pr = evaluate(m, X_tr, y_tr, X_te, y_te)
    R["test"][name] = res; fitted[name] = m
    print(name, round(res["accuracy"], 4), round(res["macro_f1"], 4))

# ---------- 4. 5-fold CV on the FULL dataset (scaling inside folds via pipeline) ----------
scoring = {"accuracy": "accuracy", "macro_f1": "f1_macro", "weighted_f1": "f1_weighted",
           "roc_auc_ovr": "roc_auc_ovr", "mci_recall": __import__("sklearn.metrics", fromlist=["make_scorer"]).make_scorer(
               lambda yt, yp: (precision_recall_fscore_support(yt, yp, labels=[1], zero_division=0)[1][0]))}
R["cv"] = {}
for name, m in models.items():
    from sklearn.base import clone
    s = cross_validate(clone(m), X, y, cv=cv, scoring=scoring, n_jobs=1)
    R["cv"][name] = {k: [float(s[f"test_{k}"].mean()), float(s[f"test_{k}"].std())] for k in scoring}
    print("CV", name, R["cv"][name]["macro_f1"])

# ---------- 5. noise-robustness: does XGBoost learn more than a linear model? ----------
# Gaussian noise (sd = k * feature sd) added to train AND test features -> progressively overlapping classes.
rng = np.random.default_rng(SEED)
sd = X.std().values
R["noise"] = {}
for k in [0.0, 0.5, 1.0, 2.0, 3.0, 5.0]:
    Xn = X + rng.normal(0, 1, X.shape) * sd * k
    a, b, ya, yb = train_test_split(Xn, y, test_size=0.2, random_state=SEED, stratify=y)
    row = {}
    for name in ["Logistic Regression", "Random Forest", "XGBoost (tuned)"]:
        from sklearn.base import clone
        r, _, _ = evaluate(clone(models[name]), a, ya, b, yb)
        row[name] = {"accuracy": r["accuracy"], "macro_f1": r["macro_f1"], "mci_recall": r["recall"][1]}
    R["noise"][str(k)] = row
    print("noise", k, {n: round(v["macro_f1"], 3) for n, v in row.items()})

# ---------- 6. feature importance: gain / permutation / SHAP ----------
booster = best_xgb = fitted["XGBoost (tuned)"]
gain = booster.get_booster().get_score(importance_type="total_gain")
tot = sum(gain.values())
R["importance_gain"] = {k: v / tot * 100 for k, v in sorted(gain.items(), key=lambda t: -t[1])}  # % of total gain
avg_gain = booster.get_booster().get_score(importance_type="gain")
pi = permutation_importance(booster, X_te, y_te, scoring="f1_macro", n_repeats=10, random_state=SEED, n_jobs=-1)
R["importance_perm"] = {FEATS[i]: [float(pi.importances_mean[i]), float(pi.importances_std[i])]
                        for i in np.argsort(-pi.importances_mean)[:15]}

sample = X_te.sample(1000, random_state=SEED)
sv = shap.TreeExplainer(booster).shap_values(sample)
sv = np.stack(sv, axis=-1) if isinstance(sv, list) else sv           # (n, features, classes)
R["shap_mean_abs"] = {}
for k, c in enumerate(CLASSES):
    m = np.abs(sv[:, :, k]).mean(0)
    R["shap_mean_abs"][c] = {FEATS[i]: float(m[i]) for i in np.argsort(-m)[:10]}
# direction of effect for the MCI class: correlation between feature value and its SHAP value
R["shap_direction_mci"] = {}
for f in list(R["shap_mean_abs"]["MCI"])[:10]:
    j = FEATS.index(f)
    R["shap_direction_mci"][f] = float(np.corrcoef(sample[f].values, sv[:, j, 1])[0, 1])
for k, c in enumerate(CLASSES):
    plt.figure(); shap.summary_plot(sv[:, :, k], sample, max_display=10, show=False)
    plt.title(f"SHAP summary - class {c}"); plt.tight_layout()
    plt.savefig(os.path.join(REPORTS, f"figures/shap_{c}.png"), dpi=150); plt.close()

# ---------- 7. figures ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, name in zip(axes, ["Logistic Regression", "Random Forest", "XGBoost (tuned)"]):
    sns.heatmap(np.array(R["test"][name]["cm"]), annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES, ax=ax, cbar=False)
    ax.set_title(name); ax.set_xlabel("Predicted"); ax.set_ylabel("True")
plt.tight_layout(); plt.savefig(os.path.join(REPORTS, "figures/confusion_matrices.png"), dpi=150); plt.close()

plt.figure(figsize=(6.5, 4))
ks = list(R["noise"])
for n in ["Logistic Regression", "Random Forest", "XGBoost (tuned)"]:
    plt.plot([float(k) for k in ks], [R["noise"][k][n]["macro_f1"] for k in ks], marker="o", label=n)
plt.xlabel("Added noise (multiple of feature SD)"); plt.ylabel("Test macro F1"); plt.legend(); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig(os.path.join(REPORTS, "figures/noise_robustness.png"), dpi=150); plt.close()

json.dump(R, open(os.path.join(REPORTS, "revision_results.json"), "w"), indent=2, default=float)
print("done")
