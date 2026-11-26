"""Evaluation of the v2 synthetic dataset: baselines, tuned XGBoost, hybrid models, CV, separation sweep, importance."""
import os, json, warnings, numpy as np, pandas as pd
import xgboost as xgb, lightgbm as lgb, shap
from sklearn.base import clone
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier, VotingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix, precision_recall_fscore_support
from generate_synthetic_v2 import generate
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
REPORTS = os.path.join(ROOT, "reports")
warnings.filterwarnings("ignore")
SEED = 42
df = pd.read_csv(os.path.join(DATA, "alzheimers_synthetic_v2_10k.csv"))
excl = {"patient_id","age","sex","education_years","bmi","apoe4_alleles","family_history_ad","hypertension","diabetes",
        "smoking_history","physical_activity","mmse","moca","cdr","diagnosis","diagnosis_code"}
F = [c for c in df.columns if c not in excl]
X, y = df[F], df.diagnosis_code
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=SEED, stratify=y)
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
R = {"n": len(df), "features": F, "class_counts": df.diagnosis.value_counts().to_dict()}

gs = GridSearchCV(xgb.XGBClassifier(objective="multi:softprob", random_state=SEED, eval_metric="mlogloss"),
    {"max_depth":[2,3,4],"learning_rate":[0.03,0.05,0.1],"n_estimators":[200,400],"subsample":[0.8,1.0],
     "colsample_bytree":[0.5,0.8],"reg_lambda":[1,5]}, scoring="f1_macro", cv=cv, n_jobs=-1).fit(Xtr, ytr)
bp = gs.best_params_; R["xgb_params"] = bp; R["xgb_grid_cv_macro_f1"] = gs.best_score_
mk = lambda: xgb.XGBClassifier(**bp, objective="multi:softprob", random_state=SEED, eval_metric="mlogloss", n_jobs=1)
lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0))
svm = lambda: make_pipeline(StandardScaler(), SVC(probability=True, random_state=SEED))
mlp = lambda: make_pipeline(StandardScaler(), MLPClassifier((64, 32), alpha=1e-2, max_iter=600, early_stopping=True, random_state=SEED))
lgbm = lambda: lgb.LGBMClassifier(random_state=SEED, verbose=-1, n_jobs=1, n_estimators=300, learning_rate=0.05, num_leaves=15)
models = {
 "Logistic Regression": lr(), "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=SEED),
 "Random Forest": RandomForestClassifier(300, random_state=SEED, n_jobs=1),
 "SVM (RBF)": svm(), "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
 "LightGBM": lgbm(), "XGBoost (tuned)": mk(),
 "Hybrid: Soft Voting (XGB+LR+SVM)": VotingClassifier([("x", mk()), ("l", lr()), ("s", svm())], voting="soft"),
 "Hybrid: Stacking (XGB+LGBM+RF+SVM+MLP -> LR)": StackingClassifier(
     [("x", mk()), ("g", lgbm()), ("r", RandomForestClassifier(200, random_state=SEED, n_jobs=1)), ("s", svm()), ("m", mlp())],
     final_estimator=LogisticRegression(max_iter=2000), cv=5, stack_method="predict_proba", n_jobs=-1),
}
def ev(m, a, ya, b, yb):
    m.fit(a, ya); p, pr = m.predict(b), m.predict_proba(b)
    pc, rc, f1, _ = precision_recall_fscore_support(yb, p, labels=[0,1,2], zero_division=0)
    return dict(accuracy=accuracy_score(yb,p), macro_f1=f1_score(yb,p,average="macro"), weighted_f1=f1_score(yb,p,average="weighted"),
        roc_auc_ovr=roc_auc_score(yb,pr,multi_class="ovr"), precision=pc.tolist(), recall=rc.tolist(), f1=f1.tolist(),
        roc_auc_per_class=[roc_auc_score((yb==k).astype(int),pr[:,k]) for k in range(3)],
        cm=confusion_matrix(yb,p,labels=[0,1,2]).tolist())
R["test"] = {}
for n, m in models.items():
    R["test"][n] = ev(m, Xtr, ytr, Xte, yte); print(n, round(R["test"][n]["accuracy"],4), round(R["test"][n]["macro_f1"],4), flush=True)
sc = {"accuracy":"accuracy","macro_f1":"f1_macro","weighted_f1":"f1_weighted","roc_auc_ovr":"roc_auc_ovr"}
R["cv"] = {}
for n, m in models.items():
    s = cross_validate(clone(m), X, y, cv=cv, scoring=sc, n_jobs=1 if "Stacking" in n else -1)
    R["cv"][n] = {k: [float(s[f"test_{k}"].mean()), float(s[f"test_{k}"].std())] for k in sc}; print("CV", n, R["cv"][n]["macro_f1"], flush=True)

# separation sweep (shows accuracy is a property of the generator settings)
R["sweep"] = []
for sd_s, K in [(1.0,0.55),(1.0,1.0),(0.7,1.0),(0.5,0.8),(0.5,1.0),(0.35,1.0)]:
    d2 = generate(effect_scale=K, sev_sd_scale=sd_s); a,b,ya,yb = train_test_split(d2[F], d2.diagnosis_code, test_size=.2, random_state=SEED, stratify=d2.diagnosis_code)
    row = {"severity_sd_scale": sd_s, "effect_scale": K}
    for n in ["Logistic Regression", "XGBoost (tuned)", "Hybrid: Stacking (XGB+LGBM+RF+SVM+MLP -> LR)"]:
        row[n] = f1_score(yb, clone(models[n]).fit(a, ya).predict(b), average="macro")
    R["sweep"].append(row); print("sweep", row, flush=True)

# importance
xm = models["XGBoost (tuned)"]
g = xm.get_booster().get_score(importance_type="total_gain"); t = sum(g.values())
R["importance_gain"] = {k: v/t*100 for k, v in sorted(g.items(), key=lambda z: -z[1])}
pi = permutation_importance(xm, Xte, yte, scoring="f1_macro", n_repeats=10, random_state=SEED, n_jobs=-1)
R["importance_perm"] = {F[i]: [float(pi.importances_mean[i]), float(pi.importances_std[i])] for i in np.argsort(-pi.importances_mean)[:10]}
smp = Xte.sample(1000, random_state=SEED); sv = shap.TreeExplainer(xm).shap_values(smp)
sv = np.stack(sv, -1) if isinstance(sv, list) else sv
R["shap_mean_abs"] = {c: {F[i]: float(v) for i, v in sorted(enumerate(np.abs(sv[:,:,k]).mean(0)), key=lambda z: -z[1])[:8]} for k, c in enumerate(["CN","MCI","AD"])}
# realised stats for documentation
R["class_stats5"] = {f: {c: [float(df[df.diagnosis==c][f].mean()), float(df[df.diagnosis==c][f].std())] for c in ["CN","MCI","AD"]}
                     for f in ["ptau217_pgml","ptau181_pgml","ttau_pgml","vilip1_pgml","gfap_pgml"]}
R["cov5"] = {c: df[df.diagnosis==c][["ptau217_pgml","ptau181_pgml","ttau_pgml","vilip1_pgml","gfap_pgml"]].cov().round(4).values.tolist() for c in ["CN","MCI","AD"]}
R["corr5"] = {c: df[df.diagnosis==c][["ptau217_pgml","ptau181_pgml","ttau_pgml","vilip1_pgml","gfap_pgml"]].corr().round(3).values.tolist() for c in ["CN","MCI","AD"]}
json.dump(R, open(os.path.join(REPORTS, "revision_results_v2.json"),"w"), indent=1, default=float); print("done")
