"""Train the 5-biomarker XGBoost model used by the web app and write its metadata.
Top-5 by gain importance (reports/revision_results.json): p-tau217, p-tau181, total tau, VILIP-1, GFAP.
Run: python scripts/train_top5_model.py  -> models/alzheimers_xgboost_model.json + models/biomarkers_metadata.json
(the original 35-marker files are kept in models/full35_backup/)"""
import os, json
import pandas as pd, xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOP5 = ["ptau217_pgml", "ptau181_pgml", "ttau_pgml", "vilip1_pgml", "gfap_pgml"]
df = pd.read_csv(os.path.join(ROOT, "data", "alzheimers_synthetic_10k.csv"), encoding="utf-8-sig")
X, y = df[TOP5], df["diagnosis_code"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
bp = json.load(open(os.path.join(ROOT, "reports", "revision_results.json")))["xgb_best_params"]
m = xgb.XGBClassifier(**bp, objective="multi:softprob", random_state=42, eval_metric="mlogloss").fit(Xtr, ytr)
p = m.predict(Xte); print("test acc", accuracy_score(yte, p), "macro F1", f1_score(yte, p, average="macro"))
m.fit(X, y)  # final model on all data, like the original export
m.save_model(os.path.join(ROOT, "models", "alzheimers_xgboost_model.json"))
old = json.load(open(os.path.join(ROOT, "models", "full35_backup", "biomarkers_metadata.json"), encoding="utf-8"))
meta = {"biomarkers": {k: old["biomarkers"][k] for k in TOP5},
        "presets": {c: {k: old["presets"][c][k] for k in TOP5} for c in old["presets"]}}
# reference distributions from the database (used by the UI "where does this patient sit" chart)
import numpy as np
ref = {}
for k in TOP5:
    ref[k] = {"all_quantiles": [round(float(v), 4) for v in np.percentile(df[k], np.arange(0, 101))]}
    for c in ["CN", "MCI", "AD"]:
        q = np.percentile(df.loc[df.diagnosis == c, k], [5, 25, 50, 75, 95])
        ref[k][c] = {"n": int((df.diagnosis == c).sum()), "p5": float(q[0]), "p25": float(q[1]), "median": float(q[2]),
                     "p75": float(q[3]), "p95": float(q[4]), "mean": float(df.loc[df.diagnosis == c, k].mean()),
                     "std": float(df.loc[df.diagnosis == c, k].std()),
                     "quantiles": [round(float(v), 4) for v in np.percentile(df.loc[df.diagnosis == c, k], np.arange(0, 101))]}
meta["reference"] = ref
json.dump(meta, open(os.path.join(ROOT, "models", "biomarkers_metadata.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("saved", TOP5)
