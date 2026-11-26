"""
Synthetic early-Alzheimer's blood-biomarker cohort, version 2 (fully documented generator).

Library : NumPy (numpy.random.Generator, PCG64) + pandas. No other generator library is used.
Design  : latent-severity model, loosely following the "hypothetical dynamic biomarker" idea
          (Jack et al., Lancet Neurol 2010)  [CITE: verify before submission].

  1. Diagnosis (CN / MCI / AD) is drawn first with fixed prior probabilities.
  2. Each patient gets a latent disease severity s in [0, 1], drawn from a class-specific
     clipped normal distribution. The class distributions OVERLAP, so some MCI patients look
     CN-like and some look AD-like.
  3. Each biomarker i responds to severity through a sigmoid g_i(s). Early markers (amyloid,
     p-tau) turn on at low severity, later markers (NfL, GFAP) at higher severity.
     Mean shift (in CN-SD units) = EFFECT_SCALE * d_i * g_i(s),  d_i = AD-vs-CN effect size.
  4. Correlated biological noise eps ~ N(0, Sigma) (block-structured correlation matrix, below)
     is added in SD units. Age and APOE e4 add small marker-specific shifts.
  5. Values are mapped to the marker scale (normal or log-normal) and clipped to physiological limits.
  6. Abeta42/Abeta40 ratio is computed from the two amyloid values.

EFFECT_SCALE controls class separation and therefore the achievable accuracy. All parameters are
below, and generate() also writes them to synthetic_v2_parameters.json.
"""
import json, os
import numpy as np
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
REPORTS = os.path.join(ROOT, "reports")

SEED = 2026
N = 10_000
PRIORS = {"CN": 0.46, "MCI": 0.30, "AD": 0.24}
EFFECT_SCALE = 1.0           # global separation knob (1.0 = very strong separation)
SEV_SD_SCALE = 0.5           # multiplies the class SDs of latent severity (smaller = less class overlap)

# latent severity per class: (mean, sd), clipped to [0, 1]
SEVERITY = {"CN": (0.15, 0.13), "MCI": (0.50, 0.15), "AD": (0.85, 0.13)}

# name: (type, CN mean [ln: median], CN sd [ln: sd of log], d_AD in CN-SD units, min, max, midpoint m_i of sigmoid)
P = {
    "ab42_pgml": ("n", 847.4, 121.1, -3.0, 200, 1300, 0.30),
    "ab40_pgml": ("n", 9494.1, 894.8, 0.8, 6453.8, 13490.8, 0.40),
    "ptau181_pgml": ("ln", 1.731, 0.301, 3.75, 0.5, 9.41, 0.30),
    "ptau217_pgml": ("ln", 0.189, 0.340, 3.72, 0.05, 1.35, 0.30),
    "ttau_pgml": ("ln", 205.2, 0.225, 3.08, 80, 744.5, 0.45),
    "nfl_pgml": ("ln", 14.09, 0.380, 2.46, 4, 82.1, 0.60),
    "gfap_pgml": ("ln", 114.2, 0.323, 2.56, 40, 534.9, 0.55),
    "snap25_pgml": ("ln", 38.73, 0.273, 2.58, 15, 138.0, 0.50),
    "syt1_ngml": ("n", 320.0, 53.9, -1.82, 80, 523.5, 0.50),
    "vilip1_pgml": ("ln", 53.52, 0.232, 3.02, 20, 175.6, 0.50),
    "ykl40_ngml": ("n", 179.5, 54.1, 2.41, 60, 556.9, 0.55),
    "trem2_pgml": ("ln", 3.705, 0.257, 2.39, 1.5, 12.06, 0.60),
    "il6_pgml": ("ln", 2.044, 0.418, 2.08, 0.5, 11.32, 0.60),
    "tnfa_pgml": ("ln", 3.338, 0.322, 2.22, 1.0, 14.3, 0.60),
    "crp_mgL": ("ln", 2.539, 0.811, 0.0, 0.5, 20, 0.50),
    "clusterin_ugml": ("n", 298.7, 53.75, 2.45, 150, 690.9, 0.55),
    "complement_c3_mgdl": ("n", 111.8, 22.0, 0.0, 60, 180, 0.50),
    "fibrinogen_mgdl": ("n", 310.6, 65.5, 0.0, 150, 552.3, 0.50),
    "albumin_gdl": ("n", 4.30, 0.296, -1.33, 2.8, 5.2, 0.60),
    "homocysteine_umol": ("n", 9.995, 2.939, 2.03, 4, 31.7, 0.50),
    "folate_nmol": ("n", 18.14, 6.979, 0.0, 3, 49.7, 0.50),
    "vitb12_pmol": ("n", 329.1, 108.6, 0.0, 100, 722, 0.50),
    "vitd_nmol": ("n", 68.06, 22.0, -0.8, 10, 130, 0.50),
    "glucose_mgdl": ("n", 95.32, 17.58, 0.0, 60, 158.5, 0.50),
    "hba1c_pct": ("n", 5.576, 0.783, 0.0, 4.0, 8.5, 0.50),
    "total_chol_mgdl": ("n", 195.6, 37.37, 0.0, 100, 320, 0.50),
    "ldl_mgdl": ("n", 118.7, 33.18, 0.0, 50, 241.9, 0.50),
    "hdl_mgdl": ("n", 55.02, 14.84, 0.0, 25, 110, 0.50),
    "triglycerides_mgdl": ("ln", 137.1, 0.611, 0.0, 50, 600, 0.50),
    "insulin_uUml": ("ln", 11.44, 0.723, 0.0, 3, 80, 0.50),
    "cortisol_nmol": ("n", 376.1, 117.8, 0.0, 100, 750, 0.50),
    "bdnf_ngml": ("n", 28.01, 6.005, -2.0, 5, 48.4, 0.55),
    "igf1_ngml": ("n", 166.4, 54.37, 0.0, 50, 373.9, 0.50),
    "pdgf_pgml": ("n", 5517.5, 1195.7, 0.0, 2000, 10000, 0.50),
}
MARKERS = list(P)

# Correlation of the biological noise: (marker group, within-group rho). Groups are independent of each other.
# A marker listed with a minus sign enters its group with reversed sign (negative correlation).
GROUPS = [
    (["ab42_pgml", "ab40_pgml"], 0.60),
    (["ptau181_pgml", "ptau217_pgml", "ttau_pgml"], 0.75),
    (["nfl_pgml", "gfap_pgml", "snap25_pgml", "syt1_ngml", "vilip1_pgml"], 0.40),
    (["ykl40_ngml", "trem2_pgml", "il6_pgml", "tnfa_pgml", "crp_mgL", "clusterin_ugml",
      "complement_c3_mgdl", "fibrinogen_mgdl"], 0.35),
    (["total_chol_mgdl", "ldl_mgdl", "-hdl_mgdl", "triglycerides_mgdl"], 0.50),
    (["glucose_mgdl", "hba1c_pct", "insulin_uUml"], 0.50),
]
# within-class shifts (CN-SD units): per APOE e4 allele, and per year of age above 70
APOE_SHIFT = {"ab42_pgml": -0.25, "ptau217_pgml": 0.15, "ptau181_pgml": 0.10}
AGE_SHIFT = {"nfl_pgml": 0.04, "gfap_pgml": 0.03, "ykl40_ngml": 0.02, "creatinine": 0.0}
AGE_SHIFT.pop("creatinine")

COV = {  # participant variables per class
    "age": {"CN": (65.3, 7.8), "MCI": (72.0, 6.9), "AD": (75.7, 7.0)},
    "apoe": {"CN": [0.704, 0.252, 0.044], "MCI": [0.500, 0.352, 0.148], "AD": [0.365, 0.444, 0.191]},
    "family": {"CN": 0.14, "MCI": 0.29, "AD": 0.39},
    "hyper": {"CN": 0.35, "MCI": 0.48, "AD": 0.58},
    "diab": {"CN": 0.09, "MCI": 0.19, "AD": 0.24},
}


def correlation_matrix():
    idx = {m: i for i, m in enumerate(MARKERS)}
    S = np.eye(len(MARKERS))
    for members, rho in GROUPS:
        names = [m.lstrip("-") for m in members]
        sign = [-1 if m.startswith("-") else 1 for m in members]
        for a in range(len(names)):
            for b in range(a + 1, len(names)):
                S[idx[names[a]], idx[names[b]]] = S[idx[names[b]], idx[names[a]]] = rho * sign[a] * sign[b]
    return S


def sigmoid_g(s, m, width=0.12):
    g = 1 / (1 + np.exp(-(s - m) / width))
    g0, g1 = 1 / (1 + np.exp(m / width)), 1 / (1 + np.exp(-(1 - m) / width))
    return (g - g0) / (g1 - g0)           # rescaled so g(0) = 0, g(1) = 1


def generate(n=N, seed=SEED, effect_scale=EFFECT_SCALE, sev_sd_scale=SEV_SD_SCALE, write_params=False):
    rng = np.random.default_rng(seed)
    cls = rng.choice(["CN", "MCI", "AD"], size=n, p=list(PRIORS.values()))
    code = pd.Series(cls).map({"CN": 0, "MCI": 1, "AD": 2}).to_numpy()
    s = np.empty(n)
    age = np.empty(n); apoe = np.empty(int(n), dtype=int)
    for c in PRIORS:
        k = cls == c
        s[k] = np.clip(rng.normal(SEVERITY[c][0], SEVERITY[c][1] * sev_sd_scale, k.sum()), 0, 1)
        age[k] = np.clip(rng.normal(*COV["age"][c], k.sum()), 50, 95)
        apoe[k] = rng.choice(3, size=k.sum(), p=COV["apoe"][c])
    S = correlation_matrix()
    L = np.linalg.cholesky(S)
    eps = rng.standard_normal((n, len(MARKERS))) @ L.T

    out = {}
    for j, m in enumerate(MARKERS):
        typ, mu, sd, d, lo, hi, mid = P[m]
        z = effect_scale * d * sigmoid_g(s, mid) + eps[:, j]
        z = z + APOE_SHIFT.get(m, 0) * apoe + AGE_SHIFT.get(m, 0) * (age - 70)
        out[m] = mu + sd * z if typ == "n" else mu * np.exp(sd * z)
        out[m] = np.clip(out[m], lo, hi)
    mk = pd.DataFrame(out)
    mk["ab42_ab40_ratio"] = mk["ab42_pgml"] / mk["ab40_pgml"]

    demo = pd.DataFrame({
        "patient_id": [f"SV{i + 1:05d}" for i in range(n)],
        "age": age.round().astype(int),
        "sex": rng.choice(["F", "M"], n, p=[0.525, 0.475]),
        "education_years": np.clip(rng.normal(14, 3, n), 6, 22).round().astype(int),
        "bmi": np.clip(rng.normal(26.5, 4.5, n), 15, 45).round(1),
        "apoe4_alleles": apoe,
        "family_history_ad": (rng.random(n) < pd.Series(cls).map(COV["family"]).to_numpy()).astype(int),
        "hypertension": (rng.random(n) < pd.Series(cls).map(COV["hyper"]).to_numpy()).astype(int),
        "diabetes": (rng.random(n) < pd.Series(cls).map(COV["diab"]).to_numpy()).astype(int),
        "smoking_history": rng.choice(["Never", "Former", "Current"], n, p=[0.55, 0.33, 0.12]),
        "physical_activity": rng.choice(["Sedentary", "Light", "Moderate", "Active"], n, p=[0.25, 0.30, 0.30, 0.15]),
    })
    cog = pd.DataFrame({
        "mmse": np.clip(29.3 - 12.0 * s + rng.normal(0, 1.8, n), 0, 30).round().astype(int),
        "moca": np.clip(28.5 - 15.5 * s + rng.normal(0, 2.2, n), 0, 30).round().astype(int),
        "cdr": pd.cut(s + rng.normal(0, 0.08, n), [-9, 0.22, 0.58, 0.78, 0.93, 9], labels=[0, 0.5, 1, 2, 3]).astype(float),
    })
    cols = ["ab42_pgml", "ab40_pgml", "ab42_ab40_ratio"] + [m for m in MARKERS if m not in ("ab42_pgml", "ab40_pgml")]
    df = pd.concat([demo, mk[cols].round(4), cog], axis=1)
    df["diagnosis"] = cls
    df["diagnosis_code"] = code
    if write_params:
        json.dump({"seed": seed, "n": n, "priors": PRIORS, "effect_scale": effect_scale, "severity_by_class": SEVERITY,
                   "marker_params": {m: dict(zip(["type", "cn_mean_or_median", "cn_sd_or_sdlog", "d_AD_vs_CN", "min", "max",
                                                   "sigmoid_midpoint"], P[m])) for m in MARKERS},
                   "noise_correlation_groups": GROUPS, "noise_correlation_matrix": S.round(3).tolist(),
                   "marker_order": MARKERS, "apoe_shift": APOE_SHIFT, "age_shift_per_year_above_70": AGE_SHIFT,
                   "covariates": COV}, open(os.path.join(DATA, "synthetic_v2_parameters.json"), "w"), indent=1)
    return df


if __name__ == "__main__":
    df = generate(write_params=True)
    df.to_csv(os.path.join(DATA, "alzheimers_synthetic_v2_10k.csv"), index=False)
    print(df.shape, df.diagnosis.value_counts().to_dict())
