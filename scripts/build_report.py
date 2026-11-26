import json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
REPORTS = os.path.join(ROOT, "reports")
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

R = json.load(open(os.path.join(REPORTS, 'revision_results.json'), encoding='utf-8'))
C = ['CN', 'MCI', 'AD']
d = Document()
for s in d.sections:
    s.left_margin = s.right_margin = Inches(0.9)
    s.top_margin = s.bottom_margin = Inches(0.9)
st = d.styles['Normal']; st.font.name = 'Calibri'; st.font.size = Pt(10.5)
for n, sz in (('Heading 1', 15), ('Heading 2', 12.5)):
    h = d.styles[n]; h.font.name = 'Calibri'; h.font.size = Pt(sz); h.font.bold = True
    h.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)


def shade(cell, hexcol):
    tcPr = cell._tc.get_or_add_tcPr(); sh = OxmlElement('w:shd')
    sh.set(qn('w:val'), 'clear'); sh.set(qn('w:color'), 'auto'); sh.set(qn('w:fill'), hexcol); tcPr.append(sh)


def table(header, rows, widths=None):
    t = d.add_table(rows=1, cols=len(header)); t.style = 'Table Grid'; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]; c.text = ''
        r = c.paragraphs[0].add_run(h); r.bold = True; r.font.size = Pt(9.5); r.font.color.rgb = RGBColor(255, 255, 255)
        shade(c, '1F3A5F'); c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    for ri, row in enumerate(rows):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ''; p = cells[i].paragraphs[0]
            r = p.add_run(str(v)); r.font.size = Pt(9.5)
            if i: p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            if ri % 2: shade(cells[i], 'EEF2F7')
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths): row.cells[i].width = Inches(w)
    d.add_paragraph()


def cap(txt):
    p = d.add_paragraph(); r = p.add_run(txt); r.bold = True; r.font.size = Pt(10)
    p.paragraph_format.space_after = Pt(3); p.paragraph_format.keep_with_next = True


def para(txt, bold=False, italic=False):
    p = d.add_paragraph(); r = p.add_run(txt); r.bold = bold; r.italic = italic


def bullet(txt): d.add_paragraph(txt, style='List Bullet')


f4 = lambda x: f'{x:.4f}'
T = R['test']; CV = R['cv']
order = ['Logistic Regression', 'Decision Tree', 'Random Forest', 'SVM (RBF)', 'Gradient Boosting', 'LightGBM', 'XGBoost (tuned)']
NM = ['Logistic Regression', 'Random Forest', 'XGBoost (tuned)']

d.add_heading("Early Alzheimer's Detection from Blood Biomarkers", 0)
para('Experimental Results for IEEE Revision', bold=True)
para('All results are on the synthetic 10,000-patient dataset (random seed 42). No ADNI/BioFINDER data has been used yet; access is pending.', italic=True)

d.add_heading('1. Summary of findings', 1)
bullet('Seven classifiers were compared (the original two plus Decision Tree, Random Forest, SVM, Gradient Boosting and LightGBM). Six reach macro-F1 above 0.99 on the held-out test set; the Decision Tree reaches 0.966.')
bullet(f'Tuned XGBoost scores {f4(T["XGBoost (tuned)"]["macro_f1"])} macro-F1, but Logistic Regression ({f4(T["Logistic Regression"]["macro_f1"])}) and SVM ({f4(T["SVM (RBF)"]["macro_f1"])}) score slightly higher, and the same ordering holds in 5-fold CV. The data therefore do not support the claim that XGBoost learns "complex" non-linear CN-to-MCI relationships: a linear model separates the classes equally well.')
bullet("Near-perfect scores reflect the class separation built into the generator (Cohen's d up to 2.2 for p-tau217), not clinical performance. Adding Gaussian noise lowers all models together (Section 6).")
bullet('The importance percentages in the draft (46/40/5/5/4) could not be reproduced. With a stated method (share of total gain) the top features are p-tau217 42.7%, p-tau181 31.0%, t-tau 5.6%, VILIP-1 4.1% and GFAP 2.8%. Update the paper with these values or with permutation/SHAP values.')
bullet('"State-of-the-art" should be replaced by "strong performance on synthetic data".')

d.add_heading('2. Dataset and tuned XGBoost settings', 1)
cc = R['class_counts']
cap('Table 1. Dataset overview')
table(['Item', 'Value'], [
    ['Patients', f'{R["n"]:,}'], ['Blood-biomarker features', R['n_features']],
    ['Class counts (CN / MCI / AD)', f'{cc["CN"]:,} / {cc["MCI"]:,} / {cc["AD"]:,}'],
    ['Missing values', R['missing_values']],
    ['Max absolute pairwise feature correlation', f'{R["max_abs_feature_corr"]:.3f}'],
    ['Train / test split', '80% / 20%, stratified'],
    ['XGBoost tuned parameters (grid search, 5-fold, macro-F1)', ', '.join(f'{k}={v}' for k, v in R['xgb_best_params'].items())],
    ['Grid-search CV macro-F1', f4(R['xgb_grid_cv_macro_f1'])]], [3.2, 3.6])

d.add_heading('3. Test-set performance', 1)
cap('Table 2. Held-out test set (n = 2,000): overall metrics')
table(['Model', 'Accuracy', 'Macro F1', 'Weighted F1', 'ROC-AUC (OvR)', 'MCI recall'],
      [[m, f4(T[m]['accuracy']), f4(T[m]['macro_f1']), f4(T[m]['weighted_f1']), f4(T[m]['roc_auc_ovr']), f4(T[m]['recall'][1])] for m in order],
      [1.8, 0.9, 0.9, 1.0, 1.1, 0.9])

d.add_heading('4. Five-fold cross-validation', 1)
cap('Table 3. Stratified 5-fold CV on all 10,000 patients, mean ± SD (scaling fitted inside each fold)')
table(['Model', 'Accuracy', 'Macro F1', 'Weighted F1', 'ROC-AUC (OvR)', 'MCI recall'],
      [[m] + [f'{CV[m][k][0]:.4f} ± {CV[m][k][1]:.4f}' for k in ('accuracy', 'macro_f1', 'weighted_f1', 'roc_auc_ovr', 'mci_recall')] for m in order],
      [1.6, 1.1, 1.1, 1.1, 1.1, 1.1])

d.add_heading('5. Per-class and error analysis', 1)
cap('Table 4. Per-class precision, recall, F1 and one-vs-rest AUC (test set)')
rows = []
for m in order:
    for i, c in enumerate(C):
        rows.append([m if i == 0 else '', c, f4(T[m]['precision'][i]), f4(T[m]['recall'][i]), f4(T[m]['f1'][i]), f4(T[m]['roc_auc_per_class'][i])])
table(['Model', 'Class', 'Precision', 'Recall', 'F1', 'ROC-AUC'], rows, [1.8, 0.8, 1.0, 1.0, 1.0, 1.0])

cap('Table 5. Misclassifications on the test set (errors / class size; rows = true class)')
rows = []
for m in order:
    cm = T[m]['cm']; tot = sum(sum(r) for r in cm); err = tot - sum(cm[i][i] for i in range(3))
    rows.append([m, f'{cm[0][1] + cm[0][2]} / {sum(cm[0])}', f'{cm[1][0] + cm[1][2]} / {sum(cm[1])}',
                 f'{cm[2][0] + cm[2][1]} / {sum(cm[2])}', cm[1][0], cm[0][1], err])
table(['Model', 'CN errors', 'MCI errors', 'AD errors', 'MCI→CN', 'CN→MCI', 'Total'], rows, [1.6, 0.9, 0.9, 0.9, 0.8, 0.8, 0.7])
para('Nearly all errors occur between neighbouring stages (CN-MCI, MCI-AD). CN-AD confusions are essentially absent. The Decision Tree makes the most errors (66 of 2,000), and the other models make 5 to 13.')
cap('Figure 1. Confusion matrices (test set)')
d.add_picture(os.path.join(REPORTS, 'figures/confusion_matrices.png'), width=Inches(6.6))

d.add_heading('6. Noise-robustness test', 1)
para('To check whether a non-linear model helps when classes overlap, Gaussian noise (SD = k × feature SD) was added to all features before splitting. Test macro-F1:')
cap('Table 6. Test macro-F1 versus added noise')
table(['Noise level k'] + NM, [[k] + [f4(R['noise'][k][m]['macro_f1']) for m in NM] for k in R['noise']], [1.3, 1.8, 1.6, 1.8])
para('Logistic Regression is better than or level with XGBoost at every noise level except k = 5 (0.483 vs 0.492), where XGBoost is marginally ahead. The synthetic classes are close to linearly separable, so this dataset cannot demonstrate a non-linear advantage.')
d.add_picture(os.path.join(REPORTS, 'figures/noise_robustness.png'), width=Inches(4.6))

d.add_heading('7. Feature importance and SHAP', 1)
para("Method: gain importance is each feature's total_gain from the tuned XGBoost booster divided by the sum over all features, times 100. Permutation importance is the mean drop in test macro-F1 when a feature is shuffled (10 repeats). SHAP values come from TreeExplainer on 1,000 random test patients; Table 8 shows mean |SHAP| per class.")
g = list(R['importance_gain'].items())[:8]
pk = list(R['importance_perm'].items())[:8]
cap('Table 7. Top features by gain share and by permutation importance')
table(['Rank', 'Feature (gain)', '% of total gain', 'Feature (permutation)', 'F1 drop (mean ± SD)'],
      [[i + 1, g[i][0], f'{g[i][1]:.1f}', pk[i][0], f'{pk[i][1][0]:.4f} ± {pk[i][1][1]:.4f}'] for i in range(8)], [0.5, 1.6, 1.1, 1.8, 1.7])
cap('Table 8. Class-specific mean |SHAP| (top 5 per class)')
sm = R['shap_mean_abs']
table(['Rank', 'CN', 'MCI', 'AD'],
      [[i + 1] + [f'{list(sm[c])[i]} ({list(sm[c].values())[i]:.2f})' for c in C] for i in range(5)], [0.5, 2.1, 2.1, 2.1])
dm = R['shap_direction_mci']
para(f'Interpretation: p-tau217 and p-tau181 matter for every class, but their relative weight differs by class (p-tau217 is largest for CN and MCI, p-tau181 for AD). For the MCI class the relationship between feature value and SHAP value is weak or non-monotonic (correlation: p-tau217 {dm["ptau217_pgml"]:.2f}, p-tau181 {dm["ptau181_pgml"]:.2f}, Aβ42 {dm["ab42_pgml"]:.2f}), consistent with MCI being an intermediate stage. Class-specific SHAP contributions should therefore not be described as general biomarker behaviour.')
for c in C:
    cap(f'Figure: SHAP summary, class {c}')
    d.add_picture(os.path.join(REPORTS, f'figures/shap_{c}.png'), width=Inches(5.2))

d.add_heading('8. Basis of the synthetic dataset', 1)
note = d.add_paragraph()
rn = note.add_run('Note to authors: Sections 8.1 to 8.5 describe the dataset as measured from alzheimers_synthetic_10k.csv. The original generator script was not available, so the design is reconstructed from the data. Please check each statement against your generator and add the literature sources (marked [CITE]) before submitting.')
rn.italic = True; rn.font.size = Pt(9.5); rn.font.color.rgb = RGBColor(0x9A, 0x3B, 0x00)

d.add_heading('8.1 Why synthetic data, and what it is for', 2)
para('Public cohorts such as ADNI and BioFINDER require a data-use application and do not release a single table that combines the 34 blood biomarkers used here for every participant. The synthetic cohort was therefore built to develop and test a blood-biomarker classification pipeline (preprocessing, model comparison, evaluation and interpretability) before real data are available. It is a development and demonstration dataset. It does not estimate clinical performance, and no real patient data were used or copied. Real-data validation on ADNI is in progress (access requested) and is stated as future work.')

d.add_heading('8.2 Generation design (reconstructed from the data)', 2)
bullet('Class-conditional sampling: each of the 10,000 synthetic patients is assigned a diagnosis first (CN 45.8%, MCI 30.1%, AD 24.1%), and covariates, cognitive scores and biomarkers are then drawn from distributions specific to that class. The diagnosis label is therefore an input to the generator, not computed from the biomarkers.')
bullet('Biomarker values are drawn independently for each patient and independently of each other within a class. Mean within-class absolute correlation between biomarkers is 0.014 to 0.017. The only strong dependence is the derived Aβ42/Aβ40 ratio, which is computed from the two amyloid values (Aβ42 vs ratio r = 0.83 to 0.90 within class). Within a class the biomarkers show no relationship with age or APOE4 (|r| ≤ 0.05).')
bullet('Marker families: Alzheimer\'s core markers (Aβ42, Aβ40, ratio, p-tau181, p-tau217, t-tau), neurodegeneration and synaptic markers (NfL, GFAP, SNAP-25, synaptotagmin-1, VILIP-1), glial and inflammatory markers (YKL-40, TREM2, IL-6, TNF-α, CRP, clusterin, complement C3, fibrinogen), and metabolic, vascular and trophic markers (albumin, homocysteine, folate, vitamin B12, vitamin D, glucose, HbA1c, lipids, insulin, cortisol, BDNF, IGF-1, PDGF).')
bullet('Direction of class effects follows the published biology: lower Aβ42 and Aβ42/Aβ40, and higher p-tau, t-tau, NfL, GFAP and neuroinflammatory markers, from CN to MCI to AD [CITE: ADNI / BioFINDER plasma-biomarker studies].')
bullet('Cognitive scores (MMSE, MoCA, CDR) are generated per class and overlap between neighbouring stages (for example CDR 0.5 occurs in both CN and MCI). They are excluded from the model features.')

d.add_heading('8.3 Participant-level variables by diagnosis', 2)
cap('Table 9. Demographic, genetic, clinical-history and cognitive variables by diagnosis (measured)')
table(['Variable', 'CN', 'MCI', 'AD'], [
    ['Patients (n)', '4,582', '3,005', '2,413'],
    ['Age, years (mean ± SD)', '65.3 ± 7.8', '72.0 ± 6.9', '75.7 ± 7.0'],
    ['Female (%)', '52.1', '52.9', '53.1'],
    ['Education, years', '14.0 ± 3.1', '13.9 ± 3.0', '14.0 ± 3.0'],
    ['BMI', '26.5 ± 4.4', '26.5 ± 4.5', '26.7 ± 4.5'],
    ['APOE ε4 alleles 0 / 1 / 2 (%)', '70.4 / 25.2 / 4.4', '50.0 / 35.2 / 14.8', '36.5 / 44.4 / 19.1'],
    ['Family history of AD (%)', '14.1', '28.5', '39.2'],
    ['Hypertension (%)', '34.5', '48.3', '58.4'],
    ['Diabetes (%)', '9.1', '18.5', '23.9'],
    ['MMSE', '28.4 ± 1.1', '25.5 ± 2.0', '18.8 ± 4.3'],
    ['MoCA', '27.0 ± 1.5', '23.0 ± 2.5', '14.8 ± 4.8'],
    ['CDR (mean)', '0.04', '0.60', '1.54']], [2.6, 1.4, 1.4, 1.4])
para('Age, APOE ε4 load, family history and vascular risk factors all increase from CN to AD, matching the direction reported in AD cohorts [CITE]. Sex, education and BMI do not differ between classes.')

d.add_heading('8.4 Distribution shapes and physiological bounds', 2)
para('Each biomarker follows one of two shapes. Right-skewed markers are consistent with log-normal sampling (raw skewness 0.7 to 1.9, log-scale skewness near 0 for p-tau181, p-tau217, t-tau, NfL, GFAP, SNAP-25, VILIP-1, TREM2, CRP, triglycerides and insulin). The remaining markers are consistent with normal sampling (|skewness| below 0.5, for example Aβ42, Aβ40, complement C3, fibrinogen, albumin, glucose, HbA1c, cholesterol, cortisol, BDNF and IGF-1). All values are clipped to physiological limits, and the number of patients sitting exactly on a limit is shown below.')
cap('Table 10. Observed ranges and clipping (selected markers)')
table(['Marker', 'Minimum', 'Maximum', 'At minimum', 'At maximum', 'Shape'], [
    ['Aβ42 (pg/mL)', '200', '1,300', '7', '1', 'normal'],
    ['Aβ40 (pg/mL)', '6,454', '13,491', '1', '1', 'normal'],
    ['p-tau181 (pg/mL)', '0.50', '9.41', '11', '1', 'log-normal'],
    ['p-tau217 (pg/mL)', '0.05', '1.35', '28', '1', 'log-normal'],
    ['t-tau (pg/mL)', '80', '744.5', '8', '1', 'log-normal'],
    ['NfL (pg/mL)', '4.0', '82.1', '67', '1', 'log-normal'],
    ['GFAP (pg/mL)', '40', '534.9', '53', '1', 'log-normal'],
    ['CRP (mg/L)', '0.5', '20.0', '16', '24', 'log-normal'],
    ['Triglycerides (mg/dL)', '50', '600', '4', '113', 'log-normal'],
    ['HbA1c (%)', '4.0', '8.5', '276', '1', 'normal'],
    ['Glucose (mg/dL)', '60', '158.5', '239', '1', 'normal']], [1.7, 0.9, 0.9, 1.0, 1.0, 1.0])
para('Reference ranges for the bounds and the class means should be cited to the ADNI / BioFINDER plasma-biomarker literature and standard clinical laboratory ranges [CITE]. The dataset has no missing values, no site or batch effects, and unique patient IDs.')

d.add_heading('8.5 Statistics of the core biomarkers', 2)
para("Per-class mean ± SD for eight core biomarkers, with Cohen's d between neighbouring stages, measured from the CSV.")
cap('Table 11. Core biomarker distributions by diagnosis')
rows = []
for f in ['ab42_pgml', 'ab40_pgml', 'ab42_ab40_ratio', 'ptau181_pgml', 'ptau217_pgml', 'ttau_pgml', 'nfl_pgml', 'gfap_pgml']:
    s = R['class_stats'][f]; dd = R['cohens_d'][f]
    rows.append([f] + [f'{s[c][0]:.2f} ± {s[c][1]:.2f}' for c in C] + [f'{dd["CN_vs_MCI"]:.2f}', f'{dd["MCI_vs_AD"]:.2f}'])
table(['Biomarker', 'CN', 'MCI', 'AD', 'd (CN→MCI)', 'd (MCI→AD)'], rows, [1.4, 1.2, 1.2, 1.2, 0.9, 0.9])

import pandas as pd, numpy as np
df = pd.read_csv(os.path.join(DATA, 'alzheimers_synthetic_10k.csv'), encoding='utf-8-sig')
F5 = ['ptau217_pgml', 'ptau181_pgml', 'ttau_pgml', 'vilip1_pgml', 'gfap_pgml']
LB = ['p-tau217', 'p-tau181', 't-tau', 'VILIP-1', 'GFAP']

d.add_heading('8.6 Answers to the specific generation questions', 2)
note2 = d.add_paragraph()
r2 = note2.add_run('Items 2 to 5 below are measured from the dataset. They are the realised values, not necessarily the inputs given to the generator. Item 1 cannot be determined from the data and must come from the authors.')
r2.italic = True; r2.font.size = Pt(9.5); r2.font.color.rgb = RGBColor(0x9A, 0x3B, 0x00)

para('1. Technique / library used for generation.', bold=True)
para('Not recoverable from the data or the project folder: no generator script, library import or random-seed record exists. The output is consistent with class-conditional random sampling of independent marginal distributions (log-normal or normal, clipped to physiological limits) using standard NumPy/SciPy-style samplers, but this is an inference. Authors to state here: [AUTHORS TO FILL: language, library and version, e.g. NumPy Generator / SciPy / SDV, random seed, script name].')

para('2. Mean, standard deviation and covariance for the five key biomarkers (p-tau217, p-tau181, t-tau, VILIP-1, GFAP).', bold=True)
cap('Table 12. Per-class mean ± SD of the five key biomarkers (measured)')
rows = []
for f, l in zip(F5, LB):
    rows.append([l] + [f'{df[df.diagnosis == c][f].mean():.3f} ± {df[df.diagnosis == c][f].std():.3f}' for c in C])
table(['Biomarker', 'CN', 'MCI', 'AD'], rows, [1.6, 1.7, 1.7, 1.7])
for c in C:
    sub = df[df.diagnosis == c][F5]
    cv = sub.cov(); cr = sub.corr()
    cap(f'Table 13{"abc"[C.index(c)]}. {c}: covariance matrix (diagonal = variance) and correlation (in brackets)')
    rows = []
    for i, a in enumerate(F5):
        rows.append([LB[i]] + [f'{cv.iloc[i, j]:.3f} ({cr.iloc[i, j]:.2f})' for j in range(5)])
    table([''] + LB, rows, [1.0, 1.1, 1.1, 1.1, 1.1, 1.1])

para('3. How CN, MCI and AD records were distributed.', bold=True)
para('The cohort has 10,000 patients: CN 4,582 (45.8%), MCI 3,005 (30.1%) and AD 2,413 (24.1%). Class sizes are unequal and were not forced to equal proportions. The train and test splits keep these proportions (stratified 80/20). Age rises across classes (65.3, 72.0 and 75.7 years) and APOE ε4 carriers increase (29.6%, 50.0% and 63.5% for one or more alleles), see Table 9.')

para('4. How correlations between biomarkers were incorporated.', bold=True)
cm = df[df.diagnosis == 'CN'][F5].corr().abs().to_numpy().copy(); np.fill_diagonal(cm, 0)
para(f'Within each class the five key biomarkers are essentially uncorrelated (largest |r| in CN = {cm.max():.2f}; see Tables 13a to 13c). Across all 34 biomarkers the mean within-class |r| is 0.014 to 0.017. The one exception is the derived Aβ42/Aβ40 ratio, which is computed from the two amyloid values (within-class r with Aβ42 = 0.83 to 0.90). So no biological correlation structure, such as p-tau181 with p-tau217, was built into the data, and the covariance matrices above are diagonal. The correlations seen in the pooled dataset (for example between p-tau217 and p-tau181) arise only because both differ between classes.')
pool = df[F5].corr()
cap('Table 14. Pooled (all patients) correlation of the five key biomarkers, which reflects class differences only')
table([''] + LB, [[LB[i]] + [f'{pool.iloc[i, j]:.2f}' for j in range(5)] for i in range(5)], [1.0, 1.1, 1.1, 1.1, 1.1, 1.1])

para('5. How the target classes were assigned.', bold=True)
para('The data are consistent with the diagnosis being assigned first and the other variables then generated for that class (class-conditional sampling), not with the diagnosis being derived from biomarker thresholds. Evidence: biomarker distributions overlap between classes, and the clinical scores overlap between neighbouring classes rather than splitting at fixed cut-offs (CDR 0.5 occurs in both CN, 358 patients, and MCI, 2,414 patients; CDR 1.0 occurs in both MCI, 591, and AD, 1,352). Class labels are coded CN = 0, MCI = 1, AD = 2. The exact assignment rule, such as fixed class proportions or a random draw with set probabilities, should be confirmed from the generator: [AUTHORS TO FILL].')

d.add_heading('9. Limitations', 1)
for b in ['All data are synthetic; no real-world noise, batch/site effects or missingness are modelled.',
          'Biomarkers are independent of each other within a class (mean |r| about 0.015), unlike real plasma data where, for example, p-tau181 and p-tau217 are strongly correlated. This makes classification easier than in practice.',
          'Classes are almost linearly separable, so scores of 0.99+ do not indicate clinical accuracy.',
          'Hyperparameter tuning used only the training split. Test-set scores are from a single split; CV is reported alongside.',
          'External validation on ADNI/BioFINDER is pending data-access approval and is listed as future work.']:
    bullet(b)
d.save(os.path.join(REPORTS, 'IEEE_Revision_Results.docx'))
print('saved')
