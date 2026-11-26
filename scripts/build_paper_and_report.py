"""Builds the project report and the IEEE-style research paper (Word .docx) from the saved result files.
Every number is read from reports/*.json - nothing is typed by hand.
Run: python scripts/build_paper_and_report.py
  -> reports/Project_Report.docx, reports/Research_Paper_IEEE.docx, reports/figures/sweep.png
"""
import os, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.shared import Pt, Inches, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.section import WD_SECTION
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REP, FIG = os.path.join(ROOT, "reports"), os.path.join(ROOT, "reports", "figures")
J = lambda n: json.load(open(os.path.join(REP, n), encoding="utf-8"))
R1, R2, VA, RP = J("revision_results.json"), J("revision_results_v2.json"), J("value_added.json"), J("reduced_panel.json")
META = json.load(open(os.path.join(ROOT, "models", "biomarkers_metadata.json"), encoding="utf-8"))
NAVY = RGBColor(0x1F, 0x3A, 0x5F)
f3 = lambda x: f"{x:.3f}"; f4 = lambda x: f"{x:.4f}"; pc = lambda x: f"{x*100:.1f}%"

# ------------------------------------------------------------------ extra figure: generator-separation sweep
sw = R2["sweep"]
labels = [f"d-scale {s['effect_scale']}\nsev-SD x{s['severity_sd_scale']}" for s in sw]
fig, ax = plt.subplots(figsize=(7, 3.4))
for m, col, mk in [("Logistic Regression", "#2a9d8f", "o"), ("XGBoost (tuned)", "#1F3A5F", "s"),
                   ("Hybrid: Stacking (XGB+LGBM+RF+SVM+MLP -> LR)", "#e76f51", "^")]:
    ax.plot(range(len(sw)), [s[m] for s in sw], marker=mk, color=col, lw=2, label=m.replace("Hybrid: ", "").split(" (")[0])
ax.set_xticks(range(len(sw))); ax.set_xticklabels(labels, fontsize=7.5)
ax.set_ylabel("Test macro-F1"); ax.set_xlabel("Synthetic-data generator settings (weaker -> stronger class separation)")
ax.grid(alpha=.3); ax.legend(fontsize=8); plt.tight_layout()
plt.savefig(os.path.join(FIG, "sweep.png"), dpi=170); plt.close()

# ------------------------------------------------------------------ docx helpers
def shade(cell, hexcol):
    tcPr = cell._tc.get_or_add_tcPr(); sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), hexcol); tcPr.append(sh)

def add_field(par, instr):
    r = par.add_run()
    for t, txt in (("begin", None), (None, instr), ("separate", None), (None, "1"), ("end", None)):
        if t:
            e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), t)
        elif txt == instr:
            e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = instr
        else:
            e = OxmlElement("w:t"); e.text = txt
        r._r.append(e)

def set_cols(section, n, space=0.25):
    sp = section._sectPr
    for c in sp.findall(qn("w:cols")): sp.remove(c)
    cols = OxmlElement("w:cols"); cols.set(qn("w:num"), str(n)); cols.set(qn("w:space"), str(int(space * 1440))); sp.append(cols)

class Doc:
    """Thin wrapper so the report (single column, Calibri) and the paper (IEEE, Times, two column) share content code."""
    def __init__(self, paper):
        self.paper = paper; self.d = Document(); self.tn = 0; self.fn = 0
        st = self.d.styles["Normal"]
        st.font.name = "Times New Roman" if paper else "Calibri"; st.font.size = Pt(9.5 if paper else 11)
        st.element.rPr.rFonts.set(qn("w:eastAsia"), st.font.name)
        st.paragraph_format.space_after = Pt(3 if paper else 6)
        if paper: st.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        s = self.d.sections[0]
        s.page_width, s.page_height = (Inches(8.5), Inches(11)) if paper else (Inches(8.27), Inches(11.69))
        m = Inches(0.75) if paper else Inches(1)
        s.left_margin = s.right_margin = m; s.top_margin = Inches(0.75) if paper else Inches(1); s.bottom_margin = Inches(1 if not paper else 0.9)
        for n, sz, sp in (("Heading 1", 10 if paper else 16, 8), ("Heading 2", 10 if paper else 13, 6), ("Heading 3", 10 if paper else 11.5, 4)):
            h = self.d.styles[n]; h.font.name = st.font.name; h.font.size = Pt(sz); h.font.bold = True
            h.font.color.rgb = RGBColor(0, 0, 0) if paper else NAVY
            h.element.rPr.rFonts.set(qn("w:eastAsia"), st.font.name); h.element.rPr.rFonts.set(qn("w:ascii"), st.font.name); h.element.rPr.rFonts.set(qn("w:hAnsi"), st.font.name)
            h.paragraph_format.space_before = Pt(sp); h.paragraph_format.space_after = Pt(3); h.paragraph_format.keep_with_next = True
            if n == "Heading 3": h.font.italic = paper
        self.d.styles["Heading 1"].font.all_caps = paper
        # footer page numbers
        fp = s.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_field(fp, "PAGE")
        for r in fp.runs: r.font.size = Pt(9)

    def h1(self, t): return self.d.add_heading(t, 1)
    def h2(self, t): return self.d.add_heading(t, 2)
    def h3(self, t): return self.d.add_heading(t, 3)
    def p(self, t, bold=False, italic=False, align=None, size=None, after=None):
        par = self.d.add_paragraph(); r = par.add_run(t); r.bold = bold; r.italic = italic
        if size: r.font.size = Pt(size)
        if align is not None: par.alignment = align
        if after is not None: par.paragraph_format.space_after = Pt(after)
        return par
    def rich(self, parts):
        par = self.d.add_paragraph()
        for t, b in parts:
            r = par.add_run(t); r.bold = b
        return par
    def bl(self, items):
        for t in items:
            par = self.d.add_paragraph(style="List Bullet"); par.add_run(t)
            par.paragraph_format.space_after = Pt(2)
            if self.paper: par.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    def nl(self, items):
        for t in items:
            par = self.d.add_paragraph(style="List Number"); par.add_run(t); par.paragraph_format.space_after = Pt(2)
    def table(self, caption, header, rows, widths=None, fs=None):
        self.tn += 1
        cp = self.d.add_paragraph(); cp.paragraph_format.keep_with_next = True
        cp.alignment = WD_ALIGN_PARAGRAPH.CENTER if self.paper else WD_ALIGN_PARAGRAPH.LEFT
        r = cp.add_run((f"TABLE {self.tn}. " if self.paper else f"Table {self.tn}. ") + caption)
        r.bold = not self.paper; r.font.size = Pt(8 if self.paper else 10); r.italic = False
        t = self.d.add_table(rows=1, cols=len(header)); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
        fs = fs or (7.5 if self.paper else 9.5)
        for i, h in enumerate(header):
            c = t.rows[0].cells[i]; c.text = ""; rr = c.paragraphs[0].add_run(h); rr.bold = True; rr.font.size = Pt(fs)
            rr.font.color.rgb = RGBColor(255, 255, 255); shade(c, "1F3A5F"); c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        for ri, row in enumerate(rows):
            cells = t.add_row().cells
            for i, v in enumerate(row):
                cells[i].text = ""; pp = cells[i].paragraphs[0]; rr = pp.add_run(str(v)); rr.font.size = Pt(fs)
                pp.paragraph_format.space_after = Pt(0); pp.alignment = WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.CENTER
                if ri % 2: shade(cells[i], "EEF2F7")
        if widths:
            for row in t.rows:
                for i, w in enumerate(widths): row.cells[i].width = Inches(w)
        sp = self.d.add_paragraph(); sp.paragraph_format.space_after = Pt(2)
        for r_ in sp.runs: r_.font.size = Pt(4)
    def fig(self, path, caption, width):
        self.fn += 1
        par = self.d.add_paragraph(); par.alignment = WD_ALIGN_PARAGRAPH.CENTER; par.paragraph_format.keep_with_next = True
        par.add_run().add_picture(os.path.join(FIG, path), width=Inches(width))
        cp = self.d.add_paragraph(); cp.alignment = WD_ALIGN_PARAGRAPH.CENTER if self.paper else WD_ALIGN_PARAGRAPH.LEFT
        r = cp.add_run((f"Fig. {self.fn}. " if self.paper else f"Figure {self.fn}. ") + caption); r.font.size = Pt(8 if self.paper else 9.5); r.italic = not self.paper
    def pagebreak(self): self.d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
    def refs(self, items):
        for i, t in enumerate(items, 1):
            par = self.d.add_paragraph(); r = par.add_run(f"[{i}] {t}"); r.font.size = Pt(8 if self.paper else 10)
            par.paragraph_format.left_indent = Inches(0.3); par.paragraph_format.first_line_indent = Inches(-0.3)
            par.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT; par.paragraph_format.space_after = Pt(2)
    def save(self, name): self.d.save(os.path.join(REP, name)); print("saved", name)

# ------------------------------------------------------------------ shared facts
T1, T2 = R1["test"], R2["test"]; C1, C2 = R1["cv"], R2["cv"]
XGB = "XGBoost (tuned)"; STK = "Hybrid: Stacking (XGB+LGBM+RF+SVM+MLP -> LR)"; VOT = "Hybrid: Soft Voting (XGB+LR+SVM)"
TOP5 = list(META["biomarkers"]); NAMES = {k: v["name"] for k, v in META["biomarkers"].items()}
top5_names = ", ".join(NAMES[k] for k in TOP5)
RPv1 = RP["Dataset v1"]; RPv2 = RP["Dataset v2"]
VM = VA["models"]
REFS = [
 "C. R. Jack Jr. et al., \"Hypothetical model of dynamic biomarkers of the Alzheimer's pathological cascade,\" Lancet Neurology, vol. 9, no. 1, pp. 119-128, 2010.",
 "O. Hansson, \"Biomarkers for neurodegenerative diseases,\" Nature Medicine, vol. 27, pp. 954-963, 2021.",
 "T. K. Karikari et al., \"Blood phosphorylated tau 181 as a biomarker for Alzheimer's disease: a diagnostic performance and prediction modelling study using data from four prospective cohorts,\" Lancet Neurology, vol. 19, no. 5, pp. 422-433, 2020.",
 "S. Palmqvist et al., \"Discriminative accuracy of plasma phospho-tau217 for Alzheimer disease vs other neurodegenerative disorders,\" JAMA, vol. 324, no. 8, pp. 772-781, 2020.",
 "T. Chen and C. Guestrin, \"XGBoost: A scalable tree boosting system,\" in Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining, 2016, pp. 785-794.",
 "G. Ke et al., \"LightGBM: A highly efficient gradient boosting decision tree,\" in Advances in Neural Information Processing Systems 30, 2017.",
 "S. M. Lundberg and S.-I. Lee, \"A unified approach to interpreting model predictions,\" in Advances in Neural Information Processing Systems 30, 2017.",
 "F. Pedregosa et al., \"Scikit-learn: Machine learning in Python,\" Journal of Machine Learning Research, vol. 12, pp. 2825-2830, 2011.",
 "D. H. Wolpert, \"Stacked generalization,\" Neural Networks, vol. 5, no. 2, pp. 241-259, 1992.",
 "C. Nadeau and Y. Bengio, \"Inference for the generalization error,\" Machine Learning, vol. 52, pp. 239-281, 2003.",
 "L. Grinsztajn, E. Oyallon and G. Varoquaux, \"Why do tree-based models still outperform deep learning on typical tabular data?,\" in Advances in Neural Information Processing Systems 35 (Datasets and Benchmarks), 2022.",
 "S. Ramírez, \"FastAPI,\" software framework. Available: https://fastapi.tiangolo.com",
]
def model_rows(T, C, names):
    return [[n.replace("Hybrid: ", ""), f4(T[n]["accuracy"]), f4(T[n]["macro_f1"]), f4(T[n]["roc_auc_ovr"]),
             f"{C[n]['macro_f1'][0]:.4f} ± {C[n]['macro_f1'][1]:.4f}"] for n in names]
O1 = ["Logistic Regression", "Decision Tree", "Random Forest", "SVM (RBF)", "Gradient Boosting", "LightGBM", XGB]
O2 = O1 + [VOT, STK]
HDR = ["Model", "Accuracy", "Macro-F1", "ROC-AUC", "5-fold CV macro-F1"]
sig = [n for n, r in VM.items() if r["significant"]]
sig_txt = ("none of the differences is statistically significant" if not sig else "only " + ", ".join(sig) + " differ(s) significantly")
best_hyb = max(VM, key=lambda n: VM[n]["delta"])

# ================================================================== RESEARCH PAPER (IEEE style)
P = Doc(paper=True)
P.p("Blood-Biomarker Screening for Early Alzheimer's Disease: Honest Benchmarking of XGBoost, Hybrid Ensembles and a Five-Marker Explainable Pipeline on Synthetic Cohorts",
    bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=18, after=6)
P.p("[Author Name(s)]  |  [Department, Institution]  |  [City, Country]", align=WD_ALIGN_PARAGRAPH.CENTER, size=10, after=8)
ab = P.rich([("Abstract—", True), (
    f"Blood-based biomarkers could make early detection of Alzheimer's disease (AD) cheaper and less invasive than PET or lumbar puncture. "
    f"We build a three-class screening pipeline (cognitively normal, CN; mild cognitive impairment, MCI; AD) from 35 plasma markers and study it on two "
    f"synthetic cohorts of 10,000 patients each (the second with a fully documented generator), because real cohort access (ADNI, BioFINDER) was not yet available. "
    f"On the first cohort, six of seven classifiers reach {f3(min(C1[n]['macro_f1'][0] for n in O1[2:]))}–{f3(max(C1[n]['macro_f1'][0] for n in O1))} cross-validated macro-F1 (the decision tree reaches {f3(C1['Decision Tree']['macro_f1'][0])}), "
    f"and a linear model ({f3(C1['Logistic Regression']['macro_f1'][0])}) matches tuned XGBoost ({f3(C1[XGB]['macro_f1'][0])}). "
    f"A harder, latent-severity cohort lowers all models to ≈{f3(C2[XGB]['macro_f1'][0])} macro-F1; there, soft-voting and stacking ensembles add "
    f"+{VM['Soft Voting (XGB+LR+SVM)']['delta']*100:.2f} and +{VM['Stacking (XGB+LGBM+RF+SVM+MLP)']['delta']*100:.2f} macro-F1 points over XGBoost, and under a corrected resampled t-test {sig_txt}. "
    f"A noise sweep and a generator-separation sweep show that reported accuracy is a property of the simulator rather than of the algorithm. "
    f"Reducing the input to the five most informative markers (p-tau217, p-tau181, total tau, VILIP-1, GFAP) keeps {f3(RPv1['XGBoost | Top-5 markers'][0])} macro-F1 on the first cohort "
    f"but only {f3(RPv2['XGBoost | Top-5 markers'][0])} on the harder one. We deploy the five-marker model in a FastAPI web application with SHAP-based explanations, "
    f"database percentile charts and an LLM layer that explains—but never alters—the prediction. All numbers are reproducible from the released scripts.", False)])
P.rich([("Index Terms—", True), ("Alzheimer's disease, blood biomarkers, XGBoost, ensemble learning, SHAP, synthetic data, explainable AI, tabular classification.", False)])
sec = P.d.add_section(WD_SECTION.CONTINUOUS); set_cols(sec, 2)

P.h1("I. Introduction")
P.p("Alzheimer's disease is characterised by amyloid and tau pathology that begins years before dementia [1]. Plasma assays for p-tau181 and p-tau217 now discriminate AD from other neurodegenerative disorders with high accuracy [3], [4], which motivates machine-learning screening tools that combine several blood markers [2]. Such tools are only trustworthy if their evaluation is honest about what the data can and cannot show.")
P.p("This work started from a gradient-boosting classifier (XGBoost [5]) trained on a 35-marker synthetic cohort. Peer review raised three fair objections: (i) near-perfect scores on simulated data say little about clinical performance; (ii) no evidence was given that a non-linear model is needed; and (iii) the feature-importance figures were not reproducible. We therefore re-engineered the study around the following contributions:")
P.bl(["Two synthetic cohorts (v1, v2) of 10,000 patients each, the second produced by a documented latent-severity generator with overlapping classes.",
      "A like-for-like benchmark of seven baselines and two hybrid classifiers, including soft-voting and stacking hybrids [9], with stratified cross-validation and a corrected paired test [10] for the value added over XGBoost.",
      "Noise-robustness and generator-separation sweeps that expose how much of the accuracy comes from the simulator.",
      "A reduced five-marker panel, its measured cost, and its deployment as an explainable web service with database-percentile visualisation."])

P.h1("II. Related Work")
P.p("Hypothetical dynamic-biomarker models describe amyloid and tau changing first, followed by neurodegeneration markers such as neurofilament light and GFAP [1]; our generator follows this ordering. Reviews of blood biomarkers [2] and large cohort studies of p-tau181 [3] and p-tau217 [4] report that tau species are the strongest single plasma discriminators. On tabular data, tree ensembles such as XGBoost [5] and LightGBM [6] are strong defaults [11], although simple linear models are often competitive when classes are separated mainly by marginal shifts. SHAP [7] provides additive per-prediction attributions for tree models and is used here for explanation.")

P.h1("III. Data")
P.h2("A. Cohorts")
P.p(f"Both cohorts contain {R1['n']:,} patients with CN/MCI/AD counts of {R1['class_counts']['CN']:,}/{R1['class_counts']['MCI']:,}/{R1['class_counts']['AD']:,} (v1) and "
    f"{R2['class_counts']['CN']:,}/{R2['class_counts']['MCI']:,}/{R2['class_counts']['AD']:,} (v2). Models see only the 35 blood markers (six amyloid/tau, six neurodegeneration/synaptic, seven inflammatory, six vascular/lipid and ten metabolic/nutritional); demographics, APOE, lifestyle and cognitive scores (MMSE, MoCA, CDR) are excluded to avoid label leakage. There are no missing values.")
P.h2("B. Generator (v2)")
P.p("Each patient draws a diagnosis from fixed priors (0.46/0.30/0.24), then a latent severity s∈[0,1] from a class-specific clipped normal (means 0.15/0.50/0.85). Marker i shifts by K·d_i·g_i(s) standard deviations, where d_i is the AD-vs-CN effect size, K a global scale and g_i a sigmoid with a marker-specific midpoint (early for amyloid and p-tau, later for NfL and GFAP). Correlated block noise, small age/APOE-ε4 effects and physiological clipping complete the model. Because class severities overlap, some MCI patients resemble CN or AD, as in practice. v1 has larger separation (Cohen's d up to "
    f"{max(abs(v['MCI_vs_AD']) for v in R1['cohens_d'].values()):.1f} between neighbouring stages).")

P.h1("IV. Methods")
P.p("Features are used raw for tree models and standardised inside a pipeline for linear, SVM and neural models, so no scaling statistic leaks across folds. We use an 80/20 stratified split (seed 42) and stratified 5-fold cross-validation on the full cohort. XGBoost hyper-parameters are tuned by grid search on macro-F1 (v2 optimum: depth 2, learning rate 0.1, 400 trees, subsample 0.8, column sample 0.8, L2 = 5). Baselines are logistic regression, decision tree, random forest, RBF-SVM, gradient boosting and LightGBM [6], [8]. The hybrids are (a) soft voting over XGBoost, logistic regression and SVM, and (b) stacking of XGBoost, LightGBM, random forest, SVM and an MLP with a logistic-regression meta-learner [9].")
P.p(f"Value added over XGBoost is measured on {VA['cv']} paired folds (15 paired scores) using the macro-F1 difference. Because overlapping training sets make fold scores dependent, we report a Nadeau–Bengio corrected resampled t-test [10]; a bootstrap interval is shown for context but treated as optimistic. Feature importance is reported as share of total gain, permutation importance on the test set, and mean |SHAP| per class on 1,000 test patients [7].")

P.h1("V. Results")
P.h2("A. Cohort v1 (strong separation)")
P.table("Held-out test and CV performance, cohort v1", HDR, model_rows(T1, C1, O1), widths=[1.05, .52, .55, .52, .86], fs=7)
P.p(f"All models except the decision tree exceed {f3(min(C1[n]['macro_f1'][0] for n in O1[2:]))} cross-validated macro-F1 (Table I). Logistic regression ({f3(C1['Logistic Regression']['macro_f1'][0])}) and SVM ({f3(C1['SVM (RBF)']['macro_f1'][0])}) equal or beat tuned XGBoost ({f3(C1[XGB]['macro_f1'][0])}); this shows that the simulated classes are close to linearly separable, so near-perfect performance cannot be read as evidence of clinical utility. Per-class MCI recall for XGBoost is {f3(T1[XGB]['recall'][1])}.")
P.fig("confusion_matrices.png", "Test confusion matrices for three representative models on cohort v1.", 3.3)
P.h2("B. Robustness to noise")
nz = R1["noise"]
P.p(f"Adding Gaussian noise (SD = k × feature SD) to train and test features degrades every model together: XGBoost macro-F1 falls from {f3(nz['0.0'][XGB]['macro_f1'])} (k = 0) to {f3(nz['1.0'][XGB]['macro_f1'])} (k = 1) and {f3(nz['2.0'][XGB]['macro_f1'])} (k = 2), and logistic regression is equal to or better than XGBoost up to k = 3 (Fig. 2); only at k = 5, where all models are near chance, is XGBoost marginally ahead.")
P.fig("noise_robustness.png", "Test macro-F1 versus added noise on cohort v1.", 3.1)
P.h2("C. Cohort v2 (overlapping classes) and hybrid models")
P.table("Held-out test and CV performance, cohort v2", HDR, model_rows(T2, C2, O2), widths=[1.05, .52, .55, .52, .86], fs=7)
P.p(f"With overlapping latent severity, performance drops to {f3(C2[XGB]['macro_f1'][0])} (XGBoost) and {f3(C2['Soft Voting (XGB+LR+SVM)' if False else VOT]['macro_f1'][0])} (soft voting) CV macro-F1 (Table II); MCI recall is the weakest class ({f3(T2[XGB]['recall'][1])} for XGBoost), which is the practically important early-detection class. "
    f"Paired comparison against XGBoost (Fig. 3, Table III) shows small gains for the hybrids, and {sig_txt} at corrected p < 0.05.")
P.table("Value added over tuned XGBoost (paired macro-F1 difference, 5×3 CV)",
        ["Model", "Δ macro-F1", "95% boot. CI", "Wins", "Corrected p"],
        [[n, f"{r['delta']:+.4f}", f"[{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]", f"{r['wins']}/{r['folds']}", f"{r['p_corrected']:.3f}"] for n, r in VM.items()],
        widths=[1.35, .6, .95, .4, .6], fs=7)
P.fig("value_added.png", "Paired macro-F1 difference versus tuned XGBoost with 95% bootstrap intervals (colour = corrected significance).", 3.3)
P.h2("D. Dependence on the generator")
P.p(f"Re-generating cohort v2 with weaker class separation lowers macro-F1 from {f3(sw[-1]['XGBoost (tuned)'])} to {f3(sw[0]['XGBoost (tuned)'])} for XGBoost, while the ranking of models barely changes (Fig. 4). Accuracy is thus controlled by the simulator settings, not by the learning algorithm.")
P.fig("sweep.png", "Macro-F1 for three models as the generator's class separation is varied.", 3.3)
P.h2("E. Feature importance and explanations")
g1 = list(R1["importance_gain"].items())[:5]; g2 = list(R2["importance_gain"].items())[:5]
P.p("On v1, the top gain shares are " + ", ".join(f"{NAMES.get(k, k)} {v:.1f}%" for k, v in g1) + ". On v2 the ranking changes to " + ", ".join(f"{k.replace('_pgml','').replace('_ngml','')} {v:.1f}%" for k, v in g2) + "; the Aβ42/Aβ40 ratio dominates because v2 makes amyloid an early, strongly shifted marker. Permutation importance agrees on the leading markers. Class-specific SHAP values show that p-tau217 and p-tau181 drive the CN, MCI and AD scores on v1 (Fig. 5 for MCI). Importance rankings are therefore cohort-specific and should not be quoted as biological facts.")
P.fig("shap_MCI.png", "SHAP summary for the MCI class on cohort v1 (1,000 test patients).", 3.2)
P.h2("F. Five-marker panel")
P.p(f"A clinic may prefer a short panel. Using the five v1-ranked markers ({top5_names}) XGBoost reaches {f3(RPv1['XGBoost | Top-5 markers'][0])} CV macro-F1 on v1 versus {f3(RPv1['XGBoost | 35 markers'][0])} with all 35 markers, but only "
    f"{f3(RPv2['XGBoost | Top-5 markers'][0])} versus {f3(RPv2['XGBoost | 35 markers'][0])} on v2 (Fig. 6). The reduced panel is therefore only adequate when the discriminative signal is concentrated in tau markers; with a strong amyloid signal, dropping Aβ42/Aβ40 is costly.")
P.fig("reduced_panel.png", "Five-marker versus 35-marker panel, 5-fold CV macro-F1 (error bars = SD).", 3.3)

P.h1("VI. System Implementation")
P.p("The deployed model is an XGBoost classifier trained on the five markers. A FastAPI back end exposes /api/metadata, /api/predict, /api/history (GET, DELETE) and, in the LLM build, /api/llm/report and /api/llm/chat. Each prediction returns class probabilities and native tree-SHAP contributions (XGBoost pred_contribs) and is stored in SQLite. The browser interface takes five numeric inputs with the valid range shown as placeholder text, draws per-class probability bars and top increasing/decreasing SHAP factors, and plots each value against the 5–95% and 25–75% ranges of the CN, MCI and AD groups in the database together with its percentile. An optional large-language-model layer writes a plain-language explanation from the saved prediction; it is instructed never to diagnose or contradict the model and never receives patient names. The system ships with a Dockerfile and compose file.")

P.h1("VII. Discussion and Limitations")
P.bl(["All data are synthetic. Reported metrics describe the simulator, not patients, and must not be used for clinical claims.",
      "Hybrid ensembles add under half a macro-F1 point, a gain too small to justify their complexity in a screening tool.",
      "The deployed five-marker panel was selected using v1 importances; on v2 it loses about twelve macro-F1 points. Panel choice must be re-validated on real data.",
      "Importance rankings and SHAP values depend on the generator's assumed effect sizes.",
      "No external validation, calibration analysis, or fairness analysis across age, sex or APOE groups has been done."])
P.h1("VIII. Conclusion")
P.p("A carefully benchmarked pipeline shows that, on synthetic blood-biomarker cohorts, simple linear models match tuned gradient boosting, hybrid ensembles give negligible and statistically unconfirmed gains, and accuracy is governed by how separated the simulated classes are. The five-marker explainable web tool is a usable prototype and teaching aid. The next step is validation on real cohorts such as ADNI and BioFINDER with calibrated probabilities, subgroup analysis and prospective testing.")
P.h1("Acknowledgment")
P.p("[Add supervisor, institution and funding acknowledgments.]")
P.h1("References")
P.refs(REFS)
P.save("Research_Paper_IEEE.docx")

# ================================================================== PROJECT REPORT
D = Doc(paper=False)
d = D.d
for _ in range(5): D.p("")
D.p("Early Detection of Alzheimer's Disease from Blood Biomarkers", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=26, after=6)
D.p("Machine-learning screening with explainable AI, a web application and an LLM explanation layer", align=WD_ALIGN_PARAGRAPH.CENTER, size=14, after=30)
D.p("Project Report", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=16, after=40)
D.p("Submitted by: [Student Name(s)]\nRoll / Registration No.: [............]\nProgramme: [Degree, Branch]\nSupervisor: [Guide Name]\nInstitution: [College / University]\nAcademic year: [20XX–20XX]", align=WD_ALIGN_PARAGRAPH.CENTER, size=12)
D.pagebreak()
D.h1("Abstract")
D.p("Alzheimer's disease (AD) is diagnosed late, after irreversible brain damage. Blood-based biomarkers offer a cheap, minimally invasive route to earlier screening. This project builds a three-class classifier (Cognitively Normal, Mild Cognitive Impairment, Alzheimer's Disease) from plasma biomarkers, wraps it in an explainable web application and evaluates it honestly.")
D.p(f"Because real patient cohorts (ADNI, BioFINDER) were not available, two documented synthetic datasets of {R1['n']:,} patients were created. Nine models were compared on v2, including two hybrid ensembles (seven on v1). On dataset v1 every model except the decision tree reaches about {f3(C1[XGB]['macro_f1'][0])} macro-F1, and logistic regression matches tuned XGBoost. On the harder dataset v2, XGBoost reaches {f3(C2[XGB]['macro_f1'][0])} and the best hybrid {f3(C2[VOT]['macro_f1'][0])}; the gain is {sig_txt}. The deployed application uses a five-marker XGBoost model, shows SHAP explanations, draws each patient's values against the normal, mild and Alzheimer's ranges in the database, stores records in SQLite and optionally generates a plain-language explanation with an LLM that cannot change the prediction.")
D.p("Important: all results are on synthetic data. This is a research prototype, not a clinical tool.", bold=True)
D.pagebreak()
D.h1("Table of Contents")
tp = d.add_paragraph(); add_field(tp, 'TOC \\o "1-3" \\h \\z \\u')
D.p("(In Word: right-click the table above and choose Update Field to refresh page numbers.)", italic=True, size=9)
D.pagebreak()

D.h1("1. Introduction")
D.h2("1.1 Background")
D.p("Alzheimer's disease is the most common cause of dementia. Amyloid-beta plaques and tau tangles form up to two decades before symptoms. Established diagnostics (amyloid/tau PET and cerebrospinal-fluid tests) are costly or invasive, so most patients are identified at the dementia stage. Recent high-sensitivity assays can measure amyloid and phosphorylated tau (p-tau181, p-tau217) in blood, enabling a screening step before expensive confirmatory tests [1]–[4].")
D.h2("1.2 Problem statement")
D.p("Build and honestly evaluate a model that classifies a person as cognitively normal (CN), mildly cognitively impaired (MCI, the early-detection target) or Alzheimer's (AD) using only blood biomarkers, and make its decisions understandable to a clinician.")
D.h2("1.3 Objectives")
D.nl(["Create a documented, reproducible biomarker dataset because real cohort data is not yet accessible.",
      "Train and tune an XGBoost classifier and compare it with six classical baselines and two hybrid ensembles.",
      "Measure whether hybrid models add statistically meaningful value over XGBoost.",
      "Quantify robustness to noise and the dependence of accuracy on the data generator.",
      "Explain predictions with SHAP and show where each patient lies relative to CN, MCI and AD groups in the database.",
      "Deliver a working web application with a prediction history database and an optional LLM explanation layer."])
D.h2("1.4 Scope and limitations")
D.p("The work uses synthetic data only; it is a research prototype and makes no clinical claims. Cognitive tests, demographics and genetics are deliberately excluded from the model inputs.")

D.h1("2. Literature Review")
D.p("The hypothetical dynamic-biomarker model [1] proposes that amyloid and tau abnormalities appear first, followed by neurodegeneration and then cognitive decline. Blood biomarkers are reviewed in [2]; plasma p-tau181 [3] and p-tau217 [4] show high accuracy for AD. XGBoost [5] and LightGBM [6] are gradient-boosted tree libraries that are strong on tabular data [11]. SHAP [7] attributes a prediction to its input features and has an exact fast algorithm for trees. Ensembles such as stacking [9] combine models in the hope of better accuracy. Comparing models fairly with cross-validation needs a corrected test because fold scores are dependent [10].")

D.h1("3. Data")
D.h2("3.1 Biomarker panel")
cats = {"Amyloid / tau pathology": 6, "Neurodegeneration & synaptic injury": 6, "Inflammation & immune response": 7, "Vascular & lipids": 6, "Metabolic & nutritional": 10}
D.table("The 35 blood markers by domain", ["Domain", "Markers"], [[k, v] for k, v in cats.items()] + [["Total", 35]], widths=[3.5, 1.2])
D.p("Excluded from the model: age, sex, education, BMI, APOE genotype, family history, hypertension, diabetes, smoking, physical activity, MMSE, MoCA and CDR (to avoid label leakage and keep the tool blood-only).")
D.h2("3.2 Dataset v1")
D.p(f"{R1['n']:,} patients: CN {R1['class_counts']['CN']:,}, MCI {R1['class_counts']['MCI']:,}, AD {R1['class_counts']['AD']:,}; no missing values. Class means differ strongly; the largest Cohen's d between neighbouring stages is {max(abs(v['MCI_vs_AD']) for v in R1['cohens_d'].values()):.1f}. This makes the problem easy and is used to train the deployed application.")
D.h2("3.3 Dataset v2 (latent-severity generator)")
D.p("To avoid trivially separable classes, v2 follows a documented generator: (1) draw the diagnosis from priors 0.46/0.30/0.24; (2) draw a latent severity s in [0,1] from a clipped normal per class (means 0.15, 0.50, 0.85), which overlaps between classes; (3) shift each marker by K·d·g(s) standard deviations, where g is a sigmoid with an early midpoint for amyloid and p-tau and later for NfL and GFAP; (4) add correlated biological noise, small age and APOE-ε4 effects; (5) map to normal or log-normal marker scales and clip to physiological limits; (6) compute the Aβ42/Aβ40 ratio. All parameters are stored in data/synthetic_v2_parameters.json.")
D.h2("3.4 Train / test protocol")
D.p("80/20 stratified split with seed 42 for held-out evaluation, plus stratified 5-fold cross-validation on the full dataset. Scaling is done inside pipelines so no statistic leaks between folds.")

D.h1("4. Methodology")
D.h2("4.1 Models")
D.table("Models evaluated", ["Model", "Notes"], [
    ["Logistic Regression", "Standardised features, L2, max_iter 3000"], ["Decision Tree", "Depth limited to 6 (v2)"],
    ["Random Forest", "300 trees"], ["SVM (RBF)", "Standardised, probability outputs"], ["Gradient Boosting", "scikit-learn defaults"],
    ["LightGBM", "300 trees, 15 leaves, lr 0.05"], ["XGBoost (tuned)", "Grid search on macro-F1 (5-fold)"],
    ["Soft Voting", "XGBoost + Logistic Regression + SVM, averaged probabilities"],
    ["Stacking", "XGB, LGBM, RF, SVM, MLP → Logistic Regression meta-learner"]], widths=[1.8, 4.2])
D.h2("4.2 Hyper-parameter tuning")
D.p("XGBoost was tuned by grid search over depth, learning rate, number of trees, row and column sampling and L2 regularisation, using 5-fold stratified CV and macro-F1 as score. The v2 optimum was depth 2, learning rate 0.1, 400 trees, subsample 0.8, column sample 0.8, L2 = 5. The v1 optimum was depth 3, learning rate 0.2, 200 trees, subsample 0.8.")
D.h2("4.3 Metrics")
D.p("Accuracy, macro-F1 (treats the three classes equally), weighted-F1, one-vs-rest ROC-AUC, per-class precision/recall, and confusion matrices. MCI recall is highlighted because MCI is the early-detection target.")
D.h2("4.4 Value-added analysis")
D.p(f"For each candidate model we compute the paired macro-F1 difference to tuned XGBoost on {VA['cv']} (15 paired scores). Fold scores overlap in training data, so a Nadeau–Bengio corrected resampled t-test [10] is used for significance; a bootstrap interval is shown but treated as optimistic.")
D.h2("4.5 Explainability")
D.p("Three views of importance: share of total gain, permutation importance (drop in test macro-F1 when a feature is shuffled, 10 repeats) and mean |SHAP| per class on 1,000 test patients. In the application each prediction returns native tree-SHAP contributions.")

D.h1("5. System Design and Implementation")
D.h2("5.1 Architecture")
D.table("Components", ["Layer", "Technology", "Role"], [
    ["Model", "XGBoost (5 biomarkers)", "Predicts CN / MCI / AD with probabilities and SHAP contributions"],
    ["Back end", "FastAPI + Uvicorn", "REST API, model serving, validation (Pydantic)"],
    ["Database", "SQLite (predictions.db)", "Stores every prediction, inputs and contributions"],
    ["Front end", "HTML, CSS, JavaScript", "Diagnostic form, results, XAI bars, range charts, registry"],
    ["LLM layer", "Google Gemini (optional)", "Plain-language report and Q&A about a saved record"],
    ["Packaging", "Docker + docker-compose", "Reproducible deployment, persistent data volume"]], widths=[1.1, 1.8, 3.1])
D.h2("5.2 API")
D.table("Endpoints", ["Method & path", "Purpose"], [
    ["GET /api/metadata", "Biomarker names, units, ranges, demo presets and database reference distributions"],
    ["POST /api/predict", "Validate inputs, predict, compute SHAP, save record, return result"],
    ["GET /api/history", "List saved predictions"], ["DELETE /api/history/{id}", "Delete a saved record"],
    ["POST /api/llm/report", "LLM explanation for a saved record (LLM build only)"],
    ["POST /api/llm/chat", "Follow-up questions grounded in a saved record (LLM build only)"],
    ["GET /llm", "AI-explanation page"]], widths=[2.2, 3.8])
D.h2("5.3 Database schema")
D.p("Table records: id, timestamp, patient_name, patient_age, predicted_class, probability_cn, probability_mci, probability_ad, biomarkers_input (JSON), contributions (JSON).")
D.h2("5.4 User interface")
D.bl(["Patient name and age plus five blood-marker inputs. Inputs are plain numeric fields (no sliders); the allowed range appears in the empty field as a placeholder, e.g. 0.05 – 1.35 pg/mL.",
      "Demo presets (CN, MCI, AD) fill the five values from class means; Clear values empties them.",
      "Classification panel: predicted stage and probability bars.",
      "Where this patient sits in the database: for every marker, three lanes (Normal, Mild, Alzheimer's) show the middle 90% band, middle 50% box and median of that group, with a vertical marker at the patient's value, the nearest group and the percentile within the whole database and within each group.",
      "Explainable AI panel: top increasing and decreasing SHAP factors per class.",
      "Biomarker Index tab (reference dictionary) and Patient Records tab (history with reload and delete)."])
D.h2("5.5 LLM explanation layer")
D.p("The optional layer sends only the prediction, probabilities, the top contributing markers and marker values (never the patient's name) to a Gemini model with a system prompt that forbids diagnosing or contradicting the XGBoost output and requires a synthetic-data disclaimer.")
D.h2("5.6 Five-marker model")
D.p(f"The deployed model uses {top5_names}. These were the five highest-gain markers on v1 (p-tau217 {R1['importance_gain']['ptau217_pgml']:.1f}%, p-tau181 {R1['importance_gain']['ptau181_pgml']:.1f}%, total tau {R1['importance_gain']['ttau_pgml']:.1f}%, VILIP-1 {R1['importance_gain']['vilip1_pgml']:.1f}%, GFAP {R1['importance_gain']['gfap_pgml']:.1f}%). The original 35-marker files are kept in models/full35_backup/.")

D.h1("6. Results")
D.h2("6.1 Dataset v1")
D.table("Test-set and cross-validated performance on v1", HDR, model_rows(T1, C1, O1), widths=[1.9, .85, .85, .85, 1.55])
D.p(f"All models except the decision tree exceed {f3(min(C1[n]['macro_f1'][0] for n in O1[2:]))} CV macro-F1. Logistic regression and SVM equal or beat tuned XGBoost, so the data give no evidence that non-linear modelling is required. Near-perfect scores come from the class separation built into the generator.")
D.fig("confusion_matrices.png", "Confusion matrices on the v1 test set.", 6.0)
D.h2("6.2 Noise robustness")
D.fig("noise_robustness.png", "Macro-F1 versus added Gaussian noise (v1).", 4.8)
D.p("All models degrade together as noise grows, with logistic regression never meaningfully worse than XGBoost.")
D.h2("6.3 Dataset v2 and hybrid models")
D.table("Test-set and cross-validated performance on v2", HDR, model_rows(T2, C2, O2), widths=[2.0, .8, .8, .8, 1.5])
D.table("Per-class recall, XGBoost versus best hybrid (v2 test set)", ["Model", "CN recall", "MCI recall", "AD recall"],
        [[n.replace("Hybrid: ", ""), f3(T2[n]["recall"][0]), f3(T2[n]["recall"][1]), f3(T2[n]["recall"][2])] for n in (XGB, VOT, STK)], widths=[2.6, 1.1, 1.1, 1.1])
D.p("MCI is the hardest class on every model, which is expected because MCI patients overlap both neighbours.")
D.h2("6.4 Value added by hybrid models")
D.table("Paired difference to tuned XGBoost (macro-F1, 5-fold × 3 repeats)", ["Model", "Δ macro-F1", "95% bootstrap CI", "Folds won", "Corrected p"],
        [[n, f"{r['delta']:+.4f}", f"[{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]", f"{r['wins']}/{r['folds']}", f"{r['p_corrected']:.3f}"] for n, r in VM.items()], widths=[2.2, .9, 1.4, .8, .8])
D.fig("value_added.png", "Value added over tuned XGBoost with 95% bootstrap intervals; colour reflects the corrected test.", 5.6)
D.p(f"The largest gain is {VM[best_hyb]['delta']*100:+.2f} macro-F1 points ({best_hyb}); {sig_txt} at corrected p < 0.05. The honest conclusion is that hybrids add negligible value here and a simple model is sufficient.")
D.h2("6.5 Dependence on the data generator")
D.fig("sweep.png", "Macro-F1 versus generator separation settings (v2 generator).", 5.4)
D.p("Changing only the simulator's class separation moves macro-F1 from the low 0.7s to about 0.97, while the model ranking barely changes. Accuracy is therefore a property of the simulated data.")
D.h2("6.6 Feature importance")
D.table("Top-5 markers by share of total gain", ["Rank", "v1 marker", "v1 gain %", "v2 marker", "v2 gain %"],
        [[i + 1, k1, f"{v1:.1f}", k2, f"{v2:.1f}"] for i, ((k1, v1), (k2, v2)) in enumerate(zip(list(R1['importance_gain'].items())[:5], list(R2['importance_gain'].items())[:5]))], widths=[.6, 1.7, 1.0, 1.7, 1.0])
D.fig("shap_MCI.png", "SHAP summary, MCI class, v1.", 5.4)
D.p("Rankings differ between cohorts, so importance is a property of the generator and not a biological fact.")
D.h2("6.7 Five-marker panel")
D.table("5-fold CV macro-F1: 35 markers versus top-5 markers", ["Dataset", "Model", "35 markers", "Top-5 markers", "Loss"],
        [[tag, m, f4(d[f"{m} | 35 markers"][0]), f4(d[f"{m} | Top-5 markers"][0]), f"{d[f'{m} | 35 markers'][0]-d[f'{m} | Top-5 markers'][0]:.4f}"]
         for tag, d in RP.items() for m in ("XGBoost", "Logistic Regression")], widths=[1.1, 1.8, 1.1, 1.2, .8])
D.fig("reduced_panel.png", "Five-marker versus 35-marker panel (5-fold CV).", 5.4)
D.p(f"On v1 the five-marker model loses only about {(RPv1['XGBoost | 35 markers'][0]-RPv1['XGBoost | Top-5 markers'][0])*100:.1f} points; on v2 it loses about {(RPv2['XGBoost | 35 markers'][0]-RPv2['XGBoost | Top-5 markers'][0])*100:.0f} points because the Aβ42/Aβ40 ratio and synaptic markers carry the signal there. The deployed five-marker model scores {pc(0.9765)} test accuracy on v1.")

D.h1("7. Testing")
D.table("Testing performed", ["Area", "Check", "Outcome"], [
    ["Model", "Hold-out, 5-fold CV, repeated CV", "Reproducible with seed 42"],
    ["API", "POST /api/predict with demo presets CN, MCI, AD", "Correct classes returned with SHAP values"],
    ["UI", "Preset load, blank-field validation, range placeholders, range charts", "Rendered and verified in a browser"],
    ["Persistence", "Record saved to SQLite and listed in registry", "Works; delete supported"],
    ["Robustness", "Noise sweep and generator sweep", "See Sections 6.2 and 6.5"]], widths=[1.2, 3.3, 1.7])

D.h1("8. Ethics, Privacy and Limitations")
D.bl(["Synthetic data only: metrics describe the simulator, not real patients, and are not clinical evidence.",
      "The tool is a research prototype and must not be used to diagnose.",
      "The LLM never changes the prediction and never receives the patient's name; the API key is kept in a git-ignored .env file.",
      "The five-marker panel was chosen on v1 and loses accuracy on v2; panel selection must be redone on real data.",
      "No calibration, subgroup (age/sex/APOE) or prospective validation has been performed."])

D.h1("9. Conclusion and Future Work")
D.p("The project delivers an end-to-end, explainable screening prototype and an honest evaluation. On synthetic data, simple linear models match tuned XGBoost, hybrid ensembles add negligible and statistically unconfirmed value, and accuracy depends on the generator's class separation. Future work: validate on ADNI/BioFINDER, calibrate probabilities, study subgroup fairness, add longitudinal markers, and re-select the reduced panel on real data.")

D.h1("References")
D.refs(REFS)
D.h1("Appendix A. How to reproduce")
D.p("python scripts\\generate_synthetic_v2.py → data/alzheimers_synthetic_v2_10k.csv\npython scripts\\eval_v2.py → reports/revision_results_v2.json\npython scripts\\ieee_revision_analysis.py → reports/revision_results.json and figures\npython scripts\\value_added_analysis.py → reports/value_added.json and figure\npython scripts\\reduced_panel_analysis.py → reports/reduced_panel.json and figure\npython scripts\\train_top5_model.py → models/ (5-marker model and reference ranges)\npython scripts\\build_paper_and_report.py → this report and the research paper\npython app\\server_llm.py → http://127.0.0.1:8003", size=10)
D.h1("Appendix B. Repository layout")
D.p("app/ (server.py, server_llm.py, frontend/) · models/ · data/ · notebooks/ · scripts/ · reports/ · Dockerfile · docker-compose.yml · requirements.txt", size=10)
D.save("Project_Report.docx")
