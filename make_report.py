import json, pandas as pd
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

A="artifacts/"; F="figures/"
M=json.load(open(A+"metrics.json")); cv=pd.read_csv(A+"cv_metrics.csv"); te=pd.read_csv(A+"test_metrics.csv")
cal=pd.read_csv(A+"calibration_oof.csv"); au=pd.read_csv(A+"zero_audit.csv")
bo=pd.read_csv(A+"bands_oof_train.csv"); bt=pd.read_csv(A+"bands_test.csv")
cm=pd.read_csv(A+"capacity_model_oof.csv"); cg=pd.read_csv(A+"capacity_glucose_oof.csv"); ct=pd.read_csv(A+"capacity_model_test.csv")
ab=pd.read_csv(A+"ablation.csv"); st=pd.read_csv(A+"stress_missingness.csv"); sg=pd.read_csv(A+"subgroups_oof.csv")
co=pd.read_csv(A+"lr_coefficients.csv"); pi=pd.read_csv(A+"permutation_importance_test.csv")
tl, th = M["thresholds"]["t_low"], M["thresholds"]["t_high"]
ci=M["final_test_bootstrap_95ci"]; sh=M["robustness"]["age_shift"]; sel=M["selection"]

d=Document()
sec=d.sections[0]; sec.left_margin=sec.right_margin=Inches(1); sec.top_margin=sec.bottom_margin=Inches(0.9)
s=d.styles["Normal"]; s.font.name="Calibri"; s.font.size=Pt(11); s.paragraph_format.space_after=Pt(6)
for n,sz in [("Heading 1",16),("Heading 2",13)]:
    h=d.styles[n]; h.font.name="Calibri"; h.font.size=Pt(sz); h.font.color.rgb=RGBColor(0x1F,0x3A,0x5F); h.font.bold=True
    h.element.rPr.rFonts.set(qn("w:asciiTheme"),"minorHAnsi") if False else None
def P(t,b=False,i=False):
    p=d.add_paragraph(); r=p.add_run(t); r.bold=b; r.italic=i; return p
def B(t,bold_lead=None):
    p=d.add_paragraph(style="List Bullet")
    if bold_lead: p.add_run(bold_lead).bold=True
    p.add_run(t); return p
def shade(c,hexc):
    tc=c._tc.get_or_add_tcPr(); sh_=OxmlElement("w:shd"); sh_.set(qn("w:val"),"clear"); sh_.set(qn("w:fill"),hexc); tc.append(sh_)
def T(df,widths=None,fs=9):
    t=d.add_table(rows=1,cols=len(df.columns)); t.style="Table Grid"; t.alignment=WD_TABLE_ALIGNMENT.CENTER
    for j,c in enumerate(df.columns):
        cell=t.rows[0].cells[j]; cell.text=""; r=cell.paragraphs[0].add_run(str(c)); r.bold=True; r.font.size=Pt(fs); shade(cell,"DCE6F1")
    for _,row in df.iterrows():
        cs=t.add_row().cells
        for j,v in enumerate(row):
            cs[j].text=""; r=cs[j].paragraphs[0].add_run(f"{v:.3f}" if isinstance(v,float) else str(v)); r.font.size=Pt(fs)
    if widths:
        for row in t.rows:
            for j,w in enumerate(widths): row.cells[j].width=Inches(w)
    d.add_paragraph().paragraph_format.space_after=Pt(2); return t
def IMG(f,cap,w=6.3):
    d.add_picture(F+f,width=Inches(w)); d.paragraphs[-1].alignment=WD_ALIGN_PARAGRAPH.CENTER
    p=d.add_paragraph(); r=p.add_run(cap); r.italic=True; r.font.size=Pt(9); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
def H1(t): d.add_heading(t,1)
def H2(t): d.add_heading(t,2)
f2=lambda x:f"{x:.2f}"
def g(df,model,op,col,src=None):
    return df[(df.model==model)&(df.operating_point==op)].iloc[0][col]

# ---------------- title
t=d.add_paragraph(); t.alignment=WD_ALIGN_PARAGRAPH.CENTER
r=t.add_run("Diabetes Risk Stratification and Follow-up Prioritisation"); r.bold=True; r.font.size=Pt(22); r.font.color.rgb=RGBColor(0x1F,0x3A,0x5F)
t=d.add_paragraph(); t.alignment=WD_ALIGN_PARAGRAPH.CENTER
t.add_run("UX25CS635A Supervised Machine Learning - Classification · Mini Project (Problem 7)\nDept. of CSE, PES University").italic=True
t=d.add_paragraph(); t.alignment=WD_ALIGN_PARAGRAPH.CENTER; t.add_run("Name: ____________________    SRN: ____________________").font.size=Pt(10)

H1("Abstract")
P(f"A public-health team can follow up only a fraction of the people it screens. Instead of merely predicting a diabetes diagnosis, this project builds a "
  f"calibrated risk-ranking system on the Pima Indians Diabetes dataset (n = {M['n_rows']}, prevalence {100*M['prevalence']:.1f}%). Zero-coded "
  f"clinical values are audited and treated as missing, four classifiers (logistic regression, RBF-SVM, random forest, gradient boosting) are tuned with leakage-safe "
  f"repeated cross-validation on PR-AUC and probability-calibrated, and the final model is turned into Low / Medium / High bands whose thresholds come from explicit "
  f"recall and precision targets. On the held-out test set the Low band ({bt.iloc[0]['share_of_people_%']:.0f}% of people) contains only {int(bt.iloc[0].cases)} of 54 cases, "
  f"and following up the top 25% of people by risk finds about half of all cases with roughly three of four follow-ups being true cases. No model was significantly better than "
  f"logistic regression, so the interpretable model was chosen. Robustness tests show the model is sensitive to age-distribution shift, and subgroup analysis shows older and obese women carry a "
  f"much higher false-positive burden. The system is a prioritisation aid, not a diagnostic tool.")

# ---------------- 1
H1("1. Problem formulation and intended use")
B(" public-health programme staff who must decide whom to invite first for confirmatory testing (fasting glucose / OGTT / HbA1c).","Intended user:")
B(" Outcome = 1 if the woman was diagnosed with diabetes (WHO criteria, from a 2-hour OGTT) within the study.","Prediction target:")
B(" rank people by calibrated risk, assign a priority band, and choose how many to follow up given a capacity limit - not to diagnose.","Intended decision:")
B(" PR-AUC (class prevalence 35% and the cost of false positives make it more informative than accuracy), recall, specificity, confusion matrices, calibration "
  "(Brier score, ECE, reliability curves) and risk-band analysis, as required by the brief.","Evaluation:")
P("Because follow-up is resource-limited, a missed case (false negative) and a wasted follow-up (false positive) have different costs. We therefore report results "
  "at several operating points rather than one accuracy number, and let the decision-maker pick a capacity (Section 8).")

# ---------------- 2
H1("2. Dataset and data-quality report")
P("The Pima Indians Diabetes dataset (NIDDK) contains 768 women aged 21+ of Pima Indian heritage with eight predictors: Pregnancies, plasma Glucose (2-h OGTT), diastolic BloodPressure, "
  "SkinThickness (triceps), serum Insulin (2-h), BMI, DiabetesPedigreeFunction (a family-history score) and Age. There are no duplicate rows.")
H2("2.1 Zero-coded measurements")
P("Zero is a valid value for Pregnancies but physiologically impossible for glucose, blood pressure, skin-fold thickness, insulin and BMI; the file uses it as a missing-value code.")
a=au.copy(); a=a[["feature","zeros","zero_pct","zero_is_invalid","median_nonzero","max"]]; a.columns=["Feature","# zeros","% zeros","0 impossible?","Median (non-zero)","Max"]
T(a,[1.9,0.7,0.7,1.0,1.2,0.7])
IMG("01_missingness.png","Figure 1. Share of impossible zeros per feature and co-missingness. Insulin is missing for 48.7% of women and SkinThickness for 29.6%.",6.2)
P(f"Only {M['complete_case_rows']} of {M['n_rows']} rows are complete, so deleting incomplete rows would discard half the data. Missingness is also not obviously random: "
  f"the diabetes rate is {100*M['outcome_rate_by_missing']['SkinThickness']['missing']:.0f}% when skin-fold is missing versus {100*M['outcome_rate_by_missing']['SkinThickness']['present']:.0f}% when recorded, "
  f"and {100*M['outcome_rate_by_missing']['BloodPressure']['missing']:.0f}% versus {100*M['outcome_rate_by_missing']['BloodPressure']['present']:.0f}% for blood pressure (small groups, so only suggestive).")
H2("2.2 Cleaning and imputation decisions")
B(" zeros in the five features above become NaN; Pregnancies = 0 is kept.","Recode:")
B(" median imputation plus a binary 'was missing' indicator per affected feature, fitted inside every training fold (the imputer never sees validation or test rows). "
  "The median is robust to the right-skewed Insulin (range 14-846). Indicators let the model learn whether 'not measured' carries signal, at the privacy/fairness cost discussed in Section 11.","Impute:")
B(" an ablation (Section 9.1) compares median, mean, KNN, complete-case and naive zero-as-value handling; all differ by less than 0.01 PR-AUC, well inside the fold-to-fold SD of about 0.06. The simple method is therefore justified.","Check:")
IMG("02_distributions.png","Figure 2. Feature distributions by outcome after treating zeros as missing. Glucose separates the classes most clearly.",6.3)

# ---------------- 3
H1("3. Leakage-safe experimental design")
sp=M["split"]
B(f" stratified 80/20 split (seed 42): {sp['train']} training rows ({sp['train_pos']} positives) and {sp['test']} test rows ({sp['test_pos']} positives). The test set is used once, for the final report.","Split:")
B(" every transformation (zero→NaN, imputation, scaling), the classifier and the calibrator live in one scikit-learn Pipeline that is re-fit inside each cross-validation fold.","Pipeline:")
B(" randomised search, 5-fold × 2 repeats stratified CV, scoring PR-AUC (average precision), training set only.","Tuning:")
B(" calibration is nested inside the pipeline (CalibratedClassifierCV, 5 inner folds); risk-band thresholds are chosen on out-of-fold (OOF) training predictions, never on the test set.","Calibration/thresholds:")
B(" 614 rows give 5-fold OOF predictions for every model, so most comparisons use OOF numbers (n = 614, 214 positives); the test set (154 rows, 54 positives) is a final sanity check with wide uncertainty.","Small-data note:")

# ---------------- 4
H1("4. Baseline and comparative models, tuning evidence")
P("Two baselines (prevalence-only, and logistic regression on glucose alone - a realistic 'simple clinical rule') are compared with four tuned classifiers. Tuned hyper-parameters:")
bp=M["best_params"]
T(pd.DataFrame({"Model":list(bp),"Best hyper-parameters (CV on PR-AUC)":[", ".join(f"{k}={v}" for k,v in x.items()) for x in bp.values()],"Calibration":[M["best_calibration"][k] for k in bp]}),[1.5,3.8,0.9])
c=cv[cv.operating_point=="thr=0.50"][["model","pr_auc","roc_auc","recall","specificity","precision","brier","ece"]]
c.columns=["Model","PR-AUC","ROC-AUC","Recall","Spec.","Precision","Brier","ECE"]
P("Table 4.1 - out-of-fold results on the training set (n = 614), probability threshold 0.50, after calibration.",i=True)
T(c,[1.6,0.7,0.7,0.65,0.65,0.75,0.6,0.55],8.5)
P(f"All four classifiers reach PR-AUC 0.70-0.73 against 0.70 for glucose alone, and the gain over the glucose-only rule is modest. The best OOF PR-AUC belongs to {sel['best_by_oof_pr_auc']}, "
  f"+{sel['diff_vs_LR']:.3f} over logistic regression, but a paired bootstrap gives a 95% CI of [{sel['diff_ci95'][0]:.3f}, {sel['diff_ci95'][1]:.3f}] for that difference, which includes zero. "
  f"By a parsimony rule (keep the simpler model unless the advantage is statistically distinguishable) we select {M['final_model']}: it is interpretable, stable and cheap to audit.")
IMG("10_validation_curve.png","Figure 3. Validation curve for logistic regression: training and validation PR-AUC are close across C, with a flat optimum around C = 0.1-1, so the model is not overfitting.",4.3)
IMG("09_learning_curve.png","Figure 4. Learning curve of the final calibrated model. The validation score is still rising slowly at 614 rows: more data would help.",4.3)

# ---------------- 5
H1("5. Probability calibration")
P("Raw scores from class-weighted logistic regression, SVMs and random forests are not probabilities, and risk bands only make sense if a score of 0.3 means 'about 30% of such people have diabetes'. "
  "Each tuned pipeline was wrapped in Platt (sigmoid) and isotonic calibration; the method with the lowest OOF Brier score was kept.")
cc=cal.pivot(index="model",columns="calibration",values=["brier","ece"]).round(3); cc.columns=[f"{a_} ({b_})" for a_,b_ in cc.columns]; cc=cc.reset_index()
cc=cc[["model","brier (none)","brier (sigmoid)","brier (isotonic)","ece (none)","ece (sigmoid)","ece (isotonic)"]]; cc.columns=["Model","Brier raw","Brier sigm.","Brier iso.","ECE raw","ECE sigm.","ECE iso."]
T(cc,[1.6,0.8,0.8,0.8,0.8,0.8,0.8],8.5)
IMG("04_calibration.png","Figure 5. Reliability curves (dashed = before, solid = after calibration), Brier score and ECE for each calibration method (out-of-fold).",6.5)
lr_raw=cal[(cal.model=="Logistic Regression")&(cal.calibration=="none")].iloc[0]; lr_s=cal[(cal.model=="Logistic Regression")&(cal.calibration=="sigmoid")].iloc[0]
P(f"For logistic regression, calibration cut ECE from {lr_raw.ece:.3f} to {lr_s.ece:.3f} and Brier from {lr_raw.brier:.3f} to {lr_s.brier:.3f} (class weighting had shifted probabilities upward). "
  "Gradient boosting was already nearly calibrated. On the small test set the final model's ECE is higher (Section 6), which we attribute largely to sampling noise but flag as a caveat.")

# ---------------- 6
H1("6. Held-out test evaluation")
t5=te[te.operating_point=="thr=0.50"][["model","pr_auc","roc_auc","recall","specificity","precision","brier","ece","tp","fp","fn","tn"]]
t5.columns=["Model","PR-AUC","ROC-AUC","Recall","Spec.","Prec.","Brier","ECE","TP","FP","FN","TN"]
P("Table 6.1 - test set (n = 154), threshold 0.50.",i=True); T(t5,[1.5,0.6,0.6,0.55,0.5,0.5,0.5,0.5,0.35,0.35,0.35,0.35],8)
t6=te[te.operating_point!="thr=0.50"][["model","recall","specificity","precision","tp","fp","fn","tn"]]
t6.columns=["Model","Recall","Spec.","Prec.","TP","FP","FN","TN"]
P(f"Table 6.2 - test set at the screen-in threshold {tl:.2f} (people at or above it are followed up).",i=True); T(t6,[1.8,0.7,0.7,0.7,0.5,0.5,0.5,0.5],8.5)
IMG("03_pr_curves.png","Figure 6. Precision-recall curves, out-of-fold (left) and held-out test (right).",6.4)
IMG("05_confusion_bands.png","Figure 7. Confusion matrices of the final model at two thresholds, and risk band versus outcome (test).",6.4)
P(f"Final model on test: PR-AUC {g(te,M['final_model'],'thr=0.50','pr_auc'):.3f} (95% bootstrap CI {ci['pr_auc'][0]:.2f}-{ci['pr_auc'][1]:.2f}), ROC-AUC {g(te,M['final_model'],'thr=0.50','roc_auc'):.3f} "
  f"({ci['roc_auc'][0]:.2f}-{ci['roc_auc'][1]:.2f}), Brier {g(te,M['final_model'],'thr=0.50','brier'):.3f}. At threshold 0.50 it finds only {100*g(te,M['final_model'],'thr=0.50','recall'):.0f}% of cases "
  f"(specificity {100*g(te,M['final_model'],'thr=0.50','specificity'):.0f}%) - unsuitable for screening, where missing cases is costly. At the screen-in threshold {tl:.2f} recall rises to "
  f"{100*g(te,M['final_model'],'thr=t_low (screen-in)','recall'):.0f}% (CI {100*ci['recall_at_tlow'][0]:.0f}-{100*ci['recall_at_tlow'][1]:.0f}%) with specificity {100*g(te,M['final_model'],'thr=t_low (screen-in)','specificity'):.0f}% "
  f"(CI {100*ci['specificity_at_tlow'][0]:.0f}-{100*ci['specificity_at_tlow'][1]:.0f}%). The test ECE is {g(te,M['final_model'],'thr=0.50','ece'):.3f} (CI {ci['ece'][0]:.2f}-{ci['ece'][1]:.2f}); even the constant "
  f"prevalence baseline scores {g(te,'Prevalence baseline','thr=0.50','ece'):.3f} on 154 rows, so binned ECE is noisy at this size and the OOF values (n = 614) are more trustworthy. "
  "The test ranking of models differs from the OOF ranking (e.g. SVM first, gradient boosting last), another sign that differences between the four models are within noise.")

# ---------------- 7
H1("7. Risk bands and threshold justification")
P(f"Bands are defined by explicit targets applied to OOF training predictions of the calibrated final model:")
B(f" the largest threshold such that people at or above it still contain at least 95% of all cases → Low if risk < {tl:.3f}. A person in the Low band therefore has a small chance of being a missed case.","Low / Medium cut-off:")
B(f" the lowest threshold above which the observed precision is still at least 65% (with at least 15 people) → High if risk ≥ {th:.3f}.","Medium / High cut-off:")
P("Table 7.1 - bands on OOF training predictions (thresholds were set here).",i=True)
def bandt(b):
    x=b.copy(); x.columns=["Band","People","% people","Cases","Observed %","Predicted %","% of all cases"]; return x.round(1)
T(bandt(bo),[0.8,0.7,0.8,0.7,0.9,0.9,1.1])
P("Table 7.2 - same bands on the held-out test set.",i=True); T(bandt(bt),[0.8,0.7,0.8,0.7,0.9,0.9,1.1])
IMG("07_threshold_bands.png","Figure 8. Recall, precision, specificity and share flagged as functions of the threshold; dotted lines mark the band cut-offs.",5.6)
P(f"Observed diabetes rates rise monotonically across bands (OOF: {bo.iloc[0]['observed_rate_%']:.0f}% → {bo.iloc[1]['observed_rate_%']:.0f}% → {bo.iloc[2]['observed_rate_%']:.0f}%; test: {bt.iloc[0]['observed_rate_%']:.0f}% → {bt.iloc[1]['observed_rate_%']:.0f}% → {bt.iloc[2]['observed_rate_%']:.0f}%) "
  f"and the mean predicted risk of the Low and High bands matches reality reasonably. The test Medium band shows 40% observed versus 26% predicted, but it contains only 40 people (16 cases), so this is within sampling error. "
  f"The Low band holds {bo.iloc[0]['share_of_people_%']:.0f}% of OOF people and {bo.iloc[0]['share_of_all_cases_%']:.1f}% of cases; on test it holds {bt.iloc[0]['share_of_people_%']:.0f}% of people and {int(bt.iloc[0].cases)} of 54 cases. "
  "The 95%/65% targets are policy parameters, not facts: the Streamlit app lets a user change them and see the bands move.")

# ---------------- 8
H1("8. Recall versus false-positive workload under follow-up capacity")
P("People are ranked by calibrated risk and the top k% are followed up. Table 8.1 shows what each capacity buys (OOF, n = 614, 214 cases, 400 non-cases), compared with ranking by glucose alone.")
rows=[]
for f in [.10,.20,.25,.30,.40,.50,.60]:
    m_=cm[abs(cm.capacity_frac-f)<1e-6].iloc[0]; g_=cg[abs(cg.capacity_frac-f)<1e-6].iloc[0]
    rows.append({"Capacity":f"{int(f*100)}%","Followed up":int(m_.followed_up),"Cases found":int(m_.tp),"Recall":m_.recall,"False pos.":int(m_.fp),"Precision":m_.precision,"FP per case":m_.fp_per_tp,"Glucose-only recall":g_.recall})
T(pd.DataFrame(rows),[0.8,0.8,0.8,0.7,0.8,0.8,0.8,1.0],8.5)
IMG("08_capacity.png","Figure 9. Recall and false-positive count versus follow-up capacity (OOF).",6.3)
r25=cm[abs(cm.capacity_frac-.25)<1e-6].iloc[0]; r40=cm[abs(cm.capacity_frac-.40)<1e-6].iloc[0]; r70=cm[abs(cm.capacity_frac-.70)<1e-6].iloc[0]
P(f"With capacity for 25% of people, the model finds {100*r25.recall:.0f}% of cases and {100*r25.precision:.0f}% of follow-ups are true cases ({r25.fp_per_tp:.2f} false positives per case). At 40% capacity recall is {100*r40.recall:.0f}% and precision {100*r40.precision:.0f}%. "
  f"Reaching ~95% recall requires following up about 70% of the population, at roughly {r70.fp_per_tp:.1f} false positives per case; this is why the Low band, which excludes the lowest-risk third, is the practical safety net. "
  "The model beats the glucose-only ranking mainly between 25% and 60% capacity (e.g. recall 55% vs 51% at 25%); below 15% both rank essentially the same people. "
  f"On the test set the same pattern holds (25% capacity: recall {100*ct[abs(ct.capacity_frac-.25)<1e-6].iloc[0].recall:.0f}%, precision {100*ct[abs(ct.capacity_frac-.25)<1e-6].iloc[0].precision:.0f}%). "
  "Because the dataset prevalence (35%) is far above most populations, the app's capacity planner lets users set their own prevalence; recall and false-positive rate are carried over, but precision and absolute workload change.")

# ---------------- 9
H1("9. Robustness, distribution shift and error analysis")
H2("9.1 Imputation and feature ablations")
a2=ab.copy(); a2.columns=["Setting","PR-AUC (mean, 5×3 CV)","SD"]; T(a2,[3.9,1.4,0.7],8.5)
P("Imputation strategy hardly matters (0.732-0.742, SD ≈ 0.06). Removing the two most-missing, least-informative columns (Insulin, SkinThickness) does not hurt, "
  "so a deployed form could drop them and avoid collecting them. Removing Age and Pregnancies is the only change that lowers performance (0.724 vs 0.737), still within one SD.")
H2("9.2 Additional missingness at deployment time")
s2=st.copy(); s2.columns=["Extra values blanked","PR-AUC","Recall @ screen-in","Brier"]; T(s2,[1.5,1,1.4,1])
IMG("12_missingness_stress.png","Figure 10. Effect of blanking additional clinical values at test time (mean of 30 random draws).",4.2)
P("PR-AUC falls from 0.68 to 0.59 and Brier rises as more values are blanked; recall at the screen-in threshold stays near 96-97%, so degradation appears mainly as lower ranking quality and more false positives, not as missed cases.")
H2("9.3 Age distribution shift")
P(f"No time or location field exists, so temporal/geographic validation is impossible. As a stand-in we trained on women aged ≤30 (n = {sh['n_train_young']}) and evaluated on a random half of women over 40 (n = {sh['n_eval_over40']}, prevalence {100*sh['eval_prevalence']:.0f}%), against a control trained on the same number of randomly drawn rows (15 repeats). This is a diagnostic experiment on the full dataset and is not used for model selection.")
a_=sh["trained_on_age<=30"]; c_=sh["control_random_same_size"]
T(pd.DataFrame({"Metric":["PR-AUC","Recall @ screen-in","Brier","Mean predicted risk"],"Trained on age ≤30":[a_["pr_auc"],a_["recall_at_tlow"],a_["brier"],a_["mean_pred"]],"Control (random rows)":[c_["pr_auc"],c_["recall_at_tlow"],c_["brier"],c_["mean_pred"]]}),[2,1.6,1.8])
P(f"The shifted model ranks slightly worse (PR-AUC {a_['pr_auc']:.2f} vs {c_['pr_auc']:.2f}) and is badly over-confident: its mean predicted risk is {a_['mean_pred']:.2f} against {sh['eval_prevalence']:.2f} observed, and Brier worsens from {c_['brier']:.2f} to {a_['brier']:.2f}. "
  "Calibration therefore does not transfer across age structure; a model must be recalibrated on local data. (Single split with n = 97: indicative only.)")
H2("9.4 Subgroup error analysis (OOF, threshold " + f"{tl:.2f})")
s3=sg[["group","level","n","prevalence","recall_at_tlow","specificity_at_tlow","flag_rate","mean_pred","observed"]].copy()
s3.columns=["Group","Level","n","Prevalence","Recall","Specificity","Flag rate","Mean pred.","Observed"]; T(s3,[0.9,1.1,0.5,0.8,0.7,0.8,0.7,0.8,0.7],8)
IMG("11_subgroups.png","Figure 11. Subgroup recall/specificity and calibration-in-the-large (OOF).",6.2)
P("Recall is at least 0.85 in every subgroup, and predicted and observed rates are close in most groups, so calibration-in-the-large holds by subgroup, within a few points (the exception is BMI < 25: 14.5% predicted versus 7.9% observed). However, specificity collapses for older women (9% for age >45, where 94% are flagged) and for BMI ≥ 30 (28%): "
  "these groups bear most of the unnecessary follow-ups. The model behaves partly as an age/BMI screening rule. The BMI < 25 group has only about 7 cases, so its 86% recall is very uncertain.")
H2("9.5 Misclassification patterns")
P("Medians of OOF predictions at the screen-in threshold (training set): the 10 false negatives have a median glucose of 106 mg/dL versus 144 for correctly caught cases and 96 for true negatives, with BMI (32) and age (30) similar to caught cases - on glucose they look like non-cases, and the dataset holds no other information that separates them. "
  "The 217 false positives have median glucose 122 (true negatives: 96), BMI 34 (27) and 4 pregnancies (2): the model flags a broad middle group with moderately raised glucose and high BMI. This is expected at a deliberately low threshold and matches Section 9.4. Individual case review was not performed.")

# ---------------- 10
H1("10. Interpretation")
IMG("06_interpretation.png","Figure 12. Permutation importance on the test set (left) and standardised coefficients of logistic regression (right).",6.4)
gl=co[co.feature=="Glucose"].iloc[0]; bm=co[co.feature=="BMI"].iloc[0]
P(f"Glucose dominates: shuffling it drops test PR-AUC by {pi[pi.feature=='Glucose'].iloc[0]['mean']:.2f}, about five times more than any other feature, and one SD of glucose multiplies the odds of diabetes by {gl.odds_ratio_per_SD:.1f}. BMI (odds ratio {bm.odds_ratio_per_SD:.1f} per SD), pregnancies, pedigree function and age contribute modestly; "
  "insulin, skin thickness and the missing-value indicators contribute little. Importance and coefficients are associational, not causal. "
  "Caution: 2-hour OGTT glucose is itself part of the diagnostic definition used to create the label, so the model partly re-discovers the diagnosis; its practical value lies in ranking people before such a test is available, which this dataset cannot fully evaluate.")

# ---------------- 11
H1("11. Representativeness, proxy variables, privacy, and why predictions cannot replace medical assessment")
H2("Population representativeness")
B(" 768 women ≥21 y from one Native American community in Arizona, collected in the 1980s. No men, no children, one ancestry group, one era. Nothing in the results should be assumed to hold for other populations.","Narrow sample:")
B(f" prevalence is {100*M['prevalence']:.0f}%, far above general-population levels. Precision, PPV and workload numbers are prevalence-dependent and will be much worse in lower-prevalence settings (the app's prevalence slider applies a prior-shift correction, assuming the score ranking is unchanged).","Selection/prevalence:")
B(" the age-shift experiment shows calibration breaks under a different age mix; Section 13 lists other gaps (no time, no location, no ethnicity labels, unknown selection process).","Shift:")
H2("Proxy variables and fairness")
B(" Age, Pregnancies (a sex/life-stage proxy) and DiabetesPedigreeFunction (a proxy for ancestry/family history) are legitimate clinical risk factors but also demographic proxies. Dropping Age and Pregnancies cost about 0.013 PR-AUC.","Demographic proxies:")
B(" whether insulin or skin-fold was measured reflects access to care and clinic protocol. Their coefficients are small here, but in a new setting they could encode socio-economic status; we recommend omitting them (Section 9.1 shows no loss).","'Was measured' indicators:")
B(" we cannot audit by ethnicity or income - not available. What we can see is an unequal burden of false positives by age and BMI (Section 9.4). Fairness here means equal opportunity (recall) plus a managed false-positive burden.","Audit limits:")
H2("Privacy")
P("Health records are special-category personal data. A real deployment needs a lawful basis and consent, purpose limitation (prioritising invitations, nothing else), data minimisation (the ablations show Insulin and SkinThickness add nothing), access control and audit logs, "
  "protection against re-identification when publishing small-cell statistics (e.g. subgroup counts under 10), and retention limits. The Streamlit tool stores nothing the user types. The public dataset itself is anonymised, but combining small-community health data with other sources can still be sensitive.")
H2("Why predictions cannot replace medical assessment")
B(f" even the High band has about one in three non-cases (OOF precision 65%), and the Low band still holds about {bo.iloc[0]['share_of_all_cases_%']:.0f}% of cases; individual risk is uncertain.","Residual error:")
B(" the model cannot see symptoms, medications, gestational history, family details, kidney or eye complications, or a clinician's examination.","Missing information:")
B(" diagnosis requires laboratory confirmation; the score only decides who is tested first.","Different task:")
B(" associations learned here are not causal and must not drive treatment decisions; automation bias and denial of care to 'Low' individuals are real risks.","Harms:")

# ---------------- 12
H1("12. Final recommendation, failure modes and monitoring")
T(pd.DataFrame({"":["Can be used for","Must not be used for","Expected failure modes","Monitoring proposal"],
 "Recommendation":["Ranking who to invite first for confirmatory testing when capacity is limited; transparent and auditable; a Low band that excludes about a third of people while keeping ≥95% of cases (OOF).",
 "Diagnosis; denying care, insurance or employment; individual treatment decisions; populations unlike the training data without local re-validation and recalibration.",
 "Over-confident probabilities under age/ancestry shift; heavy false-positive burden for older and obese groups; weaker ranking when many measurements are missing; precision collapse at lower prevalence; label leakage via glucose.",
 "Monthly: input missingness, age/BMI drift (PSI), Brier score and reliability on confirmed outcomes, observed diabetes rate per band, false positives per case found, subgroup recall and specificity. Trigger recalibration if any band's observed rate differs from its predicted rate by more than 10 percentage points; re-train on at least 12 months of local data."]}),[1.6,4.9],9)

# ---------------- 13
H1("13. Limitations")
B(" small data (test set with 54 positives, wide CIs; model differences not significant).","Statistical:")
B(" no temporal or geographic split; the age-shift test is a single split.","Validation:")
B(" the 95% recall and 65% precision targets for bands are policy choices, set by me rather than by clinicians or cost data; a real programme would set them from the cost of a missed case versus a follow-up.","Thresholds:")
B(" the label comes from an OGTT that also supplies the Glucose feature; Insulin/Skin have ~49%/30% missing data, imputed.","Data:")
B(" the model-selection rule was revised once after seeing the cross-validation results (an initial fixed 0.01 PR-AUC tolerance picked the SVM; I replaced it with the bootstrap rule). Test results were printed in the same run, so test-set conclusions should be read as exploratory.","Honesty note:")

# ---------------- 14
H1("14. Reproducibility and the Streamlit application")
P("Files: risklib.py (cleaning, pipelines, metrics, bands, capacity), train.py (all experiments; fixed seed 42; writes artifacts/ and figures/), app.py (8-section Streamlit dashboard), data/pima.csv, requirements.txt, make_report.py.")
P("Run:  pip install -r requirements.txt  →  python train.py  →  streamlit run app.py",b=True)
P("The app contains: overview, data audit, model & calibration comparison, adjustable risk bands, follow-up capacity planner (capacity and prevalence sliders), robustness & subgroup analysis, an individual screening tool (with 'not measured' options and a what-drives-this-score chart) and a limitations/ethics page.")
H2("Suggested extensions (novelty)")
B(" prior-shift prevalence adjustment and capacity planner, band thresholds derived from explicit targets, missingness stress test, age-shift experiment, glucose-only clinical baseline, bootstrap-tested model selection.","Already included:")
B(" a 'no glucose' variant to test pre-OGTT ranking; decision-curve / net-benefit analysis; a second dataset (e.g. NHANES) for external validity; conformal prediction for per-person uncertainty.","Possible next steps:")
d.save("Diabetes_Risk_Stratification_Report.docx")
