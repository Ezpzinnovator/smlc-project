"""Diabetes risk stratification & follow-up prioritisation - Streamlit dashboard.

Run:  streamlit run app.py      (run `python train.py` once first to create artifacts/ and figures/)
"""
import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

import risklib as R

ART, FIG = Path("artifacts"), Path("figures")
st.set_page_config(page_title="Diabetes Risk Stratification", page_icon="🩺", layout="wide")

DISCLAIMER = ("**Educational decision-support prototype - not a medical device.** Scores prioritise people for "
              "*further screening*; they are not diagnoses and cannot replace clinical assessment (fasting glucose / "
              "OGTT / HbA1c and a clinician's judgement).")

# ---------------------------------------------------------------- artifacts
if not (ART / "final_model.joblib").exists():
    with st.spinner("First run: training models (about 2 minutes)..."):
        subprocess.run([sys.executable, "train.py"], check=True)


@st.cache_resource
def load_bundle():
    return joblib.load(ART / "final_model.joblib")


@st.cache_data
def load_tables():
    t = {k: pd.read_csv(ART / f"{k}.csv") for k in
         ["zero_audit", "cv_metrics", "test_metrics", "calibration_oof", "bands_oof_train", "bands_test", "ablation",
          "stress_missingness", "subgroups_oof", "lr_coefficients", "permutation_importance_test", "tuning_top_configs",
          "oof_final", "test_final", "capacity_glucose_oof"]}
    t["metrics"] = json.load(open(ART / "metrics.json"))
    t["raw"] = R.load_raw()
    return t


B, T = load_bundle(), load_tables()
M = T["metrics"]
T_LOW, T_HIGH = B["t_low"], B["t_high"]
BAND_COLOR = {"Low": "#2e8b57", "Medium": "#e6a700", "High": "#c0392b"}


def img(name, caption=None):
    st.image(str(FIG / name), caption=caption, width="stretch")


# ---------------------------------------------------------------- sidebar
st.sidebar.title("🩺 Diabetes risk stratification")
page = st.sidebar.radio("Section", [
    "1 · Overview", "2 · Data audit", "3 · Models & calibration", "4 · Risk bands",
    "5 · Follow-up capacity planner", "6 · Robustness & fairness", "7 · Individual screening tool",
    "8 · Limitations & ethics"])
st.sidebar.info(DISCLAIMER)

# ================================================================ 1 overview
if page.startswith("1"):
    st.title("Diabetes risk stratification & follow-up prioritisation")
    st.markdown(
        "**Decision supported:** a public-health team has capacity to follow up only a fraction of a screened "
        "population. The model *ranks* people by calibrated risk and groups them into **Low / Medium / High** bands so that "
        "limited confirmatory-testing capacity is spent where it finds the most undiagnosed cases per visit.")
    c = st.columns(4)
    c[0].metric("Records (Pima, women ≥21 y)", M["n_rows"])
    c[1].metric("Diabetes prevalence", f"{100 * M['prevalence']:.1f}%")
    c[2].metric("Final model", M["final_model"], f"calibration: {M['final_calibration']}")
    c[3].metric("Cases caught outside the Low band (test)", f"{100 - T['bands_test'].iloc[0]['share_of_all_cases_%']:.0f}%")
    tm = T["test_metrics"]
    fin = tm[(tm.model == M["final_model"]) & (tm.operating_point == "thr=0.50")].iloc[0]
    st.subheader("Held-out test performance (n = 154, final model, calibrated)")
    ci = M["final_test_bootstrap_95ci"]
    st.dataframe(pd.DataFrame({
        "Metric": ["PR-AUC", "ROC-AUC", "Brier score", f"Recall @ screen-in threshold {T_LOW:.2f}", f"Specificity @ {T_LOW:.2f}"],
        "Value": [fin.pr_auc, fin.roc_auc, fin.brier,
                  tm[(tm.model == M['final_model']) & (tm.operating_point.str.startswith('thr=t_low'))].iloc[0].recall,
                  tm[(tm.model == M['final_model']) & (tm.operating_point.str.startswith('thr=t_low'))].iloc[0].specificity],
        "95% bootstrap CI": [f"{ci['pr_auc'][0]:.2f}-{ci['pr_auc'][1]:.2f}", f"{ci['roc_auc'][0]:.2f}-{ci['roc_auc'][1]:.2f}",
                             f"{ci['brier'][0]:.2f}-{ci['brier'][1]:.2f}", f"{ci['recall_at_tlow'][0]:.2f}-{ci['recall_at_tlow'][1]:.2f}",
                             f"{ci['specificity_at_tlow'][0]:.2f}-{ci['specificity_at_tlow'][1]:.2f}"]}).round(3),
        hide_index=True, width="content")
    st.caption("Confidence intervals are wide because the test set holds only 54 positive cases - treat every number as approximate.")
    st.warning(DISCLAIMER)
    st.markdown("**Pipeline:** zero-coded values → NaN → median imputation (+ missing indicators) → scaling → tuned classifier "
                "→ probability calibration, all inside one scikit-learn `Pipeline`, re-fit inside every cross-validation fold "
                "(no leakage). Risk-band thresholds are chosen on *out-of-fold training* predictions only; the test set is used once.")

# ================================================================ 2 data audit
elif page.startswith("2"):
    st.title("Data audit: zero-coded & missing measurements")
    st.markdown("In the Pima file, impossible values (a glucose or BMI of 0) are used as a *missing-value code*. "
                "Treating them as real numbers would bias every downstream statistic.")
    a = T["zero_audit"].copy()
    st.dataframe(a.rename(columns={"zero_is_invalid": "0 is impossible?"}), hide_index=True, width="stretch")
    img("01_missingness.png")
    o = M["outcome_rate_by_missing"]
    st.markdown("**Is missingness informative?** Diabetes rate when the value is missing vs. recorded:")
    st.dataframe(pd.DataFrame({k: {"Missing": f"{100 * v['missing']:.1f}%", "Recorded": f"{100 * v['present']:.1f}%"} for k, v in o.items()}).T)
    st.markdown(f"""
**Decisions & justification**
- `Pregnancies = 0` is valid (14.5 %), so it is *kept*. Zeros in Glucose, BloodPressure, SkinThickness, Insulin and BMI → `NaN`.
- Only **{M['complete_case_rows']} / {M['n_rows']} rows are complete**; dropping incomplete rows would discard half the data *and* change the population.
- **Median imputation + a missing-indicator flag**, fitted **inside each CV fold** (never on the full data). Median is robust to the heavily skewed Insulin.
  Indicators let the model use "was not measured" as a signal; this is a measured-or-not proxy for access to care and is discussed in section 8.
- An ablation (section 6) shows imputation choice moves PR-AUC by < 0.01, i.e. well within fold-to-fold noise, so the simple method is kept.
- No duplicate rows ({M['duplicates']}).""")
    img("02_distributions.png")
    st.dataframe(pd.read_csv(ART / "describe_clean.csv", index_col=0), width="stretch")

# ================================================================ 3 models
elif page.startswith("3"):
    st.title("Model comparison & probability calibration")
    st.markdown("Four classifiers + two baselines (prevalence-only, glucose-only logistic regression). Hyper-parameters were tuned by "
                "randomised search with **5×2 repeated stratified CV, scoring PR-AUC** on the 614-row training split only.")
    cv = T["cv_metrics"]; cv = cv[cv.operating_point == "thr=0.50"]
    st.subheader("Cross-validated (out-of-fold, train) results at probability threshold 0.5")
    st.dataframe(cv[["model", "pr_auc", "roc_auc", "recall", "specificity", "precision", "brier", "ece", "tp", "fp", "fn", "tn"]].round(3),
                 hide_index=True, width="stretch")
    st.subheader("Held-out test results")
    te = T["test_metrics"]
    op = st.radio("Operating point", ["thr=0.50", "thr=t_low (screen-in)"], horizontal=True,
                  format_func=lambda s: "Threshold 0.50 (balanced)" if s == "thr=0.50" else f"Screen-in threshold {T_LOW:.2f} (high recall)")
    st.dataframe(te[te.operating_point == op][["model", "pr_auc", "roc_auc", "recall", "specificity", "precision", "brier", "ece", "tp", "fp", "fn", "tn"]].round(3),
                 hide_index=True, width="stretch")
    sel = M["selection"]
    st.info(f"Best OOF PR-AUC: **{sel['best_by_oof_pr_auc']}**, +{sel['diff_vs_LR']:.3f} over logistic regression, paired-bootstrap 95% CI "
            f"[{sel['diff_ci95'][0]:.3f}, {sel['diff_ci95'][1]:.3f}] includes 0 → differences are not significant. "
            f"**{M['final_model']}** was chosen for interpretability and stability.")
    img("03_pr_curves.png")
    st.subheader("Calibration")
    st.markdown("Raw scores from tree ensembles, class-weighted logistic regression and SVMs are *not* probabilities. "
                "Each model was wrapped in `CalibratedClassifierCV` (Platt/sigmoid vs. isotonic, 5-fold, whole pipeline re-fit per fold); "
                "the method with the lowest out-of-fold Brier score was kept.")
    cal = T["calibration_oof"]
    st.dataframe(cal.pivot(index="model", columns="calibration", values=["brier", "ece"]).round(3), width="stretch")
    img("04_calibration.png")
    st.subheader("Tuning evidence")
    c1, c2 = st.columns(2)
    with c1: img("10_validation_curve.png")
    with c2: img("09_learning_curve.png")
    with st.expander("Top tuned configurations per model"):
        st.dataframe(T["tuning_top_configs"], hide_index=True)
    st.subheader("Interpretation")
    img("06_interpretation.png")
    st.caption("Glucose dominates by a wide margin; BMI, pregnancies, pedigree function and age follow. Insulin and skin thickness "
               "(the most-missing columns) contribute almost nothing.")

# ================================================================ 4 risk bands
elif page.startswith("4"):
    st.title("Low / Medium / High risk bands")
    st.markdown("Thresholds are *derived from explicit targets*, using out-of-fold predictions on the training set. "
                "Adjust the targets to see how the bands move (the shipped model uses the defaults).")
    oof = T["oof_final"]; y, p = oof.y.values, oof.p.values
    c1, c2 = st.columns(2)
    rt = c1.slider("Medium+High together must catch at least this share of cases (sets the Low cut-off)", 0.80, 0.99, 0.95, 0.01)
    pt = c2.slider("High band must have at least this precision (sets the High cut-off)", 0.50, 0.85, 0.65, 0.01)
    tl, th = R.choose_bands(y, p, rt, pt)
    st.markdown(f"**Low:** risk < {tl:.2f} &nbsp;|&nbsp; **Medium:** {tl:.2f} - {th:.2f} &nbsp;|&nbsp; **High:** ≥ {th:.2f}")
    left, right = st.columns(2)
    for col, name, yy, pp in [(left, "Out-of-fold (train, n=614) - used to set thresholds", y, p),
                              (right, "Held-out test (n=154) - one-time check", T["test_final"].y.values, T["test_final"].p.values)]:
        with col:
            st.subheader(name)
            bt = R.band_table(yy, pp, tl, th).round(1)
            bt.columns = ["Band", "People", "% of people", "Cases", "Observed rate %", "Mean predicted %", "% of all cases"]
            st.dataframe(bt, hide_index=True, width="stretch")
    st.markdown("""
**Why these cut-offs?**
- **Low** (safety net): about 95 % of all cases must lie *above* it, so a person told "low priority" has only a ~5 % chance of having diabetes, versus 35 % in the whole population. This is the band that protects against missed cases.
- **High**: precision ≥ 65 % - roughly two out of three people followed up in this band are true cases, so confirmatory testing is well spent.
- **Medium**: everyone in between - offered follow-up if capacity allows (see the planner).
- Observed rates rise monotonically across bands and match the mean predicted risk (calibration), which is what makes a band interpretable.""")
    img("07_threshold_bands.png")
    img("05_confusion_bands.png")
    st.caption("Test-set band counts are small (e.g. 40 people in Medium) so observed rates there are noisy.")

# ================================================================ 5 capacity planner
elif page.startswith("5"):
    st.title("Follow-up capacity planner")
    st.markdown("How many cases are found, and how many people are followed up needlessly, for a given follow-up capacity? "
                "People are ranked by calibrated risk and the top ones are followed up. Numbers come from out-of-fold predictions.")
    c1, c2, c3 = st.columns(3)
    N = c1.number_input("People screened", 100, 1_000_000, 1000, 100)
    capacity = c2.slider("Follow-up capacity (people we can follow up)", 10, int(N), int(N * 0.3), 10)
    prev = c3.slider("Expected diabetes prevalence in the screened population", 0.05, 0.60, float(round(M["prevalence"], 2)), 0.01,
                     help="Pima training prevalence is 35%. Set your own base rate - precision and workload change, ranking quality does not.")
    oof = T["oof_final"]; y, p = oof.y.values, oof.p.values
    glu = pd.read_csv(ART / "capacity_glucose_oof.csv")

    def curve(score_p, y_):
        ts = np.unique(score_p)[::-1]
        rec = np.array([(score_p[y_ == 1] >= t).mean() for t in ts]); fpr = np.array([(score_p[y_ == 0] >= t).mean() for t in ts])
        return ts, rec, fpr
    ts, rec, fpr = curve(p, y)
    flagged = prev * rec + (1 - prev) * fpr               # fraction of population flagged at each threshold
    k = np.searchsorted(flagged, capacity / N)              # first threshold that uses the capacity
    k = min(k, len(ts) - 1)
    tp = N * prev * rec[k]; fp = N * (1 - prev) * fpr[k]; cases = N * prev
    m = st.columns(5)
    m[0].metric("Expected cases in population", f"{cases:.0f}")
    m[1].metric("Cases found", f"{tp:.0f}", f"recall {100 * rec[k]:.0f}%")
    m[2].metric("False positives (wasted follow-ups)", f"{fp:.0f}")
    m[3].metric("Precision (PPV)", f"{100 * tp / max(tp + fp, 1):.0f}%")
    m[4].metric("Follow-ups per case found", f"{(tp + fp) / max(tp, 1):.1f}")
    st.caption(f"Equivalent risk cut-off at this capacity (training prevalence scale): **{ts[k]:.2f}** - "
               f"band: {'High' if ts[k] >= T_HIGH else 'Medium' if ts[k] >= T_LOW else 'Low'}-level threshold.")
    grid = np.arange(0.05, 1.0001, 0.025)
    rows = []
    for g in grid:
        kk = min(np.searchsorted(flagged, g), len(ts) - 1)
        rows.append({"capacity_%": 100 * g, "Final model recall": rec[kk], "FP (final model)": N * (1 - prev) * fpr[kk],
                     "Random selection recall": g})
    cdf = pd.DataFrame(rows)
    st.line_chart(cdf.set_index("capacity_%")[["Final model recall", "Random selection recall"]], height=300)
    st.line_chart(cdf.set_index("capacity_%")[["FP (final model)"]], height=250)
    st.subheader("Comparison at fixed capacities (Pima prevalence, out-of-fold)")
    mod = pd.read_csv(ART / "capacity_model_oof.csv")
    both = mod[mod.capacity_frac.isin([.1, .2, .25, .3, .4, .5, .6])][["capacity_frac", "recall", "precision", "fp_per_tp"]].merge(
        glu[["capacity_frac", "recall", "precision", "fp_per_tp"]], on="capacity_frac", suffixes=(" (model)", " (glucose only)"))
    both["capacity_frac"] = (100 * both.capacity_frac).astype(int).astype(str) + "%"
    st.dataframe(both.round(3), hide_index=True, width="stretch")
    img("08_capacity.png")
    st.info("Reading the trade-off: following up the top 25 % finds roughly half of all cases with about 3 in 4 follow-ups being true cases; "
            "pushing capacity to 40 % raises recall to ~72 % but about 4 in 10 follow-ups are then false positives. "
            "The model beats a glucose-only ranking mainly in the 25-60 % capacity range; below 15 % both rank equally.")

# ================================================================ 6 robustness
elif page.startswith("6"):
    st.title("Robustness, distribution shift and subgroup behaviour")
    st.subheader("A · Imputation / feature ablations (5×3 repeated CV, PR-AUC)")
    ab = T["ablation"]; st.dataframe(ab.round(3), hide_index=True, width="stretch")
    st.caption("Every variant lies within one fold-SD (~0.06) of the others: conclusions are not sensitive to the imputation strategy. "
               "Dropping demographics (Age, Pregnancies) is the only change that visibly hurts.")
    st.subheader("B · Extra missingness at deployment time")
    st.dataframe(T["stress_missingness"].round(3), hide_index=True)
    img("12_missingness_stress.png")
    st.caption("Recall at the screen-in threshold stays near 96-97 % while PR-AUC declines steadily (0.68 → 0.59 with half the values blanked), "
               "so the loss shows up as more false positives rather than missed cases.")
    st.subheader("C · Distribution shift: train on women ≤30, evaluate on women >40")
    s = M["robustness"]["age_shift"]
    st.dataframe(pd.DataFrame({"Trained on age ≤30": s["trained_on_age<=30"], "Control (random rows, same size)": s["control_random_same_size"]}).round(3))
    st.warning(f"Evaluated on {s['n_eval_over40']} women over 40 (true prevalence {100 * s['eval_prevalence']:.0f}%). "
               "The shifted model is over-confident (Brier worse, mean prediction ≫ control) - calibration is *not* portable across age structure. "
               "Re-calibrate on local data before using elsewhere.")
    st.subheader("D · Subgroups (out-of-fold, train)")
    st.dataframe(T["subgroups_oof"].round(3), hide_index=True, width="stretch")
    img("11_subgroups.png")
    st.caption("Recall is high in every group, but specificity collapses for older women and for BMI ≥ 30: the model flags 94 % of women over 45. "
               "In practice it behaves partly as an age/BMI screening rule. Small groups (e.g. BMI<25, 7 cases) give very uncertain estimates.")

# ================================================================ 7 individual tool
elif page.startswith("7"):
    st.title("Individual screening-priority tool")
    st.warning(DISCLAIMER)
    raw = T["raw"]
    st.markdown("Enter available measurements. Tick **not measured** for a lab value that is unavailable - the model handles missing inputs.")
    c1, c2 = st.columns(2)
    with c1:
        preg = st.number_input("Pregnancies", 0, 20, 2)
        age = st.number_input("Age (years)", 21, 90, 35)
        dpf = st.number_input("Diabetes pedigree function", 0.05, 2.5, 0.37, 0.01, help="Family-history score from the Pima dataset")
        bmi_m = st.checkbox("BMI not measured"); bmi = st.number_input("BMI (kg/m²)", 15.0, 70.0, 30.0, 0.1, disabled=bmi_m)
    with c2:
        glu_m = st.checkbox("Plasma glucose not measured"); glu = st.number_input("Plasma glucose, 2h OGTT (mg/dL)", 40, 250, 110, disabled=glu_m)
        bp_m = st.checkbox("Diastolic BP not measured"); bp = st.number_input("Diastolic blood pressure (mm Hg)", 30, 130, 72, disabled=bp_m)
        sk_m = st.checkbox("Skin-fold thickness not measured", value=True); sk = st.number_input("Triceps skin-fold (mm)", 5, 100, 29, disabled=sk_m)
        in_m = st.checkbox("Insulin not measured", value=True); ins = st.number_input("2-h serum insulin (µU/mL)", 10, 900, 125, disabled=in_m)
    prev_user = st.slider("Prevalence in my population (adjusts probability)", 0.05, 0.60, float(round(B["train_prevalence"], 2)), 0.01,
                          help="Calibration is tied to the 35% Pima base rate; this applies a prior-shift correction.")
    x = np.array([[preg, 0 if glu_m else glu, 0 if bp_m else bp, 0 if sk_m else sk, 0 if in_m else ins, 0 if bmi_m else bmi, dpf, age]], float)
    pr = float(B["model"].predict_proba(x)[0, 1])
    pr_adj = float(R.prevalence_adjust(pr, B["train_prevalence"], prev_user))
    band = "High" if pr >= T_HIGH else "Medium" if pr >= T_LOW else "Low"
    st.markdown(f"<div style='padding:18px;border-radius:10px;background:{BAND_COLOR[band]}22;border-left:8px solid {BAND_COLOR[band]}'>"
                f"<h2 style='margin:0'>{band} priority</h2><p style='margin:4px 0 0 0;font-size:1.1em'>Calibrated risk "
                f"<b>{100 * pr:.0f}%</b> (Pima-scale)"
                + (f" → <b>{100 * pr_adj:.0f}%</b> at {100 * prev_user:.0f}% prevalence" if abs(prev_user - B['train_prevalence']) > 0.005 else "")
                + "</p></div>", unsafe_allow_html=True)
    msg = {"High": "Prioritise for confirmatory testing (fasting glucose / HbA1c / OGTT).",
           "Medium": "Offer confirmatory testing if capacity allows; consider lifestyle advice.",
           "Low": "Lower priority for follow-up *in this ranking* - not a clean bill of health. Routine screening intervals still apply."}[band]
    st.info(msg)
    if any([bmi_m, glu_m, bp_m, sk_m, in_m]):
        st.caption("Missing values are imputed with training-set medians; the more inputs are missing, the less reliable the score.")
    # local explanation: replace each feature by 'unknown/typical' and see change in risk
    med = raw.replace({c: {0: np.nan} for c in R.ZERO_IS_MISSING})[R.FEATURES].median()
    contrib = []
    for i, f in enumerate(R.FEATURES):
        z = x.copy(); z[0, i] = 0 if f in R.ZERO_IS_MISSING else med[f]
        contrib.append({"feature": f, "effect on risk (percentage points)": 100 * (pr - float(B["model"].predict_proba(z)[0, 1]))})
    cdf = pd.DataFrame(contrib).set_index("feature")
    st.subheader("What drives this score?")
    st.bar_chart(cdf)
    st.caption("Change in predicted risk compared with replacing that input by a typical/unknown value (one-at-a-time sensitivity, not causal).")

# ================================================================ 8 ethics
else:
    st.title("Limitations, ethics and recommended use")
    st.markdown(f"""
### What the data is - and is not
- **768 women aged ≥21 of Pima Indian heritage**, Phoenix AZ, collected by NIDDK in the 1980s. One community, one sex, one era.
  Prevalence (35 %) is far above a general-population rate, so **precision/PPV values here will not transfer**; recalibrate and re-threshold locally.
- The label is derived from a 2-hour OGTT, and *glucose from the same test is also a predictor* (plasma glucose at 2 h is part of the diagnostic definition), so the
  model largely re-discovers the diagnostic criterion. Its real-world value is as a ranking aid *when the glucose test is not yet available* - evaluate that
  scenario (drop Glucose) before any deployment.
- No time or location field exists, so **temporal and geographic validation was impossible**; the age-shift test (section 6) is the closest stand-in.
- **Small sample:** the test set has 54 positives; bootstrap CIs are wide (e.g. PR-AUC 0.55-0.81).

### Proxy variables and fairness
- *Pregnancies*, *Age* and *Diabetes Pedigree Function* act as proxies for sex, life-stage and genetic ancestry. Removing Age + Pregnancies cost ≈ 0.01 PR-AUC, so the model could
  be simplified, but only after clinical review.
- **"Was measured" flags** (insulin, skin-fold) encode access to care. Their coefficients are small here, but in a new population they could encode socio-economic status.
- Subgroup audit: recall ≥ 0.85 everywhere, but older women and BMI ≥ 30 receive many more false positives → unequal *burden* of unnecessary follow-up even if no group is under-served.

### Privacy
Health data are special-category personal data. A real deployment would require: explicit purpose limitation, minimisation (only the fields that matter - the ablations show insulin and skin-fold add nothing),
consent/legal basis, access control, audit logging, and no re-identification via small-cell publication. This app stores nothing entered on the screening page.

### Why predictions cannot replace medical assessment
A risk score is a population-level statistic with irreducible uncertainty (even a *High* band is ≈ 1/3 non-cases; a *Low* band still holds ≈ 4-5 % of cases).
It cannot see symptoms, medications, gestational history, family details or lab confirmation, and it is not causal.
Diagnosis requires validated laboratory tests and a clinician.

### Recommended use / failure modes / monitoring
| | |
|---|---|
| **Can be used for** | Prioritising *who is invited first* for confirmatory testing when capacity is limited; transparent, auditable ranking. |
| **Must not be used for** | Diagnosis, denying care or insurance, individual treatment decisions, or populations unlike the training data without re-validation. |
| **Expected failure modes** | Over-confident probabilities under age/ancestry shift; high false-positive burden in older / obese groups; degraded ranking with heavy missing data; label-prevalence mismatch. |
| **Monitoring proposal** | Track monthly: input missingness, age/BMI distribution drift (PSI), calibration (Brier / reliability on confirmed outcomes), band-wise confirmed-diabetes rates, false-positive workload per case found, subgroup recall/specificity. Trigger recalibration if observed rate in any band drifts > 10 pp from predicted. |
""")
