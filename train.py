"""End-to-end experiment: audit -> tune -> calibrate -> bands -> capacity -> robustness.

Run:  python train.py          (≈ 3-6 min on 2 cores)
Outputs: artifacts/*.json|csv|joblib and figures/*.png  (consumed by app.py and the report)
"""
import json
import warnings
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import ConfusionMatrixDisplay, average_precision_score, precision_recall_curve
from sklearn.model_selection import (RandomizedSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold, cross_val_predict, learning_curve,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.linear_model import LogisticRegression

import risklib as R

warnings.filterwarnings("ignore")
rng = np.random.default_rng(R.SEED)
ART, FIG = Path("artifacts"), Path("figures")
ART.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
PAL = {"Logistic Regression": "#1f77b4", "SVM (RBF)": "#9467bd", "Random Forest": "#2ca02c",
       "Gradient Boosting": "#ff7f0e", "Glucose-only LR": "#7f7f7f", "Prevalence baseline": "#bbbbbb"}
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .25, "font.size": 10})
OUT = {}

# ------------------------------------------------------------------ 1. data audit
raw = R.load_raw()
audit = R.audit_zeros(raw)
audit.to_csv(ART / "zero_audit.csv", index=False)
OUT["n_rows"] = len(raw); OUT["prevalence"] = float(raw.Outcome.mean())
OUT["duplicates"] = int(raw.duplicated().sum())
clean = raw.copy()
clean[R.ZERO_IS_MISSING] = clean[R.ZERO_IS_MISSING].replace(0, np.nan)
OUT["complete_case_rows"] = int(clean.dropna().shape[0])
OUT["missing_pct"] = (100 * clean[R.ZERO_IS_MISSING].isna().mean()).round(1).to_dict()
# Is missingness informative (MNAR-ish)?  outcome rate when insulin / skin missing vs present
OUT["outcome_rate_by_missing"] = {c: {"missing": float(clean.loc[clean[c].isna(), "Outcome"].mean()),
                                      "present": float(clean.loc[clean[c].notna(), "Outcome"].mean())}
                                  for c in ["Insulin", "SkinThickness", "BloodPressure"]}
clean.describe().T.round(2).to_csv(ART / "describe_clean.csv")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
a = audit[audit.zero_is_invalid].sort_values("zero_pct")
ax[0].barh(a.feature, a.zero_pct, color="#d62728"); ax[0].set_xlabel("% rows coded 0 (impossible value)")
ax[0].set_title("Zero-coded clinical measurements")
for i, v in enumerate(a.zero_pct): ax[0].text(v + .5, i, f"{v}%", va="center")
miss = clean[R.ZERO_IS_MISSING].isna()
co = miss.T.dot(miss).astype(int)
im = ax[1].imshow(co, cmap="Reds"); ax[1].set_xticks(range(5)); ax[1].set_yticks(range(5))
ax[1].set_xticklabels(R.ZERO_IS_MISSING, rotation=35, ha="right"); ax[1].set_yticklabels(R.ZERO_IS_MISSING)
ax[1].set_title("Co-missingness (rows missing both)"); ax[1].grid(False)
for i in range(5):
    for j in range(5): ax[1].text(j, i, co.iloc[i, j], ha="center", va="center", fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "01_missingness.png"); plt.close()

fig, axs = plt.subplots(2, 4, figsize=(13, 5.5))
for ax, c in zip(axs.ravel(), R.FEATURES):
    for o, col in [(0, "#1f77b4"), (1, "#d62728")]:
        ax.hist(clean.loc[clean.Outcome == o, c].dropna(), bins=20, alpha=.55, color=col, density=True,
                label="No diabetes" if o == 0 else "Diabetes")
    ax.set_title(c, fontsize=9)
axs[0, 0].legend(fontsize=7)
plt.suptitle("Feature distributions after treating zeros as missing", y=1.0); plt.tight_layout()
plt.savefig(FIG / "02_distributions.png"); plt.close()

# ------------------------------------------------------------------ 2. split
X, y = raw[R.FEATURES].values, raw.Outcome.values
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=R.SEED)
age_tr, age_te = Xtr[:, R.FEATURES.index("Age")], Xte[:, R.FEATURES.index("Age")]
OUT["split"] = {"train": len(ytr), "test": len(yte), "train_pos": int(ytr.sum()), "test_pos": int(yte.sum())}
cv5 = StratifiedKFold(5, shuffle=True, random_state=R.SEED)
cv_search = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=R.SEED)

# ------------------------------------------------------------------ 3. tuning (PR-AUC scoring, train only)
MODELS = ["Logistic Regression", "SVM (RBF)", "Random Forest", "Gradient Boosting"]
tuned, tuning_rows = {}, []
for name in MODELS:
    grid = R.PARAM_GRIDS[name]
    size = int(np.prod([len(v) for v in grid.values()]))
    s = RandomizedSearchCV(R.make_model(name), grid, n_iter=min(size, 20), cv=cv_search,
                           scoring="average_precision", random_state=R.SEED, n_jobs=2, refit=True)
    # SVC needs probability-free scoring: use decision_function via scorer on the pipeline
    s.fit(Xtr, ytr)
    tuned[name] = s.best_estimator_
    res = pd.DataFrame(s.cv_results_).sort_values("rank_test_score")
    res["model"] = name
    tuning_rows.append(res[["model", "params", "mean_test_score", "std_test_score", "rank_test_score"]].head(8))
    print(f"[tune] {name:20s} best PR-AUC(cv)={s.best_score_:.3f}  {s.best_params_}")
    OUT.setdefault("best_params", {})[name] = {k.replace("clf__", ""): v for k, v in s.best_params_.items()}
pd.concat(tuning_rows).to_csv(ART / "tuning_top_configs.csv", index=False)

# ------------------------------------------------------------------ 4. calibration comparison (out-of-fold, train)
oof = {}      # (model, method) -> OOF probabilities
cal_rows = []
for name in MODELS:
    for m in ["none", "sigmoid", "isotonic"]:
        est = R.calibrated(tuned[name], m)
        if m == "none":
            # un-calibrated: probabilities straight from the model (SVC: Platt-by-default is not
            # available without probability=True, so map decision score through a logistic squash)
            if name == "SVM (RBF)":
                d = cross_val_predict(est, Xtr, ytr, cv=cv5, method="decision_function")
                p = 1 / (1 + np.exp(-d))
            else:
                p = cross_val_predict(est, Xtr, ytr, cv=cv5, method="predict_proba")[:, 1]
        else:
            p = cross_val_predict(est, Xtr, ytr, cv=cv5, method="predict_proba")[:, 1]
        oof[(name, m)] = p
        r = R.full_metrics(ytr, p); r.update(model=name, calibration=m); cal_rows.append(r)
cal = pd.DataFrame(cal_rows)
cal.to_csv(ART / "calibration_oof.csv", index=False)
best_cal = {n: cal[cal.model == n].sort_values("brier").iloc[0].calibration for n in MODELS}
OUT["best_calibration"] = best_cal
print(cal[["model", "calibration", "pr_auc", "brier", "ece"]].round(3).to_string())

# baselines
dummy_oof = cross_val_predict(DummyClassifier(strategy="prior"), Xtr, ytr, cv=cv5, method="predict_proba")[:, 1]
gl_pipe = Pipeline([("sel", FunctionTransformer(lambda Z: Z[:, [R.FEATURES.index("Glucose")]])),
                    ("zero2nan", FunctionTransformer(lambda Z: np.where(Z == 0, np.nan, Z))),
                    ("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=1000))])
gl_oof = cross_val_predict(gl_pipe, Xtr, ytr, cv=cv5, method="predict_proba")[:, 1]

# model selection: best OOF PR-AUC, BUT if the advantage over Logistic Regression is not statistically
# distinguishable from noise (paired bootstrap 95% CI of the PR-AUC difference includes 0) we keep the simpler,
# interpretable Logistic Regression (parsimony / one-standard-error style rule).
sel = cal[cal.calibration == cal.model.map(best_cal)].set_index("model")
challenger = sel.pr_auc.idxmax()
final_name = "Logistic Regression"
pa, pb = oof[(challenger, best_cal[challenger])], oof[("Logistic Regression", best_cal["Logistic Regression"])]
diffs = []
for _ in range(1000):
    i = rng.integers(0, len(ytr), len(ytr))
    diffs.append(average_precision_score(ytr[i], pa[i]) - average_precision_score(ytr[i], pb[i]))
lo, hi = np.percentile(diffs, [2.5, 97.5])
OUT["selection"] = {"best_by_oof_pr_auc": challenger, "diff_vs_LR": float(sel.pr_auc.max() - sel.loc["Logistic Regression", "pr_auc"]),
                    "diff_ci95": [float(lo), float(hi)]}
if challenger != "Logistic Regression" and lo > 0:
    final_name = challenger
final_method = best_cal[final_name]
OUT["final_model"] = final_name; OUT["final_calibration"] = final_method
print("FINAL:", final_name, final_method)

# ------------------------------------------------------------------ 5. fit on train, evaluate once on test
fitted, test_p = {}, {}
for name in MODELS:
    est = R.calibrated(tuned[name], best_cal[name]).fit(Xtr, ytr)
    fitted[name] = est; test_p[name] = est.predict_proba(Xte)[:, 1]
test_p["Glucose-only LR"] = gl_pipe.fit(Xtr, ytr).predict_proba(Xte)[:, 1]
test_p["Prevalence baseline"] = np.full(len(yte), ytr.mean())

# thresholds from OOF train predictions of the *final* model
p_oof_final = oof[(final_name, final_method)]
t_low, t_high = R.choose_bands(ytr, p_oof_final, 0.95, 0.65)
OUT["thresholds"] = {"t_low": t_low, "t_high": t_high, "low_recall_target": 0.95, "high_ppv_target": 0.65}
print("bands", t_low, t_high)

rows = []
for name in list(MODELS) + ["Glucose-only LR", "Prevalence baseline"]:
    p = test_p[name]
    for lab, thr in [("thr=0.50", 0.5), ("thr=t_low (screen-in)", t_low)]:
        r = R.full_metrics(yte, p, thr); r.update(model=name, operating_point=lab); rows.append(r)
test_df = pd.DataFrame(rows); test_df.to_csv(ART / "test_metrics.csv", index=False)
print(test_df[test_df.operating_point == "thr=0.50"][["model", "pr_auc", "roc_auc", "recall", "specificity", "brier", "ece"]].round(3))

# CV-based comparison (OOF) incl. baselines, at thr 0.5 and t_low
cvrows = []
for name in MODELS:
    for lab, thr in [("thr=0.50", 0.5), ("thr=t_low (screen-in)", t_low)]:
        r = R.full_metrics(ytr, oof[(name, best_cal[name])], thr); r.update(model=name, operating_point=lab); cvrows.append(r)
for name, p in [("Glucose-only LR", gl_oof), ("Prevalence baseline", dummy_oof)]:
    for lab, thr in [("thr=0.50", 0.5), ("thr=t_low (screen-in)", t_low)]:
        r = R.full_metrics(ytr, p, thr); r.update(model=name, operating_point=lab); cvrows.append(r)
pd.DataFrame(cvrows).to_csv(ART / "cv_metrics.csv", index=False)

# bootstrap CIs for the final model on test
pf = test_p[final_name]; boots = []
for _ in range(1000):
    i = rng.integers(0, len(yte), len(yte))
    if yte[i].sum() == 0: continue
    m = R.full_metrics(yte[i], pf[i], t_low)
    boots.append([m["pr_auc"], m["roc_auc"], m["recall"], m["specificity"], m["brier"], m["ece"]])
boots = np.array(boots)
names = ["pr_auc", "roc_auc", "recall_at_tlow", "specificity_at_tlow", "brier", "ece"]
OUT["final_test_bootstrap_95ci"] = {n: [float(np.percentile(boots[:, k], 2.5)), float(np.percentile(boots[:, k], 97.5))]
                                    for k, n in enumerate(names)}

# ------------------------------------------------------------------ 6. risk bands
bt_oof = R.band_table(ytr, p_oof_final, t_low, t_high); bt_oof.to_csv(ART / "bands_oof_train.csv", index=False)
bt_test = R.band_table(yte, pf, t_low, t_high); bt_test.to_csv(ART / "bands_test.csv", index=False)
print(bt_oof.round(1)); print(bt_test.round(1))

# threshold sweep for justification figure
sw = np.linspace(0.05, 0.9, 86)
sweep = pd.DataFrame([{"t": t, **{k: v for k, v in R.metrics_at(ytr, p_oof_final, t).items() if k in ("recall", "specificity", "precision")},
                       "flag_rate": (p_oof_final >= t).mean()} for t in sw])
sweep.to_csv(ART / "threshold_sweep.csv", index=False)
fig, ax = plt.subplots(figsize=(7.5, 4))
ax.plot(sweep.t, sweep.recall, label="Recall (sensitivity)", c="#d62728")
ax.plot(sweep.t, sweep.precision, label="Precision (PPV)", c="#1f77b4")
ax.plot(sweep.t, sweep.specificity, label="Specificity", c="#2ca02c")
ax.plot(sweep.t, sweep.flag_rate, label="Share of people flagged", c="#7f7f7f", ls="--")
ax.axvline(t_low, c="k", ls=":"); ax.axvline(t_high, c="k", ls=":")
ax.axvspan(0, t_low, color="#2ca02c", alpha=.08); ax.axvspan(t_low, t_high, color="#ffbf00", alpha=.12)
ax.axvspan(t_high, 1, color="#d62728", alpha=.08)
ax.text(t_low / 2, 1.02, "LOW", ha="center", fontsize=8); ax.text((t_low + t_high) / 2, 1.02, "MEDIUM", ha="center", fontsize=8)
ax.text((t_high + 1) / 2, 1.02, "HIGH", ha="center", fontsize=8)
ax.set_xlim(0, .95); ax.set_ylim(0, 1.08); ax.set_xlabel("Calibrated risk threshold"); ax.legend(fontsize=8, loc="center right")
ax.set_title("Threshold selection on out-of-fold training predictions")
plt.tight_layout(); plt.savefig(FIG / "07_threshold_bands.png"); plt.close()

# ------------------------------------------------------------------ 7. capacity analysis
cap = {}
cap["model_test"] = R.capacity_curve(yte, pf)
cap["glucose_test"] = R.capacity_curve(yte, test_p["Glucose-only LR"])
cap["random_test"] = R.capacity_curve(yte, rng.random(len(yte)))
cap["model_oof"] = R.capacity_curve(ytr, p_oof_final)
cap["glucose_oof"] = R.capacity_curve(ytr, gl_oof)
for k, v in cap.items(): v.to_csv(ART / f"capacity_{k}.csv", index=False)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for lab, d, c in [("Final model (OOF train)", cap["model_oof"], "#1f77b4"), ("Glucose-only (OOF train)", cap["glucose_oof"], "#7f7f7f")]:
    ax[0].plot(d.capacity_frac * 100, d.recall, marker="o", ms=3, label=lab, c=c)
    ax[1].plot(d.capacity_frac * 100, d.fp, marker="o", ms=3, label=lab, c=c)
ax[0].plot([0, 100], [0, 1], "k:", label="Random selection")
ax[0].set_xlabel("Follow-up capacity (% of people screened)"); ax[0].set_ylabel("Recall (cases found)")
ax[0].set_title("Recall vs. follow-up capacity"); ax[0].legend(fontsize=8)
ax[1].set_xlabel("Follow-up capacity (% of people screened)"); ax[1].set_ylabel("False positives (people followed up without diabetes)")
ax[1].set_title("False-positive workload vs. capacity (n=614)")
for a in ax:
    for q in (25, 40): a.axvline(q, c="#999", ls=":", lw=.8)
plt.tight_layout(); plt.savefig(FIG / "08_capacity.png"); plt.close()

# ------------------------------------------------------------------ 8. standard evaluation plots
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for name in MODELS:
    pr, rc, _ = precision_recall_curve(ytr, oof[(name, best_cal[name])])
    ax[0].plot(rc, pr, c=PAL[name], label=f"{name} (AP={average_precision_score(ytr, oof[(name, best_cal[name])]):.3f})")
pr, rc, _ = precision_recall_curve(ytr, gl_oof); ax[0].plot(rc, pr, c=PAL["Glucose-only LR"], ls="--", label=f"Glucose-only (AP={average_precision_score(ytr, gl_oof):.3f})")
ax[0].axhline(ytr.mean(), c="#bbb", ls=":", label="Prevalence"); ax[0].set_xlabel("Recall"); ax[0].set_ylabel("Precision")
ax[0].set_title("Precision-recall curves (5-fold OOF, train)"); ax[0].legend(fontsize=7)
for name in MODELS:
    pr, rc, _ = precision_recall_curve(yte, test_p[name])
    ax[1].plot(rc, pr, c=PAL[name], label=f"{name} (AP={average_precision_score(yte, test_p[name]):.3f})")
ax[1].axhline(yte.mean(), c="#bbb", ls=":"); ax[1].set_xlabel("Recall"); ax[1].set_title("Precision-recall curves (held-out test, n=154)")
ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig(FIG / "03_pr_curves.png"); plt.close()

fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
ax = axs[0]; ax.plot([0, 1], [0, 1], "k:", label="Perfect")
for name in MODELS:
    fr, mp = calibration_curve(ytr, oof[(name, "none")], n_bins=8, strategy="quantile")
    ax.plot(mp, fr, "o--", c=PAL[name], ms=4, alpha=.6)
    fr, mp = calibration_curve(ytr, oof[(name, best_cal[name])], n_bins=8, strategy="quantile")
    ax.plot(mp, fr, "o-", c=PAL[name], ms=4, label=f"{name} ({best_cal[name]})")
ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed fraction positive")
ax.set_title("Reliability: dashed = before, solid = after calibration (OOF)"); ax.legend(fontsize=7)
bars = cal.pivot(index="model", columns="calibration", values="brier").loc[MODELS, ["none", "sigmoid", "isotonic"]]
bars.plot.bar(ax=axs[1], rot=20, color=["#bbbbbb", "#1f77b4", "#ff7f0e"]); axs[1].set_ylabel("Brier score (lower = better)")
axs[1].set_ylim(bars.values.min() * .9, bars.values.max() * 1.05); axs[1].set_title("Brier score by calibration method (OOF)")
barse = cal.pivot(index="model", columns="calibration", values="ece").loc[MODELS, ["none", "sigmoid", "isotonic"]]
barse.plot.bar(ax=axs[2], rot=20, color=["#bbbbbb", "#1f77b4", "#ff7f0e"]); axs[2].set_ylabel("ECE (lower = better)")
axs[2].set_title("Expected calibration error by method (OOF)")
plt.tight_layout(); plt.savefig(FIG / "04_calibration.png"); plt.close()

fig, axs = plt.subplots(1, 3, figsize=(13.5, 4))
for ax, (title, thr) in zip(axs[:2], [("Test, threshold 0.50", .5), (f"Test, threshold {t_low:.2f} (screen-in)", t_low)]):
    ConfusionMatrixDisplay.from_predictions(yte, (pf >= thr).astype(int), display_labels=["No diabetes", "Diabetes"],
                                            cmap="Blues", ax=ax, colorbar=False); ax.grid(False); ax.set_title(f"{final_name}\n{title}", fontsize=9)
b = R.assign_bands(pf, t_low, t_high)
cm = pd.crosstab(pd.Categorical(b, ["Low", "Medium", "High"]), pd.Categorical(yte, [0, 1]))
axs[2].imshow(cm.values, cmap="Blues"); axs[2].grid(False)
axs[2].set_xticks([0, 1]); axs[2].set_xticklabels(["No diabetes", "Diabetes"]); axs[2].set_yticks(range(3)); axs[2].set_yticklabels(["Low", "Medium", "High"])
for i in range(3):
    for j in range(2): axs[2].text(j, i, cm.values[i, j], ha="center", va="center", fontsize=13, color="k")
axs[2].set_title("Risk bands vs. outcome (test)", fontsize=9)
plt.tight_layout(); plt.savefig(FIG / "05_confusion_bands.png"); plt.close()

# ------------------------------------------------------------------ 9. interpretation + learning curve
final_cal = fitted[final_name]
pi = permutation_importance(final_cal, Xte, yte, scoring="average_precision", n_repeats=50, random_state=R.SEED)
imp = pd.DataFrame({"feature": R.FEATURES, "mean": pi.importances_mean, "std": pi.importances_std}).sort_values("mean")
imp.to_csv(ART / "permutation_importance_test.csv", index=False)
lr_fit = R.make_model("Logistic Regression", **{k: v for k, v in OUT["best_params"]["Logistic Regression"].items()}).fit(Xtr, ytr)
coef_names = R.FEATURES + [f"{R.FEATURES[i]} (was missing)" for i in lr_fit.named_steps["impute"].indicator_.features_]
coef = pd.DataFrame({"feature": coef_names, "coef_std": lr_fit.named_steps["clf"].coef_[0]})
coef["odds_ratio_per_SD"] = np.exp(coef.coef_std); coef.sort_values("coef_std").to_csv(ART / "lr_coefficients.csv", index=False)
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].barh(imp.feature, imp["mean"], xerr=imp["std"], color="#1f77b4"); ax[0].set_xlabel("Drop in PR-AUC when feature is shuffled (test)")
ax[0].set_title(f"Permutation importance - {final_name}")
c2 = coef.sort_values("coef_std"); ax[1].barh(c2.feature, c2.coef_std, color=np.where(c2.coef_std > 0, "#d62728", "#1f77b4"))
ax[1].set_xlabel("Standardised log-odds coefficient"); ax[1].set_title("Logistic regression coefficients (uncalibrated fit)")
plt.tight_layout(); plt.savefig(FIG / "06_interpretation.png"); plt.close()

sizes, trs, vas = learning_curve(R.calibrated(tuned[final_name], final_method), Xtr, ytr, cv=cv5, scoring="average_precision",
                                 train_sizes=np.linspace(.15, 1, 8), random_state=R.SEED, shuffle=True, n_jobs=2)
fig, ax = plt.subplots(figsize=(6.5, 4))
for arr, lab, c in [(trs, "Training PR-AUC", "#ff7f0e"), (vas, "Validation PR-AUC", "#1f77b4")]:
    ax.plot(sizes, arr.mean(1), "o-", c=c, label=lab); ax.fill_between(sizes, arr.mean(1) - arr.std(1), arr.mean(1) + arr.std(1), color=c, alpha=.15)
ax.set_xlabel("Training examples"); ax.set_ylabel("PR-AUC"); ax.set_title("Learning curve (final calibrated model)"); ax.legend()
plt.tight_layout(); plt.savefig(FIG / "09_learning_curve.png"); plt.close()
OUT["learning_curve"] = {"sizes": sizes.tolist(), "train": trs.mean(1).tolist(), "val": vas.mean(1).tolist()}

# validation curve of C for the LR (hyperparameter evidence)
Cs = [0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30]
vc_tr, vc_va = [], []
for C in Cs:
    pp = R.make_model("Logistic Regression", C=C, class_weight=OUT["best_params"]["Logistic Regression"].get("class_weight"))
    s_tr, s_va = [], []
    for a, bb in RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=R.SEED).split(Xtr, ytr):
        pp.fit(Xtr[a], ytr[a]); s_tr.append(average_precision_score(ytr[a], pp.predict_proba(Xtr[a])[:, 1]))
        s_va.append(average_precision_score(ytr[bb], pp.predict_proba(Xtr[bb])[:, 1]))
    vc_tr.append(np.mean(s_tr)); vc_va.append(np.mean(s_va))
fig, ax = plt.subplots(figsize=(6, 3.8)); ax.semilogx(Cs, vc_tr, "o-", c="#ff7f0e", label="Train"); ax.semilogx(Cs, vc_va, "o-", c="#1f77b4", label="Validation")
ax.set_xlabel("Inverse regularisation C"); ax.set_ylabel("PR-AUC"); ax.set_title("Validation curve - Logistic Regression"); ax.legend()
plt.tight_layout(); plt.savefig(FIG / "10_validation_curve.png"); plt.close()

# ------------------------------------------------------------------ 10. robustness & fairness
final_pipe = tuned[final_name]
rob = {}

# (a) imputation strategy ablation (5x2 repeated CV, whole pipeline refit in each fold)
def lr_with(imputer, indicator=True, rows=None, drop_cols=()):
    keep = [i for i, c in enumerate(R.FEATURES) if c not in drop_cols]
    kw = {k: v for k, v in OUT["best_params"]["Logistic Regression"].items()}
    steps = [("sel", FunctionTransformer(lambda Z, k=keep: Z[:, k])),
             ("zero2nan", FunctionTransformer(lambda Z, cols=[R.FEATURES[i] for i in keep]: np.where(
                 (Z == 0) & np.isin(np.arange(Z.shape[1]), [j for j, c in enumerate(cols) if c in R.ZERO_IS_MISSING])[None, :], np.nan, Z))),
             ("impute", imputer), ("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=2000, **kw))]
    return Pipeline(steps)
def cv_ap(pipe, Xa, ya):
    sc = []
    for a, b in RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=R.SEED).split(Xa, ya):
        pipe.fit(Xa[a], ya[a]); sc.append(average_precision_score(ya[b], pipe.predict_proba(Xa[b])[:, 1]))
    return float(np.mean(sc)), float(np.std(sc))
abl = {}
abl["Median + missing-indicators (chosen)"] = cv_ap(lr_with(SimpleImputer(strategy="median", add_indicator=True)), Xtr, ytr)
abl["Median, no indicators"] = cv_ap(lr_with(SimpleImputer(strategy="median")), Xtr, ytr)
abl["Mean imputation"] = cv_ap(lr_with(SimpleImputer(strategy="mean")), Xtr, ytr)
abl["KNN imputation (k=5)"] = cv_ap(lr_with(KNNImputer(n_neighbors=5)), Xtr, ytr)
Xc = np.where(Xtr[:, R.ZERO_IDX] == 0, np.nan, Xtr[:, R.ZERO_IDX]); cc = ~np.isnan(Xc).any(1)
abl[f"Complete-case only (n={cc.sum()} of {len(ytr)})"] = cv_ap(lr_with(SimpleImputer(strategy="median")), Xtr[cc], ytr[cc])
raw0 = Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=2000, **OUT["best_params"]["Logistic Regression"]))])
abl["Naive: keep zeros as real values"] = cv_ap(raw0, Xtr, ytr)
abl["Drop Insulin + SkinThickness (49% / 30% missing)"] = cv_ap(lr_with(SimpleImputer(strategy="median", add_indicator=True), drop_cols=("Insulin", "SkinThickness")), Xtr, ytr)
abl["Drop DiabetesPedigreeFunction (proxy for family history)"] = cv_ap(lr_with(SimpleImputer(strategy="median", add_indicator=True), drop_cols=("DiabetesPedigreeFunction",)), Xtr, ytr)
abl["Drop Age + Pregnancies (demographic proxies)"] = cv_ap(lr_with(SimpleImputer(strategy="median", add_indicator=True), drop_cols=("Age", "Pregnancies")), Xtr, ytr)
rob["ablation_pr_auc_cv"] = {k: {"mean": v[0], "std": v[1]} for k, v in abl.items()}
pd.DataFrame([{"setting": k, "pr_auc_mean": v[0], "pr_auc_std": v[1]} for k, v in abl.items()]).to_csv(ART / "ablation.csv", index=False)

# (b) missingness stress: blank out extra fraction of Glucose/BMI/Insulin/Skin on TEST data (model fit on train unchanged)
stress = []
cols_s = [R.FEATURES.index(c) for c in ["Glucose", "BMI", "Insulin", "SkinThickness", "BloodPressure"]]
for frac in [0, .1, .2, .3, .5]:
    aps, rcs, brs = [], [], []
    for _ in range(30):
        Xs = Xte.copy().astype(float)
        mask = rng.random((len(Xs), len(cols_s))) < frac
        for j, c in enumerate(cols_s): Xs[mask[:, j], c] = 0  # zero is the missing-code
        p = final_cal.predict_proba(Xs)[:, 1]
        aps.append(average_precision_score(yte, p)); rcs.append(R.metrics_at(yte, p, t_low)["recall"]); brs.append(R.full_metrics(yte, p)["brier"])
    stress.append({"extra_missing_frac": frac, "pr_auc": np.mean(aps), "recall_at_tlow": np.mean(rcs), "brier": np.mean(brs)})
pd.DataFrame(stress).to_csv(ART / "stress_missingness.csv", index=False); rob["missingness_stress"] = stress

# (c) age distribution shift on the full data (diagnostic only; test split of final model is not used for selection)
age_all = X[:, R.FEATURES.index("Age")]
old = np.where(age_all > 40)[0]; rng.shuffle(old); eval_idx = old[: len(old) // 2]
young_idx = np.where(age_all <= 30)[0]
young_idx = young_idx[~np.isin(young_idx, eval_idx)]
pool_idx = np.setdiff1d(np.arange(len(y)), eval_idx)
shift_pipe = R.calibrated(tuned[final_name], final_method)
def fit_eval(tr_idx):
    m = R.calibrated(tuned[final_name], final_method).fit(X[tr_idx], y[tr_idx]); p = m.predict_proba(X[eval_idx])[:, 1]
    return average_precision_score(y[eval_idx], p), R.metrics_at(y[eval_idx], p, t_low)["recall"], R.full_metrics(y[eval_idx], p)["brier"], p.mean()
yo = fit_eval(young_idx)
ctrl = np.array([fit_eval(rng.choice(pool_idx, len(young_idx), replace=False)) for _ in range(15)])
rob["age_shift"] = {"n_train_young": int(len(young_idx)), "n_eval_over40": int(len(eval_idx)), "eval_prevalence": float(y[eval_idx].mean()),
                    "trained_on_age<=30": {"pr_auc": yo[0], "recall_at_tlow": yo[1], "brier": yo[2], "mean_pred": yo[3]},
                    "control_random_same_size": {"pr_auc": ctrl[:, 0].mean(), "recall_at_tlow": ctrl[:, 1].mean(), "brier": ctrl[:, 2].mean(), "mean_pred": ctrl[:, 3].mean()}}

# (d) subgroup performance on OOF train predictions (larger n than test)
age_g = pd.cut(age_tr, [0, 30, 45, 100], labels=["21-30", "31-45", ">45"])
preg_g = pd.cut(Xtr[:, 0], [-1, 0, 3, 100], labels=["0 pregnancies", "1-3", "4+"])
bmi_g = pd.cut(np.where(Xtr[:, R.FEATURES.index("BMI")] == 0, np.nan, Xtr[:, R.FEATURES.index("BMI")]), [0, 25, 30, 100], labels=["BMI<25", "25-30", "BMI>=30"])
sub = []
for gname, g in [("Age", age_g), ("Pregnancies", preg_g), ("BMI", bmi_g)]:
    for lv in g.categories:
        m = np.asarray(g == lv)
        if m.sum() < 20 or ytr[m].sum() == 0: continue
        r = R.metrics_at(ytr[m], p_oof_final[m], t_low)
        sub.append({"group": gname, "level": lv, "n": int(m.sum()), "prevalence": float(ytr[m].mean()),
                    "recall_at_tlow": r["recall"], "specificity_at_tlow": r["specificity"], "flag_rate": float((p_oof_final[m] >= t_low).mean()),
                    "pr_auc": average_precision_score(ytr[m], p_oof_final[m]), "mean_pred": float(p_oof_final[m].mean()), "observed": float(ytr[m].mean())})
sub = pd.DataFrame(sub); sub.to_csv(ART / "subgroups_oof.csv", index=False)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
lab = sub.group + ": " + sub.level.astype(str)
x = np.arange(len(sub)); ax[0].bar(x - .2, sub.recall_at_tlow, .4, label="Recall", color="#d62728"); ax[0].bar(x + .2, sub.specificity_at_tlow, .4, label="Specificity", color="#2ca02c")
ax[0].set_xticks(x); ax[0].set_xticklabels(lab, rotation=40, ha="right", fontsize=7); ax[0].legend(fontsize=7); ax[0].set_title(f"Subgroup recall/specificity at t={t_low:.2f} (OOF)")
ax[1].bar(x - .2, sub.observed, .4, label="Observed rate", color="#555"); ax[1].bar(x + .2, sub.mean_pred, .4, label="Mean predicted", color="#1f77b4")
ax[1].set_xticks(x); ax[1].set_xticklabels(lab, rotation=40, ha="right", fontsize=7); ax[1].legend(fontsize=7); ax[1].set_title("Subgroup calibration-in-the-large (OOF)")
plt.tight_layout(); plt.savefig(FIG / "11_subgroups.png"); plt.close()

fig, ax = plt.subplots(figsize=(6, 3.8)); st = pd.DataFrame(stress)
ax.plot(st.extra_missing_frac * 100, st.pr_auc, "o-", label="PR-AUC"); ax.plot(st.extra_missing_frac * 100, st.recall_at_tlow, "s-", label=f"Recall @ t={t_low:.2f}")
ax.set_xlabel("Extra % of lab/clinical values blanked at test time"); ax.set_title("Robustness to additional missingness"); ax.legend()
plt.tight_layout(); plt.savefig(FIG / "12_missingness_stress.png"); plt.close()

OUT["robustness"] = rob

# ------------------------------------------------------------------ 11. persist artifacts for the app
joblib.dump({"model": final_cal, "feature_names": R.FEATURES, "t_low": t_low, "t_high": t_high,
             "train_prevalence": float(ytr.mean()), "final_name": final_name, "calibration": final_method}, ART / "final_model.joblib")
pd.DataFrame({"y": ytr, "p": p_oof_final, "age": age_tr}).to_csv(ART / "oof_final.csv", index=False)
pd.DataFrame({"y": yte, "p": pf}).to_csv(ART / "test_final.csv", index=False)
cal.to_csv(ART / "calibration_oof.csv", index=False)
json.dump(OUT, open(ART / "metrics.json", "w"), indent=2, default=float)
print("DONE")
