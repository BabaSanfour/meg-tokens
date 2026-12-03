"""Assert every number the F13 and F14 write-ups quote against the ssm derivatives."""

from scripts.verify._root import group_beh

import pandas as pd

from meg_tokens.behavior.analyses.sequential_sampling import MECHANISTIC_MODELS
from meg_tokens.reports.behavior.modeling import urgency_contrast_rows


R = group_beh()


def table(name):
    return pd.read_csv(R / f"sub-group_task-tokens_desc-{name}_beh.tsv", sep="\t")


failures = []


def check(label, actual, expected, tol):
    if pd.isna(actual) or abs(float(actual) - expected) > tol:
        failures.append(f"{label}: derivative {actual} vs doc {expected}")


def rel(p):
    return abs(p) * 0.02 + (5e-4 if p > 0.01 else 0.0)


# --- in-sample delta BIC ----------------------------------------------------
c = table("ssmcomparisonstats")
insample = c.loc[(c["condition"] == "all") & (c["criterion"] == "bic")
                 & c["model"].notna()].set_index("model")
for model, delta, t_stat, p, favouring in (
    ("urgency_free_tau", -252.9, -7.97, 5.3e-9, 30),
    ("urgency", -239.6, -7.99, 5.0e-9, 30),
    ("additive_urgency", -232.7, -8.80, 6.1e-10, 31),
    ("urgency_variability", -227.4, -7.56, 1.6e-8, 30),
    ("collapsing", -170.2, -10.27, 1.7e-11, 31),
    ("ddm_variability", 11.1, 9.18, 2.4e-10, 2),
    ("filtered_fixed", 85.5, 11.64, 7.6e-13, 1),
):
    row = insample.loc[model]
    check(f"{model} deltaBIC", row["mean"], delta, 0.05)
    check(f"{model} t", row["t"], t_stat, 5e-3)
    check(f"{model} p", row["p"], p, rel(p))
    check(f"{model} favouring", row["n_subjects_favoring_candidate"], favouring, 0)

# --- the urgency-parameter entry (F14) --------------------------------------
# Every number the F14 entry quotes, including the two equivalence bounds it
# argues its nulls from. A bound is a claim; if it drifts, the entry is wrong.
urgency = urgency_contrast_rows(c).set_index("parameter")
for parameter, delta, p_value, bound in (
    ("drift_scale", +0.0290, 1.5e-5, 0.0385),
    ("urgency_scale", -0.0964, 0.0303, 0.1684),
    ("urgency_onset_s", +0.0049, 0.9345, 0.1043),
    ("nondecision_s", +0.000024, 0.9751, 0.00129),
):
    urow = urgency.loc[parameter]
    check(f"{parameter} delta", urow["mean_difference"], delta, 5e-4 if abs(delta) > 1e-3 else 5e-6)
    check(f"{parameter} p", urow["p"], p_value, rel(p_value))
    check(f"{parameter} equivalence bound", urow["equivalence_bound"], bound,
          5e-4 if bound > 0.01 else 5e-6)
check("urgency_scale t", urgency.loc["urgency_scale", "t"], -2.27, 5e-3)
# The paired interval must be registered, not rebuilt by the figure.
check("urgency_scale ci low", urgency.loc["urgency_scale", "ci95_low"], -0.1830, 5e-4)
check("urgency_scale ci high", urgency.loc["urgency_scale", "ci95_high"], -0.0098, 5e-4)

# The censoring is asymmetric in the direction of the effect: that asymmetry is
# the objection the refit panel exists to answer, so it is pinned too.
ba = table("ssmboundaryaudit")
ua = ba.loc[ba["model"] == "urgency"].set_index("condition")
check("urgency_scale pinned fast", ua.loc["fast", "urgency_scale_near_upper"], 5, 0)
check("urgency_scale pinned slow", ua.loc["slow", "urgency_scale_near_upper"], 9, 0)
# Non-decision time at its lower limit in the pooled cells.
pooled = ba.loc[ba["condition"] == "all"].set_index("model")["nondecision_s_near_lower"]
check("nondecision at floor (min)", pooled.min(), 27, 0)
check("nondecision at floor (max)", pooled.max(), 32, 0)
for model in ("urgency", "urgency_free_tau", "urgency_variability", "additive_urgency", "collapsing"):
    check(f"{model} nondecision at floor", pooled[model], 32, 0)

# --- held-out ---------------------------------------------------------------
h = table("ssmheldoutstats")
heldout = h.loc[h["condition"] == "all"].set_index("model")
for model, delta, lo, hi, p, favouring in (
    ("urgency_free_tau", +0.261, +0.194, +0.327, 5.2e-9, 30),
    ("urgency", +0.245, +0.182, +0.308, 5.8e-9, 30),
    ("urgency_variability", +0.245, +0.181, +0.308, 7.2e-9, 30),
    ("additive_urgency", +0.237, +0.181, +0.294, 1.1e-9, 31),
    ("collapsing", +0.176, +0.140, +0.211, 3.1e-11, 31),
    ("ddm_variability", -0.003, -0.011, +0.004, 0.36, 9),
    ("filtered_fixed", -0.096, -0.116, -0.076, 4.4e-11, 1),
):
    row = heldout.loc[model]
    check(f"heldout {model}", row["mean"], delta, 5e-4)
    check(f"heldout {model} lo", row["ci95_low"], lo, 5e-4)
    check(f"heldout {model} hi", row["ci95_high"], hi, 5e-4)
    check(f"heldout {model} p", row["p"], p, rel(p))
    check(f"heldout {model} favouring", row["n_subjects_favoring_candidate"], favouring, 0)

# --- pairwise, held out -----------------------------------------------------
hp = table("ssmheldoutpairwise")
hp = hp.loc[hp["condition"] == "all"]


def pair(first, second):
    """(mean, lo, hi, t, p, dz, favouring first) with first - second as the sign."""
    fwd = hp.loc[(hp["model_a"] == first) & (hp["model_b"] == second)]
    if len(fwd):
        r = fwd.iloc[0]
        return (r["mean"], r["ci95_low"], r["ci95_high"], r["t"], r["p"], r["cohens_dz"],
                r["n_subjects_favoring_model_a"])
    r = hp.loc[(hp["model_a"] == second) & (hp["model_b"] == first)].iloc[0]
    return (-r["mean"], -r["ci95_high"], -r["ci95_low"], -r["t"], r["p"], -r["cohens_dz"],
            r["n_subjects_favoring_model_b"])


for (first, second), quoted in {
    ("urgency", "collapsing"): (0.070, 0.040, 0.099, 4.76, 4.3e-5, 0.84, 28),
    ("additive_urgency", "collapsing"): (0.062, 0.036, 0.088, 4.87, 3.1e-5, 0.86, 26),
    ("urgency", "additive_urgency"): (0.008, -0.009, 0.025, 0.94, 0.35, 0.17, 24),
    ("urgency_free_tau", "urgency"): (0.015, 0.009, 0.022, 4.73, 4.6e-5, 0.84, 24),
    ("urgency_free_tau", "additive_urgency"): (0.023, 0.006, 0.040, 2.75, 0.0098, 0.49, 28),
    ("urgency_variability", "urgency"): (-0.0003, -0.0017, 0.0010, -0.54, 0.59, -0.10, 16),
    ("ddm_variability", "ddm"): (-0.003, -0.011, 0.004, -0.94, 0.36, -0.17, 9),
}.items():
    got = pair(first, second)
    for name, q, g, tol in zip(
        ("mean", "lo", "hi", "t", "p", "dz", "favouring"), quoted, got,
        (5e-4, 5e-4, 5e-4, 5e-3, rel(quoted[4]), 5e-3, 0),
    ):
        if name in ("mean", "lo", "hi") and abs(q) < 0.001:
            tol = 5e-5
        check(f"{first} - {second} {name}", g, q, tol)

# --- the pooling check ------------------------------------------------------
hr = table("ssmheldoutrobustness")
pool = hr.loc[hr["analysis"] == "ssm_heldout_condition_pooling"].set_index("model")
for model, mean, t_stat, p in (("urgency", -0.014, -3.33, 0.0022),
                               ("collapsing", -0.010, -2.73, 0.010)):
    check(f"pooling {model} mean", pool.loc[model, "mean"], mean, 5e-4)
    check(f"pooling {model} t", pool.loc[model, "t"], t_stat, 5e-3)
    check(f"pooling {model} p", pool.loc[model, "p"], p, 5e-4)

# --- held-out contrast robustness -------------------------------------------
subsets = hr.loc[hr["analysis"] == "ssm_heldout_identifiability_subset"].set_index("subset")
for subset, n, mean, t, p in (
    ("all_subjects", 32, 0.0695, 4.76, 4.3e-5),
    ("urgency_scale_not_pinned", 24, 0.0660, 4.01, 5.5e-4),
    ("finite_observed_information_se", 15, 0.0589, 2.66, 0.019),
):
    row = subsets.loc[subset]
    check(f"{subset} n", row["n_subjects"], n, 0)
    check(f"{subset} mean", row["mean"], mean, 5e-4)
    check(f"{subset} t", row["t"], t, 5e-3)
    check(f"{subset} p", row["p"], p, max(p * 0.05, 1e-9))
check("pinned vs unpinned t", subsets.loc["pinned_versus_unpinned", "t"], -0.38, 5e-3)
check("pinned vs unpinned p", subsets.loc["pinned_versus_unpinned", "p"], 0.71, 5e-3)

influence = hr.loc[hr["analysis"] == "ssm_heldout_influence"].set_index("criterion")
loo = influence.loc["leave_one_subject_out"]
check("worst leave-one-out t", loo["least_favourable_t"], 4.50, 5e-3)
check("worst leave-one-out p", loo["least_favourable_p"], 9.5e-5, 5e-6)
if loo["most_favourable_subject"] != "H20":
    failures.append(f"most favourable deletion is {loo['most_favourable_subject']}, doc says H20")
check("wilcoxon p", influence.loc["distribution_free", "wilcoxon_p"], 3.2e-5, 1e-6)
check("sign test p", influence.loc["distribution_free", "sign_test_p"], 1.9e-5, 1e-6)

# --- per-subject ranges -----------------------------------------------------
ho = table("ssmheldout")
w = ho.loc[ho["condition"] == "all"].groupby(["subject", "model"])[
    "heldout_log_likelihood_per_trial"].mean().unstack()
d = w["urgency"] - w["collapsing"]
check("urgency - collapsing min", d.min(), -0.170, 5e-4)
check("urgency - collapsing max", d.max(), 0.201, 5e-4)
check("urgency absolute min", w["urgency"].min(), -1.288, 5e-4)
check("urgency absolute max", w["urgency"].max(), -0.193, 5e-4)
favouring = {m: int((w[m] - w["ddm"] > 0).sum()) for m in w.columns if m != "ddm"}
for m in ("urgency", "urgency_free_tau", "urgency_variability", "additive_urgency", "collapsing"):
    if not 26 <= favouring[m] <= 31:
        failures.append(f"{m} favouring vs ddm {favouring[m]} outside 26-31")

# --- log-odds models (Act 3 tables and the evidence-scale bullet) ------------
cs = table("ssmcomparisonstats")
cs = cs.loc[(cs["analysis"] == "ssm_mechanistic_model_comparison") & (cs["condition"] == "all")
            & (cs["criterion"] == "bic")].set_index("model")
hs = table("ssmheldoutstats")
hs = hs.loc[hs["condition"] == "all"].set_index("model")
for model, dbic, t_bic, favour_bic, dll, low, high, favour_ll in (
    ("urgency_free_tau_logodds", -210.7, -6.83, 29, 0.215, 0.152, 0.278, 29),
    ("urgency_logodds", -207.1, -6.76, 29, 0.211, 0.148, 0.275, 29),
    ("additive_urgency_logodds", -197.9, -7.26, 29, 0.199, 0.141, 0.256, 29),
    ("collapsing_logodds", -162.9, -8.13, 29, 0.167, 0.124, 0.209, 29),
    ("ddm_logodds", -14.8, -2.14, 18, 0.014, -0.001, 0.028, 19),
    ("filtered_fixed_logodds", 64.3, 7.57, 6, -0.070, -0.089, -0.052, 4),
):
    check(f"{model} dBIC", cs.loc[model, "mean"], dbic, 0.05)
    check(f"{model} dBIC t", cs.loc[model, "t"], t_bic, 5e-3)
    check(f"{model} dBIC favouring", cs.loc[model, "n_subjects_favoring_candidate"], favour_bic, 0)
    check(f"{model} heldout", hs.loc[model, "mean"], dll, 5e-4)
    check(f"{model} heldout ci low", hs.loc[model, "ci95_low"], low, 5e-4)
    check(f"{model} heldout ci high", hs.loc[model, "ci95_high"], high, 5e-4)
    check(f"{model} heldout favouring", hs.loc[model, "n_subjects_favoring_candidate"], favour_ll, 0)
pairs = table("ssmheldoutpairwise")
pairs = pairs.loc[pairs["condition"] == "all"].set_index(["model_a", "model_b"])
for base, difference, p_value, favour in (
    ("urgency", 0.034, 4.5e-8, 32), ("urgency_free_tau", 0.045, 1.3e-8, 32),
    ("additive_urgency", 0.039, 5.5e-8, 32), ("collapsing", 0.009, 0.053, 20),
    ("ddm", -0.014, 0.061, 13), ("filtered_fixed", -0.026, 0.020, 12),
):
    row = pairs.loc[(base, base + "_logodds")]
    check(f"{base} lead - log odds", row["mean"], difference, 5e-4)
    check(f"{base} lead - log odds p", row["p"], p_value, max(5e-4, 0.05 * p_value))
    check(f"{base} lead - log odds favouring", row["n_subjects_favoring_model_a"], favour, 0)
check("held-out pairs", len(pairs), 91, 0)

# --- model recovery ---------------------------------------------------------
m = table("ssmmodelrecoverystats")
diag = m.loc[m["true_model"] == m["selected_model"]].set_index(
    ["truth_subset", "criterion", "true_model"]).sort_index()
assert len(diag.loc[("all", "bic")]) == len(MECHANISTIC_MODELS)
expected_bic = {"collapsing": 12, "filtered_fixed": 12, "ddm_logodds": 12,
                "ddm": 11, "urgency": 11, "collapsing_logodds": 11, "filtered_fixed_logodds": 11,
                "urgency_logodds": 8, "additive_urgency_logodds": 8,
                "additive_urgency": 5, "urgency_free_tau": 4, "urgency_free_tau_logodds": 3,
                "ddm_variability": 0, "urgency_variability": 0}
expected_aic = {"ddm_variability": 1, "urgency_variability": 0}
for model, n in expected_bic.items():
    row = diag.loc[("all", "bic", model)]
    check(f"bic recovery {model}", row["selection_rate"] * row["n_repetitions"], n, 1e-9)
for model, n in expected_aic.items():
    row = diag.loc[("all", "aic", model)]
    check(f"aic recovery {model}", row["selection_rate"] * row["n_repetitions"], n, 1e-9)
check("bic correct cases", sum(expected_bic.values()), 108, 0)
aic_diag = diag.loc[("all", "aic")]
check("aic correct cases", (aic_diag["selection_rate"] * aic_diag["n_repetitions"]).sum(), 104, 1e-9)
five = ["ddm", "collapsing", "filtered_fixed", "urgency", "additive_urgency"]
check("main five recovered", sum(expected_bic[name] for name in five), 51, 0)
for model, n in (("ddm_variability", 2), ("urgency_variability", 7)):
    row = diag.loc[("excluding_nested_limit", "bic", model)]
    check(f"{model} non-nested truths", row["n_repetitions"], n, 0)
    check(f"{model} non-nested recovered", row["selection_rate"], 0.0, 0)
mm = m.loc[(m["truth_subset"] == "all") & (m["criterion"] == "bic")].set_index(
    ["true_model", "selected_model"])
for (true, selected), n in {
    ("ddm_variability", "ddm"): 12, ("urgency_variability", "urgency"): 8,
    ("urgency_variability", "additive_urgency"): 2, ("urgency_variability", "urgency_logodds"): 2,
    ("urgency_free_tau", "urgency"): 3, ("urgency_free_tau", "additive_urgency"): 2,
    ("additive_urgency", "urgency"): 2, ("additive_urgency", "additive_urgency_logodds"): 5,
}.items():
    row = mm.loc[(true, selected)]
    check(f"{true} -> {selected}", row["selection_rate"] * row["n_repetitions"], n, 1e-9)

rec = table("ssmmodelrecovery")
margins = []
for _, g in rec.groupby(["true_model", "repetition"]):
    b = sorted(g["bic"])
    margins.append(b[1] - b[0])
margins = pd.Series(margins)
check("recovery cases", len(margins), 168, 0)
check("median BIC margin", margins.median(), 4.1, 0.05)
check("margins under 10", (margins < 10).sum(), 157, 0)

# --- parameter recovery -----------------------------------------------------
pr = table("ssmparameterrecoverystats")
pr = pr.loc[pr["truth_subset"] == "all"].set_index(["true_model", "parameter"])
for key, r, low, high in (
    (("urgency", "urgency_scale"), 0.928, 0.76, 0.98),
    (("urgency", "urgency_onset_s"), 0.911, 0.71, 0.97),
    (("additive_urgency", "additive_scale"), 0.967, 0.88, 0.99),
    (("urgency", "drift_scale"), 0.990, 0.96, 1.00),
    (("urgency_free_tau", "filter_tau_s"), 1.000, 1.00, 1.00),
    (("urgency_free_tau", "urgency_onset_s"), 0.746, 0.30, 0.92),
):
    row = pr.loc[key]
    check(f"recovery {key} r", row["correlation"], r, 5e-4)
    check(f"recovery {key} ci low", row["correlation_ci95_low"], low, 5e-3)
    check(f"recovery {key} ci high", row["correlation_ci95_high"], high, 5e-3)
check("collapse_rate r", pr.loc[("collapsing", "collapse_rate"), "correlation"], 0.912, 5e-4)
for key, r in (
    (("ddm_variability", "start_fraction"), 0.05),
    (("urgency_variability", "start_fraction"), 0.28),
    (("ddm_variability", "nondecision_spread_s"), -0.08),
    (("urgency_variability", "nondecision_spread_s"), 0.32),
    (("filtered_fixed", "nondecision_s"), 0.999),
    (("ddm_logodds", "nondecision_s"), 0.999),
):
    check(f"recovery {key} r", pr.loc[key, "correlation"], r, 5e-3)
nd = pr.xs("nondecision_s", level="parameter")["correlation"].drop(["filtered_fixed", "ddm_logodds"])
check("nondecision r min", nd.min(), -0.49, 5e-3)
check("nondecision r max", nd.max(), 0.50, 5e-3)
check("recovery cases per correlation", pr["n_recovery_cases"].min(), 12, 0)
check("boundary_rate min", pr["boundary_rate"].min(), 0.08, 5e-3)
check("boundary_rate max", pr["boundary_rate"].max(), 0.83, 5e-3)

# --- non-decision spans in the fitted cells ---------------------------------
fits = table("ssmcomparison")
cells = fits.loc[fits["condition"].isin(["fast", "slow"])].groupby("model")["nondecision_s"]
for model in ("urgency", "urgency_free_tau", "urgency_variability", "additive_urgency"):
    if cells.max()[model] >= 0.01 or cells.min()[model] < 0.0001:
        failures.append(f"{model} nondecision span outside 0.0001-0.0099 s")
for model in ("ddm", "collapsing"):
    check(f"{model} nondecision median", cells.median()[model], 0.006, 5e-4)
check("ddm nondecision max", cells.max()["ddm"], 0.87, 5e-3)
check("collapsing nondecision max", cells.max()["collapsing"], 0.54, 5e-3)

# --- robustness -------------------------------------------------------------
rb = table("ssmrobustnessstats")
summary = rb.loc[(rb["analysis"] == "ssm_robustness_summary") & (rb["condition"] == "all")
                 & (rb["criterion"] == "delta_bic")]
check("robustness configurations", summary["configuration"].nunique(), 4, 0)
for configuration, rows in summary.groupby("configuration"):
    rows = rows.set_index("model")["mean"]
    if rows.idxmin() != "urgency_free_tau":
        failures.append(f"{configuration}: best mean deltaBIC is {rows.idxmin()}")
    if not max(rows[m] for m in ("urgency", "urgency_free_tau", "urgency_variability",
                                 "additive_urgency")) < rows["collapsing"] < 0:
        failures.append(f"{configuration}: urgency > collapsing > ddm ordering broken")
free = summary.loc[summary["model"] == "urgency_free_tau", "mean"]
check("free_tau deltaBIC least negative", free.max(), -251.4, 0.05)
check("free_tau deltaBIC most negative", free.min(), -273.8, 0.05)

robust = table("ssmrobustness")
robust = robust.loc[(robust["condition"] == "all") & (robust["configuration"] == "baseline")]
best = robust.loc[robust.groupby("subject")["bic"].idxmin(), "model"].value_counts()
for model, n in (("urgency_free_tau", 17), ("urgency", 9), ("collapsing", 3),
                 ("additive_urgency", 2), ("filtered_fixed", 1)):
    check(f"baseline best {model}", best.get(model, 0), n, 0)

change = rb.loc[(rb["condition"] == "all") & (rb["criterion"] == "delta_bic_change_vs_baseline")
                & (rb["configuration"] == "nondecision_below_zero")].set_index("model")
gains = -change.loc[["urgency", "urgency_free_tau", "urgency_variability",
                     "additive_urgency", "collapsing"], "mean"]
check("ndt below zero gain min", gains.min(), 21, 0.5)
check("ndt below zero gain max", gains.max(), 33, 0.5)
for model in ("urgency", "urgency_variability"):
    check(f"{model} gain subjects", change.loc[model, "n_subjects_change_negative"], 32, 0)
nd_robust = table("ssmrobustness")
nd_robust = nd_robust.loc[(nd_robust["condition"] == "all")
                          & (nd_robust["configuration"] == "nondecision_below_zero")]
medians = nd_robust.groupby("model")["nondecision_s"].median()
check("ndt below zero median max", medians.max(), -0.07, 5e-3)
check("ndt below zero median min", medians.min(), -0.17, 5e-3)

contrast = rb.loc[(rb["analysis"] == "ssm_robustness_parameter_contrast")
                  & (rb["parameter"] == "urgency_scale")].set_index("configuration")
for configuration, difference, t_value, p_value in (
    ("baseline", -0.093, -2.18, 0.037),
    ("expanded_bounds", -0.195, -2.77, 0.0095),
):
    row = contrast.loc[configuration]
    check(f"{configuration} urgency_scale contrast", row["mean_difference"], difference, 5e-4)
    check(f"{configuration} urgency_scale t", row["t"], t_value, 5e-3)
    check(f"{configuration} urgency_scale p", row["p"], p_value, 5e-4)
check("expanded_bounds censored", contrast.loc["expanded_bounds", "n_cells_near_upper_bound"], 0, 0)
assert (
    abs(contrast.loc["expanded_bounds", "mean_difference"]) == contrast["mean_difference"].abs().max()
), "the uncensored refit is no longer the largest contrast"

# --- absolute fit -----------------------------------------------------------
dc = table("ssmdistributioncheckstats")
dc = dc.loc[(dc["condition"] == "all") & (dc["trial_class"] == "all")]
residual = dc.pivot_table(index="model", columns=["outcome", "quantile"], values="mean_residual_s")
keys = [("correct", q) for q in (0.1, 0.5, 0.9)] + [("error", q) for q in (0.1, 0.5, 0.9)]
for model, values in (
    ("urgency", [-0.021, -0.001, 0.045, 0.086, 0.041, -0.033]),
    ("urgency_free_tau", [-0.024, -0.017, 0.050, 0.082, 0.036, -0.015]),
    ("urgency_variability", [-0.020, 0.000, 0.047, 0.088, 0.043, -0.030]),
    ("additive_urgency", [0.027, -0.018, 0.010, 0.164, 0.014, -0.059]),
    ("collapsing", [0.012, 0.041, -0.069, 0.167, 0.171, -0.150]),
    ("ddm", [0.118, 0.025, -0.492, 0.383, 0.324, -0.326]),
    ("ddm_variability", [0.109, 0.025, -0.468, 0.372, 0.325, -0.298]),
    ("filtered_fixed", [0.232, 0.087, -0.500, 0.564, 0.507, -0.179]),
):
    for key, expected in zip(keys, values):
        check(f"{model} residual {key}", residual.loc[model, key], expected, 5e-4)

# --- accuracy, held out -----------------------------------------------------
preds = table("ssmheldoutpredictions")
preds = preds.loc[preds["condition"] == "all"]
check("observed accuracy", preds.groupby("model")["observed_correct"].mean().iloc[0], 0.8368, 5e-5)
predicted = preds.groupby("model")["predicted_accuracy"].mean()
for model, value in (("ddm", 0.8299), ("ddm_variability", 0.8233), ("collapsing", 0.8058),
                     ("additive_urgency", 0.8055), ("urgency", 0.8017),
                     ("urgency_variability", 0.8017), ("urgency_free_tau", 0.8002),
                     ("filtered_fixed", 0.7993)):
    check(f"predicted accuracy {model}", predicted[model], value, 5e-5)

# --- matched sequence -------------------------------------------------------
ms = table("ssmmatchedsequencestats").set_index(["condition", "measure"])
for key, p, pairs in (
    (("Fast", "mean_dt_ms"), 0.10, 405),
    (("Fast", "mean_accuracy"), 0.62, 405),
    (("Slow", "mean_dt_ms"), 0.58, 396),
    (("Slow", "mean_accuracy"), 0.42, 396),
):
    row = ms.loc[key]
    check(f"matched {key} p", row["p"], p, 5e-3)
    check(f"matched {key} pairs", row["n_pairs"], pairs, 0)
check("matched Fast subjects", ms.loc[("Fast", "mean_accuracy"), "n_subjects"], 29, 0)
check("matched Slow subjects", ms.loc[("Slow", "mean_accuracy"), "n_subjects"], 31, 0)

ppc = table("ssmmatchedsequenceppc")
acc = ppc.loc[ppc["measure"] == "mean_accuracy"].set_index(["condition", "model"])
for key, observed, predicted_value, residual_mean, p in (
    (("Fast", "urgency"), 0.027, 0.024, 0.003, 0.95),
    (("Slow", "urgency"), -0.052, 0.018, -0.070, 0.28),
):
    row = acc.loc[key]
    check(f"ppc {key} observed", row["mean_observed"], observed, 5e-4)
    check(f"ppc {key} predicted", row["mean_predicted"], predicted_value, 5e-4)
    check(f"ppc {key} residual", row["mean_observed_minus_predicted"], residual_mean, 5e-4)
    check(f"ppc {key} p", row["p"], p, 5e-3)
for key, value in ((("Fast", "collapsing"), -0.036), (("Slow", "collapsing"), -0.074),
                   (("Fast", "ddm"), -0.049), (("Slow", "ddm"), -0.101),
                   (("Fast", "additive_urgency"), 0.025), (("Slow", "additive_urgency"), 0.020)):
    check(f"ppc {key} predicted", acc.loc[key, "mean_predicted"], value, 5e-4)
check("ppc accuracy min p", acc["p"].min(), 0.10, 5e-3)
dt = ppc.loc[ppc["measure"] == "mean_dt_ms"].set_index(["condition", "model"])
fast = dt.loc["Fast"]
check("ppc Fast dt observed", fast["mean_observed"].iloc[0], 56, 0.5)
check("ppc Fast dt predicted max", fast["mean_predicted"].max(), -22, 0.5)
check("ppc Fast dt predicted min", fast["mean_predicted"].min(), -55, 0.5)
check("ppc Fast dt p max", fast["p"].max(), 0.040, 5e-4)
check("ppc Fast dt p min", fast["p"].min(), 0.004, 5e-4)
slow = dt.loc["Slow"]
rejected = set(slow.index[slow["p"] < 0.05])
if rejected != {"ddm", "ddm_variability", "filtered_fixed", "ddm_logodds"}:
    failures.append(f"Slow dt PPC rejects {rejected}")
check("ppc Slow dt rejected p max", slow.loc[sorted(rejected), "p"].max(), 0.046, 5e-4)
check("ppc Slow dt rejected p min", slow.loc[sorted(rejected), "p"].min(), 0.019, 5e-4)

pred = table("ssmmatchedsequencepredstats")
pred = pred.loc[pred["measure"] == "predicted_accuracy_after_convergence"].set_index(
    ["condition", "model"])
for key, p in ((("fast", "urgency"), 0.0089), (("slow", "urgency"), 0.095),
               (("fast", "urgency_free_tau"), 0.0040), (("slow", "urgency_free_tau"), 0.031),
               (("fast", "additive_urgency"), 0.011), (("slow", "additive_urgency"), 0.098)):
    check(f"predstats {key} p", pred.loc[key, "p"], p, rel(p))

if failures:
    print("MISMATCHES:")
    for line in failures:
        print(" ", line)
    raise SystemExit(1)
print("every quoted F13 and F14 value matches its derivative")
