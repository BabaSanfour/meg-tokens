"""Check quoted sequential-sampling numbers in docs/behavior.md against the ssm derivatives."""

from scripts.verify._root import group_beh

import pandas as pd

from meg_tokens.behavior.analyses.sequential_sampling import (
    MECHANISTIC_MODELS,
    ROBUSTNESS_CONFIGURATIONS,
)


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
insample = c.loc[
    (c["condition"] == "all") & (c["criterion"] == "bic") & c["model"].notna()
].set_index("model")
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

# --- urgency parameters, Fast vs. Slow --------------------------------------
# Every number quoted for the urgency parameter contrasts, including the
# equivalence bounds on the nulls.
urgency = c.loc[
    (c["analysis"] == "ssm_urgency_condition_contrast") & (c["model"] == "urgency")
].set_index("parameter")
for parameter, delta, p_value, bound in (
    ("drift_scale", +0.0290, 1.5e-5, 0.0385),
    ("urgency_scale", -0.0964, 0.0303, 0.1684),
    ("urgency_onset_s", +0.0049, 0.9345, 0.1043),
    ("nondecision_s", +0.000024, 0.9751, 0.00129),
):
    urow = urgency.loc[parameter]
    check(f"{parameter} delta", urow["mean_difference"], delta, 5e-4 if abs(delta) > 1e-3 else 5e-6)
    check(f"{parameter} p", urow["p"], p_value, rel(p_value))
    check(
        f"{parameter} equivalence bound",
        urow["equivalence_bound"],
        bound,
        5e-4 if bound > 0.01 else 5e-6,
    )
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
for model in (
    "urgency",
    "urgency_free_tau",
    "urgency_variability",
    "additive_urgency",
    "collapsing",
):
    check(f"{model} nondecision at floor", pooled[model], 32, 0)

# --- held-out ---------------------------------------------------------------
h = table("ssmheldoutstats")
heldout = h.loc[h["condition"] == "all"].set_index("model")
for model, delta, lo, hi, p, favouring in (
    ("urgency_free_tau", +0.264, +0.197, +0.331, 4.1e-9, 30),
    ("urgency", +0.246, +0.182, +0.309, 6.9e-9, 30),
    ("urgency_variability", +0.245, +0.182, +0.309, 7.0e-9, 30),
    ("additive_urgency", +0.238, +0.181, +0.295, 1.25e-9, 31),
    ("collapsing", +0.177, +0.141, +0.213, 3.2e-11, 31),
    ("ddm_variability", +0.002, -0.002, +0.006, 0.26, 13),
    ("filtered_fixed", -0.090, -0.109, -0.071, 7.3e-11, 1),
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
        return (
            r["mean"],
            r["ci95_low"],
            r["ci95_high"],
            r["t"],
            r["p"],
            r["cohens_dz"],
            r["n_subjects_favoring_model_a"],
        )
    r = hp.loc[(hp["model_a"] == second) & (hp["model_b"] == first)].iloc[0]
    return (
        -r["mean"],
        -r["ci95_high"],
        -r["ci95_low"],
        -r["t"],
        r["p"],
        -r["cohens_dz"],
        r["n_subjects_favoring_model_b"],
    )


for (first, second), quoted in {
    ("urgency", "collapsing"): (0.069, 0.039, 0.100, 4.64, 6.0e-5, 0.82, 28),
    ("additive_urgency", "collapsing"): (0.061, 0.035, 0.087, 4.79, 3.9e-5, 0.85, 25),
    ("urgency", "additive_urgency"): (0.008, -0.009, 0.025, 0.93, 0.36, 0.16, 24),
    ("urgency_free_tau", "urgency"): (0.018, 0.012, 0.025, 5.71, 2.8e-6, 1.01, 28),
    ("urgency_free_tau", "additive_urgency"): (0.026, 0.009, 0.043, 3.07, 0.0044, 0.54, 28),
    ("urgency_variability", "urgency"): (-0.0002, -0.0008, 0.0003, -0.95, 0.35, -0.17, 15),
    ("ddm_variability", "ddm"): (0.002, -0.002, 0.006, 1.14, 0.26, 0.20, 13),
}.items():
    got = pair(first, second)
    for name, q, g, tol in zip(
        ("mean", "lo", "hi", "t", "p", "dz", "favouring"),
        quoted,
        got,
        (5e-4, 5e-4, 5e-4, 5e-3, rel(quoted[4]), 5e-3, 0),
    ):
        if name in ("mean", "lo", "hi") and abs(q) < 0.001:
            tol = 5e-5
        check(f"{first} - {second} {name}", g, q, tol)
check(
    "pairwise additivity",
    pair("urgency", "collapsing")[0] + pair("collapsing", "ddm")[0] - pair("urgency", "ddm")[0],
    0.0,
    1e-12,
)

# --- per-subject ranges -----------------------------------------------------
ho = table("ssmheldout")
w = (
    ho.loc[ho["condition"] == "all"]
    .groupby(["subject", "model"])["heldout_log_likelihood_per_trial"]
    .mean()
    .unstack()
)
d = w["urgency"] - w["collapsing"]
check("urgency - collapsing min", d.min(), -0.182, 5e-4)
check("urgency - collapsing max", d.max(), 0.202, 5e-4)
check("urgency absolute min", w["urgency"].min(), -1.288, 5e-4)
check("urgency absolute max", w["urgency"].max(), -0.194, 5e-4)
counts = []
for reference, candidates in (
    (
        "ddm",
        ("urgency", "urgency_free_tau", "urgency_variability", "additive_urgency", "collapsing"),
    ),
    ("collapsing", ("urgency", "urgency_free_tau", "urgency_variability", "additive_urgency")),
):
    for model in candidates:
        n_favouring = int((w[model] - w[reference] > 0).sum())
        counts.append(n_favouring)
        if not 25 <= n_favouring <= 31:
            failures.append(f"{model} favouring vs {reference} {n_favouring} outside 25-31")
check("favouring vs ddm/collapsing min", min(counts), 25, 0)
check("favouring vs ddm/collapsing max", max(counts), 31, 0)

# --- log-odds models --------------------------------------------------------
cs = table("ssmcomparisonstats")
cs = cs.loc[
    (cs["analysis"] == "ssm_mechanistic_model_comparison")
    & (cs["condition"] == "all")
    & (cs["criterion"] == "bic")
].set_index("model")
hs = table("ssmheldoutstats")
hs = hs.loc[hs["condition"] == "all"].set_index("model")
for model, dbic, t_bic, favour_bic, dll, low, high, favour_ll in (
    ("urgency_free_tau_logodds", -210.7, -6.83, 29, 0.217, 0.153, 0.281, 29),
    ("urgency_logodds", -207.1, -6.76, 29, 0.212, 0.148, 0.275, 29),
    ("additive_urgency_logodds", -197.9, -7.26, 29, 0.199, 0.142, 0.257, 29),
    ("collapsing_logodds", -162.9, -8.13, 29, 0.167, 0.125, 0.210, 29),
    ("ddm_logodds", -14.8, -2.14, 18, 0.014, -0.0001, 0.0291, 18),
    ("filtered_fixed_logodds", 64.3, 7.57, 6, -0.066, -0.083, -0.049, 4),
):
    check(f"{model} dBIC", cs.loc[model, "mean"], dbic, 0.05)
    check(f"{model} dBIC t", cs.loc[model, "t"], t_bic, 5e-3)
    check(f"{model} dBIC favouring", cs.loc[model, "n_subjects_favoring_candidate"], favour_bic, 0)
    check(f"{model} heldout", hs.loc[model, "mean"], dll, 5e-4)
    check(f"{model} heldout ci low", hs.loc[model, "ci95_low"], low, 5e-4)
    check(f"{model} heldout ci high", hs.loc[model, "ci95_high"], high, 5e-4)
    check(
        f"{model} heldout favouring", hs.loc[model, "n_subjects_favoring_candidate"], favour_ll, 0
    )
pairs = table("ssmheldoutpairwise")
pairs = pairs.loc[pairs["condition"] == "all"].set_index(["model_a", "model_b"])
for base, difference, p_value, favour in (
    ("urgency", 0.034, 6.9e-8, 32),
    ("urgency_free_tau", 0.047, 1.6e-8, 32),
    ("additive_urgency", 0.039, 7.7e-8, 32),
    ("collapsing", 0.009, 0.053, 20),
    ("ddm", -0.014, 0.052, 14),
    ("filtered_fixed", -0.024, 0.024, 12),
):
    row = pairs.loc[(base, base + "_logodds")]
    check(f"{base} lead - log odds", row["mean"], difference, 5e-4)
    check(f"{base} lead - log odds p", row["p"], p_value, max(5e-4, 0.05 * p_value))
    check(f"{base} lead - log odds favouring", row["n_subjects_favoring_model_a"], favour, 0)
check("held-out pairs", len(pairs), 91, 0)

# --- model recovery ---------------------------------------------------------
m = table("ssmmodelrecoverystats")
diag = (
    m.loc[m["true_model"] == m["selected_model"]]
    .set_index(["truth_subset", "criterion", "true_model"])
    .sort_index()
)
assert len(diag.loc[("all", "bic")]) == len(MECHANISTIC_MODELS)
expected_bic = {
    "collapsing": 12,
    "filtered_fixed": 12,
    "ddm_logodds": 12,
    "ddm": 11,
    "urgency": 11,
    "collapsing_logodds": 11,
    "filtered_fixed_logodds": 11,
    "urgency_logodds": 8,
    "additive_urgency_logodds": 8,
    "additive_urgency": 5,
    "urgency_free_tau": 4,
    "urgency_free_tau_logodds": 3,
    "ddm_variability": 0,
    "urgency_variability": 0,
}
expected_aic = {"ddm_variability": 1, "urgency_variability": 0}
for model, n in expected_bic.items():
    row = diag.loc[("all", "bic", model)]
    check(f"bic recovery {model}", row["selection_rate"] * row["n_repetitions"], n, 1e-9)
for model, n in expected_aic.items():
    row = diag.loc[("all", "aic", model)]
    check(f"aic recovery {model}", row["selection_rate"] * row["n_repetitions"], n, 1e-9)
check("bic correct cases", sum(expected_bic.values()), 108, 0)
aic_diag = diag.loc[("all", "aic")]
check(
    "aic correct cases", (aic_diag["selection_rate"] * aic_diag["n_repetitions"]).sum(), 104, 1e-9
)
five = ["ddm", "collapsing", "filtered_fixed", "urgency", "additive_urgency"]
check("main five recovered", sum(expected_bic[name] for name in five), 51, 0)
for model, n in (("ddm_variability", 2), ("urgency_variability", 7)):
    row = diag.loc[("excluding_nested_limit", "bic", model)]
    check(f"{model} non-nested truths", row["n_repetitions"], n, 0)
    check(f"{model} non-nested recovered", row["selection_rate"], 0.0, 0)
mm = m.loc[(m["truth_subset"] == "all") & (m["criterion"] == "bic")].set_index(
    ["true_model", "selected_model"]
)
for (true, selected), n in {
    ("ddm_variability", "ddm"): 12,
    ("urgency_variability", "urgency"): 8,
    ("urgency_variability", "additive_urgency"): 2,
    ("urgency_variability", "urgency_logodds"): 2,
    ("urgency_free_tau", "urgency"): 3,
    ("urgency_free_tau", "additive_urgency"): 2,
    ("additive_urgency", "urgency"): 2,
    ("additive_urgency", "additive_urgency_logodds"): 5,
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
nd = pr.xs("nondecision_s", level="parameter")["correlation"].drop(
    ["filtered_fixed", "ddm_logodds"]
)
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
summary = rb.loc[
    (rb["analysis"] == "ssm_robustness_summary")
    & (rb["condition"] == "all")
    & (rb["criterion"] == "delta_bic")
]
assert set(summary["configuration"]) == set(ROBUSTNESS_CONFIGURATIONS), (
    sorted(set(summary["configuration"])),
    sorted(ROBUSTNESS_CONFIGURATIONS),
)
for configuration, rows in summary.groupby("configuration"):
    rows = rows.set_index("model")["mean"]
    if rows.idxmin() != "urgency_free_tau":
        failures.append(f"{configuration}: best mean deltaBIC is {rows.idxmin()}")
    if (
        not max(
            rows[m]
            for m in ("urgency", "urgency_free_tau", "urgency_variability", "additive_urgency")
        )
        < rows["collapsing"]
        < 0
    ):
        failures.append(f"{configuration}: urgency > collapsing > ddm ordering broken")
free = summary.loc[summary["model"] == "urgency_free_tau", "mean"]
check("free_tau deltaBIC least negative", free.max(), -252.5, 0.05)
check("free_tau deltaBIC most negative", free.min(), -274.5, 0.05)

nd_summary = summary.loc[summary["configuration"] == "nondecision_below_zero"].set_index("model")
for model, dbic, favouring in (
    ("urgency_free_tau", -274.5, 30),
    ("urgency", -272.1, 30),
    ("urgency_variability", -260.3, 30),
    ("additive_urgency", -257.2, 30),
    ("collapsing", -193.8, 31),
):
    check(f"ndt below zero {model} deltaBIC", nd_summary.loc[model, "mean"], dbic, 0.05)
    check(
        f"ndt below zero {model} favouring",
        nd_summary.loc[model, "n_subjects_favoring_candidate"],
        favouring,
        0,
    )

nd_robust = table("ssmrobustness")
nd_robust = nd_robust.loc[
    (nd_robust["condition"] == "all") & (nd_robust["configuration"] == "nondecision_below_zero")
]
medians = nd_robust.groupby("model")["nondecision_s"].median()
check("ndt below zero median max", medians.max(), -0.07, 5e-3)
check(
    "ndt below zero median min (other 13)", medians.drop("urgency_variability").min(), -0.12, 5e-3
)
check("ndt below zero median urgency_variability", medians["urgency_variability"], -0.16, 5e-3)

contrast = rb.loc[
    (rb["analysis"] == "ssm_robustness_parameter_contrast") & (rb["parameter"] == "urgency_scale")
].set_index("configuration")
assert set(contrast.index) == set(ROBUSTNESS_CONFIGURATIONS), (
    sorted(set(contrast.index)),
    sorted(ROBUSTNESS_CONFIGURATIONS),
)
row = contrast.loc["expanded_bounds"]
check("expanded_bounds urgency_scale contrast", row["mean_difference"], -0.182, 5e-4)
check("expanded_bounds urgency_scale t", row["t"], -2.63, 5e-3)
check("expanded_bounds urgency_scale p", row["p"], 0.0131, 5e-4)
check("expanded_bounds censored", row["n_cells_near_upper_bound"], 0, 0)
assert abs(row["mean_difference"]) == contrast["mean_difference"].abs().max(), (
    "the uncensored refit is no longer the largest contrast"
)

# --- absolute fit -----------------------------------------------------------
dc = table("ssmdistributioncheckstats")
dc = dc.loc[(dc["condition"] == "all") & (dc["trial_class"] == "all")]
residual = dc.pivot_table(index="model", columns=["outcome", "quantile"], values="mean_residual_s")
keys = [("correct", q) for q in (0.1, 0.5, 0.9)] + [("error", q) for q in (0.1, 0.5, 0.9)]
for model, values in (
    ("urgency", [-0.025, -0.006, 0.040, 0.081, 0.036, -0.038]),
    ("urgency_free_tau", [-0.029, -0.022, 0.045, 0.077, 0.031, -0.020]),
    ("urgency_variability", [-0.025, -0.005, 0.042, 0.083, 0.038, -0.035]),
    ("additive_urgency", [0.022, -0.023, 0.005, 0.159, 0.009, -0.064]),
    ("collapsing", [0.007, 0.036, -0.074, 0.162, 0.166, -0.156]),
    ("ddm", [0.113, 0.020, -0.497, 0.378, 0.319, -0.331]),
    ("ddm_variability", [0.104, 0.020, -0.473, 0.367, 0.320, -0.303]),
    ("filtered_fixed", [0.228, 0.082, -0.505, 0.559, 0.502, -0.184]),
):
    for key, expected in zip(keys, values):
        check(f"{model} residual {key}", residual.loc[model, key], expected, 5e-4)

if failures:
    print("MISMATCHES:")
    for line in failures:
        print(" ", line)
    raise SystemExit(1)
print("every quoted sequential-sampling value matches its derivative")
