"""Check every number the F08 and F09 entries, and F04's shape test, quote."""

from scripts.verify._root import group_beh

import numpy as np
import pandas as pd


root = group_beh()
failures: list[str] = []


def table(name):
    return pd.read_csv(root / f"sub-group_task-tokens_desc-{name}_beh.tsv", sep="\t")


def check(label, actual, expected, tol):
    if pd.isna(actual) or abs(float(actual) - expected) > tol:
        failures.append(f"{label}: derivative {actual} vs doc {expected}")


def rel(p):
    return abs(p) * 0.05


# --- F04: the within-block profile is not linear ---------------------------
w = table("withinblockdecilestats").set_index("term")
omnibus = w.loc["nonlinearity_omnibus"]
check("F04 T2", omnibus["T2"], 100.4, 0.05)
check("F04 F", omnibus["F"], 9.72, 5e-3)
check("F04 omnibus p", omnibus["p"], 6.5e-6, rel(6.5e-6))
curvature = w.loc["curvature_ms_per_decile_squared"]
check("F04 curvature", curvature["mean"], -3.43, 5e-3)
check("F04 curvature t", curvature["t"], -4.02, 5e-3)
check("F04 curvature p", curvature["p"], 3.4e-4, rel(3.4e-4))

# --- F08: SPD at decision by class -----------------------------------------
g = table("groupstats")
spd = g.loc[g["analysis"] == "spd"].set_index("contrast")
summary = table("summary")
for column, mean, sem in (("mean_easy_spd", 0.792, 0.011),
                          ("mean_ambiguous_spd", 0.664, 0.013),
                          ("mean_misleading_spd", 0.647, 0.006)):
    values = summary[column]
    check(f"{column} mean", values.mean(), mean, 5e-4)
    check(f"{column} sem", values.std(ddof=1) / np.sqrt(len(values)), sem, 5e-4)
for contrast, delta, t, p, dz in (
    ("easy_vs_ambiguous", 0.129, 18.39, 3.1e-18, 3.25),
    ("easy_vs_misleading", 0.145, 18.52, 2.5e-18, 3.27),
    ("ambiguous_vs_misleading", 0.0164, 1.85, 0.074, 0.33),
):
    row = spd.loc[contrast]
    check(f"{contrast} delta", row["mean_difference"], delta, 5e-4 if delta > 0.1 else 5e-5)
    check(f"{contrast} t", row["t"], t, 5e-3)
    check(f"{contrast} p", row["p"], p, rel(p))
    check(f"{contrast} dz", row["cohens_dz"], dz, 5e-3)
am = spd.loc["ambiguous_vs_misleading"]
check("A-M 90% low", am["ci_low"], 0.001, 5e-4)
check("A-M 90% high", am["ci_high"], 0.031, 5e-4)
check("A-M bound", am["equivalence_bound"], 0.0315, 5e-5)
check("A-M bound dz", am["equivalence_bound_dz"], 0.627, 5e-4)
dt = g.loc[g["analysis"] == "decision_time"].set_index("contrast")
check("A-M decision time dz", dt.loc["ambiguous_vs_misleading", "cohens_dz"], 0.95, 5e-3)

cumulative = table("spdcumulative")
cumulative = cumulative.loc[cumulative["threshold"].round(2).isin([0.4, 0.6, 0.8])]
pivot = cumulative.pivot(index="threshold", columns="trial_class_name", values="pooled_proportion")
pivot.index = pivot.index.round(2)
for threshold, values in ((0.4, (0.008, 0.058, 0.059)),
                          (0.6, (0.022, 0.253, 0.241)),
                          (0.8, (0.427, 0.806, 0.875))):
    for trial_class, value in zip(("easy", "ambiguous", "misleading"), values):
        check(f"cumulative {trial_class} {threshold}", pivot.loc[threshold, trial_class], value, 5e-4)

# --- F09: the criterion on two scales --------------------------------------
cs = table("criterionscalestats").set_index(["scale", "term"])
for scale, slope, low, high, t, p, dz in (
    ("first_order", -0.081, -0.136, -0.026, -3.02, 0.0050, -0.53),
    ("exact_log_odds", 0.385, 0.294, 0.477, 8.56, 1.1e-9, 1.51),
):
    row = cs.loc[(scale, "slope")]
    check(f"{scale} slope", row["estimate"], slope, 5e-4)
    check(f"{scale} ci low", row["ci_low"], low, 5e-4)
    check(f"{scale} ci high", row["ci_high"], high, 5e-4)
    check(f"{scale} t", row["t"], t, 5e-3)
    check(f"{scale} p", row["p"], p, rel(p))
    check(f"{scale} dz", row["cohens_dz"], dz, 5e-3)
difference = cs.loc[("first_order_vs_exact_log_odds", "slope_difference")]
check("slope difference", difference["estimate"], -0.466, 5e-4)
check("slope difference t", difference["t"], -12.47, 5e-3)
check("slope difference p", difference["p"], 1.3e-13, rel(1.3e-13))
check("slope difference dz", difference["cohens_dz"], -2.20, 5e-3)
correlation = cs.loc[("first_order_vs_exact_log_odds", "slope_correlation")]
check("slope correlation", correlation["estimate"], 0.56, 5e-3)
check("slope correlation p", correlation["p"], 9.1e-4, rel(9.1e-4))
for scale, delta, low, high, p in (("first_order", 0.004, -0.046, 0.053, 0.90),
                                   ("exact_log_odds", -0.087, -0.208, 0.034, None)):
    row = cs.loc[(scale, "fast_minus_slow")]
    check(f"{scale} fast-slow", row["estimate"], delta, 5e-4)
    check(f"{scale} fast-slow low", row["ci_low"], low, 5e-4)
    check(f"{scale} fast-slow high", row["ci_high"], high, 5e-4)
    if p is not None:
        check(f"{scale} fast-slow p", row["p"], p, 5e-3)
first = cs.loc[("first_order", "fast_minus_slow")]
check("first-order bound ratio", first["equivalence_bound"] / abs(cs.loc[("first_order", "slope"), "estimate"]), 0.66, 5e-3)
for scale, t2, f, p in (("first_order", 110.0, 10.19, 1.4e-5), ("exact_log_odds", 78.9, 7.31, 1.5e-4)):
    row = cs.loc[(scale, "nonlinearity_omnibus")]
    check(f"{scale} T2", row["T2"], t2, 0.05)
    check(f"{scale} F", row["F"], f, 5e-3)
    check(f"{scale} omnibus p", row["p"], p, rel(p))
    check(f"{scale} omnibus subjects", row["n_subjects"], 28, 0)
    check(f"{scale} omnibus df", row["df_error"], 20, 0)
for scale, p in (("first_order", 0.19), ("exact_log_odds", 0.41)):
    check(f"{scale} curvature p", cs.loc[(scale, "curvature_per_s_squared"), "p"], p, 5e-3)

fits = table("criterionscale")
pooled = fits.loc[(fits["condition"] == "all") & (fits["scale"] == "first_order")]
check("criterion trials", pooled["n_trials"].sum(), 16181, 0)
check("criterion subjects", pooled["subject"].nunique(), 32, 0)

profile = table("criterionscaleprofile")
profile = profile.loc[profile["scale"] == "first_order"]
wide = profile.pivot_table(index="subject", columns="time_bin_center_s", values="criterion")
counts = profile.pivot_table(index="subject", columns="time_bin_center_s", values="n_trials").fillna(0)
for fraction, n_bins, low, high, subjects, share in ((0.5, 14, None, None, 10, None),
                                                     (0.9, 10, 0.5, 2.3, 28, 0.92)):
    threshold = int(np.ceil(fraction * wide.shape[0]))
    kept = wide.columns[wide.notna().sum() >= threshold]
    check(f"bins at {fraction}", len(kept), n_bins, 0)
    check(f"complete subjects at {fraction}", len(wide[kept].dropna(how="any")), subjects, 0)
    if low is not None:
        check(f"first bin at {fraction}", kept.min(), low, 1e-6)
        check(f"last bin at {fraction}", kept.max(), high, 1e-6)
        check(f"trial share at {fraction}",
              counts[kept].to_numpy().sum() / counts.to_numpy().sum(), share, 5e-3)

if failures:
    print("MISMATCHES:")
    for line in failures:
        print(" ", line)
    raise SystemExit(1)
print("every quoted F04, F08 and F09 value matches its derivative")
