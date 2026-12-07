"""Check quoted individual-differences numbers in docs/behavior.md."""

from scripts.verify._root import group_beh
import math

import pandas as pd


root = group_beh()
failures: list[str] = []


def p_tolerance(doc: float) -> float:
    """Half the last digit of a two-significant-figure p-value."""
    return 0.05 * 10 ** math.floor(math.log10(doc))


def check(name: str, derivative: float, doc: float, tol: float) -> None:
    if abs(float(derivative) - doc) > tol:
        failures.append(f"{name}: derivative {derivative} vs doc {doc}")


profile = pd.read_csv(
    root / "sub-group_task-tokens_desc-individualprofile_beh.tsv", sep="\t"
)
correlations = pd.read_csv(
    root / "sub-group_task-tokens_desc-individualcorrelations_beh.tsv", sep="\t"
)

# --- the cohort spread table -------------------------------------------------
# measure -> (min, median, max, tolerance)
spread = {
    "mean_dt_ms": (582.0, 1199.0, 2024.0, 0.5),
    "percent_correct": (78.5, 83.5, 90.1, 0.05),
    "accuracy_log_odds_per_unit": (4.74, 9.21, 17.97, 0.005),
    "criterion_slope_log_odds_per_second": (-0.137, 0.380, 0.890, 0.0005),
    "criterion_slope_sum_log_lr_per_second": (-0.423, -0.094, 0.211, 0.0005),
    "sat_adjustment_ms": (-137.0, 115.0, 454.0, 0.5),
    "lapse_rate": (0.0, 0.0, 0.0056, 5e-5),
}
for measure, (low, median, high, tol) in spread.items():
    check(f"{measure} min", profile[measure].min(), low, tol)
    check(f"{measure} median", profile[measure].median(), median, tol)
    check(f"{measure} max", profile[measure].max(), high, tol)

check("n subjects", len(profile), 32, 0)

# The sign counts behind "the two slope measures disagree on sign".
check(
    "log-odds slope positive",
    (profile["criterion_slope_log_odds_per_second"] > 0).sum(), 31, 0,
)
check(
    "criterion slope positive",
    (profile["criterion_slope_sum_log_lr_per_second"] > 0).sum(), 10, 0,
)
check(
    "SAT adjustment positive", (profile["sat_adjustment_ms"] > 0).sum(), 28, 0
)


# --- the correlation table ---------------------------------------------------
def pair(measure_a: str, measure_b: str):
    rows = correlations.loc[
        (
            (correlations["measure_a"] == measure_a)
            & (correlations["measure_b"] == measure_b)
        )
        | (
            (correlations["measure_a"] == measure_b)
            & (correlations["measure_b"] == measure_a)
        )
    ]
    assert len(rows) == 1, (measure_a, measure_b, len(rows))
    return rows.iloc[0]


check("pair count", len(correlations), 21, 0)
check("df", correlations["df"].max(), 30, 0)
check("correlation n subjects", correlations["n_subjects"].min(), 32, 0)

# measure_a, measure_b -> (r, p, rho)
quoted = {
    ("mean_dt_ms", "accuracy_log_odds_per_unit"): (-0.814, 1.5e-8, -0.842),
    ("mean_dt_ms", "criterion_slope_sum_log_lr_per_second"): (
        -0.601, 2.7e-4, -0.633
    ),
    ("criterion_slope_log_odds_per_second", "criterion_slope_sum_log_lr_per_second"): (
        0.558, 9.1e-4, 0.469
    ),
    ("mean_dt_ms", "percent_correct"): (0.460, 0.0080, 0.435),
    ("percent_correct", "criterion_slope_sum_log_lr_per_second"): (
        -0.405, 0.021, -0.329
    ),
    ("criterion_slope_sum_log_lr_per_second", "accuracy_log_odds_per_unit"): (
        0.398, 0.024, 0.452
    ),
}
for (measure_a, measure_b), (r, p, rho) in quoted.items():
    row = pair(measure_a, measure_b)
    check(f"{measure_a} x {measure_b} r", row["pearson_r"], r, 5e-4)
    check(f"{measure_a} x {measure_b} p", row["pearson_p"], p, p_tolerance(p))
    check(f"{measure_a} x {measure_b} rho", row["spearman_rho"], rho, 5e-4)

# "Six of the 21 reach p < .05" is the count the whole entry rests on.
check("significant pairs", (correlations["pearson_p"] < 0.05).sum(), 6, 0)
# And the six quoted *are* those six, not six chosen to look good.
significant = {
    frozenset((row.measure_a, row.measure_b))
    for row in correlations[correlations["pearson_p"] < 0.05].itertuples()
}
if significant != {frozenset(key) for key in quoted}:
    failures.append("the six quoted pairs are not the six significant ones")
# Every significant pair involves mean DT or the first-order criterion slope.
axis = {"mean_dt_ms", "criterion_slope_sum_log_lr_per_second"}
if not all(pair & axis for pair in significant):
    failures.append("a significant pair involves neither mean DT nor the criterion slope")
row = pair("mean_dt_ms", "criterion_slope_log_odds_per_second")
check("mean DT x log-odds r", row["pearson_r"], 0.145, 5e-4)
check("mean DT x log-odds p", row["pearson_p"], 0.43, 5e-3)

# --- the SAT-adjustment null -------------------------------------------------
sat = correlations[
    (correlations["measure_a"] == "sat_adjustment_ms")
    | (correlations["measure_b"] == "sat_adjustment_ms")
]
check("SAT adjustment pairs", len(sat), 6, 0)
check("SAT adjustment largest |r|", sat["pearson_r"].abs().max(), 0.282, 5e-4)
# "no p falls below .12" across the six pairs it enters. Quoted to two
# decimals in the doc, so checked there.
check("SAT adjustment smallest p", sat["pearson_p"].min(), 0.12, 5e-3)
if not (sat["pearson_p"] >= 0.115).all():
    failures.append("a SAT-adjustment pair fell below the quoted p floor")
check(
    "SAT adjustment vs mean DT r",
    pair("sat_adjustment_ms", "mean_dt_ms")["pearson_r"], -0.200, 5e-4,
)
check(
    "SAT adjustment vs mean DT p",
    pair("sat_adjustment_ms", "mean_dt_ms")["pearson_p"], 0.273, 5e-4,
)
check(
    "SAT adjustment vs lapse rate r",
    pair("sat_adjustment_ms", "lapse_rate")["pearson_r"], 0.282, 5e-4,
)

# --- the strongest non-significant pairs -------------------------------------
check(
    "accuracy x lapse r",
    pair("percent_correct", "lapse_rate")["pearson_r"], -0.258, 5e-4,
)
check(
    "accuracy x lapse p",
    pair("percent_correct", "lapse_rate")["pearson_p"], 0.15, 5e-3,
)
not_significant = correlations[correlations["pearson_p"] >= 0.05]
check(
    "largest non-significant |r|",
    not_significant["pearson_r"].abs().max(), 0.282, 5e-4,
)

# --- Pearson and Spearman mostly agree ---------------------------------------
# The doc claims Spearman reproduces five of the six significant Pearson
# correlations, misses accuracy x criterion slope, and adds none.
pearson_significant = {
    frozenset((row.measure_a, row.measure_b))
    for row in correlations[correlations["pearson_p"] < 0.05].itertuples()
}
spearman_significant = {
    frozenset((row.measure_a, row.measure_b))
    for row in correlations[correlations["spearman_p"] < 0.05].itertuples()
}
missed = pearson_significant - spearman_significant
if missed != {frozenset(("percent_correct", "criterion_slope_sum_log_lr_per_second"))}:
    failures.append(f"Spearman misses {missed}")
if spearman_significant - pearson_significant:
    failures.append("Spearman adds a pair Pearson does not call significant")
row = pair("percent_correct", "criterion_slope_sum_log_lr_per_second")
check("accuracy x criterion rho p", row["spearman_p"], 0.066, 5e-4)

if failures:
    print("MISMATCHES:")
    for line in failures:
        print(" ", line)
    raise SystemExit(1)
print("every quoted individual-differences value matches its derivative")
