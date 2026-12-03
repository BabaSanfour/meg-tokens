"""Check the F13 pairwise held-out contrasts and per-subject ranges the doc quotes."""

from scripts.verify._root import group_beh
import pandas as pd


root = group_beh()
pw = pd.read_csv(root / "sub-group_task-tokens_desc-ssmheldoutpairwise_beh.tsv", sep="\t")
ho = pd.read_csv(root / "sub-group_task-tokens_desc-ssmheldout_beh.tsv", sep="\t")
a = pw[pw.condition == "all"]

# doc table: contrast -> (mean, ci_low, ci_high, t, p, dz, favouring)
expected = {
    ("urgency", "collapsing"): (0.070, 0.040, 0.099, 4.76, 4.3e-5, 0.84, 28),
    ("additive_urgency", "collapsing"): (0.062, 0.036, 0.088, 4.87, 3.1e-5, 0.86, 26),
    ("urgency", "additive_urgency"): (0.008, -0.009, 0.025, 0.94, 0.35, 0.17, 24),
    ("urgency_free_tau", "urgency"): (0.015, 0.009, 0.022, 4.73, 4.6e-5, 0.84, 24),
}
for (first, second), quoted in expected.items():
    fwd = a[(a.model_a == first) & (a.model_b == second)]
    rev = a[(a.model_a == second) & (a.model_b == first)]
    row, sign = (fwd.iloc[0], 1.0) if len(fwd) else (rev.iloc[0], -1.0)
    low, high = sorted([sign * row.ci95_low, sign * row.ci95_high])
    fav = row.n_subjects_favoring_model_a if sign > 0 else row.n_subjects_favoring_model_b
    got = (sign * row["mean"], low, high, sign * row.t, row.p, sign * row.cohens_dz, int(fav))
    for name, q, g in zip(("mean", "ci_low", "ci_high", "t", "p", "dz", "fav"), quoted, got):
        tol = abs(q) * 0.02 if name == "p" else 0.005
        assert abs(q - g) <= tol, f"{first}-{second} {name}: doc {q} vs derivative {g}"

w = ho[ho.condition == "all"].groupby(["subject", "model"])[
    "heldout_log_likelihood_per_trial"
].mean().unstack()
d = w["urgency"] - w["collapsing"]
assert round(float(d.min()), 3) == -0.170, d.min()
assert round(float(d.max()), 3) == 0.201, d.max()
assert round(float(w["urgency"].min()), 3) == -1.288, w["urgency"].min()
assert round(float(w["urgency"].max()), 3) == -0.193, w["urgency"].max()


def mean(x, y):
    fwd = a[(a.model_a == x) & (a.model_b == y)]
    if len(fwd):
        return float(fwd.iloc[0]["mean"])
    return -float(a[(a.model_a == y) & (a.model_b == x)].iloc[0]["mean"])


residual = abs(mean("urgency", "collapsing") + mean("collapsing", "ddm") - mean("urgency", "ddm"))
assert residual < 1e-12, residual
assert a[["model_a", "model_b"]].drop_duplicates().shape[0] == 91, "expected 91 model pairs (14 models)"

print("every quoted F13 value matches its derivative")
