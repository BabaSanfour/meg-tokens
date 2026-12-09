"""Model-predicted behaviour, urgency time courses and high-SPD error counts.

Reads the trial-feature table and the production fit table, and writes:

- ``predictive_criterion.tsv``: per subject, condition and scale, the slope of
  the evidence held at commitment against decision time, observed and for each
  simulated model (``criterion_scale_comparison``);
- ``predictive_criterion_profile.tsv``: the same evidence binned by decision
  time (``criterion_time_profile``);
- ``predictive_kernel.tsv``: the psychophysical kernel, observed and per model
  (``reverse_correlation``);
- ``predictive_summary.tsv``: accuracy and mean decision time per subject,
  condition and source;
- ``urgency_time_course.tsv``: each Fast and Slow urgency signal over time;
  ``urgency_time_course_stats.tsv``: paired Fast - Slow tests at 0, 1 and 2 s;
- ``high_spd_errors.tsv``: per subject and condition, errors and errors
  committed at a success probability above 0.75.

Usage::

    python scripts/ssm_predictive_checks.py <trialfeatures.tsv> <ssmcomparison.tsv> <out_dir> \
        [--replicates 10] [--models urgency collapsing ddm ...]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from meg_tokens.behavior.analyses.evidence import (
    criterion_scale_comparison,
    criterion_time_profile,
    reverse_correlation,
)
from meg_tokens.behavior.analyses.sequential_sampling.predictive import (
    simulated_trial_features,
    urgency_time_course,
    urgency_time_course_statistics,
)
from meg_tokens.behavior.tables import read_trial_features
from meg_tokens.behavior.trials import subject_condition_groups, task_trials
from meg_tokens.core.constants import LATENT_MODELS
from meg_tokens.io.provenance import runtime_provenance

DEFAULT_MODELS = (
    "ddm",
    "collapsing",
    "filtered_fixed",
    "urgency",
    "additive_urgency",
    "filtered_fixed_logodds",
    "urgency_logodds",
)
HIGH_SPD = 0.75


def _summary(trials: pd.DataFrame, source: str) -> pd.DataFrame:
    rows = []
    for subject, condition, cell in subject_condition_groups(task_trials(trials)):
        dt = pd.to_numeric(cell["dt_ms"], errors="coerce")
        correct = cell["isCorrect"].astype("boolean").astype(float)
        rows.append(
            {
                "subject": subject,
                "condition": condition,
                "source": source,
                "n_trials": int(len(cell)),
                "accuracy": float(np.nanmean(correct)),
                "mean_dt_ms": float(np.nanmean(dt)),
            }
        )
    return pd.DataFrame(rows)


def _high_spd_errors(features: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for subject, condition, cell in subject_condition_groups(task_trials(features)):
        correct = cell["isCorrect"].astype("boolean")
        spd = pd.to_numeric(cell["spd"], errors="coerce")
        errors = correct == False  # noqa: E712 - nullable Boolean comparison
        rows.append(
            {
                "subject": subject,
                "condition": condition,
                "n_trials": int(len(cell)),
                "n_errors": int(errors.sum()),
                "n_errors_spd_above_075": int((errors & (spd > HIGH_SPD)).sum()),
                "n_correct_spd_above_075": int(
                    (~errors & correct.notna() & (spd > HIGH_SPD)).sum()
                ),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("features")
    parser.add_argument("fits")
    parser.add_argument("out_dir")
    parser.add_argument("--replicates", type=int, default=10)
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument(
        "--urgency-only",
        action="store_true",
        help="write only the urgency time courses and their Fast - Slow tests",
    )
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    features = read_trial_features(args.features)
    fits = pd.read_csv(args.fits, sep="\t")

    course = pd.concat(
        [urgency_time_course(fits, model=m) for m in LATENT_MODELS],
        ignore_index=True,
    )
    course.to_csv(out / "urgency_time_course.tsv", sep="\t", index=False)
    urgency_time_course_statistics(course).to_csv(
        out / "urgency_time_course_stats.tsv", sep="\t", index=False
    )
    if args.urgency_only:
        commit = runtime_provenance()["git_commit"] or ""
        (out / "urgency_provenance.json").write_text(
            json.dumps(
                {
                    "fits": str(args.fits),
                    "commit": commit,
                    "outputs": ["urgency_time_course.tsv", "urgency_time_course_stats.tsv"],
                },
                indent=2,
            )
            + "\n"
        )
        return

    criterion = [criterion_scale_comparison(features).assign(source="observed")]
    profile = [criterion_time_profile(features).assign(source="observed")]
    kernel = [reverse_correlation(features).assign(source="observed")]
    summary = [_summary(features, "observed")]
    for model in args.models:
        simulated = simulated_trial_features(features, fits, model, replicates=args.replicates)
        criterion.append(criterion_scale_comparison(simulated).assign(source=model))
        profile.append(criterion_time_profile(simulated).assign(source=model))
        kernel.append(reverse_correlation(simulated).assign(source=model))
        summary.append(_summary(simulated, model))
        print(f"{model}: {len(simulated)} simulated decisions", flush=True)

    pd.concat(criterion, ignore_index=True).to_csv(
        out / "predictive_criterion.tsv", sep="\t", index=False
    )
    pd.concat(profile, ignore_index=True).to_csv(
        out / "predictive_criterion_profile.tsv", sep="\t", index=False
    )
    pd.concat(kernel, ignore_index=True).to_csv(
        out / "predictive_kernel.tsv", sep="\t", index=False
    )
    pd.concat(summary, ignore_index=True).to_csv(
        out / "predictive_summary.tsv", sep="\t", index=False
    )
    _high_spd_errors(features).to_csv(out / "high_spd_errors.tsv", sep="\t", index=False)

    commit = runtime_provenance()["git_commit"] or ""
    (out / "provenance.json").write_text(
        json.dumps(
            {
                "features": str(args.features),
                "fits": str(args.fits),
                "replicates": args.replicates,
                "models": args.models,
                "commit": commit,
                "high_spd": HIGH_SPD,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
