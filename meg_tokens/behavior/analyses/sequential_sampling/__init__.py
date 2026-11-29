"""Mechanistic sequential-sampling models for the token task.

Cisek's urgency-gating model is not a drift-diffusion model with a shrinking
bound. Its decision variable is the product of a *low-pass-filtered* estimate
of the current evidence and a growing urgency signal, compared with a
*constant* threshold (Cisek et al. 2009; Thura et al. 2012)::

    tau dE/dt = -E + S(t) + noise         low-pass filter, tau = 100-250 ms
    x(t) = E(t) * u(t)                    decision variable, u(t) = beta * t
    decide when |x(t)| >= T               T constant

where ``S(t)`` is the current evidence, here the running token lead of the
correct target. Because the threshold is constant and urgency multiplies,
``|E(t) * u(t)| >= T`` is the same statement as ``|E(t)| >= T / u(t)``: a
leaky filter (an Ornstein-Uhlenbeck process; Smith & Ratcliff 2022) of the
evidence against a hyperbolically declining criterion. That identity is
what makes the model solvable as a first-passage problem, and it is the only
sense in which a declining bound belongs here — the process being bounded is a
filter with a 200 ms memory, not an integrator. The comparison model is the
bounded integrator of Thura et al. 2012, Eq. 27: the same evidence, integrated
without leak, against a fixed bound. Carland et al. 2019 (Box 1) places the
two at opposite corners of a plane spanned by the integration time constant
and the urgency slope.

Writing the linear urgency as ``u(t) = t + urgency_onset_s`` rather than
``1 + rate * t`` matters in practice: these data want the published
zero-intercept form, which the second parameterization can only approach by
sending both its parameters to infinity along a ridge.

Both models are driven by the trial's own token-by-token evidence trajectory.
This matters: with evidence held constant within a trial the two are
algebraically equivalent (Cisek et al. 2009, Eqs. 3-4), so a fit that reduces
the trial to one scalar cannot test urgency gating at all.

``pyddm`` is used rather than HSSM because HSSM's likelihoods — analytic or
network-approximated — assume a drift that is constant within a trial, and
neither the token-by-token evidence trajectory nor the leaky filter can be
expressed through them without training a new likelihood network. ``pyddm``
solves the Fokker-Planck equation directly for an arbitrary ``drift(x, t,
conditions)`` and ``bound(t)``, which is what this model needs. The cost is
that these are maximum-likelihood point fits, so the group layer is a normal
population model rather than a posterior, and the criteria are AIC and BIC
rather than WAIC or LOO.

:func:`fit_sequential_sampling_models` fits the models of
:data:`MECHANISTIC_MODELS`, or any subset that includes ``ddm``. All models consume the same trial-level token
path, eligibility mask, decision-time origin, likelihood and motor
correction; only the state equation, the boundary or the trial-to-trial
variability differs.

The package is split by stage: :mod:`.models` (constants, fit settings and
the accumulators), :mod:`.fitting` (fits and in-sample comparison),
:mod:`.evaluation` (held-out, matched-sequence, distribution and robustness
checks, and fitted time courses) and :mod:`.recovery` (parameter and model
recovery). Every public name is importable from the package itself.
"""

from .evaluation import (
    fitted_distribution_check_statistics,
    fitted_distribution_checks,
    fitted_predictions,
    heldout_contrast_robustness,
    heldout_fold_audit,
    heldout_model_evaluation,
    heldout_model_statistics,
    heldout_pairwise_model_statistics,
    heldout_pairwise_subject_differences,
    matched_sequence_audit,
    matched_sequence_diagnostic,
    matched_sequence_model_predictions,
    matched_sequence_model_statistics,
    matched_sequence_posterior_predictive,
    matched_sequence_statistics,
    robustness_grid,
    robustness_statistics,
)
from .fitting import (
    boundary_convergence_audit,
    eligibility_audit,
    fit_mechanistic_model_set,
    fit_sequential_sampling_models,
    mechanistic_model_statistics,
    model_comparison_statistics,
    near_upper_bound,
    urgency_condition_contrast,
)
from .models import (
    DEFAULT_SETTINGS,
    FILTER_TAU_S,
    FIT_MAXITER,
    FIT_SEED,
    HESSIAN_MIN_SOLVER_STEPS,
    HESSIAN_STEP_FRACTION,
    MECHANISTIC_MODELS,
    MINIMUM_FIT_TRIALS,
    MIXTURE_COEF,
    MODEL_PARAMETERS,
    NESTED_LIMITS,
    NONDECISION_FLOOR_S,
    PARAMETER_RANGES,
    ROBUSTNESS_CONFIGURATIONS,
    SOLVER_STEP_S,
    T_DUR_S,
    TIME_COURSE_STEP_S,
    TOKEN_INTERVAL_S,
    VARIABILITY_BASE,
    VARIABILITY_PARAMETERS,
    FitSettings,
    _build_model as _build_model,
    _evidence as _evidence,
    _lead_path as _lead_path,
)
from .recovery import (
    fitted_truth_values,
    model_recovery,
    model_recovery_confusion,
    parameter_recovery,
    parameter_recovery_statistics,
)

# The private helpers imported "as" themselves above are re-exported for the
# tests that import them; they are not part of the public API.
__all__ = [
    "fitted_distribution_check_statistics",
    "fitted_distribution_checks",
    "fitted_predictions",
    "heldout_contrast_robustness",
    "heldout_fold_audit",
    "heldout_model_evaluation",
    "heldout_model_statistics",
    "heldout_pairwise_model_statistics",
    "heldout_pairwise_subject_differences",
    "matched_sequence_audit",
    "matched_sequence_diagnostic",
    "matched_sequence_model_predictions",
    "matched_sequence_model_statistics",
    "matched_sequence_posterior_predictive",
    "matched_sequence_statistics",
    "robustness_grid",
    "robustness_statistics",
    "boundary_convergence_audit",
    "eligibility_audit",
    "fit_mechanistic_model_set",
    "fit_sequential_sampling_models",
    "mechanistic_model_statistics",
    "model_comparison_statistics",
    "near_upper_bound",
    "urgency_condition_contrast",
    "DEFAULT_SETTINGS",
    "FILTER_TAU_S",
    "FIT_MAXITER",
    "FIT_SEED",
    "HESSIAN_MIN_SOLVER_STEPS",
    "HESSIAN_STEP_FRACTION",
    "MECHANISTIC_MODELS",
    "MINIMUM_FIT_TRIALS",
    "MIXTURE_COEF",
    "MODEL_PARAMETERS",
    "NESTED_LIMITS",
    "NONDECISION_FLOOR_S",
    "PARAMETER_RANGES",
    "ROBUSTNESS_CONFIGURATIONS",
    "SOLVER_STEP_S",
    "T_DUR_S",
    "TIME_COURSE_STEP_S",
    "TOKEN_INTERVAL_S",
    "VARIABILITY_BASE",
    "VARIABILITY_PARAMETERS",
    "FitSettings",
    "fitted_truth_values",
    "model_recovery",
    "model_recovery_confusion",
    "parameter_recovery",
    "parameter_recovery_statistics",
]
