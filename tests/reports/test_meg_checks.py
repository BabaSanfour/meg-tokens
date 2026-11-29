import numpy as np
import pandas as pd
import pytest

pytest.importorskip("h5py")


def test_the_inverse_figure_leaves_out_a_variant_without_a_value():
    from meg_tokens.meg.checks import INVERSE_VARIANTS
    from meg_tokens.reports.meg_checks import plot_inverse_methods

    rows = [{"subject": subject, "condition": "Fast", "run": "1", "stream": stream, "variant": variant,
             "psf_peak_err_mm": 1.0, "psf_sd_ext_mm": 1.0, "ctf_peak_err_mm": 1.0, "ctf_sd_ext_mm": 1.0,
             "visual_share": np.nan if variant == "LCMV" else 0.1, "occipital_chance": 0.08,
             "motor_beta_li": 0.05, "motor_field_li": 0.3}
            for subject in ("H01", "H05") for stream in ("dss", "ica") for variant in INVERSE_VARIANTS]
    figure = plot_inverse_methods(pd.DataFrame(rows))
    assert len(figure.axes) == 8


def test_the_flicker_figure_draws_a_version_some_subjects_lack(tmp_path):
    from meg_tokens.reports.meg_checks import _read, plot_flicker
    from meg_tokens.workflows.checks import checks_group
    from tests.test_checks import cohort_checks

    project, layout = cohort_checks(tmp_path)
    checks_group(project, subjects=["H05", "H06"])
    figure = plot_flicker(_read(layout.checks(subject="group", check="flicker")))
    for ax in figure.axes[:2]:  # panel A, each stream: every version's trace is finite
        assert len(ax.get_lines()) == 4 + 1 + 3
        assert all(np.isfinite(line.get_ydata()).all() for line in ax.get_lines()[5:])


def test_the_spectra_figure_leaves_out_a_group_without_subjects(tmp_path):
    from meg_tokens.reports.meg_checks import _read, plot_sensor_spectra
    from meg_tokens.workflows.checks import checks_group
    from tests.test_checks import cohort_checks

    project, layout = cohort_checks(tmp_path)  # none of the nine with tonic muscle
    checks_group(project, subjects=["H05", "H06"])
    figure = plot_sensor_spectra(_read(layout.checks(subject="group", check="cleaning")))
    lower = figure.axes[2]
    assert [line.get_label() for line in lower.get_lines()[1:]] == ["DSS, the other 23", "ICA, the other 23"]
