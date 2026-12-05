import h5py
import numpy as np


def _h5_dict(path):
    with h5py.File(path, "r") as handle:
        return {name: handle[name][:] for name in handle}


def test_the_flicker_figure_draws_a_version_some_subjects_lack(tmp_path):
    from meg_tokens.reports.meg_checks import plot_flicker
    from meg_tokens.workflows.checks import checks_group
    from tests.test_checks import cohort_checks

    project, layout = cohort_checks(tmp_path)
    checks_group(project, subjects=["H05", "H06"])
    figure = plot_flicker(_h5_dict(layout.checks(subject="group", check="flicker")))
    for ax in figure.axes[:2]:  # panel A, each stream: every version's trace is finite
        assert len(ax.get_lines()) == 4 + 1 + 3
        assert all(np.isfinite(line.get_ydata()).all() for line in ax.get_lines()[5:])


def test_the_spectra_figure_leaves_out_a_group_without_subjects(tmp_path):
    from meg_tokens.reports.meg_checks import plot_sensor_spectra
    from meg_tokens.workflows.checks import checks_group
    from tests.test_checks import cohort_checks

    project, layout = cohort_checks(tmp_path)  # none of the nine with tonic muscle
    checks_group(project, subjects=["H05", "H06"])
    figure = plot_sensor_spectra(_h5_dict(layout.checks(subject="group", check="cleaning")))
    lower = figure.axes[2]
    assert [line.get_label() for line in lower.get_lines()[1:]] == ["DSS, the other 23", "ICA, the other 23"]
