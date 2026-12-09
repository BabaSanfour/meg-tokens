import h5py


def _h5_dict(path):
    with h5py.File(path, "r") as handle:
        return {name: handle[name][:] for name in handle}


def test_the_spectra_figure_leaves_out_a_group_without_subjects(cohort_checks):
    from meg_tokens.reports.meg_checks import plot_sensor_spectra
    from meg_tokens.workflows.checks import checks_group

    project, layout = cohort_checks
    checks_group(project, subjects=["H05", "H06"])
    figure = plot_sensor_spectra(_h5_dict(layout.checks(subject="group", check="cleaning")))
    lower = figure.axes[2]
    assert [line.get_label() for line in lower.get_lines()[1:]] == [
        "DSS, the other 23",
        "ICA, the other 23",
    ]
