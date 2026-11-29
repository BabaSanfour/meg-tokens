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
