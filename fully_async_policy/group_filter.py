"""Admission of a single prompt group using binary rollout-side correctness."""

import numpy as np


def accepts_pass_rate(accuracy, group_size, low, high):
    values = np.asarray(accuracy)
    if values.shape != (group_size,) or not np.isin(values, [0, 1]).all():
        raise ValueError("Pass-rate filtering requires one binary acc value per rollout response")
    return low <= values.mean() <= high
