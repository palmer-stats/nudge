"""Response encodings, likelihood constants and copied ingress buffers."""

from dataclasses import replace

import numpy as np
import pytest


@pytest.mark.parametrize("family,raw,weights,expected_y,expected_trials,trial_weights", [
    ("gaussian", [-2., 3.], None, [-2., 3.], [1., 1.], False),
    ("poisson", [0., 3.], [2., 1.], [0., 3.], [1., 1.], False),
    ("binomial", [0., 1.], None, [0., 1.], [1., 1.], False),
    ("binomial", [[2., 3.], [0., 0.]], [2., 1.], [.4, 0.], [5., 0.], False),
    ("binomial", [.4, .75], [5., 4.], [.4, .75], [5., 4.], True),
    ("binomial", [16/49, 17/50], [49., 50.], [16/49, 17/50], [49., 50.], True),
    ("binomial", [.4, .75], [0., 4.], [0., .75], [0., 4.], True),
])
def test_normalized_responses_keep_original_encoding_meaning(family, raw, weights,
                                                              expected_y, expected_trials, trial_weights):
    import math
    from nudge.fitted.family import GLMMFamily, normalize_response
    # CPU JAX can borrow aligned NumPy storage; ingress must still own it.
    def aligned(values):
        values = np.asarray(values, dtype=np.float64)
        storage = np.empty(values.size + 8, dtype=np.float64)
        start = (-storage.ctypes.data % 64) // storage.itemsize
        result = storage[start:start + values.size].reshape(values.shape)
        result[:] = values
        return result
    raw = aligned(raw)
    weights = None if weights is None else aligned(weights)
    response = normalize_response(raw, GLMMFamily(family), n_obs=2, weights=weights)
    np.testing.assert_array_equal(response.y, expected_y)
    np.testing.assert_array_equal(response.trials, expected_trials)
    np.testing.assert_array_equal(response.weight_scale,
        expected_trials if family == "binomial" and np.ndim(raw) == 2 else [1., 1.])
    assert response.binomial_trials_from_weights is trial_weights
    constants = np.zeros(2)
    if family == "poisson":
        constants = [math.lgamma(y + 1) for y in raw]
    elif family == "binomial":
        counts = np.asarray(raw) if np.ndim(raw) == 2 else np.column_stack(
            (np.asarray(expected_y) * expected_trials, (1 - np.asarray(expected_y)) * expected_trials))
        constants = [(math.lgamma(n + 1) - math.lgamma(a + 1) - math.lgamma(b + 1)) / max(n, 1)
                     for (a, b), n in zip(counts, expected_trials)]
    np.testing.assert_allclose(response.likelihood_constant, constants, rtol=1e-12, atol=1e-12)
    raw[:] = -100.
    if weights is not None:
        weights[:] = -100.
    np.testing.assert_array_equal(response.y, expected_y)
    np.testing.assert_array_equal(response.trials, expected_trials)
    np.testing.assert_allclose(response.likelihood_constant, constants, rtol=1e-12, atol=1e-12)
    assert response.y.dtype == np.float64
    mutable_y = np.array(response.y)
    owned = replace(response, y=mutable_y)
    mutable_y[:] = -100.
    np.testing.assert_array_equal(owned.y, expected_y)
    assert owned.trials is response.trials
    if family == "gaussian":
        invalid = (
            ("poisson", [-1., 0.], None, "non-negative"),
            ("binomial", [1.1, 0.], None, "proportions"),
            ("binomial", [.4, .7], None, "require weights"),
            ("binomial", [.4, .7], [0., 0.], "all zero"),
            ("binomial", [[0., 0.], [0., 0.]], None, "all zero"),
            ("binomial", [[-1., 2.], [0., 0.]], None, "non-negative"),
        )
        for name, values, trial_counts, message in invalid:
            with pytest.raises(ValueError, match=message):
                normalize_response(values, GLMMFamily(name), n_obs=2, weights=trial_counts)
