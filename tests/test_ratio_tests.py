import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rndvi import ratio_tests as rt
from rndvi.bands import BANDS

RED, NIR = BANDS.index("red"), BANDS.index("nir")
GRID, PATCH = 14, 16


def _fake_token_activations(model, xs, layers, dates, locs, chunk):
    n = xs.shape[0]
    pm = xs.reshape(n, 6, GRID, PATCH, GRID, PATCH).mean(axis=(3, 5))
    red, nir = pm[:, RED], pm[:, NIR]
    ratio = (nir - red) / (nir + red)
    diff = nir - red
    bright = pm.mean(axis=1)
    units = np.stack([ratio, diff, bright], axis=-1).reshape(n, GRID * GRID, 3)
    return {l: units for l in layers}


def _curves():
    original = rt.token_activations
    rt.token_activations = _fake_token_activations
    try:
        x = np.random.default_rng(0).uniform(400, 3000, size=(2, 6, 224, 224))
        dates = np.zeros((2, 2))
        locs = np.zeros((2, 2))
        masks = [np.ones(2 * GRID * GRID, dtype=bool)]
        cols = [{"layer": 0, "unit": j, "pair": "red-nir"} for j in range(3)]
        return rt.curves(None, x, dates, locs, masks, cols, [0])
    finally:
        rt.token_activations = original


def test_change_is_median_absolute_difference_over_spread():
    base = np.array([[0.0], [1.0], [2.0]])
    shifted = base + np.array([[0.5], [0.5], [3.5]])
    assert np.allclose(rt.change(shifted, base, np.array([2.0])), 0.25)


def test_pair_idx_uses_band_order():
    assert rt.pair_idx("red-nir") == (RED, NIR)


def test_an_exact_ratio_has_zero_error_at_every_scale():
    res = _curves()
    for (pair, s), (p, o, r) in res.items():
        assert pair == (RED, NIR)
        assert abs(p[0]) < 1e-6 and abs(o[0]) < 1e-6 and abs(r[0]) < 1e-6, s


def test_a_difference_and_a_brightness_unit_fail():
    res = _curves()
    for (pair, s), (p, o, r) in res.items():
        if abs(np.log(s)) > 0.4:
            assert p[1] > 0.1 and r[1] > 0.1, s
            assert o[2] > 0.1 and p[2] > 0.1, s


def test_error_grows_with_the_size_of_the_rescaling_for_a_non_ratio():
    res = _curves()
    small = max(res[((RED, NIR), s)][0][1] for s in (1.1, 1 / 1.1))
    large = max(res[((RED, NIR), s)][0][1] for s in (2.0, 0.5))
    assert large > small
