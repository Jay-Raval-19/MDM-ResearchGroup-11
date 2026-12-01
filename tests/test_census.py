import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rndvi import census
from rndvi import indices as ix
from rndvi.battery import elasticities, sample_spectra
from rndvi.spectra import synthetic_patches


def _features(x):
    fns = [ix.patch_mean(ix.ndvi), ix.brightness_patch, ix.patch_mean(ix.nir_minus_red)]
    e = np.concatenate([elasticities(f, x) for f in fns], axis=1)
    values = np.concatenate([np.atleast_2d(f(x)).reshape(len(x), -1) for f in fns], axis=1)
    return e, values, sample_spectra(x)


def test_sample_tokens_is_valid_deterministic_and_capped():
    valid = np.zeros((4, 20), dtype=bool)
    valid[0, [2, 5, 7]] = True
    valid[1, :] = True
    valid[3, 10:] = True
    a = census.sample_tokens(valid, 6, np.random.default_rng(0))
    b = census.sample_tokens(valid, 6, np.random.default_rng(0))
    assert all(np.array_equal(p, q) for p, q in zip(a, b))
    assert [len(t) for t in a] == [3, 6, 0, 6]
    for i, t in enumerate(a):
        assert valid[i, t].all() and len(set(t.tolist())) == len(t)


def test_sample_tokens_object_array_when_every_tile_has_k_tokens():
    valid = np.ones((3, 10), dtype=bool)
    out = census.sample_tokens(valid, 4, np.random.default_rng(1))
    assert out.dtype == object and out.shape == (3,)


def test_score_units_calls_the_ratio_a_ratio_and_nothing_else():
    x = synthetic_patches(300, seed=11)
    e, values, spectra = _features(x)
    sc = census.score_units(e, values, spectra)
    assert sc["strict"].tolist() == [True, False, False]
    assert {s for s in sc["best"][0][3:-1].split(",")} == {"red", "nir"}
    assert sc["residual"][0] < 1e-6 and sc["residual"][1] > 0.9


def test_score_units_does_not_depend_on_chunk_size():
    x = synthetic_patches(120, seed=12)
    e, values, spectra = _features(x)
    ref = census.score_units(e, values, spectra)
    old = census.UNIT_CHUNK
    census.UNIT_CHUNK = 1
    try:
        small = census.score_units(e, values, spectra)
    finally:
        census.UNIT_CHUNK = old
    for k in ref:
        assert np.array_equal(ref[k], small[k]), k


def test_table_row_round_trips_through_saved_units():
    sc = {"best": np.array(["ND(red,nir)", "ND(red,nir)", "blue", "broadband"]),
          "strict": np.array([True, False, False, False]), "loose": np.array([True, True, False, False])}
    row = census.table_row("trained", 3, "neurons", sc)
    assert (row["ratio_strict"], row["ratio_loose"], row["best_pair"], row["best_band"], row["best_broadband"]) == (1, 2, 2, 1, 1)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "units_trained.npz"
        arrays = {f"L3_{b}_{k}": sc[k] for b in ("neurons", "pcs") for k in ("best", "strict", "loose")}
        np.savez(path, **arrays)
        rows = census.rows_from_saved("trained", path, [3])
    assert rows[0] == row and rows[1]["basis"] == "pcs"


def test_eps_is_read_from_the_module_at_call_time():
    assert "EPS" in census.collect.__code__.co_names
    assert "EPS" in census.report.__code__.co_names
