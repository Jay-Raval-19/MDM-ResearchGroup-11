import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rndvi import indices as ix
from rndvi import probes


def test_site_split_never_mixes_sites_and_is_deterministic():
    rows = [{"site": f"s{i % 9}"} for i in range(90)]
    tr, te, sites = probes.site_split(rows, n_test_sites=3, seed=1)
    again = probes.site_split(rows, n_test_sites=3, seed=1)
    assert np.array_equal(te, again[1]) and sites == again[2]
    assert len(sites) == 3 and set(tr).isdisjoint(te) and len(tr) + len(te) == 90
    assert {rows[i]["site"] for i in te} == set(sites)
    assert not {rows[i]["site"] for i in tr} & set(sites)


def test_fit_readouts_recovers_a_linear_map():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(400, 6))
    W = rng.normal(size=(6, 2))
    Y = A @ W
    w, b, mu, sd = probes.fit_readouts(A, Y)
    pred = ((A - mu) / sd) @ w + b
    assert probes.r2(pred[:, 0], Y[:, 0]) > 0.99 and probes.r2(pred[:, 1], Y[:, 1]) > 0.99


def test_r2_ignores_missing_targets():
    y = np.array([1.0, 2.0, np.nan, 4.0])
    pred = np.array([1.0, 2.0, 99.0, 4.0])
    assert probes.r2(pred, y) == 1.0


def test_set_targets_switches_the_target_table():
    probes.set_targets("core")
    core = len(probes.TARGETS)
    probes.set_targets("all15")
    assert len(probes.TARGETS) == 15 and core < 15
    probes.set_targets("core")


def test_patch_targets_match_the_index_functions():
    probes.set_targets("core")
    x = np.random.default_rng(3).uniform(300, 3000, size=(1, 6, 224, 224))
    out = probes.patch_targets(x)
    assert out.shape == (1, 196, len(probes.TARGETS))
    first = next(iter(probes.TARGETS.values()))[0]
    expected = first(x).reshape(1, 14, 16, 14, 16).mean(axis=(2, 4)).reshape(1, -1)
    assert np.allclose(out[..., 0], expected)
