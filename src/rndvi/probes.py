import numpy as np
from sklearn.linear_model import RidgeCV

from . import indices as ix, prithvi as rp
from .prithvi import token_activations


TARGETS = ix.pair_table("core")


def set_targets(which: str) -> None:
    global TARGETS
    TARGETS = ix.pair_table(which)


def patch_targets(x: np.ndarray) -> np.ndarray:
    n, _, h, w = x.shape
    P = rp.PATCH
    cols = [fn(x).reshape(n, h // P, P, w // P, P).mean(axis=(2, 4)).reshape(n, -1) for fn, _ in TARGETS.values()]
    return np.stack(cols, axis=-1)


def site_split(rows, n_test_sites=5, seed=0):
    sites = sorted({r["site"] for r in rows})
    test_sites = set(np.random.default_rng(seed).choice(sites, n_test_sites, replace=False))
    is_test = np.array([r["site"] in test_sites for r in rows])
    return np.flatnonzero(~is_test), np.flatnonzero(is_test), sorted(test_sites)


class Rows:

    def __init__(self, a, idx):
        self.a, self.idx = a, idx

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, sl):
        return self.a[self.idx[sl]]


def sampled_activations(model, tiles, dates, locs, token_idx, layers, batch):
    out = {l: [] for l in layers}
    for s in range(0, len(tiles), batch):
        sl = slice(s, s + batch)
        acts = token_activations(model, tiles[sl].astype(np.float64), layers, dates[sl], locs[sl], batch)
        ti = np.concatenate([np.full(len(t), i) for i, t in enumerate(token_idx[sl])]).astype(int)
        tt = np.concatenate(list(token_idx[sl])).astype(int)
        for l in layers:
            out[l].append(acts[l][ti, tt])
    return {l: np.concatenate(v) for l, v in out.items()}


def fit_readouts(A: np.ndarray, Y: np.ndarray):
    mu, sd = A.mean(0), A.std(0) + 1e-6
    ok = ~np.isnan(Y).any(1)
    reg = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit((A[ok] - mu) / sd, Y[ok])
    return reg.coef_.T, reg.intercept_, mu, sd


def r2(pred, y):
    ok = ~np.isnan(y)
    return float(1 - ((pred[ok] - y[ok]) ** 2).mean() / y[ok].var())
