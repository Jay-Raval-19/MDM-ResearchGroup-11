import csv
import re

import numpy as np

from .bands import BANDS, edit
from .config import DATA_ROOT
from .prithvi import patch_spectra, token_activations, valid_patches


def manifest(name):
    return [{**r, "set": name} for r in csv.DictReader(open(DATA_ROOT / "hls" / name / "manifest.csv"))]


def fresh_tiles(per_site, max_tiles, seed):
    seen = {r["site"] for n in ("pilot", "y2022", "offseason") for r in manifest(n)}
    by = {}
    for n in ("global2020", "global2023"):
        for r in manifest(n):
            if r["site"] not in seen:
                by.setdefault(r["site"], []).append(r)
    rng = np.random.default_rng(seed)
    for s in by:
        by[s] = [by[s][i] for i in rng.permutation(len(by[s]))]
    picked = []
    for k in range(per_site):
        for s in sorted(by):
            if k < len(by[s]) and len(picked) < max_tiles:
                picked.append(by[s][k])
    return picked, len(by)


WANT = {"ND(green,red)": "Green-Red", "ND(blue,green)": "Blue-Green", "ND(red,swir1)": "Red-SWIR1",
        "ND(blue,red)": "Blue-Red"}


def parse_pair(name):
    m = re.match(r"ND\((\w+),(\w+)\)", name)
    return BANDS.index(m.group(1)), BANDS.index(m.group(2))


def select_columns(census, n_pop, seed):
    s = np.load(census / "units_trained.npz")
    cols, seen = [], set()

    def add(group, l, u, pair):
        if (l, u) not in seen:
            seen.add((l, u))
            cols.append({"group": group, "layer": l, "unit": u, "pair": pair})

    for l in range(24):
        for u in np.flatnonzero(s[f"L{l}_neurons_strict"]):
            add("strict", l, int(u), parse_pair(str(s[f"L{l}_neurons_best"][u])))
    for l in range(24):
        for u in np.flatnonzero(s[f"L{l}_neurons_loose"]):
            nm = str(s[f"L{l}_neurons_best"][u])
            if nm in WANT:
                add("loose " + WANT[nm], l, int(u), parse_pair(nm))
    rng = np.random.default_rng(seed)
    for l in range(24):
        for u in rng.choice(1024, n_pop, replace=False):
            add("population", l, int(u), None)
    return cols


def acts(model, x, gains, dates, locs, mask_chunks, cols, layers, chunk=20):
    parts = []
    for i, s in enumerate(range(0, len(x), chunk)):
        xs = edit(x[s:s + chunk], gains)
        f = token_activations(model, xs, layers, dates[s:s + chunk], locs[s:s + chunk], chunk)
        cut = {l: f[l].reshape(-1, f[l].shape[-1])[mask_chunks[i]] for l in layers}
        parts.append(np.stack([cut[c["layer"]][:, c["unit"]] for c in cols], axis=1))
        del f, cut
    return np.concatenate(parts).astype(np.float32)


def change(a, base, sd):
    return np.median(np.abs(a - base), axis=0) / sd


UP = [1.1, 1.25, 1.5, 2.0]


SCALES = UP + [1 / s for s in UP]


LIM = 0.10


def pair_idx(s):
    a, b = s.split("-")
    return BANDS.index(a), BANDS.index(b)


def curves(model, x, dates, locs, mask_chunks, cols, layers):
    base = acts(model, x, np.ones(6), dates, locs, mask_chunks, cols, layers)
    sd = base.std(0) + 1e-9
    pairs = sorted({pair_idx(c["pair"]) for c in cols})
    bands = sorted({k for p in pairs for k in p})
    single = {}
    for k in bands:
        for s in SCALES:
            g = np.ones(6)
            g[k] = s
            single[(k, s)] = acts(model, x, g, dates, locs, mask_chunks, cols, layers)
    out = {}
    for (a, b) in pairs:
        for s in SCALES:
            g = np.ones(6)
            g[[a, b]] = s
            p = change(acts(model, x, g, dates, locs, mask_chunks, cols, layers), base, sd)
            g = np.full(6, s)
            g[[a, b]] = 1.0
            o = change(acts(model, x, g, dates, locs, mask_chunks, cols, layers), base, sd)
            r = change(single[(a, s)], single[(b, 1 / s)], sd)
            out[((a, b), s)] = (p, o, r)
        print(f"    pair {BANDS[a]}-{BANDS[b]} done", flush=True)
    return out


def extract(model, tiles, rows, cols, layers, batch=16):
    dates = np.array([[int(r["year"]), int(r["doy"])] for r in rows], float)
    locs = np.array([[float(r["lon"]), float(r["lat"])] for r in rows])
    A, S, V = [], [], []
    for s in range(0, len(rows), batch):
        x = np.asarray(tiles[s:s + batch], dtype=np.float64)
        f = token_activations(model, x, layers, dates[s:s + batch], locs[s:s + batch], batch)
        cut = {l: f[l].reshape(-1, f[l].shape[-1]) for l in layers}
        A.append(np.stack([cut[c["layer"]][:, c["unit"]] for c in cols], axis=1).astype(np.float32))
        S.append(patch_spectra(x))
        V.append(valid_patches(x))
        del f, cut, x
        if (s // batch) % 25 == 0:
            print(f"    {s}/{len(rows)} tiles", flush=True)
    v = np.concatenate(V)
    return np.concatenate(A)[v], np.concatenate(S)[v], v


def nd(s, a, b):
    return (s[:, a] - s[:, b]) / (s[:, a] + s[:, b])


def binned_fit(x_tr, y_tr, x_te, bins=20):
    edges = np.quantile(x_tr, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, x_tr, side="right") - 1, 0, bins - 1)
    n = np.bincount(idx, minlength=bins)
    mean = np.divide(np.bincount(idx, weights=y_tr, minlength=bins), np.maximum(n, 1))
    mean[n == 0] = y_tr.mean()
    return mean[np.clip(np.searchsorted(edges, x_te, side="right") - 1, 0, bins - 1)]


def r2(y, p):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))
