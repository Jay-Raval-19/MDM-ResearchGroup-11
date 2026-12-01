import csv
import sys
from pathlib import Path

import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")

from rndvi.ratio_tests import fresh_tiles
from rndvi.bands import BANDS
from rndvi.config import DATA_ROOT, RUNS_DIR
from rndvi.prithvi import patch_spectra, valid_patches

A, B = 1, 2
HARSH, MILD = (2.0, 0.5), (1.25, 0.8)


def stats(fn, spec, scales, a=A, b=B):
    v0 = fn(spec)
    sd = v0.std() + 1e-9
    s1, s2 = scales

    def gains(pair=None, other=None, one=None):
        g = np.ones(6)
        if pair is not None:
            g[[a, b]] = pair
        if other is not None:
            g = np.full(6, other)
            g[[a, b]] = 1.0
        if one is not None:
            g[one[0]] = one[1]
        return g

    def ch(g):
        return float(np.median(np.abs(fn(spec * g) - v0)) / sd)

    P = max(ch(gains(pair=c)) for c in scales)
    O = max(ch(gains(other=c)) for c in scales)
    R = max(float(np.median(np.abs(fn(spec * gains(one=(a, s1))) - fn(spec * gains(one=(b, s2))))) / sd),
            float(np.median(np.abs(fn(spec * gains(one=(a, s2))) - fn(spec * gains(one=(b, s1))))) / sd))
    resp = max(ch(gains(one=(k, c))) for k in (a, b) for c in scales)
    return P, O, R, resp


def eta2(y, x, bins=20):
    edges = np.quantile(x, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, bins - 1)
    n = np.bincount(idx, minlength=bins)
    m = np.divide(np.bincount(idx, weights=y, minlength=bins), np.maximum(n, 1))
    return float(np.sum(n * (m - y.mean()) ** 2) / np.sum((y - y.mean()) ** 2))


def main():
    out = RUNS_DIR / "threshold_calibration"
    out.mkdir(parents=True, exist_ok=True)
    rows, _ = fresh_tiles(2, 100, 0)
    x = np.stack([rasterio.open(DATA_ROOT / "hls" / r["set"] / r["file"]).read().astype(np.float64) for r in rows])
    spec = patch_spectra(x)[valid_patches(x)]
    q = lambda s: (s[:, A] - s[:, B]) / (s[:, A] + s[:, B])
    sq = q(spec).std()
    z = lambda f: (lambda s: f(s) / (f(spec).std() + 1e-9))
    bright = lambda s: s.mean(1)
    blue = lambda s: s[:, 0]
    swir1 = lambda s: s[:, 4]
    nd_ns = lambda s: (s[:, 3] - s[:, 4]) / (s[:, 3] + s[:, 4])
    feats = {"pure ratio, g = q": q, "pure ratio, g = tanh(3q)": lambda s: np.tanh(3 * q(s))}
    for w in (0.1, 0.25, 0.5, 1.0):
        feats[f"ratio + {w} x brightness"] = (lambda w: lambda s: q(s) / sq + w * z(bright)(s))(w)
    feats["ratio + 0.5 x blue band"] = lambda s: q(s) / sq + 0.5 * z(blue)(s)
    feats["ratio + 0.3 x another ratio (NIR/SWIR1)"] = lambda s: q(s) / sq + 0.3 * nd_ns(s) / nd_ns(spec).std()
    feats["ratio x SWIR1 band"] = lambda s: z(lambda t: q(t) * t[:, 4])(s)
    feats["plain difference a-b"] = lambda s: s[:, A] - s[:, B]

    L = ["# Calibration of the finite-scale ratio test", "",
         f"Real fresh-site patch spectra ({len(spec):,} patches, 75 sites). Pass rule: P, O, R each at most 0.10 and "
         "response at least 0.25, for the pair Green-Red.", "",
         "## 1. What the test says about known functions", "",
         "| Function | Share of variance explained by the ratio (eta2) | x2 / x0.5: P | O | R | Pass | x1.25 / x0.8: P | O | R | Pass |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for name, fn in feats.items():
        y = fn(spec)
        cells = []
        for sc in (HARSH, MILD):
            P, O, R, resp = stats(fn, spec, sc)
            cells += [f"{P:.3f}", f"{O:.3f}", f"{R:.3f}", "yes" if max(P, O, R) <= 0.10 and resp >= 0.25 else "no"]
        L.append(f"| {name} | {eta2(y, q(spec)):.2f} | " + " | ".join(cells) + " |")

    pil = list(csv.DictReader(open(DATA_ROOT / "hls" / "pilot" / "manifest.csv")))[::4]
    pspec = np.concatenate([patch_spectra(rasterio.open(DATA_ROOT / "hls" / "pilot" / r["file"]).read()
                                          .astype(np.float64)[None])[valid_patches(
        rasterio.open(DATA_ROOT / "hls" / "pilot" / r["file"]).read().astype(np.float64)[None])] for r in pil])
    lo, hi = np.percentile(pspec, 0.1, axis=0), np.percentile(pspec, 99.9, axis=0)
    L += ["", "## 2. How far the rescalings are from real data", "",
          f"Pilot patch-mean spectra ({len(pspec):,} patches): the 0.1 and 99.9 percentiles per band, in reflectance x10,000: "
          + "; ".join(f"{BANDS[k]} {lo[k]:.0f}-{hi[k]:.0f}" for k in range(6)) + ".", "",
          "| Rescaling | Patches with any band above physical reflectance 1.0 | Patches with any band outside the pilot's 0.1-99.9 percentile range |",
          "|---|---|---|"]
    for c in (0.5, 0.8, 1.25, 2.0):
        s = spec * c
        L.append(f"| x{c} (all six bands) | {np.mean((s > 10000).any(1)):.1%} | {np.mean(((s < lo) | (s > hi)).any(1)):.1%} |")
    L.append("| unscaled (reference) | " + f"{np.mean((spec > 10000).any(1)):.1%} | {np.mean(((spec < lo) | (spec > hi)).any(1)):.1%} |")

    L += ["", "## 3. Pass counts as the line moves", "",
          "Entries (of each group) whose worst error Z is at most the line and whose response is at least 0.25.", "",
          "| Test | Group | Entries | 0.10 | 0.15 | 0.20 | 0.25 | 0.30 | 0.40 |", "|---|---|---|---|---|---|---|---|---|"]
    for tag, path in (("x2/x0.5", "ratio_proof_300m-tl"), ("x1.25/x0.8", "ratio_proof_300m-tl_mild")):
        rs = [r for r in csv.DictReader(open(RUNS_DIR / path / "units.csv")) if r.get("pair")]
        for g in ["strict", "loose Green-Red", "loose Blue-Green", "loose Red-SWIR1", "loose Blue-Red"]:
            gr = [r for r in rs if r["group"] == g]
            cnt = [sum(float(r["trained_Z"]) <= t and float(r["trained_Resp"]) >= 0.25 for r in gr)
                   for t in (0.10, 0.15, 0.20, 0.25, 0.30, 0.40)]
            L.append(f"| {tag} | {g} | {len(gr)} | " + " | ".join(map(str, cnt)) + " |")
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
