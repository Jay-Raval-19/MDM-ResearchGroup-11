import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import RidgeCV

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")

from rndvi.census import load_sets, sample_tokens
from rndvi import indices as ix
from rndvi import prithvi as rp
from rndvi.battery import score
from rndvi.config import RUNS_DIR, THRESHOLDS
from rndvi.prithvi import patch_spectra, valid_patches

TARGETS = ix.pair_table("all15")
FLOOR = 1.0


def patch_targets(x):
    n, _, h, w = x.shape
    P = rp.PATCH
    cols = [fn(x).reshape(n, h // P, P, w // P, P).mean(axis=(2, 4)).reshape(n, -1)
            for fn, _ in TARGETS.values()]
    return np.stack(cols, axis=-1)


def make_encoders(seed=0, k_per_band=32):
    rng = np.random.default_rng(seed)
    a = rng.normal(0, 1.4, (6, k_per_band))
    c = rng.normal(0, 1.0, (6, k_per_band))

    def raw(s):
        return s

    def logb(s):
        return np.log(np.maximum(s, FLOOR))

    def sep_mlp(s):
        z = np.log(np.maximum(s, FLOOR))
        z = (z - 7.0) / 1.0
        return np.tanh(z[:, :, None] * a[None] + c[None]).reshape(len(s), -1)

    return {"raw bands": raw, "log bands": logb, f"per-band MLP (k={k_per_band})": sep_mlp}


def fit_readouts(A, Y):
    ok = np.isfinite(A).all(1) & np.isfinite(Y).all(1)
    mu, sd = A[ok].mean(0), A[ok].std(0) + 1e-8
    reg = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit((A[ok] - mu) / sd, Y[ok])
    return reg.coef_.T, reg.intercept_, mu, sd


def r2(pred, y):
    ok = np.isfinite(pred) & np.isfinite(y)
    return float(1 - np.sum((pred[ok] - y[ok]) ** 2) / np.sum((y[ok] - y[ok].mean()) ** 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-tiles", type=int, default=400)
    ap.add_argument("--test-tiles", type=int, default=150)
    ap.add_argument("--tokens-per-tile", type=int, default=10)
    ap.add_argument("--tau-from", type=Path,
                    default=ROOT / "runs" / "calibration_v3_FINAL_300m-tl" / "pairs.csv",
                    help="per-pair cutoffs from the C1 calibration, so this is judged by C1's own rule")
    args = ap.parse_args()
    out = RUNS_DIR / "band_separable_control"
    out.mkdir(parents=True, exist_ok=True)

    tau = {}
    if args.tau_from.exists():
        for r in csv.DictReader(open(args.tau_from, encoding="utf-8")):
            tau[r["pair"]] = float(r["tau"])
    else:
        print(f"no cutoff file at {args.tau_from}; falling back to the global threshold")

    tiles, _dates, _locs, rows = load_sets(["pilot"])
    sites = sorted({r["site"] for r in rows})
    test_sites = set(np.random.default_rng(0).choice(sites, 5, replace=False))
    is_test = np.array([r["site"] in test_sites for r in rows])
    train_idx = np.flatnonzero(~is_test)[: args.train_tiles]
    test_idx = np.flatnonzero(is_test)[: args.test_tiles]
    print(f"{len(train_idx)} train tiles, {len(test_idx)} test tiles, held-out sites {sorted(test_sites)}",
          flush=True)

    rng = np.random.default_rng(0)

    def prep(idx):
        x = np.asarray(tiles[idx], dtype=np.float64)
        v = valid_patches(x).reshape(len(idx), -1)
        tok = sample_tokens(v, args.tokens_per_tile, rng)
        mask = np.zeros((len(idx), (224 // rp.PATCH) ** 2), bool)
        for i, t in enumerate(tok):
            mask[i, t] = True
        mask = mask.reshape(-1)
        y = patch_targets(x).reshape(-1, len(TARGETS))[mask]
        return x, mask, y

    xtr, mtr, ytr = prep(train_idx)
    xte, mte, yte = prep(test_idx)
    str_, ste = patch_spectra(xtr)[mtr], patch_spectra(xte)[mte]

    results = []
    for label, enc in make_encoders().items():
        W, b, mu, sd = fit_readouts(enc(str_), ytr)

        def f(t, enc=enc, W=W, b=b, mu=mu, sd=sd, m=mte):
            return (enc(patch_spectra(t)[m]) - mu) / sd @ W + b

        pred = (enc(ste) - mu) / sd @ W + b
        scored = score(f, xte, THRESHOLDS, spectra=ste, n_boot=100)
        for k, name in enumerate(TARGETS):
            res = scored[k]
            t = tau.get(name, THRESHOLDS["ratio_residual"])
            row = {"encoder": label, "target": name,
                   "test_r2": round(r2(pred[:, k], yte[:, k]), 3),
                   "residual": round(res["ratio_residual"], 4),
                   "tau": round(t, 4),
                   "direction": round(res["direction"], 3),
                   "margin": round(res["margin"], 3),
                   "verdict": res["verdict"]}
            row["claimable"] = bool(row["residual"] < t and row["test_r2"] >= 0.5
                                    and row["direction"] >= 0.9 and row["margin"] > 0.1)
            results.append(row)
        n = sum(r["claimable"] for r in results if r["encoder"] == label)
        print(f"  {label:<24} {n}/{len(TARGETS)} pairs clear C1's own gate", flush=True)

    with open(out / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)

    lines = ["# Band-separable control", "",
             "Encoders with no cross-band interaction, pushed through the C1 pipeline and judged by "
             "C1's own per-pair cutoffs. A pair counts as claimable on exactly the C1 rule: residual "
             "below tau, held-out R2 at least 0.5, direction at least 0.9, margin above 0.1.", "",
             f"{len(train_idx)} train tiles, {len(test_idx)} held-out-site test tiles, "
             f"{args.tokens_per_tile} tokens per tile.", "",
             "| Encoder | Cross-band? | Pairs claimable | Median residual | Median R2 |",
             "|---|---|---|---|---|"]
    for label in make_encoders():
        rs = [r for r in results if r["encoder"] == label]
        lines.append(f"| {label} | no | **{sum(r['claimable'] for r in rs)}/{len(rs)}** | "
                     f"{np.median([r['residual'] for r in rs]):.3f} | "
                     f"{np.median([r['test_r2'] for r in rs]):.3f} |")
    lines += ["", "| Encoder | Pair | R2 | residual | tau | direction | margin | claimable |",
              "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r['encoder']} | {r['target']} | {r['test_r2']} | {r['residual']} | {r['tau']} | "
              f"{r['direction']} | {r['margin']} | {'YES' if r['claimable'] else 'no'} |"
              for r in results]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:14]))


if __name__ == "__main__":
    main()
