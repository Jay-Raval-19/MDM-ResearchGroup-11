import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")

from rndvi import indices as ix
from rndvi.battery import eps_sweep, score
from rndvi.bands import BANDS
from rndvi.config import RUNS_DIR, THRESHOLDS
from rndvi.spectra import synthetic_patches

LEAKS = (0.02, 0.05, 0.1, 0.2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--eps", type=float, nargs="+", default=[0.01, 0.02, 0.05, 0.1, 0.2])
    ap.add_argument("--out", default="formula_check_v3")
    args = ap.parse_args()

    out = RUNS_DIR / args.out
    out.mkdir(parents=True, exist_ok=True)
    x = synthetic_patches(args.n, seed=0)
    table = ix.pair_table("all15")
    labels = list(table)

    def f_pairs(t):
        return np.stack([np.nanmean(fn(t).reshape(len(t), -1), axis=1) for fn, _ in table.values()], axis=-1)

    print(f"A1: {args.n} synthetic patches, {len(labels)} pairs, eps {args.eps}", flush=True)
    scored = score(f_pairs, x, THRESHOLDS, n_boot=200)
    rows = []
    for k, label in enumerate(labels):
        r = scored[k]
        ok = r["verdict"].startswith(f"ratio-type {table[label][1]}")
        rows.append({"family": "exact pair", "feature": label, "expected": table[label][1],
                     "verdict": r["verdict"], "direction": round(r["direction"], 4),
                     "residual": round(r["ratio_residual"], 5), "margin": round(r["margin"], 4),
                     "correct": ok})
        print(f"  {label:6s} {'OK ' if ok else 'BAD'} resid {r['ratio_residual']:.5f} dir {r['direction']:.4f}", flush=True)

    def f_decoys(t):
        cols = [np.nanmean(ix.band(t, b).reshape(len(t), -1), axis=1) for b in BANDS]
        cols.append(np.nanmean(ix.band(t, "nir").reshape(len(t), -1) - ix.band(t, "red").reshape(len(t), -1), axis=1))
        cols.append(np.nanmean(np.stack([ix.band(t, b) for b in BANDS]).sum(0).reshape(len(t), -1), axis=1))
        for lam in LEAKS:
            cols.append(np.nanmean((ix.ndvi(t) + lam * ix.band(t, "nir")).reshape(len(t), -1), axis=1))
        return np.stack(cols, axis=-1)

    decoy_names = [f"band({b})" for b in BANDS] + ["NIR-Red", "brightness"] + [f"NDVI+{lam}*NIR" for lam in LEAKS]
    scored_d = score(f_decoys, x, THRESHOLDS, n_boot=200)
    for k, name in enumerate(decoy_names):
        r = scored_d[k]
        rejected = not r["verdict"].startswith("ratio-type")
        rows.append({"family": "decoy", "feature": name, "expected": "not ratio-type",
                     "verdict": r["verdict"], "direction": round(r["direction"], 4),
                     "residual": round(r["ratio_residual"], 5), "margin": round(r["margin"], 4),
                     "correct": rejected})
        print(f"  {name:16s} {'OK ' if rejected else 'MISS'} resid {r['ratio_residual']:.5f} -> {r['verdict'][:48]}", flush=True)

    with open(out / "classification.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    sweep = eps_sweep(f_pairs, x, args.eps)
    with open(out / "eps_sweep.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["eps", "feature", "residual", "best", "direction", "margin"])
        w.writeheader()
        for r in sweep:
            r = dict(r, feature=labels[r["feature"]])
            w.writerow(r)
    sweep_leak = eps_sweep(f_decoys, x, args.eps)
    with open(out / "eps_sweep_decoys.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["eps", "feature", "residual", "best", "direction", "margin"])
        w.writeheader()
        for r in sweep_leak:
            w.writerow(dict(r, feature=decoy_names[r["feature"]]))

    n_ok = sum(r["correct"] for r in rows)
    lines = [f"# A1 · formula check, all 15 pairs (v3)", "",
             f"{args.n} synthetic mixed-pixel patches; thresholds {THRESHOLDS}; eps sweep {args.eps}.", "",
             f"**{n_ok}/{len(rows)} features classified correctly.**", "",
             "| Feature | Expected | Verdict | Direction | Residual | Margin |", "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['feature']} | {r['expected']} | {r['verdict']} | {r['direction']:.4f} | "
                     f"{r['residual']:.5f} | {r['margin']:.4f} |")
    lines += ["", "## Residual across perturbation sizes (exact pairs)", "",
              "| Pair | " + " | ".join(f"eps {e}" for e in args.eps) + " |",
              "|---" * (len(args.eps) + 1) + "|"]
    by = {(r["feature"], r["eps"]): r for r in [dict(s, feature=labels[s["feature"]]) for s in sweep]}
    for label in labels:
        lines.append(f"| {label} | " + " | ".join(f"{by[(label, e)]['residual']:.5f}" for e in args.eps) + " |")
    lines += ["", "## Detection limit: leaky NDVI + lambda*NIR", "",
              "| lambda | " + " | ".join(f"eps {e}" for e in args.eps) + " |",
              "|---" * (len(args.eps) + 1) + "|"]
    byd = {(r["feature"], r["eps"]): r for r in [dict(s, feature=decoy_names[s["feature"]]) for s in sweep_leak]}
    for lam in LEAKS:
        name = f"NDVI+{lam}*NIR"
        lines.append(f"| {lam} | " + " | ".join(f"{byd[(name, e)]['residual']:.5f}" for e in args.eps) + " |")
    lines += ["", f"Residual threshold {THRESHOLDS['ratio_residual']}: a leak is caught when its residual "
                  "exceeds that value.", ""]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n{n_ok}/{len(rows)} correct -> {out}", flush=True)


if __name__ == "__main__":
    main()
