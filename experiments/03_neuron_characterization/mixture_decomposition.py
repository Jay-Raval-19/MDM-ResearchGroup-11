import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")

from rndvi.ratio_tests import pair_idx
from rndvi.ratio_tests import fresh_tiles
from rndvi.ratio_tests import binned_fit, extract, nd, r2
from rndvi.census import LazyTiles
from rndvi.config import DATA_ROOT, RUNS_DIR
from rndvi.prithvi import load_prithvi


def boosted(Xtr, ytr, Xte, sub):
    m = HistGradientBoostingRegressor(max_iter=80, learning_rate=0.12, random_state=0)
    m.fit(Xtr[sub], ytr[sub])
    return m.predict(Xte)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="300m-tl")
    ap.add_argument("--master", type=Path, default=ROOT / "runs" / "ratio_master_300m-tl" / "units.csv")
    ap.add_argument("--min-r2", type=float, default=0.35)
    args = ap.parse_args()
    out = RUNS_DIR / f"mixture_{args.variant}"
    out.mkdir(parents=True, exist_ok=True)

    rows = list(csv.DictReader(open(args.master)))
    chosen = [r for r in rows if float(r["r2_ratio"]) >= args.min_r2]
    quiet = [r for r in rows if r["group"] == "loose Green-Red" and r["unit"] in ("576", "197", "7")
             and r["layer"] in ("1", "4", "6")]
    cols, seen = [], set()
    for r in chosen + quiet:
        k = (int(r["layer"]), int(r["unit"]))
        if k not in seen:
            seen.add(k)
            cols.append({"group": r["group"], "layer": k[0], "unit": k[1], "pair": pair_idx(r["pair"]),
                         "pair_name": r["pair"], "quiet": r in quiet})
    layers = sorted({c["layer"] for c in cols})
    print(f"{len(cols)} candidates over layers {layers}", flush=True)

    folder = DATA_ROOT / "hls" / "pilot"
    prow = list(csv.DictReader(open(folder / "manifest.csv")))
    ptiles = LazyTiles(folder / r["file"] for r in prow)
    frows, _ = fresh_tiles(2, 100, 0)
    ftiles = LazyTiles(DATA_ROOT / "hls" / r["set"] / r["file"] for r in frows)

    model = load_prithvi(args.variant, num_frames=1)
    print("pilot patches", flush=True)
    A_tr, S_tr, _ = extract(model, ptiles, prow, cols, layers)
    print("fresh-site patches", flush=True)
    A_te, S_te, _ = extract(model, ftiles, frows, cols, layers)
    del model
    torch.cuda.empty_cache()

    lb_tr, lb_te = np.log(S_tr.mean(1)), np.log(S_te.mean(1))
    L6_tr, L6_te = np.log(np.maximum(S_tr, 1.0)), np.log(np.maximum(S_te, 1.0))
    sub = np.random.default_rng(0).choice(len(S_tr), 25000, replace=False)
    res = []
    for j, c in enumerate(cols):
        a, b = c["pair"]
        q_tr, q_te = nd(S_tr, a, b), nd(S_te, a, b)
        y_tr, y_te = A_tr[:, j].astype(np.float64), A_te[:, j].astype(np.float64)
        row = {"group": c["group"], "layer": c["layer"], "unit": c["unit"], "pair": c["pair_name"],
               "r2_ratio": r2(y_te, binned_fit(q_tr, y_tr, q_te)),
               "r2_brightness": r2(y_te, binned_fit(lb_tr, y_tr, lb_te)),
               "r2_ratio_plus_brightness": r2(y_te, boosted(np.column_stack([q_tr, lb_tr]), y_tr,
                                                            np.column_stack([q_te, lb_te]), sub)),
               "r2_six_bands": r2(y_te, boosted(L6_tr, y_tr, L6_te, sub))}
        X = np.column_stack([(q_tr - q_tr.mean()) / q_tr.std(), (lb_tr - lb_tr.mean()) / lb_tr.std()])
        w, *_ = np.linalg.lstsq(np.column_stack([X, np.ones(len(X))]), (y_tr - y_tr.mean()) / y_tr.std(), rcond=None)
        row["weight_ratio"], row["weight_brightness"] = float(w[0]), float(w[1])
        row["quiet_channel"] = c["quiet"]
        res.append(row)
        print(f"  L{row['layer']} u{row['unit']}: ratio {row['r2_ratio']:.3f} bright {row['r2_brightness']:.3f} "
              f"both {row['r2_ratio_plus_brightness']:.3f} six {row['r2_six_bands']:.3f}", flush=True)
    with open(out / "units.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(res[0]))
        w.writeheader()
        w.writerows(res)

    L = ["# Ratio, brightness or both? Held-out decomposition of the best candidates", "",
         "Fitted on the 25 pilot sites, scored on 75 fresh sites. Weights are standardised coefficients of a straight-line "
         "fit on (ratio, log brightness).", "",
         "| Group | Layer | Unit | Pair | R2 ratio | R2 brightness | R2 ratio + brightness | R2 six bands | Weight ratio | Weight brightness |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(res, key=lambda r: -r["r2_ratio_plus_brightness"]):
        L.append(f"| {r['group']}{' (quiet channel)' if r['quiet_channel'] else ''} | {r['layer']} | {r['unit']} | "
                 f"{r['pair']} | {r['r2_ratio']:.3f} | {r['r2_brightness']:.3f} | {r['r2_ratio_plus_brightness']:.3f} | "
                 f"{r['r2_six_bands']:.3f} | {r['weight_ratio']:+.2f} | {r['weight_brightness']:+.2f} |")
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
