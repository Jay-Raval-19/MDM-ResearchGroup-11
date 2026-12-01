import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import rasterio
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")

from rndvi.ratio_tests import fresh_tiles
from rndvi.config import DATA_ROOT, RUNS_DIR
from rndvi.prithvi import load_prithvi, valid_patches
from rndvi.ratio_tests import LIM, SCALES, UP, curves, pair_idx


def pick_units(mild_csv):
    rows = [r for r in csv.DictReader(open(mild_csv)) if r.get("pair")]
    chosen, seen = [], set()

    def add(r):
        k = (int(r["layer"]), int(r["unit"]))
        if k not in seen:
            seen.add(k)
            chosen.append({"group": r["group"], "layer": k[0], "unit": k[1], "pair": r["pair"]})

    for r in rows:
        if r.get("trained_passes") == "True":
            add(r)
    for r in rows:
        if r["group"] == "strict" and ((r["layer"] == "0") or (r["unit"] in ("954", "283") and
                                                                  int(r["layer"]) in (3, 12, 23))):
            add(r)
    for g in sorted({r["group"] for r in rows if r["group"].startswith("loose")} - {"loose Green-Red"}):
        for r in sorted((r for r in rows if r["group"] == g), key=lambda r: float(r["trained_Z"]))[:3]:
            add(r)
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="300m-tl")
    ap.add_argument("--mild", type=Path, default=ROOT / "runs" / "ratio_proof_300m-tl_mild" / "units.csv")
    ap.add_argument("--max-tiles", type=int, default=100)
    ap.add_argument("--per-site", type=int, default=2)
    args = ap.parse_args()
    out = RUNS_DIR / f"breakdown_{args.variant}"
    out.mkdir(parents=True, exist_ok=True)

    rows, _ = fresh_tiles(args.per_site, args.max_tiles, 0)
    x = np.stack([rasterio.open(DATA_ROOT / "hls" / r["set"] / r["file"]).read().astype(float) for r in rows])
    dates = np.array([[int(r["year"]), int(r["doy"])] for r in rows], float)
    locs = np.array([[float(r["lon"]), float(r["lat"])] for r in rows])
    mask_chunks = [valid_patches(x[s:s + 20]) for s in range(0, len(x), 20)]
    cols = pick_units(args.mild)
    layers = sorted({c["layer"] for c in cols})
    print(f"{len(rows)} fresh tiles; {len(cols)} units over layers {layers}", flush=True)

    res = {}
    for name, seed in [("trained", None), ("untrained", 0)]:
        print(f"measuring {name} ...", flush=True)
        model = load_prithvi(args.variant, num_frames=1, random_init_seed=seed)
        res[name] = curves(model, x, dates, locs, mask_chunks, cols, layers)
        del model
        torch.cuda.empty_cache()

    long_rows, summ = [], []
    for j, c in enumerate(cols):
        pr = pair_idx(c["pair"])
        rec = {"group": c["group"], "layer": c["layer"], "unit": c["unit"], "pair": c["pair"]}
        for name in ("trained", "untrained"):
            worst = {}
            for s in SCALES:
                p, o, r = (v[j] for v in res[name][(pr, s)])
                long_rows.append({**{k: c[k] for k in ("group", "layer", "unit", "pair")}, "model": name,
                                  "scale": round(s, 4), "P": float(p), "O": float(o), "R": float(r)})
                m = max(s, 1 / s)
                worst[m] = max(worst.get(m, 0.0), float(p), float(o), float(r))
            rng = 1.0
            for m in sorted(worst):
                if worst[m] <= LIM:
                    rng = m
                else:
                    break
            rec[f"{name}_range"] = rng
            rec[f"{name}_worst"] = worst
        summ.append(rec)
    with open(out / "curves.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(long_rows[0]))
        w.writeheader()
        w.writerows(long_rows)

    L = ["# Breakdown curves, " + args.variant, "",
         f"{len(rows)} fresh tiles. Worst of P, O, R at each rescaling m (tested at m and 1/m), as a fraction of "
         f"the unit's own spread; invariance range = largest m with the worst error at most {LIM} for every "
         "smaller m too (1.0 = none).", "",
         "| Group | Layer | Unit | Pair | x1.1 | x1.25 | x1.5 | x2.0 | Range (trained) | Range (untrained twin) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(summ, key=lambda r: (-r["trained_range"], r["group"], r["layer"])):
        w = r["trained_worst"]
        L.append(f"| {r['group']} | {r['layer']} | {r['unit']} | {r['pair']} | " +
                 " | ".join(f"{w[m]:.3f}" for m in UP) + f" | x{r['trained_range']:.2f} | x{r['untrained_range']:.2f} |")
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:24]))


if __name__ == "__main__":
    main()
