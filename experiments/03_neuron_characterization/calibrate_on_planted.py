import csv
import sys
from pathlib import Path

import numpy as np
import rasterio
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")

from rndvi import synthetic as sv
from rndvi.ratio_tests import LIM, SCALES, UP, curves, pair_idx
from rndvi.ratio_tests import fresh_tiles
from rndvi.ratio_tests import acts
from rndvi.config import DATA_ROOT, RUNS_DIR
from rndvi.prithvi import valid_patches

PAIR_OF = {"NDVI": "red-nir", "NDWI": "green-nir", "NBR": "nir-swir2", "NGRDI": "green-red", "brightness": "green-red"}


def main():
    out = RUNS_DIR / "calibration_planted_300m"
    out.mkdir(parents=True, exist_ok=True)
    sv.configure("300m", 24)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(sv.ckpt_path("A"), weights_only=False)
    model = sv.SyntheticModel(len(sv.TARGETS["A"]), 0).to(device)
    model.load_state_dict(ck["state"])
    model.eval()
    names = list(sv.TARGETS["A"])
    print(f"planted model A, 300M architecture; heads {names}; recorded R2 {ck.get('r2')}", flush=True)

    rows, _ = fresh_tiles(2, 100, 0)
    x = np.stack([rasterio.open(DATA_ROOT / "hls" / r["set"] / r["file"]).read().astype(float) for r in rows])
    dates = np.zeros((len(rows), 2))
    locs = np.zeros((len(rows), 2))
    mask_chunks = [valid_patches(x[s:s + 20]) for s in range(0, len(x), 20)]
    cols = [{"group": "planted head", "layer": 24, "unit": j, "pair": PAIR_OF[n], "name": n} for j, n in enumerate(names)]
    layers = [24]

    base = acts(model, x, np.ones(6), dates, locs, mask_chunks, cols, layers)
    valid = np.concatenate(mask_chunks)
    r2 = {}
    mu, sd = np.asarray(ck["mu"]), np.asarray(ck["sd"])
    for j, n in enumerate(names):
        y = (sv.TARGETS["A"][n][0](x).reshape(-1)[valid] - mu[j]) / sd[j]
        r2[n] = float(1 - np.sum((y - base[:, j]) ** 2) / np.sum((y - y.mean()) ** 2))
    print("held-out R2 of the heads on fresh sites:", {k: round(v, 3) for k, v in r2.items()}, flush=True)

    res = curves(model, x, dates, locs, mask_chunks, cols, layers)
    long_rows, table = [], []
    for j, c in enumerate(cols):
        pr = pair_idx(c["pair"])
        worst = {}
        for s in SCALES:
            p, o, r = (v[j] for v in res[(pr, s)])
            long_rows.append({"head": c["name"], "pair": c["pair"], "scale": round(s, 4), "P": float(p), "O": float(o),
                              "R": float(r)})
            m = max(s, 1 / s)
            worst[m] = max(worst.get(m, 0.0), float(p), float(o), float(r))
        rng = 1.0
        for m in sorted(worst):
            if worst[m] <= LIM:
                rng = m
            else:
                break
        table.append((c["name"], c["pair"], r2[c["name"]], worst, rng))
    with open(out / "curves.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(long_rows[0]))
        w.writeheader()
        w.writerows(long_rows)

    L = ["# Finite-scale test on a network trained to be a ratio (planted model A, 300M architecture)", "",
         f"{len(rows)} fresh tiles from 75 sites. Trained with global scaling x0.6 to x1.4; x1.5 and x2.0 are outside "
         "that range. Worst of P, O, R at each rescaling m (tested at m and 1/m); line = " + f"{LIM}.", "",
         "| Head | Pair tested | Held-out R2 | x1.1 | x1.25 | x1.5 | x2.0 | Invariance range |", "|---|---|---|---|---|---|---|---|"]
    for n, p, r, w_, rng in table:
        L.append(f"| {n} | {p} | {r:.3f} | " + " | ".join(f"{w_[m]:.3f}" for m in UP) + f" | x{rng:.2f} |")
    L += ["", "Per-scale detail (P, O, R) is in curves.csv. The brightness head is the negative control."]
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
