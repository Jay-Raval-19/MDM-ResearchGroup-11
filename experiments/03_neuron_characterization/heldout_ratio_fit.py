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

from rndvi.ratio_tests import fresh_tiles
from rndvi.census import LazyTiles
from rndvi.ratio_tests import select_columns
from rndvi.bands import BANDS
from rndvi.config import DATA_ROOT, RUNS_DIR
from rndvi.prithvi import load_prithvi
from rndvi.ratio_tests import binned_fit, extract, nd, r2

T = 196


def site_ci(y, p, groups, n_boot=200, seed=0):
    rng = np.random.default_rng(seed)
    u = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in u}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(u, len(u), replace=True)
        rows = np.concatenate([idx[g] for g in pick])
        vals.append(r2(y[rows], p[rows]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def evaluate(A_tr, S_tr, A_te, S_te, groups, cols, with_bands):
    ltr, lte = np.log(np.maximum(S_tr, 1.0)), np.log(np.maximum(S_te, 1.0))
    rng = np.random.default_rng(0)
    sub = rng.choice(len(S_tr), min(20000, len(S_tr)), replace=False)
    out = []
    for j, c in enumerate(cols):
        a, b = c["pair"]
        x_tr, x_te = nd(S_tr, a, b), nd(S_te, a, b)
        y_tr, y_te = A_tr[:, j].astype(np.float64), A_te[:, j].astype(np.float64)
        pg = binned_fit(x_tr, y_tr, x_te)
        slope, icpt = np.polyfit(x_tr, y_tr, 1)
        row = {"r2_ratio": r2(y_te, pg), "r2_linear": r2(y_te, slope * x_te + icpt)}
        row["r2_ratio_lo"], row["r2_ratio_hi"] = site_ci(y_te, pg, groups)
        if with_bands:
            m = HistGradientBoostingRegressor(max_iter=60, learning_rate=0.15, random_state=0)
            m.fit(ltr[sub], y_tr[sub])
            row["r2_bands"] = r2(y_te, m.predict(lte))
            row["ratio_share"] = row["r2_ratio"] / row["r2_bands"] if row["r2_bands"] > 0.02 else float("nan")
        out.append(row)
    return out


def load_csv(path, keys):
    d = {}
    if Path(path).exists():
        for r in csv.DictReader(open(path)):
            if r.get("pair"):
                d[(int(r["layer"]), int(r["unit"]))] = r
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="300m-tl")
    ap.add_argument("--census", type=Path, default=ROOT / "runs" / "census_300m-tl_all_layers")
    ap.add_argument("--max-tiles", type=int, default=100)
    args = ap.parse_args()
    out = RUNS_DIR / f"ratio_master_{args.variant}"
    out.mkdir(parents=True, exist_ok=True)

    cols = select_columns(args.census, 0, 0)
    layers = sorted({c["layer"] for c in cols})
    print(f"{len(cols)} candidate entries over {len(layers)} layers", flush=True)

    folder = DATA_ROOT / "hls" / "pilot"
    prow = list(__import__("csv").DictReader(open(folder / "manifest.csv")))
    ptiles = LazyTiles(folder / r["file"] for r in prow)
    frows, _ = fresh_tiles(2, args.max_tiles, 0)
    ftiles = LazyTiles(DATA_ROOT / "hls" / r["set"] / r["file"] for r in frows)
    sites = np.concatenate([np.repeat(r["site"], T) for r in frows])

    fits = {}
    for name, seed in [("trained", None), ("untrained", 0)]:
        model = load_prithvi(args.variant, num_frames=1, random_init_seed=seed)
        print(f"{name}: pilot patches", flush=True)
        A_tr, S_tr, _ = extract(model, ptiles, prow, cols, layers)
        print(f"{name}: fresh-site patches", flush=True)
        A_te, S_te, vte = extract(model, ftiles, frows, cols, layers)
        del model
        torch.cuda.empty_cache()
        fits[name] = evaluate(A_tr, S_tr, A_te, S_te, sites[vte], cols, with_bands=(name == "trained"))
        print(f"{name}: fits done ({len(A_tr):,} train patches, {len(A_te):,} fresh patches)", flush=True)

    s = np.load(args.census / "units_trained.npz")
    harsh = load_csv(ROOT / "runs" / "ratio_proof_300m-tl" / "units.csv", None)
    mild = load_csv(ROOT / "runs" / "ratio_proof_300m-tl_mild" / "units.csv", None)
    rows = []
    for j, c in enumerate(cols):
        l, u = c["layer"], c["unit"]
        h, m = harsh.get((l, u), {}), mild.get((l, u), {})
        row = {"group": c["group"], "layer": l, "unit": u, "pair": f"{BANDS[c['pair'][0]]}-{BANDS[c['pair'][1]]}",
               "census_residual": float(s[f"L{l}_neurons_residual"][u]),
               "census_direction": float(s[f"L{l}_neurons_direction"][u]),
               "census_margin": float(s[f"L{l}_neurons_margin"][u]),
               "census_magnitude": float(s[f"L{l}_neurons_magnitude"][u])}
        for tag, d in (("harsh", h), ("mild", m)):
            for k in ("P", "O", "R", "Resp", "Z"):
                row[f"{tag}_{k}"] = float(d[f"trained_{k}"]) if d else float("nan")
            row[f"{tag}_untrained_Z"] = float(d["untrained_Z"]) if d else float("nan")
        for k, v in fits["trained"][j].items():
            row[k] = v
        row["untrained_r2_ratio"] = fits["untrained"][j]["r2_ratio"]
        row["full_pass"] = bool(row["census_residual"] < 0.05 and row["census_direction"] >= 0.9
                                and row["harsh_P"] <= 0.10 and row["harsh_O"] <= 0.10 and row["harsh_R"] <= 0.10
                                and row["harsh_Resp"] >= 0.25 and row["r2_ratio"] >= 0.5
                                and not (row["harsh_untrained_Z"] <= 0.10))
        rows.append(row)
    with open(out / "units.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    f = lambda k: np.array([r[k] for r in rows], float)
    L = [f"# Master table of ratio-neuron candidates, {args.variant}", "",
         f"{len(rows)} entries (61 strict, plus loose Green-Red, Blue-Green, Red-SWIR1 and Blue-Red), "
         f"{len({r['unit'] for r in rows})} distinct channels. Held-out = fitted on 25 pilot sites, scored on 75 fresh sites.", "",
         "How many entries meet each criterion (pre-specified):", "",
         f"- census residual < 0.05 and direction >= 0.9: {int(((f('census_residual') < 0.05) & (f('census_direction') >= 0.9)).sum())}",
         f"- harsh finite-scale P, O, R <= 0.10 and response >= 0.25: "
         f"{int(((f('harsh_P') <= 0.1) & (f('harsh_O') <= 0.1) & (f('harsh_R') <= 0.1) & (f('harsh_Resp') >= 0.25)).sum())}",
         f"- held-out R2 of the ratio >= 0.5: {int((f('r2_ratio') >= 0.5).sum())}",
         f"- ALL of the above plus the untrained twin failing: **{int(sum(r['full_pass'] for r in rows))}**", "",
         f"Held-out R2 of the assigned ratio: median {np.median(f('r2_ratio')):.3f}, max {np.max(f('r2_ratio')):.3f}; "
         f"straight line only: median {np.median(f('r2_linear')):.3f}; all six bands (boosted trees): "
         f"median {np.median(f('r2_bands')):.3f}, max {np.max(f('r2_bands')):.3f}; untrained twin, ratio: "
         f"median {np.median(f('untrained_r2_ratio')):.3f}.", "",
         "| Group | Layer | Unit | Pair | Residual | Direction | Harsh P | O | R | Mild Z | R2 ratio [95% site CI] | R2 six bands | Untrained R2 ratio |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: -r["r2_ratio"])[:60]:
        L.append(f"| {r['group']} | {r['layer']} | {r['unit']} | {r['pair']} | {r['census_residual']:.3f} | "
                 f"{r['census_direction']:.2f} | {r['harsh_P']:.2f} | {r['harsh_O']:.2f} | {r['harsh_R']:.2f} | "
                 f"{r['mild_Z']:.3f} | {r['r2_ratio']:.3f} [{r['r2_ratio_lo']:.2f}, {r['r2_ratio_hi']:.2f}] | "
                 f"{r['r2_bands']:.3f} | {r['untrained_r2_ratio']:.3f} |")
    L += ["", "(top 60 by held-out R2 of the ratio; every entry is in units.csv)"]
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:20]))


if __name__ == "__main__":
    main()
