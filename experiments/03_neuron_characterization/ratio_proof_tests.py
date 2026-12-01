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
from rndvi.bands import BANDS
from rndvi.config import DATA_ROOT, RUNS_DIR
from rndvi.prithvi import load_prithvi, patch_spectra, valid_patches
from rndvi.ratio_tests import acts, change, select_columns

PAIRS = [(a, b) for a in range(6) for b in range(a + 1, 6)]
SCALES = (2.0, 0.5)
LIM = 0.10
RESP_MIN = 0.25


def measure(model, x, dates, locs, mask_chunks, cols, layers):
    base = acts(model, x, np.ones(6), dates, locs, mask_chunks, cols, layers)
    sd = base.std(0) + 1e-9
    single = {}
    for k in range(6):
        for c in SCALES:
            g = np.ones(6)
            g[k] = c
            single[(k, c)] = acts(model, x, g, dates, locs, mask_chunks, cols, layers)
    P, O = {}, {}
    for q, (a, b) in enumerate(PAIRS):
        for c in SCALES:
            g = np.ones(6)
            g[[a, b]] = c
            P[(q, c)] = change(acts(model, x, g, dates, locs, mask_chunks, cols, layers), base, sd)
            g = np.full(6, c)
            g[[a, b]] = 1.0
            O[(q, c)] = change(acts(model, x, g, dates, locs, mask_chunks, cols, layers), base, sd)
        print(f"    pair {BANDS[a]}-{BANDS[b]} done", flush=True)
    out = {}
    for q, (a, b) in enumerate(PAIRS):
        p = np.max([P[(q, c)] for c in SCALES], axis=0)
        o = np.max([O[(q, c)] for c in SCALES], axis=0)
        s1, s2 = SCALES[0], SCALES[1]
        r = np.maximum(change(single[(a, s1)], single[(b, s2)], sd), change(single[(a, s2)], single[(b, s1)], sd))
        resp = np.max([change(single[(k, c)], base, sd) for k in (a, b) for c in SCALES], axis=0)
        out[q] = {"P": p, "O": o, "R": r, "Resp": resp, "Z": np.maximum(np.maximum(p, o), r)}
    return out


def references(spec, a, b):
    feats = {"exact ND(a,b)": lambda s: (s[:, a] - s[:, b]) / (s[:, a] + s[:, b]),
             "plain difference a-b": lambda s: s[:, a] - s[:, b], "band a alone": lambda s: s[:, a],
             "brightness": lambda s: s.mean(1)}
    rows = {}
    for name, fn in feats.items():
        v0 = fn(spec)
        sd = v0.std() + 1e-9

        def ch(g):
            return float(np.median(np.abs(fn(spec * g) - v0)) / sd)

        def gains(pair_c=None, oth_c=None, one=None):
            g = np.ones(6)
            if pair_c is not None:
                g[[a, b]] = pair_c
            if oth_c is not None:
                g = np.full(6, oth_c)
                g[[a, b]] = 1.0
            if one is not None:
                g[one[0]] = one[1]
            return g

        P = max(ch(gains(pair_c=c)) for c in SCALES)
        O = max(ch(gains(oth_c=c)) for c in SCALES)
        s1, s2 = SCALES[0], SCALES[1]
        R = max(float(np.median(np.abs(fn(spec * gains(one=(a, s1))) - fn(spec * gains(one=(b, s2))))) / sd),
                float(np.median(np.abs(fn(spec * gains(one=(a, s2))) - fn(spec * gains(one=(b, s1))))) / sd))
        resp = max(ch(gains(one=(k, c))) for k in (a, b) for c in SCALES)
        rows[name] = (P, O, R, resp)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="300m-tl")
    ap.add_argument("--census", type=Path, default=ROOT / "runs" / "census_300m-tl_all_layers")
    ap.add_argument("--max-tiles", type=int, default=100)
    ap.add_argument("--per-site", type=int, default=2)
    ap.add_argument("--pop-per-layer", type=int, default=20)
    ap.add_argument("--scales", type=float, nargs=2, default=[2.0, 0.5],
                    help="the pre-specified primary test is 2.0 0.5; 1.25 0.8 was added after seeing it")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    global SCALES
    SCALES = tuple(args.scales)
    out = RUNS_DIR / f"ratio_proof_{args.variant}{args.tag}"
    out.mkdir(parents=True, exist_ok=True)

    rows, _ = fresh_tiles(args.per_site, args.max_tiles, 0)
    x = np.stack([rasterio.open(DATA_ROOT / "hls" / r["set"] / r["file"]).read().astype(float) for r in rows])
    dates = np.array([[int(r["year"]), int(r["doy"])] for r in rows], float)
    locs = np.array([[float(r["lon"]), float(r["lat"])] for r in rows])
    mask_chunks = [valid_patches(x[s:s + 20]) for s in range(0, len(x), 20)]
    spec = patch_spectra(x)[np.concatenate(mask_chunks)]
    cols = select_columns(args.census, args.pop_per_layer, 0)
    layers = sorted({c["layer"] for c in cols})
    print(f"{len(rows)} fresh tiles from {len({r['site'] for r in rows})} sites, {int(sum(m.sum() for m in mask_chunks)):,} "
          f"valid patches; {len(cols)} units ({sum(c['group'] == 'strict' for c in cols)} strict, "
          f"{sum(c['group'].startswith('loose') for c in cols)} loose, "
          f"{sum(c['group'] == 'population' for c in cols)} population sample)", flush=True)

    res = {}
    for name, seed in [("trained", None), ("untrained", 0)]:
        print(f"measuring {name} ...", flush=True)
        model = load_prithvi(args.variant, num_frames=1, random_init_seed=seed)
        res[name] = measure(model, x, dates, locs, mask_chunks, cols, layers)
        del model
        torch.cuda.empty_cache()

    table = []
    for j, c in enumerate(cols):
        row = {"group": c["group"], "layer": c["layer"], "unit": c["unit"]}
        for name in ("trained", "untrained"):
            Z = np.array([res[name][q]["Z"][j] for q in range(len(PAIRS))])
            Rs = np.array([res[name][q]["Resp"][j] for q in range(len(PAIRS))])
            ok = (Z <= LIM) & (Rs >= RESP_MIN)
            best = int(np.argmin(np.where(Rs >= RESP_MIN, Z, 9.0)))
            row[f"{name}_best_pair"] = f"{BANDS[PAIRS[best][0]]}-{BANDS[PAIRS[best][1]]}"
            row[f"{name}_best_Z"] = float(np.where(Rs >= RESP_MIN, Z, 9.0)[best])
            row[f"{name}_any_pair_passes"] = bool(ok.any())
            if c["pair"] is not None:
                q = PAIRS.index(c["pair"]) if c["pair"] in PAIRS else PAIRS.index(c["pair"][::-1])
                d = res[name][q]
                row["pair"] = f"{BANDS[PAIRS[q][0]]}-{BANDS[PAIRS[q][1]]}"
                for k in ("P", "O", "R", "Resp", "Z"):
                    row[f"{name}_{k}"] = float(d[k][j])
                row[f"{name}_passes"] = bool(d["Z"][j] <= LIM and d["Resp"][j] >= RESP_MIN)
                row[f"{name}_assigned_is_best"] = (best == q)
        table.append(row)
    fields = sorted({k for r in table for k in r})
    with open(out / "units.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(table)

    L = [f"# Ratio proof tests, {args.variant}", "",
         f"Fresh sites: {len(rows)} tiles from {len({r['site'] for r in rows})} sites. Pass rule fixed in advance: "
         f"P, O, R each <= {LIM} and Resp >= {RESP_MIN} (all as a fraction of the unit's own spread).", ""]
    groups = ["strict"] + sorted({r["group"] for r in table if r["group"].startswith("loose")})
    L += ["| Group | Entries | Distinct channels | Pass (trained) | Pass (untrained twin) | Assigned pair is best of 15 |",
          "|---|---|---|---|---|---|"]
    for g in groups:
        rs = [r for r in table if r["group"] == g]
        ch = len({r["unit"] for r in rs})
        pt = [r for r in rs if r.get("trained_passes")]
        L.append(f"| {g} | {len(rs)} | {ch} | {len(pt)} ({len({r['unit'] for r in pt})} channels) | "
                 f"{sum(bool(r.get('untrained_passes')) for r in rs)} | "
                 f"{sum(bool(r.get('trained_assigned_is_best')) for r in rs)} |")
    pop = [r for r in table if r["group"] == "population"]
    L += ["", f"Random ordinary units (false-positive rate): {sum(r['trained_any_pair_passes'] for r in pop)} of "
          f"{len(pop)} trained pass for SOME pair; {sum(r['untrained_any_pair_passes'] for r in pop)} of {len(pop)} "
          "untrained.", ""]
    L += ["Exact references for the Green-Red pair (P, O, R, Resp):", ""]
    for nm, v in references(spec, 1, 2).items():
        L.append(f"- {nm}: P {v[0]:.3f}, O {v[1]:.3f}, R {v[2]:.3f}, Resp {v[3]:.3f}")
    L += ["", "Every tested unit (trained):", "",
          "| Group | Layer | Unit | Pair | P | O | R | Resp | Pass | Best pair of 15 | Untrained twin Z |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in table:
        if r["group"] == "population":
            continue
        L.append(f"| {r['group']} | {r['layer']} | {r['unit']} | {r['pair']} | {r['trained_P']:.3f} | "
                 f"{r['trained_O']:.3f} | {r['trained_R']:.3f} | {r['trained_Resp']:.3f} | "
                 f"{'PASS' if r['trained_passes'] else 'fail'} | {r['trained_best_pair']} | {r['untrained_Z']:.3f} |")
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:22]))


if __name__ == "__main__":
    main()
