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

from rndvi.bands import edit
from rndvi.battery import score, site_bootstrap
from rndvi.config import DATA_ROOT, RUNS_DIR, THRESHOLDS
from rndvi.prithvi import load_prithvi, patch_spectra, token_activations, valid_patches
from rndvi.ratio_tests import fresh_tiles

LAYERS = [0, 3, 6, 9, 12, 15, 18, 21, 23]
EXTRA = [(0, 661), (0, 117)]
GRID = 14


def units_from_run(run):
    s = np.load(run / "units_trained.npz")
    out = []
    for l in LAYERS:
        for u in np.flatnonzero(s[f"L{l}_neurons_strict"]):
            out.append({"layer": l, "unit": int(u), "pilot_residual": float(s[f"L{l}_neurons_residual"][u]),
                        "pilot_best": str(s[f"L{l}_neurons_best"][u]), "group": "strict"})
    have = {(o["layer"], o["unit"]) for o in out}
    for l, u in EXTRA:
        if (l, u) not in have:
            out.append({"layer": l, "unit": u, "pilot_residual": float(s[f"L{l}_neurons_residual"][u]),
                        "pilot_best": str(s[f"L{l}_neurons_best"][u]), "group": "missed cutoff"})
    return out


def finite_scale(model, x, dates, locs, mask, layers, scales):
    out = {}
    for l in layers:
        a0 = token_activations(model, x, [l], dates, locs, 16)[l]
        a0 = a0.reshape(-1, a0.shape[-1])[mask]
        sd = a0.std(0) + 1e-9
        for c in scales:
            a1 = token_activations(model, edit(x, np.full(6, c)), [l], dates, locs, 16)[l]
            a1 = a1.reshape(-1, a1.shape[-1])[mask]
            out[(l, c)] = np.median(np.abs(a1 - a0), axis=0) / sd
            del a1
        del a0
    return out


def reference_rows(spec, scales):
    feats = {"NBR2 (exact ratio)": lambda s: (s[:, 4] - s[:, 5]) / (s[:, 4] + s[:, 5]),
             "NIR band (not a ratio)": lambda s: s[:, 3],
             "brightness (not a ratio)": lambda s: s.mean(1)}
    out = {}
    for name, fn in feats.items():
        v0 = fn(spec)
        sd = v0.std() + 1e-9
        out[name] = {c: float(np.median(np.abs(fn(spec * c) - v0)) / sd) for c in scales}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="300m-tl")
    ap.add_argument("--run", type=Path, default=ROOT / "runs" / "step13_pilot_300m-tl_1428")
    ap.add_argument("--per-site", type=int, default=2)
    ap.add_argument("--max-tiles", type=int, default=100)
    ap.add_argument("--scales", type=float, nargs="+", default=[0.5, 0.7, 0.85, 1.2, 1.5, 2.0])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = RUNS_DIR / f"fresh_sites_{args.variant}"
    out.mkdir(parents=True, exist_ok=True)

    rows, n_sites_avail = fresh_tiles(args.per_site, args.max_tiles, args.seed)
    x = np.stack([rasterio.open(DATA_ROOT / "hls" / r["set"] / r["file"]).read().astype(float) for r in rows])
    dates = np.array([[int(r["year"]), int(r["doy"])] for r in rows], float)
    locs = np.array([[float(r["lon"]), float(r["lat"])] for r in rows])
    mask = valid_patches(x)
    spec = patch_spectra(x)[mask]
    groups = np.repeat(np.array([r["site"] for r in rows]), GRID * GRID)[mask]
    years = sorted({r["year"] for r in rows})
    print(f"{len(rows)} fresh tiles from {len(set(groups))} sites ({n_sites_avail} available), years {years}, "
          f"{int(mask.sum()):,} valid patches", flush=True)

    units = units_from_run(args.run)
    layers = sorted({u["layer"] for u in units})
    addr = [(u["layer"], u["unit"]) for u in units]
    print(f"{len(units)} units ({sum(u['group'] == 'strict' for u in units)} strict from the pilot census)", flush=True)

    res = {}
    fs = {}
    for name, seed in [("trained", None), ("random0", 0)]:
        model = load_prithvi(args.variant, num_frames=1, random_init_seed=seed)

        def f(tiles, model=model):
            acts = token_activations(model, tiles, layers, dates, locs, batch_size=16)
            cols = [acts[l].reshape(-1, acts[l].shape[-1])[:, u] for l, u in addr]
            return np.stack(cols, axis=1)[mask]

        print(f"scoring {name} ...", flush=True)
        scored = score(f, x, THRESHOLDS, spectra=spec, n_boot=100)
        ci = site_bootstrap(f, x, groups, n_boot=200)
        res[name] = (scored, ci)
        print(f"sweeping scale {name} ...", flush=True)
        fs[name] = finite_scale(model, x, dates, locs, mask, layers, args.scales)
        del model
        torch.cuda.empty_cache()

    refs = reference_rows(spec, args.scales)

    tr, ci_t = res["trained"]
    rd, _ = res["random0"]
    table = []
    for i, u in enumerate(units):
        t, c = tr[i], ci_t[i]
        passed = t["verdict"].startswith("ratio-type")
        table.append({**u, "fresh_residual": t["ratio_residual"], "ci_lo": c["site_ci_lo"], "ci_hi": c["site_ci_hi"],
                      "worst_site": c["worst_site"], "direction": t["direction"], "margin": t["margin"],
                      "magnitude": t["magnitude"], "verdict": t["verdict"], "passes_fresh": passed,
                      "residual_below_cutoff": t["ratio_residual"] < THRESHOLDS["ratio_residual"],
                      "untrained_residual": rd[i]["ratio_residual"]})
    with open(out / "units.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)

    fs_rows = []
    for i, u in enumerate(units):
        for c in args.scales:
            pop = fs["trained"][(u["layer"], c)]
            v = float(pop[u["unit"]])
            fs_rows.append({"layer": u["layer"], "unit": u["unit"], "group": u["group"], "scale": c,
                            "trained_change": v, "percentile_in_layer": float((pop < v).mean() * 100),
                            "layer_median_change": float(np.median(pop)),
                            "untrained_change": float(fs["random0"][(u["layer"], c)][u["unit"]])})
    with open(out / "finite_scale.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fs_rows[0]))
        w.writeheader()
        w.writerows(fs_rows)

    strict = [t for t in table if t["group"] == "strict"]
    n_pass = sum(t["passes_fresh"] for t in strict)
    n_res = sum(t["residual_below_cutoff"] for t in strict)
    drift = np.median([t["fresh_residual"] - t["pilot_residual"] for t in strict])
    untr = sum(t["untrained_residual"] < THRESHOLDS["ratio_residual"] for t in strict)
    ci_in = sum(t["ci_hi"] < THRESHOLDS["ratio_residual"] for t in strict)
    L = [f"# Replication on fresh sites and finite-scale test, {args.variant}", "",
         f"{len(rows)} tiles from {len(set(groups))} sites that no development set contains (years {', '.join(years)}), "
         f"{int(mask.sum()):,} valid patches. The units were selected on the 25 pilot sites.", "",
         "## 1. Do the strict neurons replicate on sites they were not selected on?", "",
         f"- Strict units tested: **{len(strict)}**",
         f"- Still pass the full battery on fresh sites: **{n_pass} / {len(strict)}**",
         f"- Residual still under the 0.05 cutoff: **{n_res} / {len(strict)}**",
         f"- Whole site-bootstrap interval under the cutoff: **{ci_in} / {len(strict)}**",
         f"- Median change in residual, fresh minus pilot: **{drift:+.4f}**",
         f"- Same-address units in the untrained copy that pass the residual cutoff: **{untr} / {len(strict)}**", "",
         "| Layer | Unit | Pilot residual | Fresh residual | Site CI 95% | Worst site | Verdict on fresh sites | Untrained twin |",
         "|---|---|---|---|---|---|---|---|"]
    for t in table:
        tag = "" if t["group"] == "strict" else " (missed cutoff on pilot)"
        L.append(f"| {t['layer']} | {t['unit']}{tag} | {t['pilot_residual']:.3f} | {t['fresh_residual']:.3f} | "
                 f"[{t['ci_lo']:.3f}, {t['ci_hi']:.3f}] | {t['worst_site']:.3f} | {t['verdict']} | "
                 f"{t['untrained_residual']:.3f} |")
    L += ["", "## 2. Finite-scale invariance", "",
          "Every band multiplied by c. Entries: median |f(cx) - f(x)| divided by the unit's own spread. "
          "0 = unchanged. The percentile is the unit's rank among all 1,024 units of its layer "
          "(0 = most invariant of the layer), which accounts for picking these out of ~1,000.", "",
          "Exact closed-form references, same statistic:", "",
          "| Feature | " + " | ".join(f"c={c}" for c in args.scales) + " |",
          "|---|" + "---|" * len(args.scales)]
    for name, v in refs.items():
        L.append(f"| {name} | " + " | ".join(f"{v[c]:.3f}" for c in args.scales) + " |")
    L += ["", "Strict units (median over the units) and their within-layer rank:", "",
          "| c | Trained: median change | Trained: median percentile in layer | Untrained twin: median change | "
          "Layer median change |", "|---|---|---|---|---|"]
    for c in args.scales:
        rs = [r for r in fs_rows if r["scale"] == c and r["group"] == "strict"]
        L.append(f"| {c} | {np.median([r['trained_change'] for r in rs]):.3f} | "
                 f"{np.median([r['percentile_in_layer'] for r in rs]):.1f} | "
                 f"{np.median([r['untrained_change'] for r in rs]):.3f} | "
                 f"{np.median([r['layer_median_change'] for r in rs]):.3f} |")
    L += ["", "Per unit at the extremes of the range:", "",
          "| Layer | Unit | change at c=0.5 | rank | change at c=2.0 | rank | Untrained twin at c=2.0 |",
          "|---|---|---|---|---|---|---|"]
    lo, hi = min(args.scales), max(args.scales)
    for u in units:
        a = next(r for r in fs_rows if r["layer"] == u["layer"] and r["unit"] == u["unit"] and r["scale"] == lo)
        b = next(r for r in fs_rows if r["layer"] == u["layer"] and r["unit"] == u["unit"] and r["scale"] == hi)
        L.append(f"| {u['layer']} | {u['unit']} | {a['trained_change']:.3f} | {a['percentile_in_layer']:.0f} | "
                 f"{b['trained_change']:.3f} | {b['percentile_in_layer']:.0f} | {b['untrained_change']:.3f} |")
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:14]))


if __name__ == "__main__":
    main()
