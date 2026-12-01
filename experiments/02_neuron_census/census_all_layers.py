import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")

import rndvi.census as census
from rndvi.census import EPS, N_PCS, LazyTiles, report, rows_from_saved, sample_tokens, score_units, table_row
from rndvi.bands import BANDS, edit
from rndvi.config import DATA_ROOT, RUNS_DIR
from rndvi.prithvi import load_prithvi, patch_spectra, token_activations, valid_patches

PILOT_LAYERS = [0, 3, 6, 9, 12, 15, 18, 21, 23]
T = 196


def sweep(model, tiles, dates, locs, token_idx, layers, batch, spill):
    n_tok = int(sum(len(t) for t in token_idx))
    base_mm, elas_mm = {}, {}
    off = 0
    for s in range(0, len(tiles), batch):
        sl = slice(s, s + batch)
        x = np.asarray(tiles[sl], dtype=np.float64)
        d, loc = dates[sl], locs[sl]
        sel = [(i, t) for i, toks in enumerate(token_idx[sl]) for t in toks]
        ti, tt = np.array([a for a, _ in sel]), np.array([b for _, b in sel])
        a0 = token_activations(model, x, layers, d, loc, batch)
        if not base_mm:
            D = a0[layers[0]].shape[-1]
            for l in layers:
                base_mm[l] = np.lib.format.open_memmap(spill / f"base_L{l}.npy", mode="w+", dtype=np.float32,
                                                       shape=(n_tok, D))
                elas_mm[l] = np.lib.format.open_memmap(spill / f"elas_L{l}.npy", mode="w+", dtype=np.float32,
                                                       shape=(n_tok, D, 6))
        k = len(ti)
        for l in layers:
            base_mm[l][off:off + k] = a0[l][ti, tt]
        del a0
        cols = {l: [] for l in layers}
        for b in range(len(BANDS)):
            up, down = np.ones(6), np.ones(6)
            up[b], down[b] = np.exp(EPS), np.exp(-EPS)
            a_up = token_activations(model, edit(x, up), layers, d, loc, batch)
            a_dn = token_activations(model, edit(x, down), layers, d, loc, batch)
            for l in layers:
                cols[l].append((a_up[l][ti, tt] - a_dn[l][ti, tt]) / (2 * EPS))
            del a_up, a_dn
        for l in layers:
            elas_mm[l][off:off + k] = np.stack(cols[l], axis=-1).astype(np.float32)
        off += k
        del x, cols
        if (s // batch) % 25 == 0:
            print(f"    sweep {s}/{len(tiles)} tiles", flush=True)
    for l in layers:
        base_mm[l].flush()
        elas_mm[l].flush()
    return n_tok


def score_layers(layers, spill, spectra):
    saved, rows = {}, []
    for l in layers:
        base = np.load(spill / f"base_L{l}.npy")
        elas = np.load(spill / f"elas_L{l}.npy")
        centered = base - base.mean(0)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        P = vt[:N_PCS].T.astype(np.float32)
        for basis, e, vals in [("neurons", elas, base), ("pcs", np.einsum("sub,up->spb", elas, P), centered @ P)]:
            sc = score_units(e, vals, spectra)
            rows.append((l, basis, sc))
            for k, v in sc.items():
                saved[f"L{l}_{basis}_{k}"] = v
        print(f"    scored layer {l}", flush=True)
        del base, elas, centered
    return saved, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="300m-tl")
    ap.add_argument("--layers", type=int, nargs="+", default=None, help="default: every layer")
    ap.add_argument("--tokens-per-tile", type=int, default=6)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--n-random", type=int, default=3)
    ap.add_argument("--max-tiles", type=int, default=None, help="smoke tests only")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--eps", type=float, default=None)
    args = ap.parse_args()
    global EPS
    if args.eps:
        EPS = args.eps
        census.EPS = args.eps

    n_blocks = {"tiny-tl": 12, "100m-tl": 12, "300m-tl": 24, "300m": 24, "600m-tl": 32, "600m": 32}[args.variant]
    layers = args.layers or list(range(n_blocks))
    out = args.out or RUNS_DIR / f"census_{args.variant}_all_layers"
    if args.eps and not args.out:
        out = out.with_name(out.name + f"_eps{args.eps}")
    out.mkdir(parents=True, exist_ok=True)

    folder = DATA_ROOT / "hls" / "pilot"
    rows = list(csv.DictReader(open(folder / "manifest.csv")))[:args.max_tiles]
    tiles = LazyTiles(folder / r["file"] for r in rows)
    dates = np.array([[int(r["year"]), int(r["doy"])] for r in rows], float)
    locs = np.array([[float(r["lon"]), float(r["lat"])] for r in rows])
    n = len(rows)

    valid = np.empty((n, T), bool)
    spec = np.empty((n, T, 6), np.float32)
    for s in range(0, n, 16):
        x = np.asarray(tiles[s:s + 16], dtype=np.float64)
        valid[s:s + len(x)] = valid_patches(x).reshape(len(x), -1)
        spec[s:s + len(x)] = patch_spectra(x).reshape(len(x), -1, 6)
    token_idx = sample_tokens(valid, args.tokens_per_tile, np.random.default_rng(0))
    spectra = np.concatenate([spec[i, t] for i, t in enumerate(token_idx)]).astype(np.float64)
    del spec
    meta = {"variant": args.variant, "tiles": n, "tokens": len(spectra), "layers": layers}
    (out / "meta.json").write_text(json.dumps(meta))
    print(f"{args.variant}: {n} tiles, {len(spectra)} sampled valid tokens, layers {layers[0]}..{layers[-1]} "
          f"({len(layers)}), {len(layers) * 1024} units per model", flush=True)

    spill = out / "_spill"
    table = []
    for name, seed in [("trained", None)] + [(f"random{i}", i) for i in range(args.n_random)]:
        done = out / f"units_{name}.npz"
        if done.exists():
            table += rows_from_saved(name, done, layers)
            print(f"  {name}: already done", flush=True)
            continue
        t0 = time.time()
        spill.mkdir(exist_ok=True)
        model = load_prithvi(args.variant, num_frames=1, random_init_seed=seed)
        print(f"  {name}: sweep", flush=True)
        sweep(model, tiles, dates, locs, token_idx, layers, args.batch, spill)
        del model
        torch.cuda.empty_cache()
        saved, scored = score_layers(layers, spill, spectra)
        for l, basis, sc in scored:
            table.append(table_row(name, l, basis, sc))
        tmp = out / f"units_{name}.tmp.npz"
        np.savez_compressed(tmp, **saved)
        tmp.replace(done)
        shutil.rmtree(spill, ignore_errors=True)
        print(f"  {name}: done in {time.time() - t0:.0f} s", flush=True)

    with open(out / "counts.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)

    s = np.load(out / "units_trained.npz")
    with open(out / "new_strict.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["layer", "unit", "best", "residual", "direction", "margin", "magnitude", "scanned_by_pilot"])
        for l in layers:
            for u in np.flatnonzero(s[f"L{l}_neurons_strict"]):
                w.writerow([l, int(u), s[f"L{l}_neurons_best"][u], round(float(s[f"L{l}_neurons_residual"][u]), 4),
                            round(float(s[f"L{l}_neurons_direction"][u]), 4),
                            round(float(s[f"L{l}_neurons_margin"][u]), 4),
                            round(float(s[f"L{l}_neurons_magnitude"][u]), 4), l in PILOT_LAYERS])

    ref = ROOT / "runs" / f"step13_pilot_{args.variant}_1428" / "units_trained.npz"
    if ref.exists():
        r = np.load(ref)
        same = [l for l in PILOT_LAYERS if l in layers]
        diff = {l: int((r[f"L{l}_neurons_strict"] != s[f"L{l}_neurons_strict"]).sum()) for l in same}
        print(f"self-check vs {ref.name}: strict flags that differ per layer {diff}", flush=True)
        (out / "selfcheck.json").write_text(json.dumps({"differing_strict_flags": diff}))
    report(out)


if __name__ == "__main__":
    main()
