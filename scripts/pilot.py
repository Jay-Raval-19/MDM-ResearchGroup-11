import argparse
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")

from rndvi.config import DATA_ROOT, RUNS_DIR
from rndvi.prithvi import load_prithvi, patch_spectra, valid_patches
import rndvi.census as census
from rndvi.census import N_PCS, collect, load_tiles, report, rows_from_saved, sample_tokens, score_units, table_row


def run(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    tiles, dates, locs = load_tiles(DATA_ROOT / "hls" / "pilot", args.max_tiles)
    rng = np.random.default_rng(0)
    valid = valid_patches(tiles).reshape(len(tiles), -1)
    token_idx = sample_tokens(valid, args.tokens_per_tile, rng)
    spectra_all = patch_spectra(tiles.astype(np.float64)).reshape(len(tiles), -1, 6)
    spectra = np.concatenate([spectra_all[i, t] for i, t in enumerate(token_idx)])
    meta = {"variant": args.variant, "tiles": len(tiles), "tokens": len(spectra), "layers": args.layers}
    (out / "meta.json").write_text(json.dumps(meta))
    print(f"{args.variant}: {len(tiles)} tiles, {len(spectra)} sampled valid tokens, layers {args.layers}", flush=True)

    models = [("trained", None)] + [(f"random{i}", i) for i in range(args.n_random)]
    table = []
    for name, seed in models:
        done_path = out / f"units_{name}.npz"
        if done_path.exists():
            table += rows_from_saved(name, done_path, args.layers)
            print(f"  {name}: already done, loaded saved results", flush=True)
            continue
        t0 = time.time()
        model = load_prithvi(args.variant, num_frames=1, random_init_seed=seed)
        base, elas = collect(model, tiles, dates, locs, token_idx, args.layers, args.batch)
        del model
        torch.cuda.empty_cache()
        saved = {}
        for l in args.layers:
            centered = base[l] - base[l].mean(0)
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            P = vt[:N_PCS].T.astype(np.float32)
            for basis, e, vals in [("neurons", elas[l], base[l]),
                                   ("pcs", np.einsum("sub,up->spb", elas[l], P), centered @ P)]:
                sc = score_units(e, vals, spectra)
                table.append(table_row(name, l, basis, sc))
                for k, v in sc.items():
                    saved[f"L{l}_{basis}_{k}"] = v
        tmp = out / f"units_{name}.tmp.npz"
        np.savez_compressed(tmp, **saved)
        tmp.replace(done_path)
        del base, elas
        print(f"  {name}: done in {time.time() - t0:.0f} s", flush=True)

    with open(out / "counts.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    report(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="tiny-tl")
    ap.add_argument("--layers", type=int, nargs="+", default=list(range(12)))
    ap.add_argument("--max-tiles", type=int, default=None)
    ap.add_argument("--tokens-per-tile", type=int, default=10)
    ap.add_argument("--n-random", type=int, default=3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--eps", type=float, default=None,
                    help="v3 F1: perturbation size for the census (default 0.05); the output folder "
                         "gets an _eps<value> suffix so a sweep does not overwrite the primary run")
    args = ap.parse_args()
    if args.eps:
        census.EPS = args.eps
    args.out = args.out or RUNS_DIR / ("step13_pilot" if args.variant == "tiny-tl" else f"step13_pilot_{args.variant}")
    if args.eps:
        args.out = args.out.with_name(args.out.name + f"_eps{args.eps}")
    report(args.out) if args.report_only else run(args)


if __name__ == "__main__":
    main()
