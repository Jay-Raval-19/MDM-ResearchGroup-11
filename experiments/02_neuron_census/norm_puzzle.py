import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")

from rndvi.census import collect, load_tiles, sample_tokens, score_units
from rndvi.bands import BANDS, PRITHVI_MEAN, PRITHVI_STD, normalize
from rndvi.config import DATA_ROOT, RUNS_DIR
from rndvi.prithvi import load_prithvi, patch_spectra, valid_patches

OUT = RUNS_DIR / "norm_puzzle"
N_TILES, TOKENS_PER_TILE, SEEDS, LAYERS = 250, 10, (0, 1), list(range(12))
MU, SD = PRITHVI_MEAN.reshape(1, 6, 1, 1), PRITHVI_STD.reshape(1, 6, 1, 1)
NORMS = {
    "prithvi: (x - mu_b) / sd_b": (normalize, PRITHVI_STD),
    "shared: (x - mean mu) / mean sd": (lambda x: (x - PRITHVI_MEAN.mean()) / PRITHVI_STD.mean(),
                                        np.full(6, PRITHVI_STD.mean())),
    "scale only: x / sd_b": (lambda x: x / SD, PRITHVI_STD),
    "center only: (x - mu_b) / mean sd": (lambda x: (x - MU) / PRITHVI_STD.mean(), np.full(6, PRITHVI_STD.mean())),
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tiles, dates, locs = load_tiles(DATA_ROOT / "hls" / "pilot", N_TILES)
    rng = np.random.default_rng(0)
    valid = valid_patches(tiles).reshape(len(tiles), -1)
    token_idx = sample_tokens(valid, TOKENS_PER_TILE, rng)
    spectra_all = patch_spectra(tiles.astype(np.float64)).reshape(len(tiles), -1, 6)
    spectra = np.concatenate([spectra_all[i, t] for i, t in enumerate(token_idx)])
    print(f"{len(tiles)} tiles, {len(spectra)} tokens", flush=True)

    sens_rows, counts = [], {}
    for name, (fn, scale) in NORMS.items():
        sens = np.median(spectra / scale, axis=0)
        sens_rows.append([name] + [f"{v:.2f}" for v in sens])
        c = Counter()
        for seed in SEEDS:
            model = load_prithvi("tiny-tl", num_frames=1, random_init_seed=seed)
            base, elas = collect(model, tiles, dates, locs, token_idx, LAYERS, 32, normalizer=fn)
            del model
            torch.cuda.empty_cache()
            for l in LAYERS:
                sc = score_units(elas[l], base[l], spectra)
                c.update(map(str, sc["best"][sc["loose"]]))
        counts[name] = c
        print(f"  {name}: {sum(c.values())} loose ratio-type neurons over {len(SEEDS)} seeds", flush=True)

    pairs = sorted({p for c in counts.values() for p in c}, key=lambda p: -sum(c[p] for c in counts.values()))[:8]
    with open(OUT / "pairs.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["normalization"] + [p[3:-1] for p in pairs] + ["total"])
        for name, c in counts.items():
            w.writerow([name] + [c[p] for p in pairs] + [sum(c.values())])
    with open(OUT / "sensitivity.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["normalization"] + list(BANDS))
        w.writerows(sens_rows)

    lines = ["# Normalization puzzle: random-init tiny-TL", "",
             f"{len(tiles)} tiles, {len(spectra)} tokens, seeds {SEEDS}, all 12 layers, neurons only; "
             "loose ratio-type counts summed over seeds and layers.", "",
             "## Loose ratio-type neurons by pair", "",
             "| Normalization | " + " | ".join(p[3:-1] for p in pairs) + " | total |",
             "|---|" + "---|" * (len(pairs) + 1)]
    for name, c in counts.items():
        lines.append(f"| {name} | " + " | ".join(str(c[p]) for p in pairs) + f" | {sum(c.values())} |")
    lines += ["", "## Median effective sensitivity x_b / scale_b (what a random unit's fingerprint is weighted by)", "",
              "| Normalization | " + " | ".join(BANDS) + " |", "|---|" + "---|" * 6]
    lines += [f"| {r[0]} | " + " | ".join(r[1:]) + " |" for r in sens_rows]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(pairs))
    w = 0.8 / len(counts)
    for i, (name, c) in enumerate(counts.items()):
        ax.bar(x + (i - (len(counts) - 1) / 2) * w, [c[p] for p in pairs], w, label=name)
    ax.set_xticks(x, [p[3:-1].replace(",", "–") for p in pairs], rotation=30, ha="right")
    ax.set_ylabel("loose ratio-type neurons (untrained)")
    ax.set_title("Untrained tiny-TL: ratio-like units under different input normalizations")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "pairs.png", dpi=150)


if __name__ == "__main__":
    main()
