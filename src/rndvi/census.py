import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import rasterio

from .bands import BANDS, edit, normalize
from .battery import alignment_cosines, magnitude, ratio_residual
from .config import DATA_ROOT, RUNS_DIR, THRESHOLDS
from .prithvi import load_prithvi, patch_spectra, token_activations, valid_patches


EPS = 0.05
N_PCS = 50
LOOSE = {"direction": 0.80, "ratio_residual": 0.15}
UNIT_CHUNK = 256


def sample_tokens(valid: np.ndarray, k: int, rng) -> np.ndarray:
    out = np.empty(len(valid), dtype=object)
    for i, v in enumerate(valid):
        idx = np.flatnonzero(v)
        out[i] = rng.choice(idx, size=min(k, len(idx)), replace=False) if len(idx) else np.array([], dtype=int)
    return out


def load_tiles(tile_dir: Path, max_tiles: int | None):
    rows = list(csv.DictReader(open(tile_dir / "manifest.csv")))[:max_tiles]
    tiles = np.stack([rasterio.open(tile_dir / r["file"]).read().astype(np.float32) for r in rows])
    dates = np.array([[int(r["year"]), int(r["doy"])] for r in rows], dtype=float)
    locs = np.array([[float(r["lon"]), float(r["lat"])] for r in rows])
    return tiles, dates, locs


class LazyTiles:

    def __init__(self, files):
        self.files = list(files)
        self.shape = (len(self.files), 6, 224, 224)

    def __len__(self):
        return len(self.files)

    def _read(self, f):
        with rasterio.open(f) as src:
            return src.read().astype(np.float32)

    def __getitem__(self, idx):
        if isinstance(idx, (int, np.integer)):
            return self._read(self.files[idx])
        return np.stack([self._read(self.files[i]) for i in np.arange(len(self.files))[idx]])


def load_sets(names, lazy: bool | None = None):
    rows = []
    for n in names:
        rows += [{**r, "set": n} for r in csv.DictReader(open(DATA_ROOT / "hls" / n / "manifest.csv"))]
    if lazy or (lazy is None and len(rows) > 4000):
        dates = np.array([[int(r["year"]), int(r["doy"])] for r in rows], dtype=float)
        locs = np.array([[float(r["lon"]), float(r["lat"])] for r in rows])
        return LazyTiles(DATA_ROOT / "hls" / r["set"] / r["file"] for r in rows), dates, locs, rows
    parts = [load_tiles(DATA_ROOT / "hls" / n, None) for n in names]
    if len(parts) == 1:
        return (*parts[0], rows)
    return (*(np.concatenate([p[k] for p in parts]) for k in range(3)), rows)


def collect(model, tiles, dates, locs, token_idx, layers, batch, normalizer=normalize):
    base = {l: [] for l in layers}
    elas = {l: [] for l in layers}
    for s in range(0, len(tiles), batch):
        sl = slice(s, s + batch)
        x, d, loc = tiles[sl].astype(np.float64), dates[sl], locs[sl]
        sel = [(i, t) for i, toks in enumerate(token_idx[sl]) for t in toks]
        ti, tt = np.array([a for a, _ in sel]), np.array([b for _, b in sel])
        acts0 = token_activations(model, x, layers, d, loc, batch, normalizer)
        for l in layers:
            base[l].append(acts0[l][ti, tt])
        cols = {l: [] for l in layers}
        for b in range(len(BANDS)):
            up, down = np.ones(6), np.ones(6)
            up[b], down[b] = np.exp(EPS), np.exp(-EPS)
            a_up = token_activations(model, edit(x, up), layers, d, loc, batch, normalizer)
            a_dn = token_activations(model, edit(x, down), layers, d, loc, batch, normalizer)
            for l in layers:
                cols[l].append((a_up[l][ti, tt] - a_dn[l][ti, tt]) / (2 * EPS))
        for l in layers:
            elas[l].append(np.stack(cols[l], axis=-1).astype(np.float32))
    return ({l: np.concatenate(base[l]) for l in layers},
            {l: np.concatenate(elas[l]) for l in layers})


def score_units(e, values, spectra):
    parts = []
    for u0 in range(0, e.shape[1], UNIT_CHUNK):
        names, cos = alignment_cosines(e[:, u0:u0 + UNIT_CHUNK], spectra=spectra)
        parts.append(np.abs(np.median(cos, axis=0)))
    M = np.concatenate(parts)
    order = np.argsort(-M, axis=1)
    best, second = order[:, 0], order[:, 1]
    rows = np.arange(M.shape[0])
    direction, margin = M[rows, best], M[rows, best] - M[rows, second]
    r, mag = ratio_residual(e), magnitude(e, values)
    best_names = np.array(names)[best].astype(str)
    is_pair = np.char.startswith(best_names, "ND(")
    strict = (is_pair & (direction >= THRESHOLDS["direction"]) & (r < THRESHOLDS["ratio_residual"])
              & (mag >= THRESHOLDS["magnitude"]) & (margin >= THRESHOLDS["margin"]))
    loose = (is_pair & (direction >= LOOSE["direction"]) & (r < LOOSE["ratio_residual"])
             & (mag >= THRESHOLDS["magnitude"]))
    return dict(best=best_names, direction=direction, margin=margin, residual=r, magnitude=mag,
                strict=strict, loose=loose)


def class_kind(name: str) -> str:
    return "pair" if name.startswith("ND(") else ("broadband" if name == "broadband" else "band")


def table_row(model: str, layer: int, basis: str, sc: dict) -> dict:
    kinds = Counter(class_kind(b) for b in sc["best"])
    return {
        "model": model, "layer": layer, "basis": basis, "units": len(sc["best"]),
        "ratio_strict": int(sc["strict"].sum()), "ratio_loose": int(sc["loose"].sum()),
        "strict_by_pair": json.dumps(dict(Counter(map(str, sc["best"][sc["strict"]])))),
        "best_pair": kinds["pair"], "best_band": kinds["band"], "best_broadband": kinds["broadband"],
    }


def rows_from_saved(model: str, path: Path, layers) -> list[dict]:
    s = np.load(path)
    return [table_row(model, l, basis, {k: s[f"L{l}_{basis}_{k}"] for k in ("best", "strict", "loose")})
            for l in layers for basis in ("neurons", "pcs")]


def report(out: Path):
    meta = json.loads((out / "meta.json").read_text())
    layers = meta["layers"]
    table = [{k: (v if k in ("model", "basis", "strict_by_pair") else int(v)) for k, v in r.items()}
             for r in csv.DictReader(open(out / "counts.csv"))]
    randoms = sorted({r["model"] for r in table if r["model"].startswith("random")})
    saved = {m: np.load(out / f"units_{m}.npz") for m in ["trained"] + randoms}

    def get(model, basis, key):
        return np.array([r[key] for r in table if r["model"] == model and r["basis"] == basis])

    lines = [f"# Step 13 pilot · {meta['variant']} vs {len(randoms)} random-init copies", "",
             f"{meta['tiles']} HLS tiles, {meta['tokens']} sampled valid tokens, 12 single-band edits (x e^±{EPS}), "
             f"layers {layers}; eps {EPS}. Strict = provisional thresholds {THRESHOLDS}; loose = direction ≥ "
             f"{LOOSE['direction']}, residual < {LOOSE['ratio_residual']}.", ""]
    verdict_bits = []
    for basis in ("neurons", "pcs"):
        ts, tl = get("trained", basis, "ratio_strict"), get("trained", basis, "ratio_loose")
        rs = np.stack([get(m, basis, "ratio_strict") for m in randoms])
        rl = np.stack([get(m, basis, "ratio_loose") for m in randoms])
        lines += [f"## {basis}", "",
                  "| Layer | Trained strict | Random strict | Trained loose | Random loose | Top trained loose pairs |",
                  "|---|---|---|---|---|---|"]
        for i, l in enumerate(layers):
            b = saved["trained"][f"L{l}_{basis}_best"]
            lo = saved["trained"][f"L{l}_{basis}_loose"]
            top = ", ".join(f"{k[3:-1]}:{v}" for k, v in Counter(b[lo]).most_common(3))
            lines.append(f"| {l} | {ts[i]} | {'/'.join(map(str, rs[:, i]))} | {tl[i]} | "
                         f"{'/'.join(map(str, rl[:, i]))} | {top} |")
        excess = ts - rs.max(0)
        verdict_bits.append((basis, int(excess.max()), layers[int(np.argmax(excess))], int(ts.sum()),
                             int(rs.max(0).sum()), int(tl.sum()), int(rl.max(0).sum())))
        lines.append("")

    lines += ["## Pairs among loose ratio-type units, trained vs random (all layers)", "",
              "| Pair | Trained | " + " | ".join(randoms) + " |", "|---|---|" + "---|" * len(randoms)]
    counts = {m: Counter() for m in saved}
    for m, s in saved.items():
        for l in layers:
            for basis in ("neurons", "pcs"):
                counts[m].update(s[f"L{l}_{basis}_best"][s[f"L{l}_{basis}_loose"]])
    for pair, n in counts["trained"].most_common(8):
        lines.append(f"| {pair[3:-1]} | {n} | " + " | ".join(str(counts[m][pair]) for m in randoms) + " |")
    plot_pairs(out, counts, randoms, meta["variant"])

    lines += ["", "## Stage 0 decision (provisional rule, written before the data)", ""]
    strong = any(ex >= 3 and ts_sum > 2 * max(rs_sum, 1) for _, ex, _, ts_sum, rs_sum, _, _ in verdict_bits)
    nothing = all(ts_sum == 0 for _, _, _, ts_sum, _, _, _ in verdict_bits)
    for basis, ex, at, ts_sum, rs_sum, tl_sum, rl_sum in verdict_bits:
        lines.append(f"- {basis}: strict units trained {ts_sum} vs random max {rs_sum} (best excess {ex} at layer {at}); "
                     f"loose {tl_sum} vs {rl_sum}.")
    lines += ["", "**Strong go**" if strong else ("**Soft go** (nothing in raw units)" if nothing else "**Needs judgement**"), ""]

    ndvi = []
    for l in layers:
        s = saved["trained"]
        b, d, r = s[f"L{l}_neurons_best"], s[f"L{l}_neurons_direction"], s[f"L{l}_neurons_residual"]
        m = b == "ND(nir,red)"
        if m.any():
            i = int(np.argmax(np.where(m, d, -1)))
            ndvi.append(f"L{l} #{i} (dir {d[i]:.2f}, resid {r[i]:.2f}, {int(m.sum())} with NDVI as best class)")
    lines += ["## Best NDVI-class neuron per layer", "", "; ".join(ndvi) or "none", ""]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    plot(out, table, layers, randoms, meta["variant"])


def plot_pairs(out, counts, randoms, variant, top=8):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pairs = [p for p, _ in counts["trained"].most_common(top)]
    for m in randoms:
        pairs += [p for p, _ in counts[m].most_common(3) if p not in pairs]
    trained = np.array([counts["trained"][p] for p in pairs])
    rnd = np.array([[counts[m][p] for p in pairs] for m in randoms])
    with open(out / "pairs.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pair", "trained", *randoms])
        for i, p in enumerate(pairs):
            w.writerow([p[3:-1], trained[i], *rnd[:, i]])
    x = np.arange(len(pairs))
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(x - 0.2, trained, 0.4, color="#A62B55", label="trained")
    ax.bar(x + 0.2, rnd.mean(0), 0.4, color="0.65", label=f"random-init (mean, range of {len(randoms)})",
           yerr=[rnd.mean(0) - rnd.min(0), rnd.max(0) - rnd.mean(0)], capsize=3)
    ax.set_xticks(x, [p[3:-1].replace(",", "–") for p in pairs], rotation=30, ha="right")
    ax.set_ylabel("loose ratio-type units\n(all layers, neurons + PCs)")
    ax.set_title(f"{variant}: which band pairs the ratio-type units read")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "pairs.png", dpi=150)
    plt.close(fig)


def plot(out, table, layers, randoms, variant):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    get = lambda m, b, k: [r[k] for r in table if r["model"] == m and r["basis"] == b]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, basis in zip(axes, ("neurons", "pcs")):
        for i, m in enumerate(randoms):
            ax.plot(layers, get(m, basis, "ratio_loose"), color="0.6", lw=1, label="random-init (loose)" if i == 0 else None)
        ax.plot(layers, get("trained", basis, "ratio_loose"), color="#A62B55", lw=2, label="trained (loose)")
        ax.plot(layers, get("trained", basis, "ratio_strict"), color="#A62B55", lw=2, ls="--", label="trained (strict)")
        ax.set_title(f"{variant}: ratio-type {basis} per layer")
        ax.set_xlabel("layer")
        ax.set_ylabel("units")
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "counts.png", dpi=150)
