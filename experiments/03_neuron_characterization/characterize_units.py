import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")

from rndvi.characterize import GRID, INDEX_FNS, PATCH, crop_at, gallery, patch_means, patch_stds, spearman
from rndvi.census import LazyTiles
from rndvi.config import DATA_ROOT, RUNS_DIR
from rndvi.prithvi import load_prithvi, token_activations, valid_patches


def correlation_ratio(a, v, bins=20):
    ok = ~(np.isnan(a) | np.isnan(v))
    a, v = a[ok], v[ok]
    if a.size < bins * 20:
        return float("nan")
    edges = np.quantile(v, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, v, side="right") - 1, 0, bins - 1)
    n = np.bincount(idx, minlength=bins)
    means = np.divide(np.bincount(idx, weights=a, minlength=bins), np.maximum(n, 1))
    total = float(np.sum((a - a.mean()) ** 2))
    between = float(np.sum(n * np.where(n > 0, means - a.mean(), 0.0) ** 2))
    return between / total if total > 0 else float("nan")


def tuning_profile(a, v, bins=20):
    ok = ~(np.isnan(a) | np.isnan(v))
    a, v = a[ok], v[ok]
    edges = np.quantile(v, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, v, side="right") - 1, 0, bins - 1)
    n = np.bincount(idx, minlength=bins)
    means = np.divide(np.bincount(idx, weights=a, minlength=bins), np.maximum(n, 1))
    centres = (edges[:-1] + edges[1:]) / 2
    return centres[n > 0], means[n > 0]


def parse_units(specs):
    out = []
    for s in specs:
        layer, unit = s.split(":")
        out.append((int(layer), int(unit)))
    return out


def unit_report(out, act_v, valid, means, stds, rows, tiles, variant, label):
    out.mkdir(parents=True, exist_ok=True)

    corr = []
    for name in INDEX_FNS:
        lvl = means[name].ravel()
        corr.append({
            "index": name,
            "spearman_level": round(spearman(act_v.ravel(), lvl), 3),
            "spearman_contrast": round(spearman(act_v.ravel(), stds[name].ravel()), 3),
            "eta2_level": round(correlation_ratio(act_v.ravel(), lvl), 3),
        })
    corr.sort(key=lambda r: -max(abs(r["spearman_level"]), abs(r["spearman_contrast"])))
    with open(out / "correlations.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["index", "spearman_level", "spearman_contrast", "eta2_level"])
        w.writeheader()
        w.writerows(corr)

    sites = {}
    for i, r in enumerate(rows):
        sites.setdefault(r["site"], []).append(np.nanmean(act_v[i]))
    site_rows = sorted(({"site": s, "mean_activation": round(float(np.mean(v)), 3), "tiles": len(v)}
                        for s, v in sites.items()), key=lambda r: -r["mean_activation"])
    with open(out / "sites.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["site", "mean_activation", "tiles"])
        w.writeheader()
        w.writerows(site_rows)

    flat = act_v.ravel()
    order = np.argsort(np.where(np.isnan(flat), -np.inf, flat))
    top = [divmod(int(k), act_v.shape[1]) for k in order[::-1][:24]]
    bottom = [divmod(int(k), act_v.shape[1]) for k in order[np.isfinite(flat[order])][:24]]
    gallery(tiles, top, act_v, f"{variant} {label}: 24 most activating patches (outlined)", out / "top.png")
    gallery(tiles, bottom, act_v, f"{variant} {label}: 24 least activating patches (outlined)", out / "bottom.png")
    for name, picks in (("top.csv", top), ("bottom.csv", bottom)):
        with open(out / name, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["rank", "tile", "token", "activation", "site", "file"])
            for rank, (ti, tok) in enumerate(picks, 1):
                w.writerow([rank, ti, tok, round(float(act_v[ti, tok]), 4),
                            rows[ti]["site"], rows[ti]["file"]])

    best = max(corr, key=lambda r: abs(r["spearman_level"]))
    reads = "level" if abs(best["spearman_level"]) >= abs(best["spearman_contrast"]) else "contrast"
    shaped = max(corr, key=lambda r: (r["eta2_level"] if r["eta2_level"] == r["eta2_level"] else -1))
    lines = [f"# {variant} {label}", "",
             f"{int(valid.sum())} valid patches from {len(rows)} tiles.", "",
             "| Index | rho level | rho contrast |", "|---|---|---|"]
    lines += [f"| {r['index']} | {r['spearman_level']} | {r['spearman_contrast']} |" for r in corr]
    lines += ["", "| Site | Mean | Tiles |", "|---|---|---|"]
    lines += [f"| {r['site']} | {r['mean_activation']} | {r['tiles']} |" for r in site_rows]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    profile = tuning_profile(act_v.ravel(), means[shaped["index"]].ravel())
    with open(out / "tuning.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([shaped["index"], "mean_activation"])
        w.writerows(zip(*(a.round(5) for a in profile)))

    if shaped["eta2_level"] < 0.10:
        shape = "weak"
    elif abs(shaped["spearman_level"]) ** 2 >= 0.5 * shaped["eta2_level"]:
        shape = "monotone"
    else:
        shape = "tuned"
    return {"unit": label, "best_index": best["index"], "spearman_level": best["spearman_level"],
            "spearman_contrast": best["spearman_contrast"], "reads": reads,
            "shape_index": shaped["index"], "eta2": shaped["eta2_level"], "shape": shape,
            "brightness_level": next(r["spearman_level"] for r in corr if r["index"] == "brightness"),
            "top_site": site_rows[0]["site"]}, top, profile


def what_units_see(tiles, picks, summaries, variant, n_valid, path, ncol=7):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe

    nrow = len(summaries)
    fig, axes = plt.subplots(nrow, ncol, figsize=(1.52 * ncol + 1.85, 1.52 * nrow + 0.95),
                             squeeze=False)
    for row, s in enumerate(summaries):
        for col in range(ncol):
            ax = axes[row][col]
            ti, tok = picks[s["unit"]][col]
            rgb, (px, py) = crop_at(tiles, ti, tok)
            ax.imshow(rgb, interpolation="nearest")
            rect = plt.Rectangle((px - 0.5, py - 0.5), PATCH, PATCH, fill=False,
                                 ec="#FF2D6F", lw=1.5, zorder=5)
            rect.set_path_effects([pe.withStroke(linewidth=2.9, foreground="#10100f", alpha=0.75)])
            ax.add_patch(rect)
            ax.set_xticks([]), ax.set_yticks([])
            ax.set_aspect("equal")
            for sp in ax.spines.values():
                sp.set_visible(False)
        rho, idx = s["spearman_level"], s["best_index"].split(" (")[0]
        axes[row][0].set_ylabel(f"{s['unit']}\n{idx}  rho {rho:+.2f}", fontsize=8.5,
                                labelpad=9, linespacing=1.7, rotation=0, ha="right", va="center")

    fig.suptitle(f"Prithvi {variant}: the ground that each confirmed unit responds to most",
                 fontsize=12, y=0.995)
    fig.text(0.5, 0.955,
             f"Each row is one neuron, showing the {ncol} patches (outlined) out of {n_valid:,} that drive it hardest, "
             "with the index it tracks best.\nDifferent rows pick out different ground, which is what it means for a unit to be "
             "selective rather than just bright or dark.",
             fontsize=8.2, color="#52514e", ha="center", va="top", linespacing=1.6)
    fig.subplots_adjust(left=1.85 / (1.52 * ncol + 1.85), right=0.996, top=0.9 - 0.012 * nrow, bottom=0.006,
                        wspace=0.06, hspace=0.06)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def tuning_figure(profiles, summaries, variant, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(summaries)
    fig, axes = plt.subplots(1, n, figsize=(2.5 * n + 0.6, 2.85), squeeze=False)
    for ax, s in zip(axes[0], summaries):
        x, y = profiles[s["unit"]]
        ax.plot(x, y, color="#2a78d6", lw=1.8, marker="o", ms=3.2, mfc="white", mew=1.1)
        ax.set_title(f"{s['unit']}\n{s['shape_index'].split(' (')[0]}   eta2 {s['eta2']:.2f}"
                     f"   {s['shape']}",
                     fontsize=8.5, pad=6, linespacing=1.5,
                     color={"monotone": "#0b0b0b", "tuned": "#eb6834", "weak": "#898781"}[s["shape"]])
        ax.set_xlabel("index value (patch mean)", fontsize=7.5)
        ax.tick_params(labelsize=7, length=2.5)
        ax.grid(True, color="#e1e0d9", lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0][0].set_ylabel("mean activation", fontsize=7.5)
    fig.suptitle(f"Prithvi {variant}: how each unit answers, not just how much",
                 fontsize=11.5, y=0.995)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.70, bottom=0.17, wspace=0.3)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="300m-tl")
    ap.add_argument("--units", nargs="+", required=True, help="layer:unit pairs, e.g. 0:875 0:954")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--every", type=int, default=1, help="use every Nth tile (1 = all of them)")
    args = ap.parse_args()

    specs = parse_units(args.units)
    layers = sorted({l for l, _ in specs})
    out_root = RUNS_DIR / f"units_{args.variant}"
    out_root.mkdir(parents=True, exist_ok=True)

    folder = DATA_ROOT / "hls" / "pilot"
    rows = list(csv.DictReader(open(folder / "manifest.csv")))[::args.every]
    tiles = LazyTiles(folder / r["file"] for r in rows)
    dates = np.array([[int(r["year"]), int(r["doy"])] for r in rows], dtype=float)
    locs = np.array([[float(r["lon"]), float(r["lat"])] for r in rows])

    model = load_prithvi(args.variant, num_frames=1)
    n, T = len(rows), GRID * GRID
    act = {s: np.empty((n, T), dtype=np.float32) for s in specs}
    valid = np.empty((n, T), dtype=bool)
    means = {name: np.empty((n, T)) for name in INDEX_FNS}
    stds = {name: np.empty((n, T)) for name in INDEX_FNS}

    print(f"{len(specs)} units over {len(layers)} layer(s), {n} tiles", flush=True)
    for s in range(0, n, args.batch):
        chunk = np.asarray(tiles[s:s + args.batch], dtype=np.float64)
        m = len(chunk)
        feats = token_activations(model, chunk, layers, dates[s:s + m], locs[s:s + m], args.batch)
        for layer, unit in specs:
            act[(layer, unit)][s:s + m] = feats[layer][:, :, unit]
        valid[s:s + m] = valid_patches(chunk).reshape(m, -1)
        for name, fn in INDEX_FNS.items():
            means[name][s:s + m] = patch_means(fn, chunk)
            stds[name][s:s + m] = patch_stds(fn, chunk)
        del chunk, feats
        if s % (args.batch * 40) == 0:
            print(f"  {s}/{n} tiles", flush=True)

    vm = {name: np.where(valid, means[name], np.nan) for name in INDEX_FNS}
    vs = {name: np.where(valid, stds[name], np.nan) for name in INDEX_FNS}
    summaries, picks, profiles = [], {}, {}
    for layer, unit in specs:
        label = f"L{layer} u{unit}"
        summary, top, profile = unit_report(out_root / f"L{layer}_u{unit}",
                                            np.where(valid, act[(layer, unit)], np.nan),
                                            valid, vm, vs, rows, tiles, args.variant, label)
        summaries.append(summary)
        picks[label] = top
        profiles[label] = profile
        print(f"  {label}: {summary['best_index']} rho {summary['spearman_level']:+.3f} "
              f"({summary['reads']}), brightness {summary['brightness_level']:+.3f}", flush=True)

    fields = ["unit", "best_index", "spearman_level", "spearman_contrast", "reads",
              "shape_index", "eta2", "shape", "brightness_level", "top_site"]
    with open(out_root / "comparison.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(summaries)

    lines = [f"# Confirmed units of {args.variant}", "",
             f"{int(valid.sum())} valid patches from {n} tiles.", "",
             "`rho level` is against the patch mean of the index the unit tracks best; "
             "`rho contrast` is against its spread inside the patch. A unit reading an index "
             "value tracks level, one responding to an index edge tracks contrast.", "",
             "A scale-invariant ratio should correlate 0 with brightness. A large "
             "`rho brightness` means the unit has not fully divided illumination out.", "",
             "`eta2` is the share of activation variance the best index explains with no assumption "
             "about the shape of the response. When it far exceeds `rho level` squared the unit is "
             "tuned to a band of index values rather than rising monotonically with it. Below eta2 0.10 "
             "the unit barely tracks any index, whatever the shape, and is called weak.", "",
             "| Unit | Tracks | rho level | rho contrast | Reads | Explains most (eta2) | Shape | rho brightness | Top site |",
             "|---|---|---|---|---|---|---|---|---|"]
    lines += [f"| {s['unit']} | {s['best_index']} | {s['spearman_level']:+.3f} | "
              f"{s['spearman_contrast']:+.3f} | {s['reads']} | {s['shape_index']} {s['eta2']:.3f} | "
              f"{s['shape']} | {s['brightness_level']:+.3f} | "
              f"{s['top_site']} |" for s in summaries]
    lines += ["", "Figure: `what_units_see.png`. Per-unit detail in `L<layer>_u<unit>/`."]
    (out_root / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    what_units_see(tiles, picks, summaries, args.variant, int(valid.sum()),
                   out_root / "what_units_see.png")
    tuning_figure(profiles, summaries, args.variant, out_root / "tuning_curves.png")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
