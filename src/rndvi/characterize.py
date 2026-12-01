import numpy as np

from . import indices as ix


PATCH, GRID = 16, 14


ND = ix.normalized_difference


INDEX_FNS = {
    "NDVI (vegetation)": ix.ndvi,
    "NGRDI (visible greenness)": lambda x: ND(ix.band(x, "green"), ix.band(x, "red")),
    "NDWI (open water)": ix.ndwi,
    "BSI (bare soil)": lambda x: ND(ix.band(x, "swir1") + ix.band(x, "red"), ix.band(x, "nir") + ix.band(x, "blue")),
    "NBR (burn)": ix.nbr,
    "NBR2 (SWIR1-SWIR2)": lambda x: ND(ix.band(x, "swir1"), ix.band(x, "swir2")),
    "brightness": ix.brightness,
}


def spearman(a, b):
    ok = ~(np.isnan(a) | np.isnan(b))
    ra, rb = np.argsort(np.argsort(a[ok])), np.argsort(np.argsort(b[ok]))
    return float(np.corrcoef(ra, rb)[0, 1])


def patch_means(fn, x):
    n = x.shape[0]
    return fn(x).reshape(n, GRID, PATCH, GRID, PATCH).mean(axis=(2, 4)).reshape(n, -1)


def patch_stds(fn, x):
    n = x.shape[0]
    return fn(x).reshape(n, GRID, PATCH, GRID, PATCH).std(axis=(2, 4)).reshape(n, -1)


def crop_at(tiles, ti, tok, span=3 * PATCH):
    r, c = divmod(int(tok), GRID)
    h, w = tiles.shape[-2:]
    r0 = int(np.clip((r - 1) * PATCH, 0, max(h - span, 0)))
    c0 = int(np.clip((c - 1) * PATCH, 0, max(w - span, 0)))
    crop = np.asarray(tiles[int(ti)])[:, r0:r0 + span, c0:c0 + span]
    rgb = np.moveaxis(crop[[2, 1, 0]], 0, -1).astype(float)
    lo, hi = np.percentile(rgb, [2, 98])
    return np.clip((rgb - lo) / max(hi - lo, 1), 0, 1), (c * PATCH - c0, r * PATCH - r0)


def gallery(tiles, picks, values, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe

    span = 3 * PATCH
    fig, axes = plt.subplots(4, 6, figsize=(12.6, 9.2))
    for ax, (ti, tok) in zip(axes.flat, picks):
        rgb, (px, py) = crop_at(tiles, ti, tok, span)
        ax.imshow(rgb, interpolation="nearest")
        rect = plt.Rectangle((px - 0.5, py - 0.5), PATCH, PATCH,
                             fill=False, ec="#FF2D6F", lw=1.6, zorder=5)
        rect.set_path_effects([pe.withStroke(linewidth=3.0, foreground="#10100f", alpha=0.75)])
        ax.add_patch(rect)
        ax.set_title(f"{values[ti, tok]:.2f}", fontsize=8.5, pad=3)
        ax.set_xlim(-0.5, span - 0.5)
        ax.set_ylim(span - 0.5, -0.5)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.suptitle(title, fontsize=11.5, y=0.985)
    fig.subplots_adjust(left=0.006, right=0.994, top=0.945, bottom=0.006, wspace=0.05, hspace=0.12)
    fig.savefig(path, dpi=210)
    plt.close(fig)
