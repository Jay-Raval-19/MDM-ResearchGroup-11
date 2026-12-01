import argparse
import csv
import json
import time
from collections import Counter

import numpy as np
import torch
from torch import nn


from .census import collect, load_tiles, sample_tokens, score_units
from . import indices as ix
from .bands import normalize
from .config import DATA_ROOT, RUNS_DIR, THRESHOLDS
from .prithvi import MODEL_DIRS, _import_model_module, patch_spectra, valid_patches

OUT = RUNS_DIR / "synthetic_validation"
CKPT = DATA_ROOT / "models" / "synthetic"
DEPTH, EMBED, HEADS_ATTN = 12, 192, 3
ARCH = "tiny"
SEED = 0
ARCHS = {"tiny": (192, 3, 12), "100m": (768, 12, 12), "300m": (1024, 16, 24), "600m": (1280, 16, 32)}
PATCHES = {"tiny": 16, "100m": 16, "300m": 16, "600m": 14}
PATCH = 16


def configure(arch: str, depth: int | None = None, seed: int = 0):
    global ARCH, EMBED, HEADS_ATTN, DEPTH, OUT, SEED, PATCH
    ARCH, SEED = arch, seed
    EMBED, HEADS_ATTN, default_depth = ARCHS[arch]
    PATCH = PATCHES[arch]
    from . import prithvi as rp
    rp.set_patch(PATCH)
    DEPTH = depth or default_depth
    OUT = RUNS_DIR / ((f"synthetic_validation_d{DEPTH}" if arch == "tiny" else f"synthetic_validation_{arch}_d{DEPTH}")
                      + (f"_s{seed}" if seed else ""))


def ckpt_path(kind: str):
    name = f"synthetic_{kind}_d{DEPTH}" if ARCH == "tiny" else f"synthetic_{kind}_{ARCH}_d{DEPTH}"
    return CKPT / (name + (f"_s{SEED}" if SEED else "") + ".pt")


def _band_patch_mean(x, b):
    n, c, h, w = x.shape
    return x[:, b].reshape(n, h // PATCH, PATCH, w // PATCH, PATCH).mean(axis=(2, 4)).reshape(n, -1) / 1e4


def _index_patch_mean(fn, x):
    n, c, h, w = x.shape
    v = fn(x)
    return v.reshape(n, h // PATCH, PATCH, w // PATCH, PATCH).mean(axis=(2, 4)).reshape(n, -1)


TARGETS = {
    "A": {
        "NDVI": (lambda x: _index_patch_mean(ix.ndvi, x), "ND(nir,red)"),
        "NDWI": (lambda x: _index_patch_mean(ix.ndwi, x), "ND(green,nir)"),
        "NBR": (lambda x: _index_patch_mean(ix.nbr, x), "ND(nir,swir2)"),
        "NGRDI": (lambda x: _index_patch_mean(lambda t: ix.normalized_difference(ix.band(t, "green"), ix.band(t, "red")), x),
                  "ND(green,red)"),
        "brightness": (lambda x: _index_patch_mean(ix.brightness, x), "broadband"),
    },
    "B": {
        "brightness": (lambda x: _index_patch_mean(ix.brightness, x), "broadband"),
        "blue": (lambda x: _band_patch_mean(x, 0), "band(blue)"),
        "nir": (lambda x: _band_patch_mean(x, 3), "band(nir)"),
        "swir1": (lambda x: _band_patch_mean(x, 4), "band(swir1)"),
    },
    "C": {**{label: (lambda x, fn=fn: _index_patch_mean(fn, x), cls)
             for label, (fn, cls) in ix.pair_table("all15").items()},
          "brightness": (lambda x: _index_patch_mean(ix.brightness, x), "broadband")},
}


class SyntheticModel(nn.Module):

    def __init__(self, n_out: int, seed: int):
        super().__init__()
        module = _import_model_module(MODEL_DIRS["tiny-tl"])
        torch.manual_seed(seed)
        self.encoder = module.PrithviViT(img_size=224, patch_size=(1, PATCH, PATCH), num_frames=1, in_chans=6,
                                         embed_dim=EMBED, depth=DEPTH, num_heads=HEADS_ATTN, mlp_ratio=4.0,
                                         coords_encoding=None)
        self.head = nn.Linear(EMBED, n_out)

    def forward_features(self, x, temporal_coords=None, location_coords=None):
        feats = self.encoder.forward_features(x)
        return feats + [self.head(feats[-1])]

    def forward(self, x):
        return self.head(self.encoder.forward_features(x)[-1][:, 1:, :])


def augment(x: np.ndarray, rng) -> np.ndarray:
    scale = rng.uniform(0.6, 1.4, size=(len(x), 1, 1, 1)) * rng.uniform(0.9, 1.1, size=(len(x), 6, 1, 1))
    return x * scale


def targets_for(kind: str, x: np.ndarray) -> np.ndarray:
    return np.stack([fn(x) for fn, _ in TARGETS[kind].values()], axis=-1)


def train(kind, tiles, train_idx, test_idx, epochs, batch, device, seed=0, lr=3e-4, bf16=False):
    rng = np.random.default_rng(seed)
    model = SyntheticModel(len(TARGETS[kind]), seed).to(device)
    y0 = targets_for(kind, tiles[train_idx].astype(np.float64))
    mu, sd = np.nanmean(y0, axis=(0, 1)), np.nanstd(y0, axis=(0, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    steps = epochs * int(np.ceil(len(train_idx) / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    log, t0 = [], time.time()

    def batch_loss(idx, aug):
        x = tiles[idx].astype(np.float64)
        if aug:
            x = augment(x, rng)
        y = (targets_for(kind, x) - mu) / sd
        valid = valid_patches(x).reshape(len(idx), -1)
        xt = torch.as_tensor(normalize(x), dtype=torch.float32, device=device).unsqueeze(2)
        yt = torch.as_tensor(np.nan_to_num(y), dtype=torch.float32, device=device)
        mt = torch.as_tensor(valid & ~np.isnan(y).any(-1), device=device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bf16 and device == "cuda"):
            pred = model(xt)
        pred = pred.float()
        per = ((pred - yt) ** 2).mean(-1)
        return (per * mt).sum() / mt.sum().clamp(min=1), pred, yt, mt

    for ep in range(epochs):
        model.train()
        order = rng.permutation(train_idx)
        tr = []
        for s in range(0, len(order), batch):
            loss, *_ = batch_loss(order[s:s + batch], aug=True)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tr.append(loss.item())
        model.eval()
        with torch.no_grad():
            te = [batch_loss(test_idx[s:s + batch], aug=True)[0].item() for s in range(0, len(test_idx), batch)]
        log.append({"model": kind, "epoch": ep + 1, "train_mse": np.mean(tr), "test_mse": np.mean(te)})
        print(f"  {kind} epoch {ep + 1:2d}  train {np.mean(tr):.4f}  test {np.mean(te):.4f}  ({time.time() - t0:.0f} s)", flush=True)

    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for s in range(0, len(test_idx), batch):
            _, pred, yt, mt = batch_loss(test_idx[s:s + batch], aug=True)
            ys.append(yt[mt].cpu().numpy())
            ps.append(pred[mt].cpu().numpy())
    y, p = np.concatenate(ys), np.concatenate(ps)
    r2 = {name: float(1 - ((p[:, k] - y[:, k]) ** 2).mean() / y[:, k].var())
          for k, name in enumerate(TARGETS[kind])}
    CKPT.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "mu": mu, "sd": sd, "r2": r2}, ckpt_path(kind))
    return model, log, r2


def evaluate(models: dict, tiles, dates, locs, test_idx, tokens_per_tile=10):
    rng = np.random.default_rng(1)
    x = tiles[test_idx]
    valid = valid_patches(x).reshape(len(x), -1)
    token_idx = sample_tokens(valid, tokens_per_tile, rng)
    spectra_all = patch_spectra(x.astype(np.float64)).reshape(len(x), -1, 6)
    spectra = np.concatenate([spectra_all[i, t] for i, t in enumerate(token_idx)])
    layers = list(range(DEPTH + 1))
    head_rows, neuron_rows = [], []
    for name, (model, kind) in models.items():
        base, elas = collect(model, x, dates[test_idx], locs[test_idx], token_idx, layers, 16)
        for l in layers:
            sc = score_units(elas[l], base[l], spectra)
            if l == DEPTH:
                for k, tname in enumerate(TARGETS[kind]):
                    verdict_ratio = bool(sc["strict"][k])
                    if name.startswith("random"):
                        expected, ok = "no ratio (untrained)", not verdict_ratio
                    else:
                        expected = TARGETS[kind][tname][1]
                        ok = (sc["best"][k] == expected) and (verdict_ratio == expected.startswith("ND("))
                    head_rows.append({"model": name, "target": tname, "expected": expected, "best": str(sc["best"][k]),
                                      "direction": round(float(sc["direction"][k]), 4),
                                      "residual": round(float(sc["residual"][k]), 4),
                                      "margin": round(float(sc["margin"][k]), 4),
                                      "magnitude": round(float(sc["magnitude"][k]), 3),
                                      "strict_ratio": verdict_ratio, "pass": ok})
            else:
                c = Counter(map(str, sc["best"][sc["loose"]]))
                neuron_rows.append({"model": name, "layer": l, "strict": int(sc["strict"].sum()),
                                    "loose": int(sc["loose"].sum()), "loose_pairs": json.dumps(dict(c.most_common(4)))})
        print(f"  evaluated {name}", flush=True)
    return head_rows, neuron_rows, len(spectra)


def main():
    global DEPTH, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--arch", default="tiny", choices=list(ARCHS), help="tiny (192 wide) or 300m (1024 wide)")
    ap.add_argument("--depth", type=int, default=None, help="transformer blocks (default: the architecture's own)")
    ap.add_argument("--kinds", nargs="+", default=["A", "B"], help="which synthetic models to train/evaluate")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--bf16", action="store_true", help="bfloat16 autocast in training (needed for 300m on 8 GB)")
    ap.add_argument("--seed", type=int, default=0, help="training seed (init + augmentation); the tile split is fixed")
    args = ap.parse_args()
    configure(args.arch, args.depth, args.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tiles, dates, locs = load_tiles(DATA_ROOT / "hls" / "pilot", None)
    idx = np.random.default_rng(0).permutation(len(tiles))
    test_idx, train_idx = np.sort(idx[:200]), np.sort(idx[200:])
    print(f"{len(train_idx)} train tiles, {len(test_idx)} test tiles, device {device}", flush=True)

    models, logs, r2s = {}, [], {}
    for kind in args.kinds:
        if args.eval_only:
            ck = torch.load(ckpt_path(kind), weights_only=False)
            m = SyntheticModel(len(TARGETS[kind]), 0).to(device)
            m.load_state_dict(ck["state"])
            r2s[kind] = ck["r2"]
        else:
            m, log, r2s[kind] = train(kind, tiles, train_idx, test_idx, args.epochs, args.batch, device,
                                      lr=args.lr, bf16=args.bf16, seed=args.seed)
            logs += log
        models[f"trained {kind}"] = (m.eval(), kind)
    models["random-init A"] = (SyntheticModel(len(TARGETS["A"]), 123).to(device).eval(), "A")

    head_rows, neuron_rows, n_tokens = evaluate(models, tiles, dates, locs, test_idx)
    for fname, rows in [("heads.csv", head_rows), ("neurons.csv", neuron_rows), ("training.csv", logs)]:
        if rows:
            with open(OUT / fname, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)

    planted = [r for r in head_rows if r["model"].startswith("trained") and r["expected"].startswith("ND(")]
    lines = ["# Stage 0.5 synthetic validation", "",
             f"{len(train_idx)} train / {len(test_idx)} test HLS tiles; {n_tokens} test tokens; "
             f"{DEPTH}-block Prithvi-architecture ViTs; provisional thresholds {THRESHOLDS}.", "",
             "## Fit (R² on augmented test tiles)", ""]
    lines += [f"- model {k}: " + ", ".join(f"{t} {v:.3f}" for t, v in r.items()) for k, r in r2s.items()]
    lines += ["", "## Prediction heads (known mechanisms)", "",
              "| Model | Target | Expected | Best class | Direction | Residual | Margin | Magnitude | Strict ratio | Pass |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r['model']} | {r['target']} | {r['expected']} | {r['best']} | {r['direction']} | {r['residual']} | "
              f"{r['margin']} | {r['magnitude']} | {r['strict_ratio']} | {'yes' if r['pass'] else 'NO'} |" for r in head_rows]
    lines += ["", f"**Heads classified correctly: {sum(r['pass'] for r in head_rows)}/{len(head_rows)}.**", "",
              "Planted ratio heads, for calibration: residual " +
              ", ".join(f"{r['target']} {r['residual']}" for r in planted) +
              "; direction " + ", ".join(f"{r['target']} {r['direction']}" for r in planted) + ".", "",
              "## Ratio-type neurons per block", "", "| Model | Block | Strict | Loose | Top loose pairs |", "|---|---|---|---|---|"]
    lines += [f"| {r['model']} | {r['layer']} | {r['strict']} | {r['loose']} | {r['loose_pairs']} |" for r in neuron_rows]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    if logs:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 3.5))
        for kind, color in (("A", "#A62B55"), ("B", "#2F63C8")):
            rows = [r for r in logs if r["model"] == kind]
            if not rows:
                continue
            ax.plot([r["epoch"] for r in rows], [r["train_mse"] for r in rows], color=color, lw=1, ls="--", label=f"{kind} train")
            ax.plot([r["epoch"] for r in rows], [r["test_mse"] for r in rows], color=color, lw=2, label=f"{kind} test")
        ax.set_yscale("log")
        ax.set_xlabel("epoch")
        ax.set_ylabel("MSE (standardized targets)")
        ax.set_title("Synthetic models: training curves")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / "loss.png", dpi=150)


if __name__ == "__main__":
    main()
