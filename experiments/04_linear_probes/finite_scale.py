import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")

from rndvi.census import load_sets, sample_tokens
from rndvi import probes as pdir
from rndvi.probes import Rows, fit_readouts, patch_targets, sampled_activations, set_targets, site_split
from rndvi import prithvi as rp
from rndvi.config import RUNS_DIR
from rndvi.prithvi import load_prithvi, patch_spectra, valid_patches


class Scaled:

    def __init__(self, tiles, idx, c):
        self.tiles, self.idx, self.c = tiles, idx, c

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, sl):
        return self.tiles[self.idx[sl]] * self.c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="300m-tl")
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 6, 12, 23])
    ap.add_argument("--targets", default="all15", choices=["core", "named", "all15"])
    ap.add_argument("--random-seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--scales", type=float, nargs="+", default=[0.5, 0.7, 0.85, 1.2, 1.4, 2.0])
    ap.add_argument("--sets", nargs="+", default=["pilot"])
    ap.add_argument("--tokens-per-tile", type=int, default=10)
    ap.add_argument("--max-train-tiles", type=int, default=1200)
    ap.add_argument("--max-test-tiles", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out-name", default=None)
    args = ap.parse_args()

    set_targets(args.targets)
    labels = list(pdir.TARGETS)
    rp.set_patch(rp.variant_patch(args.variant))
    out = RUNS_DIR / f"finite_scale_{args.out_name or args.variant}"
    out.mkdir(parents=True, exist_ok=True)

    tiles, dates, locs, rows = load_sets(args.sets)
    test_sites = site_split(rows)[2]
    in_test = np.array([r["site"] in test_sites for r in rows])
    train_idx, test_idx = np.flatnonzero(~in_test), np.flatnonzero(in_test)
    train_idx = train_idx[:: max(1, len(train_idx) // args.max_train_tiles)][:args.max_train_tiles]
    test_idx = test_idx[:: max(1, len(test_idx) // args.max_test_tiles)][:args.max_test_tiles]
    rng = np.random.default_rng(0)

    def toks(idx):
        valid = np.concatenate([valid_patches(tiles[idx[s:s + 128]]).reshape(len(idx[s:s + 128]), -1)
                                for s in range(0, len(idx), 128)])
        return sample_tokens(valid, args.tokens_per_tile, rng)

    def per_token(idx, tk, fn, c=1.0):
        outs = []
        for s in range(0, len(idx), 64):
            v = fn(tiles[idx[s:s + 64]].astype(np.float64) * c)
            v = v.reshape(len(idx[s:s + 64]), -1, v.shape[-1])
            outs += [v[i, t] for i, t in enumerate(tk[s:s + 64])]
        return np.concatenate(outs)

    tok_train, tok_test = toks(train_idx), toks(test_idx)
    Y_train = per_token(train_idx, tok_train, patch_targets)
    Y_test = per_token(test_idx, tok_test, patch_targets)
    print(f"{args.variant}: {len(train_idx)} train / {len(test_idx)} held-out tiles from {test_sites}; "
          f"{len(Y_test)} test tokens; scales {args.scales}", flush=True)

    results = []

    def record(model_label, layer, pred0, pred_c):
        spread = np.nanstd(pred0, axis=0) + 1e-12
        for k, name in enumerate(labels):
            ok = ~np.isnan(Y_test[:, k])
            r2 = float(1 - ((pred0[ok, k] - Y_test[ok, k]) ** 2).mean() / Y_test[ok, k].var())
            row = {"model": model_label, "layer": layer, "target": name, "r2": round(r2, 4)}
            for c in args.scales:
                row[f"c{c}"] = round(float(np.nanmedian(np.abs(pred_c[c][:, k] - pred0[:, k])) / spread[k]), 4)
            row["worst"] = max(row[f"c{c}"] for c in args.scales)
            results.append(row)

    record("exact", "", Y_test, {c: per_token(test_idx, tok_test, patch_targets, c) for c in args.scales})
    spec = lambda idx, tk, c=1.0: per_token(idx, tk, lambda x: patch_spectra(x), c)
    for label, feat in (("raw bands", lambda s: s), ("log bands", lambda s: np.log(np.clip(s, 1.0, None)))):
        W, b, mu, sd = fit_readouts(feat(spec(train_idx, tok_train)), Y_train)
        pred = lambda s: ((feat(s) - mu) / sd) @ W + b
        record(label, "", pred(spec(test_idx, tok_test)), {c: pred(spec(test_idx, tok_test, c)) for c in args.scales})
    print("  controls done", flush=True)

    for label, seed in [("trained", None)] + [(f"random{s}", s) for s in args.random_seeds]:
        model = load_prithvi(args.variant, num_frames=1, random_init_seed=seed)
        A_train = sampled_activations(model, Rows(tiles, train_idx), dates[train_idx], locs[train_idx],
                                      tok_train, args.layers, args.batch)
        readouts = {l: fit_readouts(A_train[l], Y_train) for l in args.layers}
        del A_train

        def predict(c):
            A = sampled_activations(model, Scaled(tiles, test_idx, c), dates[test_idx], locs[test_idx],
                                    tok_test, args.layers, args.batch)
            return {l: ((A[l] - readouts[l][2]) / readouts[l][3]) @ readouts[l][0] + readouts[l][1] for l in args.layers}

        p0 = predict(1.0)
        pc = {c: predict(c) for c in args.scales}
        for l in args.layers:
            record(label, l, p0[l], {c: pc[c][l] for c in args.scales})
        del model
        print(f"  {label} done", flush=True)

    with open(out / "results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)

    def med(model_label, layer):
        v = [r["worst"] for r in results if r["model"] == model_label and r["layer"] == layer]
        return float(np.median(v)) if v else float("nan")

    lines = [f"# V5-F · finite-scale invariance · {args.variant}", "",
             f"Held-out sites {', '.join(test_sites)}; {len(Y_test)} tokens. Each cell is the median over tokens of "
             "|readout(c·x) − readout(x)| divided by the readout's own standard deviation, at its worst scale factor "
             f"among {args.scales}; then the median over the {len(labels)} pairs. 0 is exactly scale-invariant.", "",
             "| Model | Layer | Median worst-case shift |", "|---|---|---|"]
    for label in ("exact", "log bands", "raw bands"):
        lines.append(f"| {label} | — | {med(label, ''):.4f} |")
    for label in ["trained"] + [f"random{s}" for s in args.random_seeds]:
        for l in args.layers:
            lines.append(f"| {label} | {l} | {med(label, l):.4f} |")
    lines += ["", "## Per pair, trained model against the best untrained copy (worst-case shift)", "",
              "| Pair | " + " | ".join(f"L{l} trained / untrained" for l in args.layers) + " | log bands | raw bands |",
              "|---|" + "---|" * (len(args.layers) + 2)]
    for name in labels:
        cells = []
        for l in args.layers:
            tr = next(r["worst"] for r in results if r["model"] == "trained" and r["layer"] == l and r["target"] == name)
            un = [r["worst"] for r in results if r["model"].startswith("random") and r["layer"] == l and r["target"] == name]
            cells.append(f"{tr:.3f} / {min(un):.3f}" if un else f"{tr:.3f} / —")
        lg = next(r["worst"] for r in results if r["model"] == "log bands" and r["target"] == name)
        rw = next(r["worst"] for r in results if r["model"] == "raw bands" and r["target"] == name)
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {lg:.3f} | {rw:.3f} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
