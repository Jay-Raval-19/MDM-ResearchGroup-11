import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")

from rndvi.census import load_sets, sample_tokens
from rndvi import indices as ix
from rndvi.battery import PAIRS, eps_sweep, pair_invariance, score, site_bootstrap
from rndvi.bands import BANDS
from rndvi.config import RUNS_DIR, THRESHOLDS
from rndvi import prithvi as rp
from rndvi.prithvi import load_prithvi, patch_spectra, token_activations, valid_patches
from rndvi.probes import Rows, fit_readouts, patch_targets, r2, sampled_activations, set_targets, site_split
from rndvi import probes

ND = ix.normalized_difference


def load_model(args, seed=None):
    if args.synthetic:
        from rndvi import synthetic as sv
        sv.configure(args.synthetic_arch, args.synthetic, args.synthetic_seed)
        model = sv.SyntheticModel(len(sv.TARGETS[args.synthetic_kind]), 0 if seed is None else 123 + seed)
        if seed is None:
            model.load_state_dict(torch.load(sv.ckpt_path(args.synthetic_kind), weights_only=False)["state"])
        return model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    return load_prithvi(args.variant, num_frames=1, random_init_seed=seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="tiny-tl")
    ap.add_argument("--synthetic", type=int, default=None, help="use Stage 0.5 model A with this depth")
    ap.add_argument("--layers", type=int, nargs="+", default=None)
    ap.add_argument("--tokens-per-tile", type=int, default=10)
    ap.add_argument("--max-test-tiles", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--synthetic-arch", default="tiny", choices=["tiny", "100m", "300m", "600m"])
    ap.add_argument("--synthetic-seed", type=int, default=0, help="training seed of the synthetic model to load")
    ap.add_argument("--synthetic-kind", default="A", choices=["A", "B", "C"],
                    help="which known-answer model to load (v3: C has a head per band pair)")
    ap.add_argument("--random-seeds", type=int, nargs="*", default=[0], help="untrained copies to test (none: give no values)")
    ap.add_argument("--skip-trained", action="store_true")
    ap.add_argument("--skip-raw", action="store_true")
    ap.add_argument("--tag", default="", help="suffix for results/summary files, e.g. seeds12")
    ap.add_argument("--train-sets", nargs="+", default=["pilot"], help="datasets under hls/ whose training sites fit the readouts")
    ap.add_argument("--test-sets", nargs="+", default=None, help="datasets whose held-out sites are tested (default: first train set)")
    ap.add_argument("--out-name", default=None, help="results folder probe_direction_<out-name> (default: the model name)")
    ap.add_argument("--test-sites", nargs="+", default=None,
                    help="held-out site names (default: 5 drawn with a fixed seed from the training sets' sites)")
    ap.add_argument("--targets", default="core", choices=["core", "named", "all15"],
                    help="v3: which band pairs to fit readouts for (core = the six pre-registered indices)")
    ap.add_argument("--eps", type=float, nargs="*", default=None,
                    help="v3 F1: also report residual and direction at these perturbation sizes")
    ap.add_argument("--site-bootstrap", type=int, default=0, metavar="N",
                    help="v3 F2: N-resample cluster bootstrap over held-out sites for the residual CI")
    ap.add_argument("--sparse-k", type=int, nargs="*", default=None,
                    help="v3 B3: also score readouts kept to their top-k weights, testing how distributed the "
                         "mechanism is (weights are hard-thresholded, so R2 drops and is reported)")
    args = ap.parse_args()
    test_sets = args.test_sets or args.train_sets[:1]
    if args.synthetic:
        from rndvi import synthetic as sv
        sv.configure(args.synthetic_arch, args.synthetic, args.synthetic_seed)
        name = f"synthetic_d{args.synthetic}" if args.synthetic_arch == "tiny" else f"synthetic_{args.synthetic_arch}_d{args.synthetic}"
        name += "" if args.synthetic_kind == "A" else f"_{args.synthetic_kind.lower()}"
        name += f"_s{args.synthetic_seed}" if args.synthetic_seed else ""
    else:
        rp.set_patch(rp.variant_patch(args.variant))
        name = args.variant
    set_targets(args.targets)
    layers = args.layers or ([args.synthetic - 1] if args.synthetic else [0])
    out = RUNS_DIR / f"probe_direction_{args.out_name or name}"
    out.mkdir(parents=True, exist_ok=True)

    tiles, dates, locs, rows = load_sets(list(dict.fromkeys(args.train_sets + test_sets)))
    test_sites = (sorted(args.test_sites) if args.test_sites
                  else site_split([r for r in rows if r["set"] in args.train_sets])[2])
    in_test = np.array([r["site"] in test_sites for r in rows])
    set_of = np.array([r["set"] for r in rows])
    train_idx = np.flatnonzero(np.isin(set_of, args.train_sets) & ~in_test)
    rng = np.random.default_rng(0)

    def valid_tokens(idx):
        return np.concatenate([valid_patches(tiles[idx[s:s + 256]]).reshape(len(idx[s:s + 256]), -1)
                               for s in range(0, len(idx), 256)])

    def token_targets(idx, toks):
        ys = []
        for s in range(0, len(idx), 128):
            y = patch_targets(tiles[idx[s:s + 128]].astype(np.float64))
            ys += [y[i, t] for i, t in enumerate(toks[s:s + 128])]
        return np.concatenate(ys)

    tok_train = sample_tokens(valid_tokens(train_idx), args.tokens_per_tile, rng)
    tests = {}
    for ts in test_sets:
        idx = np.flatnonzero((set_of == ts) & in_test)
        idx = idx[:: max(1, len(idx) // args.max_test_tiles)][: args.max_test_tiles]
        if not len(idx):
            print(f"no held-out-site tiles in {ts}; skipped", flush=True)
            continue
        tok = sample_tokens(valid_tokens(idx), args.tokens_per_tile, rng)
        x = tiles[idx].astype(np.float64)
        mask = np.zeros((len(idx), (224 // rp.PATCH) ** 2), bool)
        for i, t in enumerate(tok):
            mask[i, t] = True
        mask = mask.reshape(-1)
        tests[ts] = {"idx": idx, "tok": tok, "x": x, "mask": mask, "spec": patch_spectra(x)[mask], "Y": token_targets(idx, tok),
                     "sites": np.concatenate([np.repeat(rows[i]["site"], len(t)) for i, t in zip(idx, tok)])}
    Y_train = token_targets(train_idx, tok_train)
    multi = len(tests) > 1
    print(f"{name}: {len(train_idx)} train tiles ({' + '.join(args.train_sets)}), held-out sites {test_sites}; test tiles "
          + ", ".join(f"{ts} {len(T['idx'])}" for ts, T in tests.items()) + f"; {len(Y_train)} train tokens", flush=True)

    results, sweeps = [], []

    def run_battery(label, layer, f, pred_test, ts):
        T = tests[ts]
        scored = score(f, T["x"], THRESHOLDS, spectra=T["spec"], n_boot=100)
        site_ci = (site_bootstrap(f, T["x"], T["sites"], n_boot=args.site_bootstrap)
                   if args.site_bootstrap else None)
        S = pair_invariance(f, T["x"], k=1.1)
        for k, (tname, (_, expected)) in enumerate(probes.TARGETS.items()):
            top = np.argsort(-np.nan_to_num(S[k], nan=-9))[:2]
            res = scored[k]
            results.append({"model": label, "layer": layer, "target": tname, "expected": expected,
                            "test_r2": round(r2(pred_test[:, k], T["Y"][:, k]), 3), "verdict": res["verdict"],
                            "direction": round(res["direction"], 3), "residual": round(res["ratio_residual"], 3),
                            "margin": round(res["margin"], 3), "all_band_S": round(res["all_band_S"], 2),
                            "own_pair_S": round(res["own_pair_S"], 2),
                            **({"site_ci_lo": round(site_ci[k]["site_ci_lo"], 3),
                                "site_ci_hi": round(site_ci[k]["site_ci_hi"], 3),
                                "worst_site_residual": round(site_ci[k]["worst_site"], 3)} if site_ci else {}),
                            "most_invariant": ", ".join(f"{BANDS[PAIRS[p][0]]}+{BANDS[PAIRS[p][1]]} {S[k][p]:.2f}" for p in top),
                            "test_set": ts})
            print(f"  {label:10s} L{layer:<2} {tname:6s}{f' [{ts}]' if multi else ''} R² {results[-1]['test_r2']:.3f}  "
                  f"{res['verdict']}", flush=True)

    if not args.skip_raw:
        spec_train = np.concatenate([patch_spectra(tiles[[i]].astype(np.float64))[t] for i, t in zip(train_idx, tok_train)])
        W, b, mu, sd = fit_readouts(spec_train, Y_train)
        for ts, T in tests.items():
            f_raw = lambda t, m=T["mask"]: ((patch_spectra(t)[m] - mu) / sd) @ W + b
            run_battery("raw bands", "-", f_raw, ((T["spec"] - mu) / sd) @ W + b, ts)

    models = ([] if args.skip_trained else [("trained", None)]) + [(f"random{s}", s) for s in args.random_seeds]
    for label, seed in models:
        model = load_model(args, seed)
        A_train = sampled_activations(model, Rows(tiles, train_idx), dates[train_idx], locs[train_idx], tok_train, layers, args.batch)
        A_test = {ts: sampled_activations(model, Rows(tiles, T["idx"]), dates[T["idx"]], locs[T["idx"]], T["tok"], layers, args.batch)
                  for ts, T in tests.items()}
        for l in layers:
            W, b, mu, sd = fit_readouts(A_train[l], Y_train)
            for ts, T in tests.items():
                def f(t, l=l, W=W, b=b, mu=mu, sd=sd, model=model, T=T):
                    a = token_activations(model, t, [l], dates[T["idx"]], locs[T["idx"]], args.batch)[l]
                    return ((a.reshape(-1, a.shape[-1])[T["mask"]] - mu) / sd) @ W + b

                run_battery(label, l, f, ((A_test[ts][l] - mu) / sd) @ W + b, ts)
                if args.eps:
                    for row in eps_sweep(f, T["x"], args.eps, spectra=T["spec"]):
                        sweeps.append({"model": label, "layer": l, "test_set": ts,
                                       "target": list(probes.TARGETS)[row["feature"]], **{k: v for k, v in row.items()
                                                                                   if k != "feature"}})
                for kk in (args.sparse_k or []):
                    Ws = np.zeros_like(W)
                    for j in range(W.shape[1]):
                        keep = np.argsort(-np.abs(W[:, j]))[:kk]
                        Ws[keep, j] = W[keep, j]

                    def fs(t, l=l, Ws=Ws, b=b, mu=mu, sd=sd, model=model, T=T):
                        a = token_activations(model, t, [l], dates[T["idx"]], locs[T["idx"]], args.batch)[l]
                        return ((a.reshape(-1, a.shape[-1])[T["mask"]] - mu) / sd) @ Ws + b

                    run_battery(f"{label} top{kk}", l, fs, ((A_test[ts][l] - mu) / sd) @ Ws + b, ts)
        del model, A_train, A_test
        torch.cuda.empty_cache()

    if not results:
        print("nothing to test (no models, raw baseline skipped)")
        return
    suffix = f"_{args.tag}" if args.tag else ""
    with open(out / f"results{suffix}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    if sweeps:
        with open(out / f"eps_sweep{suffix}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(sweeps[0]))
            w.writeheader()
            w.writerows(sweeps)
    lines = [f"# Probe-direction battery · {name}", "",
             f"Ridge readouts fitted on {len(train_idx)} tiles ({' + '.join(args.train_sets)}), tested on held-out sites "
             f"{', '.join(test_sites)} (" + ", ".join(f"{ts}: {len(T['idx'])} tiles" for ts, T in tests.items())
             + "). Provisional thresholds.", "",
             "| Model | Layer |" + (" Test set |" if multi else "") + " Target | Expected | Test R² | Verdict | Direction | "
             "Residual | Margin | All-band S | Own-pair S | Most-invariant pairs |",
             "|---|---|" + ("---|" if multi else "") + "---|---|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r['model']} | {r['layer']} |" + (f" {r['test_set']} |" if multi else "") + f" {r['target']} | {r['expected']} | "
              f"{r['test_r2']} | {r['verdict']} | {r['direction']} | {r['residual']} | {r['margin']} | {r['all_band_S']} | "
              f"{r['own_pair_S']} | {r['most_invariant']} |" for r in results]
    (out / f"summary{suffix}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out / f'summary{suffix}.md'}")


if __name__ == "__main__":
    main()
