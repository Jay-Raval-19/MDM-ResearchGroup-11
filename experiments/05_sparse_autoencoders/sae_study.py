import argparse
import csv
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")

from rndvi.census import collect, load_sets, sample_tokens
from rndvi.probes import site_split
from rndvi import indices as ix
from rndvi.battery import alignment_cosines
from rndvi.config import DATA_ROOT, RUNS_DIR
from rndvi import prithvi as rp
from rndvi.prithvi import load_prithvi, patch_spectra, token_activations, valid_patches

MODELS = {"trained": None, "random0": 0}
N_LATENTS_MULT, K = 8, 32
PAIR_OF_CLASS = {"ND(nir,red)": "NDVI", "ND(green,nir)": "NDWI", "ND(nir,swir1)": "NDMI", "ND(nir,swir2)": "NBR",
                 "ND(green,red)": "NGRDI", "ND(swir1,swir2)": "NBR2"}
MIN_ACTIVE, DIR_MIN, MARGIN_MIN = 25, 0.9, 0.1


def sets_suffix(sets) -> str:
    return "" if list(sets) == ["pilot"] else "_" + "+".join(sets)


def seed_suffix(seed: int) -> str:
    return f"_s{seed}" if seed else ""


def k_suffix() -> str:
    return "" if K == 32 else f"_k{K}"


def act_dir(variant, model_name, sets=("pilot",)):
    return DATA_ROOT / "activations" / f"{variant}{sets_suffix(sets)}_{model_name}"


def sae_path(args, name, l):
    return DATA_ROOT / "models" / "sae" / f"{args.variant}{sets_suffix(args.sets)}_{name}_L{l}{seed_suffix(args.seed)}{k_suffix()}.pt"


def out_dir(args):
    d = RUNS_DIR / f"sae_{args.variant}{sets_suffix(args.sets)}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def run_tag(args) -> str:
    return seed_suffix(args.seed) + k_suffix() + ("" if args.models == list(MODELS) else "_" + "+".join(args.models))


def extract(args):
    tiles, dates, locs, rows = load_sets(args.sets)
    train_idx, test_idx, _ = site_split(rows)
    for name in args.models:
        d = act_dir(args.variant, name, args.sets)
        d.mkdir(parents=True, exist_ok=True)
        todo = [l for l in args.layers if not ((d / f"L{l}.npy").exists() and (d / f"L{l}_test.npy").exists())]
        if not todo:
            print(f"{name}: activations already extracted", flush=True)
            continue
        model = load_prithvi(args.variant, num_frames=1, random_init_seed=MODELS[name])
        for part, idx in (("train", train_idx), ("test", test_idx)):
            n_valid = sum(int(valid_patches(tiles[idx[s:s + 256]]).sum()) for s in range(0, len(idx), 256))
            files, pos = {}, 0
            for s in range(0, len(idx), args.batch):
                sl = idx[s:s + args.batch]
                acts = token_activations(model, tiles[sl].astype(np.float64), todo, dates[sl], locs[sl], args.batch)
                valid = valid_patches(tiles[sl]).reshape(len(sl), -1)
                n = int(valid.sum())
                for l in todo:
                    if l not in files:
                        files[l] = np.lib.format.open_memmap(d / f"L{l}{'' if part == 'train' else '_test'}.tmp.npy",
                                                             mode="w+", dtype=np.float16, shape=(n_valid, acts[l].shape[-1]))
                    files[l][pos:pos + n] = acts[l][valid].astype(np.float16)
                pos += n
            assert pos == n_valid, (pos, n_valid)
            for l in todo:
                files[l].flush()
                shape = files[l].shape
                del files[l]
                final = d / (f"L{l}.npy" if part == "train" else f"L{l}_test.npy")
                os.replace(d / f"{final.stem}.tmp.npy", final)
                print(f"{name} L{l} {part}: {shape}", flush=True)
        del model
        torch.cuda.empty_cache()


class TopKSAE(nn.Module):
    def __init__(self, d: int, n: int, k: int):
        super().__init__()
        self.k = k
        W = torch.randn(d, n)
        W /= W.norm(dim=0, keepdim=True)
        self.W_dec = nn.Parameter(W)
        self.W_enc = nn.Parameter(W.T.clone())
        self.b_enc = nn.Parameter(torch.zeros(n))
        self.b_dec = nn.Parameter(torch.zeros(d))

    def pre(self, a):
        return (a - self.b_dec) @ self.W_enc.T + self.b_enc

    def encode(self, a):
        p = torch.relu(self.pre(a))
        vals, idx = p.topk(self.k, dim=-1)
        return torch.zeros_like(p).scatter_(-1, idx, vals)

    def forward(self, a):
        z = self.encode(a)
        return z @ self.W_dec.T + self.b_dec, z

    @torch.no_grad()
    def renorm(self):
        self.W_dec /= self.W_dec.norm(dim=0, keepdim=True).clamp(min=1e-8)


def train_one(A, A_test, device, epochs, batch=4096, lr=2e-4, seed=0):
    torch.manual_seed(seed)
    A = torch.as_tensor(A, dtype=torch.float32)
    scale = float(A.pow(2).sum(1).mean().sqrt())
    A, At = A / scale, torch.as_tensor(A_test, dtype=torch.float32, device=device) / scale
    sae = TopKSAE(A.shape[1], N_LATENTS_MULT * A.shape[1], K).to(device)
    with torch.no_grad():
        sae.b_dec.copy_(A.mean(0).to(device))
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    fired = torch.zeros(sae.W_enc.shape[0], dtype=torch.bool, device=device)
    for ep in range(epochs):
        perm = torch.randperm(len(A))
        fired.zero_()
        for s in range(0, len(A), batch):
            a = A[perm[s:s + batch]].to(device)
            rec, z = sae(a)
            loss = (rec - a).pow(2).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sae.renorm()
            fired |= (z > 0).any(0)
    with torch.no_grad():
        rec, _ = sae(At)
        fvu = float((rec - At).pow(2).sum() / (At - At.mean(0)).pow(2).sum())
    return sae, scale, fvu, float(1 - fired.float().mean())


def train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = out_dir(args)
    (DATA_ROOT / "models" / "sae").mkdir(parents=True, exist_ok=True)
    metrics = []
    for name in args.models:
        d = act_dir(args.variant, name, args.sets)
        for l in args.layers:
            t0 = time.time()
            sae, scale, fvu, dead = train_one(np.load(d / f"L{l}.npy"), np.load(d / f"L{l}_test.npy"), device,
                                              args.epochs, seed=args.seed)
            torch.save({"state": sae.state_dict(), "scale": scale, "k": K}, sae_path(args, name, l))
            metrics.append({"model": name, "layer": l, "seed": args.seed, "latents": sae.W_enc.shape[0], "k": K,
                            "fvu_heldout": round(fvu, 4), "dead_fraction": round(dead, 4), "seconds": round(time.time() - t0)})
            print(metrics[-1], flush=True)
    with open(out / f"train_metrics{run_tag(args)}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(metrics[0]))
        w.writeheader()
        w.writerows(metrics)


def per_pair_cutoffs(arch: str) -> dict:
    f = RUNS_DIR / "calibration_pairs" / "pairs.csv"
    if f.exists():
        cut = {}
        for r in csv.DictReader(open(f)):
            if r["arch"] == arch:
                cut[r["pair"]] = (float(r["tau"]), r["valid"] == "True")
        if cut:
            return cut
    tau = float(re.search(r"\*\*τ_r = ([0-9.]+)\*\*", (RUNS_DIR / "calibration" / "summary.md").read_text(encoding="utf-8")).group(1))
    return {p: (tau, True) for p in PAIR_OF_CLASS.values()}


def battery(args):
    out = out_dir(args)
    arch = args.variant.split("-")[0]
    cutoffs = per_pair_cutoffs(arch)
    tiles, dates, locs, rows = load_sets(["pilot"])
    _, test_idx, test_sites = site_split(rows)
    test_idx = test_idx[:: max(1, len(test_idx) // 100)][:100]
    x = tiles[test_idx]
    tok = sample_tokens(valid_patches(x).reshape(len(x), -1), args.tokens_per_tile, np.random.default_rng(2))
    spectra_all = patch_spectra(x.astype(np.float64)).reshape(len(x), -1, 6)
    spectra = np.concatenate([spectra_all[i, t] for i, t in enumerate(tok)])
    P = rp.PATCH
    G = x.shape[-1] // P
    ndvi = np.concatenate([ix.ndvi(x.astype(np.float64)).reshape(len(x), G, P, G, P).mean(axis=(2, 4)).reshape(len(x), -1)[i, t]
                           for i, t in enumerate(tok)])
    summary = [f"# SAE study · {args.variant}" + (f" · SAEs trained on {' + '.join(args.sets)}" if args.sets != ["pilot"] else "")
               + (f" · SAE seed {args.seed}" if args.seed else ""), "",
               f"Held-out sites {', '.join(test_sites)}; {len(spectra)} tokens; latents scored on tokens where active "
               f"(≥ {MIN_ACTIVE}). Cutoffs: per-pair (`runs/calibration_pairs/pairs.csv`) when available.", ""]
    for name in args.models:
        model = load_prithvi(args.variant, num_frames=1, random_init_seed=MODELS[name])
        base, elas = collect(model, x, dates[test_idx], locs[test_idx], tok, args.layers, 8)
        del model
        torch.cuda.empty_cache()
        for l in args.layers:
            ck = torch.load(sae_path(args, name, l), weights_only=False)
            sae = TopKSAE(base[l].shape[1], N_LATENTS_MULT * base[l].shape[1], ck["k"])
            sae.load_state_dict(ck["state"])
            W = sae.W_enc.detach().numpy().astype(np.float32) / ck["scale"]
            b = (sae.b_enc.detach().numpy() - sae.W_enc.detach().numpy() @ sae.b_dec.detach().numpy()).astype(np.float32)
            with torch.no_grad():
                active = (sae.encode(torch.as_tensor(base[l], dtype=torch.float32) / ck["scale"]) > 0).numpy()
            pre_vals = base[l].astype(np.float32) @ W.T + b
            rows = []
            for c0 in range(0, W.shape[0], 512):
                sl = slice(c0, c0 + 512)
                e = np.einsum("sdb,nd->snb", elas[l], W[sl])
                names, cos = alignment_cosines(e, spectra=spectra)
                act = active[:, sl]
                cos = np.where(act[..., None], cos, np.nan)
                resid = np.where(act, np.abs(e.sum(-1)) / (np.abs(e).sum(-1) + 1e-12), np.nan)
                vals = np.where(act, pre_vals[:, sl], np.nan)
                n_act = act.sum(0)
                for j in np.flatnonzero(n_act >= MIN_ACTIVE):
                    M = np.abs(np.nanmedian(cos[:, j], axis=0))
                    order = np.argsort(-M)
                    best = names[order[0]]
                    mag = np.nanmedian(np.linalg.norm(e[act[:, j], j], axis=-1)) / max(np.nanstd(vals[:, j]), 1e-12)
                    ok_tok = act[:, j] & ~np.isnan(ndvi)
                    rho = float(np.corrcoef(np.argsort(np.argsort(pre_vals[ok_tok, c0 + j])),
                                            np.argsort(np.argsort(ndvi[ok_tok])))[0, 1]) if ok_tok.sum() > 5 else np.nan
                    pair = PAIR_OF_CLASS.get(best)
                    r = float(np.nanmedian(resid[:, j]))
                    tau, valid_pair = cutoffs.get(pair, (np.nan, False)) if pair else (np.nan, False)
                    rows.append({"latent": c0 + j, "n_active": int(n_act[j]), "best": best, "direction": round(float(M[order[0]]), 3),
                                 "margin": round(float(M[order[0]] - M[order[1]]), 3), "residual": round(r, 4),
                                 "magnitude": round(float(mag), 3), "spearman_ndvi": round(rho, 3),
                                 "passes_pair_cutoff": bool(pair and r < tau and M[order[0]] >= DIR_MIN
                                                            and M[order[0]] - M[order[1]] >= MARGIN_MIN),
                                 "pair_valid": valid_pair})
            with open(out / f"latents_L{l}_{name}{seed_suffix(args.seed)}.csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            passing = Counter(PAIR_OF_CLASS[r["best"]] for r in rows if r["passes_pair_cutoff"])
            ndvi_rows = sorted((r for r in rows if r["best"] == "ND(nir,red)"), key=lambda r: r["residual"])[:5]
            summary += [f"## {name}, layer {l}: {len(rows)} latents scored", "",
                        "Passing the per-pair cutoff, by pair: " + (", ".join(f"{p} {n}" for p, n in passing.most_common()) or "none"), "",
                        "Best NDVI-class latents: " + ("; ".join(f"#{r['latent']} resid {r['residual']} dir {r['direction']} "
                                                                  f"ρ_NDVI {r['spearman_ndvi']} (n={r['n_active']})" for r in ndvi_rows) or "none"), ""]
            print(f"{name} L{l}: {len(rows)} latents scored; passing {dict(passing)}", flush=True)
    (out / f"summary{run_tag(args)}.md").write_text("\n".join(summary) + "\n", encoding="utf-8")


def main():
    global K
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["extract", "train", "battery"])
    ap.add_argument("--variant", default="300m-tl")
    ap.add_argument("--layers", type=int, nargs="+", default=[6, 12])
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--tokens-per-tile", type=int, default=20)
    ap.add_argument("--sets", nargs="+", default=["pilot"], help="datasets under hls/ to train SAEs on")
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--seed", type=int, default=0, help="SAE initialization seed")
    ap.add_argument("--k", type=int, default=K, help="v3 B2: active latents per token (robustness sweep; primary is 32)")
    args = ap.parse_args()
    K = args.k
    rp.set_patch(rp.variant_patch(args.variant))
    {"extract": extract, "train": train, "battery": battery}[args.step](args)


if __name__ == "__main__":
    main()
