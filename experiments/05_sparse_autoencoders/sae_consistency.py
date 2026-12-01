import argparse
import csv
import itertools
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")

from sae_study import MODELS, out_dir, sae_path, seed_suffix

MATCH = 0.7


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="300m-tl")
    ap.add_argument("--layers", type=int, nargs="+", default=[6, 12])
    ap.add_argument("--sets", nargs="+", default=["pilot"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    args = ap.parse_args()
    out = out_dir(argparse.Namespace(variant=args.variant, sets=args.sets))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def decoder(name, l, seed):
        ck = torch.load(sae_path(argparse.Namespace(variant=args.variant, sets=args.sets, seed=seed), name, l), weights_only=False)
        W = ck["state"]["W_dec"].float().to(device)
        return W / W.norm(dim=0, keepdim=True).clamp(min=1e-8)

    def latents(name, l, seed):
        f = out / f"latents_L{l}_{name}{seed_suffix(seed)}.csv"
        return {int(r["latent"]): r for r in csv.DictReader(open(f))} if f.exists() else {}

    rows = []
    for name in args.models:
        for l in args.layers:
            W = {s: decoder(name, l, s) for s in args.seeds}
            L = {s: latents(name, l, s) for s in args.seeds}
            for a, b in itertools.permutations(args.seeds, 2):
                best, j = (W[a].T @ W[b]).max(dim=1)
                best, j = best.cpu().numpy(), j.cpu().numpy()
                passing = [i for i, r in L[a].items() if r["passes_pair_cutoff"] == "True"]
                replicated = [i for i in passing if best[i] >= MATCH and L[b].get(int(j[i]), {}).get("passes_pair_cutoff") == "True"
                              and L[b][int(j[i])]["best"] == L[a][i]["best"]]
                rows.append({"model": name, "layer": l, "seed_a": a, "seed_b": b, "latents": len(best),
                             "median_best_cos": round(float(np.median(best)), 3),
                             "share_cos_0.9": round(float((best >= 0.9).mean()), 3),
                             "share_cos_0.7": round(float((best >= MATCH).mean()), 3),
                             "passing_a": len(passing), "passing_replicated_in_b": len(replicated)})
                print(rows[-1], flush=True)

    with open(out / "consistency.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = [f"# SAE seed consistency · {args.variant}" + (f" · {' + '.join(args.sets)}" if args.sets != ["pilot"] else ""), "",
             f"Seeds {args.seeds}. Each latent of seed a matched to its nearest seed-b latent by decoder cosine. "
             f"'Replicated' = a latent passing its pair cutoff in seed a whose match (cosine ≥ {MATCH}) also passes "
             "with the same best pair in seed b.", "",
             "| Model | Layer | Seeds a→b | Median best cosine | Share ≥ 0.9 | Share ≥ 0.7 | Passing in a | Replicated in b |",
             "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r['model']} | {r['layer']} | {r['seed_a']}→{r['seed_b']} | {r['median_best_cos']} | {r['share_cos_0.9']} | "
              f"{r['share_cos_0.7']} | {r['passing_a']} | {r['passing_replicated_in_b']} |" for r in rows]
    (out / "consistency.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out / 'consistency.md'}")


if __name__ == "__main__":
    main()
