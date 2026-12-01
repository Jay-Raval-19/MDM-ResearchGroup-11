import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")

from rndvi import indices as ix
from rndvi.battery import score
from rndvi.config import RUNS_DIR, THRESHOLDS
from rndvi.spectra import synthetic_patches

SCALES = (0.5, 0.7, 1.4, 2.0)


def library(x_ref: np.ndarray):
    centre = float(np.median(np.log(ix.brightness(x_ref))))

    def n(x):
        return ix.band(x, "nir")

    def r(x):
        return ix.band(x, "red")

    def b(x):
        return ix.band(x, "blue")

    def dev(x):
        return np.log(np.mean(x, axis=1) / 10_000.0) - centre

    lib = {
        "ND(nir,red)": ("member", lambda x: ix.ndvi(x)),
        "log(nir/red)": ("member", lambda x: np.log(n(x) / r(x))),
        "nir/red": ("member", lambda x: n(x) / r(x)),
        "(nir/red)^2": ("member", lambda x: (n(x) / r(x)) ** 2),
        "sqrt(nir/red)": ("member", lambda x: np.sqrt(n(x) / r(x))),
        "atan(nir/red)": ("member", lambda x: np.arctan(n(x) / r(x))),
        "ND^3": ("member", lambda x: ix.ndvi(x) ** 3),
        "ND + 0.1*NIR": ("first", lambda x: ix.ndvi(x) + 0.1 * n(x)),
        "ND + 0.2*NIR": ("first", lambda x: ix.ndvi(x) + 0.2 * n(x)),
        "ND * (1 + 0.3*tanh(dev))": ("first", lambda x: ix.ndvi(x) * (1 + 0.3 * np.tanh(dev(x)))),
        "ND + 0.1*dev": ("first", lambda x: ix.ndvi(x) + 0.1 * dev(x)),
        "SAVI": ("first", lambda x: ix.savi(x)),
        "ND + 0.1*dev^2": ("second", lambda x: ix.ndvi(x) + 0.1 * dev(x) ** 2),
        "ND + 0.5*dev^2": ("second", lambda x: ix.ndvi(x) + 0.5 * dev(x) ** 2),
        "ND + 1.0*dev^2": ("second", lambda x: ix.ndvi(x) + 1.0 * dev(x) ** 2),
        "ND * cos(dev)": ("second", lambda x: ix.ndvi(x) * np.cos(dev(x))),
        "ND + 0.3*(1-cos(2*dev))": ("second", lambda x: ix.ndvi(x) + 0.3 * (1 - np.cos(2 * dev(x)))),
        "(nir-red)/(nir+red+blue)": ("threeband", lambda x: (n(x) - r(x)) / (n(x) + r(x) + b(x))),
        "EVI without constant": ("threeband", lambda x: 2.5 * (n(x) - r(x)) / (n(x) + 6 * r(x) + 7.5 * b(x))),
        "nir*blue/red^2": ("threeband", lambda x: n(x) * b(x) / r(x) ** 2),
    }
    return lib


def patch_mean(fn):
    return lambda x: np.nanmean(fn(x).reshape(len(x), -1), axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--illumination", type=float, nargs=2, default=[0.6, 1.4])
    ap.add_argument("--out", default="adversarial_library")
    args = ap.parse_args()

    out = RUNS_DIR / args.out
    out.mkdir(parents=True, exist_ok=True)
    x = synthetic_patches(args.n, seed=0, illumination=tuple(args.illumination))
    lib = library(x)
    names = list(lib)
    fns = [patch_mean(fn) for _, fn in lib.values()]

    def f(t):
        return np.stack([g(t) for g in fns], axis=-1)

    scored = score(f, x, THRESHOLDS, n_boot=200)
    base = f(x)
    spread = base.std(axis=0)
    finite = {c: np.median(np.abs(f(x * c) - base), axis=0) / spread for c in SCALES}
    worst = np.max(np.stack([finite[c] for c in SCALES]), axis=0)

    rows = []
    for k, name in enumerate(names):
        group = lib[name][0]
        s = scored[k]
        called_nd = s["verdict"].startswith("ratio-type ND(nir,red)")
        invariant = worst[k] < 0.05
        want_nd = group == "member"
        rows.append({"function": name, "group": group, "battery_calls_it_ND(nir,red)": called_nd,
                     "should_be_called_ND(nir,red)": want_nd, "battery_correct": called_nd == want_nd,
                     "ratio_residual": round(s["ratio_residual"], 5), "direction": round(s["direction"], 4),
                     "best_class": s["best"],
                     **{f"finite_c{c}": round(float(finite[c][k]), 4) for c in SCALES},
                     "finite_scale_invariant": bool(invariant)})

    with open(out / "results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def count(group):
        g = [r for r in rows if r["group"] == group]
        return sum(r["battery_correct"] for r in g), len(g)

    lines = ["# V5-A · adversarial function library", "",
             f"{args.n} synthetic mixed-pixel patches, illumination factor U({args.illumination[0]}, "
             f"{args.illumination[1]}); battery thresholds {THRESHOLDS}. `finite c` columns are "
             "median |f(cx) - f(x)| / std(f): 0 for an exactly scale-invariant function.", "",
             "| Group | Battery correct |", "|---|---|"]
    for g in ("member", "first", "second", "threeband"):
        a, b_ = count(g)
        lines.append(f"| {g} | {a} / {b_} |")
    lines += ["", "| Function | Group | Called ND(nir,red)? | Should be? | Residual | Direction | Best class | "
              + " | ".join(f"finite c={c}" for c in SCALES) + " |", "|---|---|---|---|---|---|---|" + "---|" * len(SCALES)]
    for r in rows:
        lines.append(f"| {r['function']} | {r['group']} | {'yes' if r['battery_calls_it_ND(nir,red)'] else 'no'} | "
                     f"{'yes' if r['should_be_called_ND(nir,red)'] else 'no'} | {r['ratio_residual']:.5f} | "
                     f"{r['direction']:.4f} | {r['best_class']} | "
                     + " | ".join(f"{r[f'finite_c{c}']:.4f}" for c in SCALES) + " |")
    missed = [r["function"] for r in rows if not r["battery_correct"]]
    lines += ["", "Functions the battery gets wrong: " + (", ".join(missed) if missed else "none") + ".", ""]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
