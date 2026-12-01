import argparse
import csv
import glob
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")

from rndvi.config import RUNS_DIR, THRESHOLDS

MULTS = (0.8, 0.9, 1.0, 1.1)


def read_rows(folder: str):
    rows = []
    for f in sorted(glob.glob(str(RUNS_DIR / folder / "results*.csv"))):
        rows += list(csv.DictReader(open(f, encoding="utf-8")))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True, help="results folder of the model under test")
    ap.add_argument("--positive", default=None, help="results folder of the known-answer control")
    ap.add_argument("--arch", default="", help="architecture label for the report")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rows = read_rows(args.probe)
    if not rows:
        sys.exit(f"no results in {args.probe}")
    pos = read_rows(args.positive) if args.positive else []
    out = RUNS_DIR / (args.out or f"calibration_v3_{args.arch or args.probe}")
    out.mkdir(parents=True, exist_ok=True)

    pairs = list(dict.fromkeys(r["target"] for r in rows))
    trained = [r for r in rows if r["model"] == "trained"]
    untrained = [r for r in rows if r["model"].startswith("random")]
    n_seeds = len({r["model"] for r in rows if r["model"].startswith("random")})

    table, lines = [], []
    for p in pairs:
        null = np.array([float(r["residual"]) for r in untrained if r["target"] == p])
        if null.size == 0:
            continue
        tau = 0.9 * null.min()
        tr = sorted(((int(r["layer"]) if r["layer"].isdigit() else -1), float(r["residual"]),
                     float(r["test_r2"]), float(r["direction"]), float(r["margin"]))
                    for r in trained if r["target"] == p)
        pos_vals = [float(r["residual"]) for r in pos if r["target"] == p and r["model"] == "trained"]
        valid = bool(pos_vals) and all(v < tau for v in pos_vals)

        def claimable(mult):
            t = mult * null.min()
            return [l for l, res, r2, d, m in tr
                    if res < t and r2 >= 0.5 and d >= THRESHOLDS["direction"] and m >= THRESHOLDS["margin"]]

        best = min(tr, key=lambda z: z[1]) if tr else None
        q = float((null < best[1]).mean()) if best else float("nan")
        row = {"arch": args.arch, "pair": p, "n_untrained": int(null.size), "untrained_min": round(float(null.min()), 4),
               "untrained_p05": round(float(np.percentile(null, 5)), 4), "untrained_median": round(float(np.median(null)), 4),
               "tau": round(tau, 4), "trained_best": round(best[1], 4) if best else None,
               "trained_best_layer": best[0] if best else None, "null_quantile_of_best": round(q, 4),
               "positive": ";".join(f"{v:.4f}" for v in pos_vals) or "none", "valid": valid,
               "verdict": ("untestable" if not valid else ("present" if claimable(0.9) else "absent")),
               **{f"claimable_x{m}": f"{len(claimable(m))}/{len(tr)}" for m in MULTS}}
        table.append(row)
        print(f"  {p:6s} tau {tau:.4f} (n={null.size})  best {row['trained_best']} @L{row['trained_best_layer']}  "
              f"null-q {q:.3f}  {row['verdict']:11s} " + "  ".join(f"x{m} {row[f'claimable_x{m}']}" for m in MULTS), flush=True)

    with open(out / "pairs.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)

    named = {"NDVI", "NDWI", "NDMI", "NBR", "NGRDI", "NBR2", "MNDWI"}
    lines = [f"# Calibration v3 · {args.arch or args.probe}", "",
             f"Probe folder `{args.probe}`; {n_seeds} untrained copies; "
             f"{'known-answer controls from `' + args.positive + '`' if args.positive else '**no known-answer controls yet**, so every pair is untestable by rule'}.",
             "", "tau = 0.9 x min(untrained residual) for that pair, as pre-registered. null-q is the share of "
             "untrained residuals below the trained model's best, so 0.000 means no untrained copy ever matched it. "
             "The x0.8 / x0.9 / x1.0 / x1.1 columns are claimable layers as the cutoff moves, which shows whether a "
             "verdict depends on the constant.", "",
             "| Pair | Named | tau | Untrained min / p05 / median | Trained best (layer) | null-q | Positive | Verdict | "
             + " | ".join(f"x{m}" for m in MULTS) + " |",
             "|---|---|---|---|---|---|---|---|" + "---|" * len(MULTS)]
    for r in table:
        lines.append(f"| {r['pair']} | {'yes' if r['pair'] in named else '—'} | {r['tau']} | "
                     f"{r['untrained_min']} / {r['untrained_p05']} / {r['untrained_median']} | "
                     f"{r['trained_best']} (L{r['trained_best_layer']}) | {r['null_quantile_of_best']} | "
                     f"{r['positive']} | {r['verdict']} | " + " | ".join(r[f"claimable_x{m}"] for m in MULTS) + " |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nwrote {out / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
