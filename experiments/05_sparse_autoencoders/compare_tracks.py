import argparse
import csv
import glob
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")

from rndvi.config import RUNS_DIR, THRESHOLDS


def verdicts(folder: str) -> dict:
    rows = []
    for f in sorted(glob.glob(str(RUNS_DIR / folder / "results*.csv"))):
        rows += list(csv.DictReader(open(f, encoding="utf-8")))
    out = {}
    for r in rows:
        if r["model"] != "trained":
            continue
        ratio_type = r["verdict"].startswith("ratio-type") and float(r["direction"]) >= THRESHOLDS["direction"]
        out[(r["target"], r["layer"])] = ("ratio-type" if ratio_type else "no",
                                          float(r["residual"]), float(r["test_r2"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    ap.add_argument("--out", default="track_comparison")
    args = ap.parse_args()

    A, B = verdicts(args.a), verdicts(args.b)
    shared = sorted(set(A) & set(B))
    if not shared:
        sys.exit(f"no overlapping (pair, layer) cells between {args.a} and {args.b}")

    diffs = [(k, A[k], B[k]) for k in shared if A[k][0] != B[k][0]]
    only_a = sorted(set(A) - set(B))
    only_b = sorted(set(B) - set(A))
    out = RUNS_DIR / args.out
    out.mkdir(parents=True, exist_ok=True)

    lines = [f"# Track comparison · {args.label_a} vs {args.label_b}", "",
             f"`{args.a}` vs `{args.b}`. {len(shared)} shared (pair, layer) cells; "
             f"**{len(diffs)} disagree**. Cells present in only one run: {len(only_a)} / {len(only_b)}.", ""]
    if diffs:
        lines += [f"| Pair | Layer | {args.label_a} | residual | {args.label_b} | residual |", "|---|---|---|---|---|---|"]
        for (pair, layer), a, b in diffs:
            lines.append(f"| {pair} | {layer} | {a[0]} | {a[1]:.3f} | {b[0]} | {b[1]:.3f} |")
    else:
        lines.append("The two tracks agree on every shared cell.")
    (out / f"{args.label_a}_vs_{args.label_b}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"{len(shared)} shared cells, {len(diffs)} disagreements")
    for (pair, layer), a, b in diffs:
        print(f"  {pair:6s} L{layer:<3} {args.label_a}: {a[0]:10s} r={a[1]:.3f}   {args.label_b}: {b[0]:10s} r={b[1]:.3f}")
    if only_a or only_b:
        print(f"  cells only in {args.label_a}: {len(only_a)}; only in {args.label_b}: {len(only_b)}")
    print(f"wrote {out / f'{args.label_a}_vs_{args.label_b}.md'}")


if __name__ == "__main__":
    main()
