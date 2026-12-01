import csv
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.stdout.reconfigure(encoding="utf-8")
RUNS = ROOT / "runs_ilab" / "runs"
OUT = ROOT / "runs" / "claim_gate_audit"
NAMED = {"NDVI", "NDWI", "NDMI", "NBR", "NGRDI", "NBR2", "MNDWI"}
MODELS = {"tiny-TL": "probe_direction_tiny-tl_v4_layers", "100M-TL": "probe_direction_100m-tl_v4_layers",
          "300M-TL": "probe_direction_300m-tl_v3_layers", "300M": "probe_direction_300m_v4_layers",
          "600M-TL": "probe_direction_600m-tl_v4_layers", "600M": "probe_direction_600m_v4_layers"}
CALIB = {"tiny-TL": "calibration_v4_tiny-tl", "100M-TL": "calibration_v4_100m-tl",
         "300M-TL": "calibration_v3_FINAL_300m-tl", "300M": "calibration_v4_300m",
         "600M-TL": "calibration_v4_600m-tl", "600M": "calibration_v4_600m"}
TIE = 1e-6


def load(folder):
    rows = []
    for f in sorted((RUNS / folder).glob("results_*.csv")):
        if "eps_sweep" not in f.name:
            rows += list(csv.DictReader(open(f, encoding="utf-8")))
    return rows


def passes(x, tau, identity, ties_out):
    cutoff = tau * (1 - TIE) if ties_out else tau
    ok = (float(x["residual"]) < cutoff and float(x["test_r2"]) >= 0.5
          and float(x["direction"]) >= 0.9 and float(x["margin"]) > 0.1)
    if ok and identity:
        want = x["expected"].split(":")[-1]
        ok = x["verdict"].startswith("ratio-type") and want in x["verdict"]
    return ok


def shares(folder, identity, ties_out):
    rows = load(folder)
    tr = [x for x in rows if x["model"] == "trained" and x["layer"].isdigit()]
    un = [x for x in rows if x["model"].startswith("random")]
    out = {}
    for p in sorted({x["target"] for x in tr}):
        null = [float(x["residual"]) for x in un if x["target"] == p]
        if not null:
            continue
        tau = 0.9 * min(null)
        cells = [x for x in tr if x["target"] == p]
        out[p] = (sum(passes(x, tau, identity, ties_out) for x in cells), len(cells))
    return out


def calibrated(model):
    f = ROOT / "runs" / CALIB[model] / "pairs.csv"
    return {r["pair"]: tuple(map(int, r["claimable_x0.9"].split("/"))) for r in csv.DictReader(open(f, encoding="utf-8"))}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gates = {"as reported": (False, False), "pair identity enforced": (True, False),
             "identity + ties excluded": (True, True)}
    table = {g: {m: shares(f, *flags) for m, f in MODELS.items()} for g, flags in gates.items()}

    mismatch = []
    for m in MODELS:
        cal = calibrated(m)
        for p, v in table["as reported"][m].items():
            if p in cal and cal[p] != v:
                mismatch.append((m, p, cal[p], v))

    lines = ["# Claim gate audit", "",
             "Same readouts, same cutoffs, same untrained controls. Only the gate changes.", "",
             f"Reproduction check: the unmodified gate reproduces the published calibration counts in "
             f"{6 * 15 - len(mismatch)} of 90 cells" + (f"; differences: {mismatch}" if mismatch else "."), ""]
    for g in gates:
        t = table[g]
        cells = {m: (sum(n for n, _ in t[m].values()), sum(d for _, d in t[m].values())) for m in MODELS}
        lines += [f"## {g}", "", "| Variant | Claimable cells |", "|---|---|"]
        lines += [f"| {m} | {n} / {d} |" for m, (n, d) in cells.items()]
        pooled = {p: st.mean(t[m][p][0] / t[m][p][1] for m in MODELS if p in t[m]) for p in t["300M-TL"]}
        named = st.mean(v for p, v in pooled.items() if p in NAMED)
        unnamed = st.mean(v for p, v in pooled.items() if p not in NAMED)
        lines += ["", f"Pooled over six variants: named pairs **{named:.3f}**, unnamed pairs **{unnamed:.3f}**.", "",
                  "| Rank | Pair | Named | Pooled share | " + " | ".join(MODELS) + " |",
                  "|---|---|---|---|" + "---|" * len(MODELS)]
        for i, (p, v) in enumerate(sorted(pooled.items(), key=lambda kv: -kv[1]), 1):
            per = " | ".join(f"{t[m][p][0]}/{t[m][p][1]}" for m in MODELS)
            lines.append(f"| {i} | {p} | {'yes' if p in NAMED else '-'} | {v:.3f} | {per} |")
        lines.append("")

    rows = []
    for g in gates:
        for m in MODELS:
            for p, (n, d) in table[g][m].items():
                rows.append({"gate": g, "variant": m, "pair": p, "claimable": n, "layers": d})
    with open(OUT / "pairs_corrected.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
