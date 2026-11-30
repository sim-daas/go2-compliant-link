"""Summarize a runs.csv: mean and 95% CI across seeds per (scenario, link, human stiffness).

Usage: python scripts/summarize.py results/m5/runs.csv [--md results/m5/summary.md]
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from go2_stick.metrics import mean_ci95

METRICS = ["rms_force", "peak_force", "hand_jerk", "lag", "energy", "hand_path_err", "turn_time", "turn_frac", "heading_err",
           "stop_dist", "trips"]


def summarize(rows: list[dict]):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["scenario"], r["link"], r["human_k"])].append(r)
    out = []
    for key, rs in groups.items():
        rec = dict(scenario=key[0], link=key[1], human_k=key[2], n=len(rs), falls=sum(int(r["fell"]) for r in rs))
        for m in METRICS:
            rec[m] = mean_ci95(np.array([float(r.get(m) or "nan") for r in rs]))  # older CSVs lack the newer columns
        out.append(rec)
    return out


def fmt(ci):
    mean, hw = ci
    return f"{mean:.2f}" if np.isnan(hw) else f"{mean:.2f} ± {hw:.2f}"


def render(recs) -> str:
    lines = []
    for sc in sorted({r["scenario"] for r in recs}):
        cols = [c for c in ("rms_force", "peak_force", "hand_jerk", "energy", "hand_path_err", "turn_time", "turn_frac",
                            "heading_err", "stop_dist", "trips")
                if not all(np.isnan(r[c][0]) for r in recs if r["scenario"] == sc)]  # drop columns with no data
        lines += [f"\n### {sc}\n", "| link | human k | n | falls | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 4)]
        for r in sorted((r for r in recs if r["scenario"] == sc), key=lambda r: (r["human_k"], r["link"])):
            lines.append(f"| {r['link']} | {r['human_k']} | {r['n']} | {r['falls']} | " + " | ".join(fmt(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", type=Path)
    ap.add_argument("--md", type=Path)
    a = ap.parse_args()
    with open(a.csv) as f:
        text = render(summarize(list(csv.DictReader(f))))
    print(text)
    if a.md:
        a.md.write_text(text + "\n")


if __name__ == "__main__":
    main()
