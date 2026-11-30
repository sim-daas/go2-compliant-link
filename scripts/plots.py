"""M7 plots from the experiment CSVs and per-run logs. Runs in the go2-stick env (no simulator).

Usage: python scripts/plots.py --runs results/m6/runs.csv results/m6b/runs.csv --logs results/m6/logs --out results/m7
Writes:
  metrics.png    RMS handle force, hand jerk, lag and robot energy per scenario and link (human k 300, mean ± 95% CI)
  stiffness.png  RMS handle force against human reaction stiffness, walking turns
  traces.png     handle force and robot heading over time for one walking-turn run per link
"""

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize import summarize  # noqa: E402

LINKS = {"rigid": ("Rigid", "#2a78d6"), "flexible": ("Passive flexible", "#eb6834"), "admittance": ("Admittance", "#1baf7a")}
SCEN = {"walk_turn_L": "Walk turn L", "walk_turn_R": "Walk turn R", "inplace_turn_L": "In-place L",
        "sudden_stop": "Sudden stop", "s_curve": "S-curve"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def style():
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
                         "axes.axisbelow": True, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
                         "legend.frameon": False, "savefig.dpi": 160})


def load(paths):
    """Rows of every CSV. Older runs (M6) lack heading_err; it is recomputed from their logs next to the CSV."""
    from go2_stick.metrics import heading_error
    from go2_stick.scenarios import nominal_trajectory

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_all import SCENARIOS

    rows = []
    for p in map(Path, paths):
        if not p.exists():
            continue
        with open(p) as f:
            for r in csv.DictReader(f):
                if not r.get("heading_err"):
                    log = p.parent / "logs" / f"{r['scenario']}_{r['link']}_{r['human_k'].removesuffix('.0')}_s{r['seed']}.npz"
                    if log.exists():
                        a = np.load(log)
                        tn, _, yn, _ = nominal_trajectory(SCENARIOS[r["scenario"]](), np.zeros(3), 0.0)
                        r["heading_err"] = str(heading_error(a["yaw"], np.interp(a["t"] - a["t"][0], tn, yn)))
                rows.append(r)
    return rows


def bar_panel(ax, recs, metric, label, scenarios):
    n = len(LINKS)
    w = 0.8 / n
    for j, (link, (name, color)) in enumerate(LINKS.items()):
        x, y, e = [], [], []
        for i, sc in enumerate(scenarios):
            r = recs.get((sc, link))
            if r is None or np.isnan(r[metric][0]):
                continue
            x.append(i + (j - (n - 1) / 2) * w)
            y.append(r[metric][0])
            e.append(0 if np.isnan(r[metric][1]) else r[metric][1])
        ax.bar(x, y, w * 0.9, color=color, label=name, yerr=e, error_kw=dict(ecolor=INK2, lw=0.8, capsize=2))
    ax.set_xticks(range(len(scenarios)), [SCEN[s] for s in scenarios])
    ax.set_title(label, loc="left", color=INK, fontsize=10)


def metrics_fig(rows, out, human_k="300.0"):
    recs = {(r["scenario"], r["link"]): r for r in summarize([r for r in rows if r["human_k"] == human_k and r["link"] in LINKS])}
    scenarios = [s for s in SCEN if any(k[0] == s for k in recs)]
    fig, axes = plt.subplots(3, 2, figsize=(11, 9))
    for ax, (m, lab) in zip(axes.flat, [("rms_force", "RMS handle force (N)"), ("peak_force", "Peak handle force (N)"),
                                        ("hand_jerk", "RMS hand jerk (m/s³)"),
                                        ("lag", "Hand lag behind robot heading (s), 90° turns only"),
                                        ("energy", "Robot joint energy (J)"),
                                        ("heading_err", "RMS heading error from the plan (rad)")]):
        bar_panel(ax, recs, m, lab, scenarios)
    axes[0, 0].legend(loc="upper right", ncols=3)
    fig.suptitle(f"Link comparison per scenario, simulated human k = {float(human_k):.0f} N/m, 5 seeds, mean ± 95% CI",
                 x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "metrics.png")
    plt.close(fig)


def stiffness_fig(rows, out):
    recs = {(r["scenario"], r["link"], float(r["human_k"])): r
            for r in summarize([r for r in rows if r["human_k"] != "prescribed" and r["link"] in LINKS])}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, sc in zip(axes, ("walk_turn_L", "walk_turn_R")):
        for link, (name, color) in LINKS.items():
            ks = sorted(k for s, l, k in recs if s == sc and l == link)
            if not ks:
                continue
            m = np.array([recs[(sc, link, k)]["rms_force"] for k in ks])
            ax.errorbar(ks, m[:, 0], yerr=m[:, 1], color=color, lw=2, marker="o", ms=6, capsize=2, label=name)
        ax.set_xscale("log")
        ax.set_xticks([100, 300, 1000], ["100", "300", "1000"])
        ax.set_xlim(80, 1300)
        ax.set_xlabel("Human reaction stiffness (N/m)")
        ax.set_title(SCEN[sc], loc="left", color=INK, fontsize=10)
    axes[0].set_ylabel("RMS handle force (N)")
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "stiffness.png")
    plt.close(fig)


def traces_fig(logs: Path, out, scenario="walk_turn_L", human_k="300", seed=5):
    fig, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    plan = None
    for link, (name, color) in LINKS.items():
        p = logs / f"{scenario}_{link}_{human_k}_s{seed}.npz"
        if not p.exists():
            continue
        a = np.load(p)
        t = a["t"] - a["t"][0]
        axes[0].plot(t, np.linalg.norm(a["f_hand"], axis=1), color=color, lw=1.5, label=name)
        yaw = np.unwrap(a["yaw"])
        axes[1].plot(t, np.degrees(yaw - yaw[0]), color=color, lw=2, label=name)
        if plan is None:  # planned heading: integrate the commanded path yaw rate (the controller's output is a["cmd"])
            from go2_stick.scenarios import nominal_trajectory, walk_turn

            sc = walk_turn(1 if scenario.endswith("L") else -1)
            tn, _, yn, _ = nominal_trajectory(sc, np.zeros(3), 0.0)
            plan = (tn, np.degrees(yn))
    if plan is not None:
        axes[1].plot(*plan, color=INK2, lw=1.2, ls="--", label="Planned")
    axes[0].set_ylabel("Handle force (N)")
    axes[0].set_title(f"{SCEN[scenario]}, human k = {human_k} N/m, seed {seed}", loc="left", color=INK, fontsize=10)
    axes[0].legend(loc="upper left", ncols=3)
    axes[1].set_ylabel("Robot heading change (deg)")
    axes[1].set_xlabel("Time from scenario start (s)")
    axes[1].legend(loc="upper left", ncols=4)
    fig.tight_layout()
    fig.savefig(out / "traces.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["results/m6/runs.csv", "results/m6b/runs.csv"])
    ap.add_argument("--logs", type=Path, default=Path("results/m6/logs"))
    ap.add_argument("--out", type=Path, default=Path("results/m7"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    style()
    rows = load(a.runs)
    metrics_fig(rows, a.out)
    stiffness_fig(rows, a.out)
    traces_fig(a.logs, a.out)
    print("wrote", *sorted(p.name for p in a.out.glob("*.png")))


if __name__ == "__main__":
    main()
