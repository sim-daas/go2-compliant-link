"""M7 comparison video: rigid vs passive flexible vs admittance on the walking 90-degree turn, force trace overlaid.

Usage (Isaac Sim env): PYTHONPATH=src python scripts/make_video.py [--out results/m7/comparison.mp4]
Layout: a title card, one clip per link (camera view beside a live handle-force and heading trace), then all three
side by side. About 30 s at 25 fps. The simulated human, seed and late-turn draw are the same for every link.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_all import run_one  # noqa: E402

LINKS = {"rigid": ("Rigid stick", "#2a78d6"), "flexible": ("Passive flexible stick", "#eb6834"),
         "admittance": ("Flexible stick + admittance control", "#1baf7a")}
INK, INK2, BG = "#0b0b0b", "#52514e", "#fcfcfb"
FPS, STRIDE = 25, 2  # the sim records at 50 Hz; keep every 2nd frame for real-time playback at 25 fps
CAPTION = "Simulation only. The human is a spring-damper model; forces are proxies, not user-study data."


def record(sim, link, scenario, human_k, seed):
    _, log = run_one(sim, scenario, link, human_k, seed, noise=0.5)
    a = log.arrays()
    frames = sim.frames[-len(a["t"]):]
    sim.frames = []
    t = a["t"] - a["t"][0]
    yaw = np.unwrap(a["yaw"])
    return dict(frames=frames, t=t, f=np.linalg.norm(a["f_hand"], axis=1), yaw=np.degrees(yaw - yaw[0]))


def canvas(fig):
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


def title_card(plt, size, seconds, lines):
    fig = plt.figure(figsize=size, dpi=100, facecolor=BG)
    fig.text(0.06, 0.62, lines[0], fontsize=26, color=INK, weight="bold")
    for i, line in enumerate(lines[1:]):
        fig.text(0.06, 0.50 - 0.07 * i, line, fontsize=15, color=INK2)
    fig.text(0.06, 0.08, CAPTION, fontsize=11, color=INK2)
    img = canvas(fig)
    plt.close(fig)
    return [img] * int(seconds * FPS)


def trace_axes(fig, rect_f, rect_y, tmax, fmax):
    af = fig.add_axes(rect_f)
    ay = fig.add_axes(rect_y, sharex=af)
    for ax in (af, ay):
        ax.set_facecolor(BG)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e4e3df", lw=0.6)
        ax.tick_params(colors=INK2, labelsize=9)
    af.set_xlim(0, tmax)
    af.set_ylim(0, fmax)
    af.set_ylabel("Handle force (N)", color=INK2)
    ay.set_ylim(-5, 160)
    ay.set_ylabel("Heading change (deg)", color=INK2)
    ay.set_xlabel("Time (s)", color=INK2)
    ay.axhline(90, color=INK2, lw=1, ls="--")
    ay.text(0.02 * tmax, 94, "planned 90°", color=INK2, fontsize=8)
    af.tick_params(labelbottom=False)
    return af, ay


def single_clip(plt, size, run, name, color, others, tmax, fmax):
    """Camera on the left, live traces on the right; finished runs of the other links drawn faint for reference."""
    fig = plt.figure(figsize=size, dpi=100, facecolor=BG)
    aim = fig.add_axes([0.01, 0.10, 0.52, 0.80])
    aim.axis("off")
    fig.text(0.015, 0.93, name, fontsize=18, color=INK, weight="bold")
    fig.text(0.015, 0.04, CAPTION, fontsize=9, color=INK2)
    af, ay = trace_axes(fig, [0.61, 0.56, 0.37, 0.36], [0.61, 0.12, 0.37, 0.36], tmax, fmax)
    for o in others:
        af.plot(o["t"], o["f"], color=o["color"], lw=1, alpha=0.3)
        ay.plot(o["t"], o["yaw"], color=o["color"], lw=1.2, alpha=0.3)
    lf, = af.plot([], [], color=color, lw=1.8)
    ly, = ay.plot([], [], color=color, lw=2.2)
    readout = af.text(0.98, 0.92, "", transform=af.transAxes, ha="right", fontsize=11, color=INK)
    im = aim.imshow(run["frames"][0])
    out = []
    for i in range(0, len(run["frames"]), STRIDE):
        im.set_data(run["frames"][i])
        lf.set_data(run["t"][: i + 1], run["f"][: i + 1])
        ly.set_data(run["t"][: i + 1], run["yaw"][: i + 1])
        readout.set_text(f"{run['f'][i]:5.1f} N   heading {run['yaw'][i]:5.0f}°")
        out.append(canvas(fig))
    plt.close(fig)
    return out


def side_by_side(plt, size, runs, tmax, fmax):
    fig = plt.figure(figsize=size, dpi=100, facecolor=BG)
    ims, lines = [], []
    for j, (link, run) in enumerate(runs.items()):
        ax = fig.add_axes([0.005 + j * 0.333, 0.50, 0.325, 0.42])
        ax.axis("off")
        ims.append(ax.imshow(run["frames"][0]))
        fig.text(0.01 + j * 0.333, 0.94, LINKS[link][0], fontsize=13, color=INK, weight="bold")
    af, ay = trace_axes(fig, [0.07, 0.28, 0.88, 0.19], [0.07, 0.07, 0.88, 0.19], tmax, fmax)
    for link, run in runs.items():
        lines.append((af.plot([], [], color=LINKS[link][1], lw=1.6, label=LINKS[link][0])[0],
                      ay.plot([], [], color=LINKS[link][1], lw=2)[0]))
    af.legend(loc="upper left", ncols=3, frameon=False, fontsize=9)
    n = min(len(r["frames"]) for r in runs.values())
    out = []
    for i in range(0, n, STRIDE):
        for im, (lf, ly), run in zip(ims, lines, runs.values()):
            im.set_data(run["frames"][i])
            lf.set_data(run["t"][: i + 1], run["f"][: i + 1])
            ly.set_data(run["t"][: i + 1], run["yaw"][: i + 1])
        out.append(canvas(fig))
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("results/m7/comparison.mp4"))
    ap.add_argument("--scenario", default="walk_turn_L")
    ap.add_argument("--human-k", type=float, default=300.0)
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()

    from go2_stick.isaac.session import Go2Session

    sim = Go2Session(video_size=(640, 480))
    runs = {link: record(sim, link, a.scenario, a.human_k, a.seed) for link in LINKS}
    # SimulationApp.close() ends the process, so the simulator is closed only after the video is written

    import imageio.v2 as imageio
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    size = (12.8, 7.2)
    tmax = max(r["t"][-1] for r in runs.values())
    fmax = 1.1 * max(r["f"].max() for r in runs.values())
    frames = title_card(plt, size, 3.0, ["Go2 guiding a simulated hand through a stick",
                                         "Walking 90° left turn at 0.4 m/s; the person takes the corner late",
                                         "Rigid stick  ·  passive flexible stick  ·  flexible stick + admittance control",
                                         f"Simulated hand reaction stiffness {a.human_k:.0f} N/m, seed {a.seed}"])
    done = []
    for link, run in runs.items():
        frames += single_clip(plt, size, run, LINKS[link][0], LINKS[link][1], done, tmax, fmax)
        frames += [frames[-1]] * FPS  # hold the last frame for 1 s
        done.append(dict(run, color=LINKS[link][1]))
    frames += title_card(plt, size, 1.5, ["All three together", "Same seed and the same late turn for each link"])
    frames += side_by_side(plt, size, runs, tmax, fmax)
    frames += [frames[-1]] * (2 * FPS)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(a.out, frames, fps=FPS, macro_block_size=1)
    print(f"wrote {a.out}: {len(frames) / FPS:.1f} s", flush=True)
    sim.close()


if __name__ == "__main__":
    main()
