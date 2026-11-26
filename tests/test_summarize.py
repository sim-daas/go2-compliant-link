import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from summarize import render, summarize  # noqa: E402


def row(link, f, seed):
    base = dict(scenario="s", link=link, human_k="300.0", seed=str(seed), fell="0", rms_force=str(f), peak_force="1", hand_jerk="1",
                lag="nan", energy="1", hand_path_err="1", turn_time="nan", turn_frac="nan", trips="0")
    return base


def test_groups_by_link_and_reports_ci():
    rows = [row("a", 1.0, 0), row("a", 3.0, 1), row("b", 5.0, 0)]
    recs = {r["link"]: r for r in summarize(rows)}
    assert recs["a"]["n"] == 2 and recs["a"]["rms_force"][0] == 2.0 and recs["a"]["rms_force"][1] > 0
    assert recs["b"]["n"] == 1
    assert "| a | 300.0 | 2 |" in render(list(recs.values()))
