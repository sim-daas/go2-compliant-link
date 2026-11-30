"""Run an Isaac Lab RSL-RL script (train.py or play.py) with the turn-in-place task registered.

Usage (env_isaaclab, from the repo root):
  python training/run_isaaclab.py train --task Go2Stick-Velocity-Flat-TurnInPlace-v0 --headless --num_envs 2048 \
      --export_io_descriptors --run_name turn
  python training/run_isaaclab.py play --task Go2Stick-Velocity-Flat-TurnInPlace-Play-v0 --headless --num_envs 16
Set ISAACLAB_DIR if Isaac Lab is not at ~/IsaacLab.
"""

import os
import runpy
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
script_dir = Path(os.environ.get("ISAACLAB_DIR", Path.home() / "IsaacLab")) / "scripts/reinforcement_learning/rsl_rl"
which = sys.argv.pop(1)
if which not in ("train", "play"):
    sys.exit("first argument must be 'train' or 'play'")
sys.path[:0] = [str(here), str(script_dir)]
import go2_turn_task  # noqa: E402,F401  (registers the gym ids)

sys.argv[0] = str(script_dir / f"{which}.py")
runpy.run_path(sys.argv[0], run_name="__main__")
