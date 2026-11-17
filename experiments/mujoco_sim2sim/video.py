"""Headless video capture (EGL offscreen rendering) for verification runs."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio  # noqa: E402
import mujoco  # noqa: E402


class Recorder:
    """Collects frames from a tracking camera and writes an mp4.

    Call `capture(data)` once per control step; frames are kept at `fps` by sim time.
    """

    def __init__(self, model: mujoco.MjModel, fps: int = 30, size=(640, 480), distance=2.2, azimuth=135, elevation=-20):
        self.model, self.fps = model, fps
        self.renderer = mujoco.Renderer(model, height=size[1], width=size[0])
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        self.cam.trackbodyid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
        self.cam.distance, self.cam.azimuth, self.cam.elevation = distance, azimuth, elevation
        self.frames: list = []
        self._next = 0.0

    def capture(self, data: mujoco.MjData) -> None:
        if data.time + 1e-9 < self._next:
            return
        self.renderer.update_scene(data, camera=self.cam)
        self.frames.append(self.renderer.render().copy())
        self._next += 1.0 / self.fps

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(path, self.frames, fps=self.fps, macro_block_size=1)
        return path
