"""Headless Isaac Sim session: Go2 under a body-velocity command (vx, vy, wz), with telemetry and video.

Isaac Sim must be imported after the `SimulationApp` exists, so every omni import is deferred to `Go2Session`.
The locomotion policy is the Go2 flat-terrain policy bundled with Isaac Sim (see docs/NOTES.md).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

POLICY_DT = 0.02  # one world step = one policy period (physics 0.005 s x decimation 4)


@dataclass
class State:
    t: float
    pos: np.ndarray  # world, m
    rot: np.ndarray  # base-to-world rotation matrix
    v_body: np.ndarray  # (vx, vy, vz) in the body frame
    w_body: np.ndarray  # angular velocity in the body frame
    q: np.ndarray  # joint positions, policy order
    qd: np.ndarray  # joint velocities
    tau: np.ndarray  # joint efforts
    lin_w: np.ndarray = None  # base linear velocity, world frame
    ang_w: np.ndarray = None  # base angular velocity, world frame

    @property
    def vel_cmd_space(self) -> np.ndarray:
        """(vx, vy, wz): the quantities the command controls."""
        return np.array([self.v_body[0], self.v_body[1], self.w_body[2]])


def quat_to_rot(q_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = q_wxyz
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _policy_spec(get_go2_spec, policy_run):
    """The bundled Go2 spec, or the same spec pointing at our own trained checkpoint (same 48-in / 12-out interface)."""
    if policy_run is None:
        return get_go2_spec()
    import hashlib

    from isaacsim.robot.policy.examples.spec import PolicyArtifact

    run = Path(policy_run).resolve()
    model = run / "exported" / "policy.pt"
    files = (model, run / "params" / "env.yaml", run / "io_descriptors" / "IO_descriptors.yaml")
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(f"policy run is missing {missing}; train with --export_io_descriptors and run play.py")
    sha = hashlib.sha256(model.read_bytes()).hexdigest()  # our own file: the digest pins it against later changes
    return get_go2_spec(engines={"physx": PolicyArtifact.from_files(*map(str, files), model_sha256=sha)}, name="go2_turn_in_place")


class Go2Session:
    def __init__(self, spawn=(0.0, 0.0, 0.5), video_size: tuple[int, int] | None = None, policy_run: str | Path | None = None):
        """`policy_run` is an Isaac Lab RSL-RL run folder holding a policy trained by `training/` (exported with
        play.py). None uses the policy bundled with Isaac Sim."""
        from isaacsim import SimulationApp

        self.app = SimulationApp({"headless": True})
        import omni.usd
        from pxr import Gf, UsdGeom

        import isaacsim.core.experimental.utils.stage as stage_utils
        from isaacsim.core.api import World
        from isaacsim.core.simulation_manager import IsaacEvents, SimulationManager
        from isaacsim.robot.policy.examples import RobotPolicyRunner, get_go2_spec
        from isaacsim.storage.native import get_assets_root_path

        self._spawn = tuple(spawn)
        self.world = World(stage_units_in_meters=1.0, physics_dt=0.005, rendering_dt=POLICY_DT)
        root = get_assets_root_path()
        stage_utils.add_reference_to_stage(
            usd_path=root + "/Isaac/Environments/Grid/default_environment.usd", path="/World/ground"
        )
        self.runner = RobotPolicyRunner(_policy_spec(get_go2_spec, policy_run), prim_path="/World/Go2", position=list(spawn))
        self.runner.spawn()

        self._rgb = None
        if video_size:
            import omni.replicator.core as rep

            cam = UsdGeom.Camera.Define(omni.usd.get_context().get_stage(), "/World/TrackCam")
            self._cam_xf = UsdGeom.XformCommonAPI(cam)
            self._cam_xf.SetRotate(Gf.Vec3f(90 - 19.5, 0, -45), UsdGeom.XformCommonAPI.RotationOrderXYZ)
            rp = rep.create.render_product("/World/TrackCam", video_size)
            self._rgb = rep.AnnotatorRegistry.get_annotator("rgb")
            self._rgb.attach([rp])
            self._Gf = Gf

        self.world.reset()
        self.cmd = np.zeros(3)
        self.link = self.hand = self._last_link = None
        self._base_path = self._find_base_path()
        self._ready = False
        self.frames: list[np.ndarray] = []
        SimulationManager.register_callback(self._on_physics, IsaacEvents.POST_PHYSICS_STEP)
        self.world.play()
        self.step()  # first physics callback initialises the policy

    # ------------------------------------------------------------------------------------------
    def _on_physics(self, dt, ctx) -> None:
        if not self._ready:
            self.runner.restart_from_default_state(self.cmd.tolist())
            self._ready = True
            return
        self.runner.step(dt, self.cmd.tolist())
        if self.link is not None:
            self._apply_link()

    @staticmethod
    def _find_base_path() -> str:
        import omni.usd
        from pxr import UsdPhysics

        for prim in omni.usd.get_context().get_stage().Traverse():
            path = str(prim.GetPath())
            if path.startswith("/World/Go2") and prim.GetName() == "base" and prim.HasAPI(UsdPhysics.RigidBodyAPI):
                return path
        raise RuntimeError("Go2 base rigid body not found under /World/Go2")

    def reset(self) -> None:
        """Return the robot to its spawn pose and default joint state."""
        self.cmd[:] = 0.0
        self._ready = False
        self.step()

    def state(self) -> State:
        art = self.runner.articulation
        pos, quat = (np.asarray(x, dtype=float).reshape(-1) for x in art.get_world_poses())
        lin, ang = (np.asarray(x, dtype=float).reshape(-1) for x in art.get_velocities())
        rot = quat_to_rot(quat)
        return State(
            t=float(self.world.current_time),
            pos=pos,
            rot=rot,
            v_body=rot.T @ lin,
            w_body=rot.T @ ang,
            q=np.asarray(art.get_dof_positions(), dtype=float).reshape(-1),
            qd=np.asarray(art.get_dof_velocities(), dtype=float).reshape(-1),
            tau=np.asarray(art.get_dof_efforts(), dtype=float).reshape(-1),
            lin_w=lin,
            ang_w=ang,
        )

    # stick link ---------------------------------------------------------------------------------
    def attach_stick(self, link, hand) -> None:
        """Attach a `StickLink` and a hand trajectory `hand(t) -> (position, velocity)` in the world frame.

        Each physics tick the stick force is applied to the robot's base link. When recording, the hand and stick
        are drawn. Per-policy-step wrench samples accumulate in `link_log`.
        """
        from isaacsim.core.experimental.prims import RigidPrim

        self.link, self.hand = link, hand
        self._base_rigid = RigidPrim(self._base_path)
        self.link_log: list[dict] = []
        self._last_link = None
        if self._rgb is not None:
            self._make_viz()

    def detach_stick(self) -> None:
        self.link = self.hand = self._last_link = None
        if self._rgb is not None:
            self._hide_viz()

    def _apply_link(self) -> None:
        s = self.state()
        p_h, v_h = self.hand(s.t)
        res = self.link.evaluate(s.pos, s.rot, s.lin_w, s.ang_w, np.asarray(p_h, float), np.asarray(v_h, float))
        self._base_rigid.apply_forces_and_torques_at_pos(
            forces=res.force_on_robot[None], positions=res.rest_point[None]
        )
        if hasattr(self.hand, "observe"):  # a reactive hand (SimulatedHuman) feels the stick force next tick
            self.hand.observe(res.force_on_hand)
        self._last_link = (s.t, np.asarray(p_h, float), res)

    def _make_viz(self) -> None:
        if getattr(self, "_viz", None):  # prims are created once and reused across attach/detach
            return
        import omni.usd
        from pxr import Gf, UsdGeom, Vt

        stage = omni.usd.get_context().get_stage()
        self._viz = {}
        for name, prim in (
            ("stick", UsdGeom.Cylinder.Define(stage, "/World/Stick")),
            ("hand", UsdGeom.Sphere.Define(stage, "/World/Hand")),
        ):
            prim.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(0.95, 0.45, 0.1) if name == "stick" else Gf.Vec3f(0.9, 0.1, 0.1)]))
            self._viz[name] = UsdGeom.Xformable(prim).AddTransformOp()
        UsdGeom.Cylinder(stage.GetPrimAtPath("/World/Stick")).CreateRadiusAttr(0.012)
        UsdGeom.Cylinder(stage.GetPrimAtPath("/World/Stick")).CreateHeightAttr(1.0)
        UsdGeom.Sphere(stage.GetPrimAtPath("/World/Hand")).CreateRadiusAttr(0.045)

    def _hide_viz(self) -> None:
        from pxr import Gf

        far = Gf.Matrix4d(1).SetTranslate(Gf.Vec3d(0, 0, -50))
        for op in self._viz.values():
            op.Set(far)

    def _update_viz(self) -> None:
        if self._last_link is None:
            return
        from pxr import Gf

        _, p_hand, _ = self._last_link
        s = self.state()
        start = self.link.mount_point(s.pos, s.rot)
        d = p_hand - start
        length = float(np.linalg.norm(d))
        if length < 1e-6:
            return
        rot = Gf.Rotation(Gf.Vec3d(0, 0, 1), Gf.Vec3d(*(d / length)))
        mid = Gf.Vec3d(*(start + d / 2))
        m = Gf.Matrix4d(1).SetScale(Gf.Vec3d(1, 1, length)) * Gf.Matrix4d(1).SetRotate(rot) * Gf.Matrix4d(1).SetTranslate(mid)
        self._viz["stick"].Set(m)
        self._viz["hand"].Set(Gf.Matrix4d(1).SetTranslate(Gf.Vec3d(*p_hand)))

    def fallen(self, s: State | None = None) -> bool:
        """Trunk tilted past ~60 degrees or lying on the ground. Base height is not used (the policy crouches)."""
        s = s or self.state()
        return bool(s.rot[2, 2] < 0.5 or s.pos[2] < 0.08)

    def step(self, cmd=None) -> None:
        """Advance one policy period (0.02 s) under `cmd`, capturing a frame if recording."""
        if cmd is not None:
            self.cmd[:] = cmd
        if self._rgb is not None:
            p = self.state().pos if self._ready else np.array(self._spawn)
            self._cam_xf.SetTranslate(self._Gf.Vec3d(float(p[0]) - 2.0, float(p[1]) - 2.0, float(p[2]) + 1.0))
        if self._rgb is not None and self.link is not None:
            self._update_viz()
        # World.step advances one physics tick (0.005 s) without rendering but a full render period
        # (0.02 s, four ticks) with rendering. Make both advance exactly one policy period.
        if self._rgb is None:
            for _ in range(4):
                self.world.step(render=False)
        else:
            self.world.step(render=True)
        if self.link is not None and self._last_link is not None:
            t, p_hand, res = self._last_link
            self.link_log.append(
                dict(t=t, hand=p_hand, delta=res.delta_base, f_hand=res.force_on_hand,
                     f_robot=res.force_on_robot, moment=res.mount_moment)
            )
        if self._rgb is not None:
            data = self._rgb.get_data()
            if data is not None and getattr(data, "size", 0):
                self.frames.append(np.asarray(data)[..., :3].copy())

    def save_video(self, path: str | Path, fps: int = 50) -> Path | None:
        import imageio.v2 as imageio

        frames, self.frames = self.frames[3:], []  # drop warm-up frames
        if not frames:
            return None
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(path, frames, fps=fps, macro_block_size=1)
        return path

    def close(self) -> None:
        self.app.close()
