import numpy as np

from go2_stick.human.follower import HumanParams, SimulatedHuman

DT = 0.005
Z = np.zeros(3)


def step_path(amp=0.1):
    """Intended hand position jumps from 0 to `amp` along x at t = 0."""
    return lambda t: (np.array([amp if t >= 0 else 0.0, 0, 0]), Z)


def run(h, T, force=None):
    xs = []
    for _ in range(int(T / DT)):
        x, _ = h.step(DT, force)
        xs.append(x[0])
    return np.array(xs)


def start_at_zero(path, params):
    h = SimulatedHuman(params, path, t0=-DT)  # hand starts at the pre-step position 0
    return h


def test_step_overshoot_matches_theory():
    for zeta in (0.3, 0.5):
        p = HumanParams(wn=2 * np.pi * 2.0, zeta=zeta)
        x = run(start_at_zero(step_path(), p), 2.0) / 0.1
        theory = np.exp(-np.pi * zeta / np.sqrt(1 - zeta**2))
        assert abs((x.max() - 1) - theory) < 0.02


def test_step_peak_time_matches_theory():
    p = HumanParams(wn=2 * np.pi * 2.0, zeta=0.4)
    x = run(start_at_zero(step_path(), p), 2.0)
    wd = p.wn * np.sqrt(1 - p.zeta**2)
    assert abs((x.argmax() + 1) * DT - np.pi / wd) < 2 * DT


def test_step_settles_to_target():
    x = run(start_at_zero(step_path(), HumanParams()), 3.0)
    assert abs(x[-1] - 0.1) < 1e-3


def test_constant_force_gives_static_deflection():
    p = HumanParams.from_stiffness(200.0)
    h = SimulatedHuman(p, lambda t: (Z, Z))
    x = run(h, 4.0, force=np.array([10.0, 0, 0]))
    assert abs(x[-1] - 10.0 / 200.0) < 1e-3


def test_stiffer_human_yields_less():
    f = np.array([10.0, 0, 0])
    soft = run(SimulatedHuman(HumanParams.from_stiffness(100.0), lambda t: (Z, Z)), 4.0, f)[-1]
    stiff = run(SimulatedHuman(HumanParams.from_stiffness(2000.0), lambda t: (Z, Z)), 4.0, f)[-1]
    assert stiff < soft / 10


def test_callable_uses_observed_force():
    h = SimulatedHuman(HumanParams.from_stiffness(200.0), lambda t: (Z, Z))
    h.observe(np.array([10.0, 0, 0]))
    for i in range(1, 1001):
        x, _ = h(i * DT)
    assert abs(x[0] - 0.05) < 1e-3


def test_default_params_stable_at_physics_dt():
    assert HumanParams().explicit_stable(DT)
    assert not HumanParams.from_stiffness(1e6).explicit_stable(DT)


def test_noise_is_seeded_and_changes_motion():
    def final(seed, noise):
        h = SimulatedHuman(HumanParams(), lambda t: (Z, Z), noise=noise, seed=seed)
        return run(h, 1.0)[-1]

    assert final(1, 5.0) == final(1, 5.0)
    assert final(1, 5.0) != final(2, 5.0)
    assert final(1, 0.0) == 0.0
