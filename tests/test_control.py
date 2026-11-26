import numpy as np
import pytest

from go2_stick.control.admittance import AdmittanceController, AdmittanceParams
from go2_stick.control.links import parse_link

DT = 0.02
V0 = (0.4, 0.0, 0.0)


def settle(c, f=0.0, mz=0.0, hf=0.0, n=400, v=V0):
    out = v
    for _ in range(n):
        out = c.update(DT, f, mz, hf, v)
    return out


def test_zero_force_passes_path_through():
    assert settle(AdmittanceController()) == V0


def test_steady_state_gain_is_one_over_d():
    p = AdmittanceParams()
    vx, _, _ = settle(AdmittanceController(p), f=-10.0, hf=10.0)
    assert np.isclose(vx, 0.4 - 10.0 / p.d_surge, atol=1e-3)


def test_time_constant_matches_m_over_d():
    p = AdmittanceParams(max_adm_v=10.0)
    c = AdmittanceController(p)
    tau, n = p.m_surge / p.d_surge, 0
    target = 5.0 / p.d_surge
    while c.v_adm < 0.632 * target:
        c.update(DT, 5.0, 0.0, 5.0, V0)
        n += 1
    assert abs(n * DT - tau) < 2 * DT


def test_yaw_channel_follows_moment():
    p = AdmittanceParams()
    _, _, wz = settle(AdmittanceController(p), mz=4.0, hf=8.0)
    assert np.isclose(wz, 4.0 / p.d_yaw, atol=1e-3)


def test_clamps():
    p = AdmittanceParams(force_limit=1e9)
    vx, _, wz = settle(AdmittanceController(p), f=1e4, mz=1e4)
    assert vx <= p.vx_range[1] and np.isclose(wz, p.max_adm_w)  # admittance clamp
    _, _, wz = settle(AdmittanceController(p), mz=1e4, v=(0.4, 0.0, 0.5))
    assert np.isclose(wz, p.wz_max)  # final clamp
    vx, _, _ = settle(AdmittanceController(p), f=-1e4)
    assert vx >= p.vx_range[0]


def test_turn_speed_floor():
    p = AdmittanceParams()
    vx, _, wz = settle(AdmittanceController(p), v=(0.1, 0.0, 0.5))
    assert wz > p.turn_wz_thresh and vx >= p.turn_floor_vx
    vx, _, _ = settle(AdmittanceController(p), v=(0.0, 0.0, 0.0))
    assert vx == 0.0  # no floor when going straight


def test_force_stop_latches_releases_and_counts():
    p = AdmittanceParams(force_limit=40.0)
    c = AdmittanceController(p)
    assert c.update(DT, 0, 0, 50.0, V0) == (0.0, 0.0, 0.0) and c.trips == 1
    assert c.update(DT, 0, 0, 30.0, V0) == (0.0, 0.0, 0.0)  # still above 20 N release level
    assert c.update(DT, 0, 0, 50.0, V0) == (0.0, 0.0, 0.0) and c.trips == 1  # no double count while latched
    assert c.update(DT, 0, 0, 10.0, V0)[0] > 0.0
    c.update(DT, 0, 0, 50.0, V0)
    assert c.trips == 2


def test_parse_link():
    p, c = parse_link("rigid")
    assert c is None and p.k[0] == 5000.0
    p, c = parse_link("flexible:k0.5:c2")
    assert c is None and np.isclose(p.k[1], 75.0) and np.isclose(p.c[1], 12.0)
    p, c = parse_link("admittance")
    assert isinstance(c, AdmittanceController) and p.k[0] == 300.0
    with pytest.raises(ValueError):
        parse_link("squishy")
    with pytest.raises(ValueError):
        parse_link("flexible:x3")


def test_no_turn_floor_for_in_place_path():
    p = AdmittanceParams()
    vx, _, wz = settle(AdmittanceController(p), v=(0.0, 0.0, 1.0))
    assert wz > p.turn_wz_thresh and vx == 0.0


def test_gain_and_force_limit_modifiers():
    _, c = parse_link("admittance:g2:f10")
    base = AdmittanceParams()
    assert np.isclose(c.p.d_surge, base.d_surge / 2) and np.isclose(c.p.m_surge / c.p.d_surge, base.m_surge / base.d_surge)
    assert c.p.force_limit == 10.0
    with pytest.raises(ValueError):
        parse_link("rigid:g2")


def test_stiffness_bounds_offset_and_returns():
    p = AdmittanceParams(k_surge=50.0, k_yaw=10.0, max_adm_v=10.0, max_adm_w=10.0, wz_max=10.0)
    c = AdmittanceController(p)
    settle(c, mz=4.0, hf=8.0, n=1000)
    assert np.isclose(c.th_adm, 4.0 / p.k_yaw, atol=1e-2)  # static deflection M/K
    settle(c, mz=0.0, hf=0.0, n=1500)
    assert abs(c.th_adm) < 1e-2  # relaxes back to the planned heading
    pure = AdmittanceController(AdmittanceParams())
    settle(pure, mz=4.0, hf=8.0, n=200)
    th = pure.th_adm
    settle(pure, mz=0.0, n=1000)
    assert pure.th_adm >= th  # K = 0: the offset never returns


def test_impedance_spec():
    _, c = parse_link("impedance:ks25:kw5")
    assert c.p.k_surge == 25.0 and c.p.k_yaw == 5.0
    _, c = parse_link("impedance:g2")
    assert np.isclose(c.p.k_yaw, 5.0)
    with pytest.raises(ValueError):
        parse_link("flexible:kw5")
