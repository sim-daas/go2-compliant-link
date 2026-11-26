"""Link specs: a short string names a stick setting and optional controller, so a sweep is a list of strings.

    rigid | flexible | admittance                  base settings (admittance = flexible stick + admittance controller)
    flexible:k0.5:c2                               passive flexible stick with stiffness x0.5 and damping x2
    admittance:k2                                  k and c also work on admittance (they scale the stick)
    impedance                                      admittance plus restoring stiffness (heading returns to the path)
    impedance:ks25:kw5                             restoring stiffness override (surge N/m, yaw N m/rad)
    admittance:g2                                  admittance gain x2 (D and M divided by 2: same time constant)
    admittance:f10                                 force-limit stop at 10 N
"""

from __future__ import annotations

from dataclasses import replace

from go2_stick.control.admittance import AdmittanceController, AdmittanceParams
from go2_stick.link.stick import StickParams


def parse_link(spec: str):
    """Return `(StickParams, controller or None)`. Raises ValueError on an unknown name or modifier."""
    base, *mods = spec.split(":")
    if base == "rigid":
        params, ctrl = StickParams.rigid(), None
    elif base == "flexible":
        params, ctrl = StickParams.flexible(), None
    elif base == "admittance":
        params, ctrl = StickParams.flexible(), AdmittanceController(AdmittanceParams())
    elif base == "impedance":
        params, ctrl = StickParams.flexible(), AdmittanceController(AdmittanceParams(k_surge=50.0, k_yaw=10.0))
    else:
        raise ValueError(f"unknown link '{base}' in '{spec}'")
    ks, cs, gain, flim, k_over = 1.0, 1.0, 1.0, None, {}
    for m in mods:
        if m[:2] in ("ks", "kw") and ctrl is not None:
            k_over["k_surge" if m[:2] == "ks" else "k_yaw"] = float(m[2:])
        elif m[:1] == "k":
            ks = float(m[1:])
        elif m[:1] == "c":
            cs = float(m[1:])
        elif m[:1] == "g" and ctrl is not None:
            gain = float(m[1:])
        elif m[:1] == "f" and ctrl is not None:
            flim = float(m[1:])
        else:
            raise ValueError(f"unknown modifier '{m}' in '{spec}'")
    if ctrl is not None and (gain != 1.0 or flim is not None or k_over):
        a = replace(ctrl.p, **k_over)
        a = replace(a, m_surge=a.m_surge / gain, d_surge=a.d_surge / gain, m_yaw=a.m_yaw / gain, d_yaw=a.d_yaw / gain,
                    k_surge=a.k_surge / gain, k_yaw=a.k_yaw / gain,
                    force_limit=flim if flim is not None else a.force_limit)
        ctrl = AdmittanceController(a)
    if ks != 1.0 or cs != 1.0:
        params = StickParams(harness=params.harness, rest=params.rest, k=params.k * ks, c=params.c * cs)
    return params, ctrl
