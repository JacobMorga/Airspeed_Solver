"""
AI_Testing sweeps: motor Kv / winding / prop studies built on solver.py (unchanged).

Run from the Airspeed_Solver folder:

    python ai_testing/sweeps.py

Everything is solved with solver.residuals, so the physics is exactly the
12-equation system. This file only adds:
  * multi-start solving and a physical-root filter (the single default initial
    guess in solver.py fails or lands on a non-physical root for many inputs),
  * motor winding laws fitted to published datasheet points,
  * current-limited "what Kv loads the battery to X amps" searches,
  * trust flags computed from the solver outputs.

CSV output goes to ai_testing/out/.
"""

from __future__ import annotations

import csv
import dataclasses as dc
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, root

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

from prop_model import load_prop  # noqa: E402
from solver import (  # noqa: E402
    MPS_TO_MPH,
    UNKNOWN_NAMES,
    Params,
    _derived,
    load_config,
    residuals,
    solve,
    validity_warnings,
)

BASE_YAML = REPO / "configs" / "ai_testing_12s.yaml"
PROP_DIR = REPO.parent / "prop_data"
OUT_DIR = HERE / "out"
PROPS = ("5x11E", "7x11E", "7x15E")

# APC published limit for Thin Electric (E) props: max RPM = 145,000 / diameter [in]
APC_E_RPM_LIMIT = {"5x11E": 145000 / 5, "7x11E": 145000 / 7, "7x15E": 145000 / 7}

# ---------------------------------------------------------------------------
# Motor families: published datasheet points (Kv, Rm [ohm], I0 [A] at 10 V)
# ---------------------------------------------------------------------------
MOTOR_DATA = {
    # T-Motor Velox V3115, 113 g. 10 s peak current: 41 / 62 / 83 / 83.6 A
    "V3115": [(400, 0.14538, 0.59), (640, 0.06713, 1.10), (900, 0.03808, 1.57), (1050, 0.03384, 1.79)],
    # T-Motor Velox V3120, 148 g. 10 s peak current: 68.9 / 79.4 A
    "V3120": [(500, 0.07635, 0.95), (700, 0.04059, 1.35)],
}


@dc.dataclass(frozen=True)
class WindingLaw:
    """Rm = a / Kv^2 + b (copper scales with turns^2, b = leads), I0 = k0 * Kv."""

    name: str
    a: float
    b: float
    k0: float

    def Rm(self, Kv: float) -> float:
        return self.a / Kv**2 + self.b

    def I0(self, Kv: float) -> float:
        return self.k0 * Kv


def fit_winding_law(name: str) -> WindingLaw:
    pts = MOTOR_DATA[name]
    A = np.array([[1.0 / kv**2, 1.0] for kv, _, _ in pts])
    y = np.array([rm for _, rm, _ in pts])
    (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
    k0 = float(np.mean([i0 / kv for kv, _, i0 in pts]))
    return WindingLaw(name, float(a), float(b), k0)


# ---------------------------------------------------------------------------
# Building parameter sets
# ---------------------------------------------------------------------------
_PROP_CACHE: dict[str, object] = {}


def prop(name: str):
    if name not in _PROP_CACHE:
        _PROP_CACHE[name] = load_prop(PROP_DIR / f"{name}_analysed.json")
    return _PROP_CACHE[name]


def with_motor(p: Params, Kv: float, Rm: float, I0: float) -> Params:
    Kt = 60.0 / (2.0 * math.pi * Kv)
    return dc.replace(p, Kv=Kv, Kt=Kt, Ke=Kt, Rm=Rm, I0=I0)


def with_mass(p: Params, mass_kg: float) -> Params:
    return dc.replace(p, mass_kg=mass_kg, W=mass_kg * 9.80665)


# ---------------------------------------------------------------------------
# Robust solve
# ---------------------------------------------------------------------------
def _guess(p: Params, v: float, J: float) -> np.ndarray:
    """Self-consistent starting point for a chosen airspeed and advance ratio."""
    d, c75 = p.prop.diameter_m, p.prop.chord_75R_m
    D = 0.5 * p.rho * v**2 * p.CdA
    T = math.hypot(p.W, D)
    phi = math.atan2(p.W, D)
    v_ax = v * math.cos(phi)
    n = v_ax / (J * d)
    Re = p.rho * c75 * v / p.mu
    CP = max(p.prop.cp(J, Re), 0.01)
    I_m = p.I0 + CP * p.rho * n**2 * d**5 / (2.0 * math.pi * p.Kt)
    I_bat = p.N * p.DC * I_m / p.eta_bus
    V_term = p.Voc - I_bat * p.Rbat
    return np.array([Re, v, phi, D, T, v_ax, J, n, V_term, I_bat, p.DC * V_term, I_m])


def is_physical(state: dict[str, float], derived: dict, p: Params) -> bool:
    """Thrusting, power-absorbing, forward-flying solution."""
    return (
        state["v"] > 1.0
        and state["n"] > 1.0
        and state["I_m"] > p.I0
        and state["V_term"] > 0.0
        and derived["CT"] > 0.0
        and derived["CP"] > 0.0
        and 0.0 < derived["eta_p"] < 1.0
        and 0.0 < derived["eta_m"] < 1.0
    )


def robust_solve(p: Params) -> dict:
    """
    Returns a result dict like solver.solve plus:
      default_ok  : did solver.solve (single default guess) find this same physical root?
      n_roots     : number of distinct physical roots found by multi-start
    """
    default = solve(p)
    default_phys = default["success"] and is_physical(default["state"], default["derived"], p)

    roots: list[np.ndarray] = []
    if default_phys:
        roots.append(np.array([default["state"][k] for k in UNKNOWN_NAMES]))

    J_zero = p.prop.pitch_m / p.prop.diameter_m  # rough zero-thrust advance ratio
    for v0 in (40.0, 70.0, 100.0, 130.0, 160.0, 200.0):
        for jf in (0.6, 0.8):
            sol = root(lambda x: residuals(x, p), _guess(p, v0, jf * J_zero), method="hybr")
            if not sol.success or np.linalg.norm(residuals(sol.x, p)) > 1e-6:
                continue
            state = {k: float(sol.x[i]) for i, k in enumerate(UNKNOWN_NAMES)}
            if not is_physical(state, _derived(state, p), p):
                continue
            if not any(abs(r[1] - sol.x[1]) < 1e-3 * abs(sol.x[1]) for r in roots):
                roots.append(sol.x)

    if not roots:
        return {"success": False, "default_ok": False, "n_roots": 0, "params": p}

    x = max(roots, key=lambda r: r[1])  # report the fastest physical root
    state = {k: float(x[i]) for i, k in enumerate(UNKNOWN_NAMES)}
    return {
        "success": True,
        "state": state,
        "derived": _derived(state, p),
        "warnings": validity_warnings(state["J"], state["Re"], p.prop),
        "params": p,
        "default_ok": bool(default_phys and abs(default["state"]["v"] - state["v"]) < 1e-3 * state["v"]),
        "n_roots": len(roots),
    }


# ---------------------------------------------------------------------------
# Row extraction
# ---------------------------------------------------------------------------
def row(r: dict, **labels) -> dict:
    p: Params = r["params"]
    out = dict(labels)
    out.update(Kv=p.Kv, Rm_mohm=p.Rm * 1e3, I0_A=p.I0, Rbat=p.Rbat, CdA=p.CdA, mass_kg=p.mass_kg, Voc=p.Voc)
    if not r["success"]:
        out["solved"] = False
        return out
    s, d = r["state"], r["derived"]
    copper_W = s["I_m"] ** 2 * p.Rm
    out.update(
        solved=True,
        v_mph=d["v_mph"],
        v_mps=s["v"],
        rpm=d["n_rpm"],
        J=s["J"],
        Re=s["Re"],
        M_tip=d.get("M_tip", float("nan")),
        I_m=s["I_m"],
        I_bat=s["I_bat"],
        V_term=s["V_term"],
        V_cell=s["V_term"] / 12.0,
        V_m=s["V_m"],
        P_bat_kW=d["P_battery_W"] / 1e3,
        P_motor_in_W=s["V_m"] * s["I_m"],
        P_shaft_W=d["eta_m"] * s["V_m"] * s["I_m"],
        copper_W=copper_W,
        eta_p=d["eta_p"],
        eta_m=d["eta_m"],
        eta_bat=d["eta_bat"],
        C_rate=d.get("C_rate", float("nan")),
        thrust_N=s["T"],
        range_warnings=len(r["warnings"]),
        default_ok=r["default_ok"],
        n_roots=r["n_roots"],
    )
    return out


def write_csv(name: str, rows: list[dict]) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for r_ in rows:
        for k in r_:
            if k not in keys:
                keys.append(k)
    path = OUT_DIR / name
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r_ in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r_.items()})
    return path


# ---------------------------------------------------------------------------
# Studies
# ---------------------------------------------------------------------------
def kv_sweep(base: Params, law: WindingLaw, prop_name: str, kvs) -> list[dict]:
    rows = []
    for Kv in kvs:
        p = dc.replace(with_motor(base, Kv, law.Rm(Kv), law.I0(Kv)), prop=prop(prop_name))
        rows.append(row(robust_solve(p), prop=prop_name, family=law.name))
    return rows


def kv_for_battery_current(base: Params, law: WindingLaw, prop_name: str, I_cap: float,
                           lo: float = 300.0, hi: float = 2500.0) -> dict | None:
    """Kv at which the solved battery current equals I_cap (speed rises with Kv below it)."""

    def f(Kv: float) -> float:
        p = dc.replace(with_motor(base, Kv, law.Rm(Kv), law.I0(Kv)), prop=prop(prop_name))
        r = robust_solve(p)
        if not r["success"]:
            raise RuntimeError(f"no physical root at Kv={Kv:.0f} ({prop_name}, {law.name})")
        return r["state"]["I_bat"] - I_cap

    # bracket by marching up from lo so we stay on the first crossing
    grid = np.arange(lo, hi + 1, 50.0)
    prev_k, prev_f = None, None
    for k in grid:
        try:
            fk = f(float(k))
        except RuntimeError:
            prev_k = None
            continue
        if prev_k is not None and prev_f < 0.0 <= fk:
            Kv = brentq(f, prev_k, float(k), xtol=0.5)
            p = dc.replace(with_motor(base, Kv, law.Rm(Kv), law.I0(Kv)), prop=prop(prop_name))
            return row(robust_solve(p), prop=prop_name, family=law.name, I_cap=I_cap)
        prev_k, prev_f = float(k), fk
    return None


def fmt(r: dict) -> str:
    if not r.get("solved"):
        return f"{r.get('prop','')} Kv {r['Kv']:.0f}: no physical root"
    flag = ""
    if r["range_warnings"]:
        flag += " RANGE-WARN"
    if not r["default_ok"]:
        flag += " default-guess-miss"
    if r["n_roots"] > 1:
        flag += f" {r['n_roots']}-roots"
    return (
        f"{r.get('prop',''):6s} {r.get('family',''):6s} Kv {r['Kv']:6.0f} Rm {r['Rm_mohm']:5.1f} I0 {r['I0_A']:4.2f} | "
        f"{r['v_mph']:6.1f} mph  rpm {r['rpm']:6.0f}  J {r['J']:.2f}  Mtip {r['M_tip']:.2f} | "
        f"Im {r['I_m']:5.1f}  Ibat {r['I_bat']:5.1f} ({r['C_rate']:3.0f}C)  Vcell {r['V_cell']:.2f} | "
        f"Pmot {r['P_motor_in_W']:5.0f} W  Cu {r['copper_W']:4.0f} W  eta_p {r['eta_p']:.3f} eta_m {r['eta_m']:.3f}{flag}"
    )


def main() -> None:
    base = load_config(BASE_YAML)
    laws = {name: fit_winding_law(name) for name in MOTOR_DATA}

    print("Base:", BASE_YAML.name, f"DC={base.DC} Voc={base.Voc} Rbat={base.Rbat} CdA={base.CdA} "
          f"mass={base.mass_kg} rho={base.rho:.4f}")
    for law in laws.values():
        print(f"Winding law {law.name}: Rm = {law.a:.0f}/Kv^2 + {law.b*1e3:.1f} mohm,  I0 = {law.k0*1e3:.2f} mA per Kv")
        for kv, rm, i0 in MOTOR_DATA[law.name]:
            print(f"   check Kv {kv}: Rm fit {law.Rm(kv)*1e3:6.1f} vs datasheet {rm*1e3:6.1f} mohm, "
                  f"I0 fit {law.I0(kv):.2f} vs {i0:.2f} A")

    # --- Study 1: unconstrained Kv sweeps -------------------------------------------------
    kvs = list(range(400, 1601, 25))
    all_rows: list[dict] = []
    for rbat_label, rbat in (("user_0.020", 0.020), ("est_0.040", 0.040)):
        b = dc.replace(base, Rbat=rbat)
        for law in laws.values():
            for pn in PROPS:
                rows = kv_sweep(b, law, pn, kvs)
                for r_ in rows:
                    r_["rbat_case"] = rbat_label
                all_rows += rows
    path = write_csv("kv_sweep.csv", all_rows)
    solved = [r_ for r_ in all_rows if r_.get("solved")]
    print(f"\nStudy 1: {len(all_rows)} points, {len(solved)} with a physical root, "
          f"{sum(1 for r_ in solved if not r_['default_ok'])} of those missed by solver.py's default guess, "
          f"{sum(1 for r_ in solved if r_['n_roots'] > 1)} with more than one physical root, "
          f"{sum(1 for r_ in solved if r_['range_warnings'])} with J/Re range warnings -> {path.name}")

    print("\nUnconstrained fastest point per prop (V3115 law, Rbat 0.020) -- shows why a current limit is needed:")
    for pn in PROPS:
        best = max((r_ for r_ in solved if r_["prop"] == pn and r_["family"] == "V3115"
                    and r_["rbat_case"] == "user_0.020"), key=lambda r_: r_["v_mph"])
        print("  ", fmt(best))

    # --- Study 2: Kv that loads the battery to a current cap ------------------------------
    cap_rows: list[dict] = []
    for rbat_label, rbat in (("user_0.020", 0.020), ("est_0.040", 0.040)):
        b = dc.replace(base, Rbat=rbat)
        print(f"\nStudy 2: Kv that draws I_cap from the pack at DC={base.DC}  [Rbat={rbat}]")
        for I_cap in (150.0, 200.0, 250.0):
            print(f"  I_bat = {I_cap:.0f} A")
            for law in laws.values():
                for pn in PROPS:
                    r_ = kv_for_battery_current(b, law, pn, I_cap)
                    if r_ is None:
                        print(f"    {pn} {law.name}: no crossing found")
                        continue
                    r_["rbat_case"] = rbat_label
                    r_["rpm_over_apc_limit_pct"] = 100.0 * (r_["rpm"] / APC_E_RPM_LIMIT[pn] - 1.0)
                    cap_rows.append(r_)
                    print("    " + fmt(r_) + f"  rpm vs APC limit {r_['rpm_over_apc_limit_pct']:+.0f}%")
    write_csv("kv_at_current_cap.csv", cap_rows)

    # --- Study 3: real purchasable windings at fixed DC -----------------------------------
    print("\nStudy 3: datasheet motors as-is")
    real_rows: list[dict] = []
    for rbat_label, rbat in (("user_0.020", 0.020), ("est_0.040", 0.040)):
        b = dc.replace(base, Rbat=rbat)
        print(f"  [Rbat={rbat}]")
        for fam, pts in MOTOR_DATA.items():
            for kv, rm, i0 in pts:
                for pn in PROPS:
                    p = dc.replace(with_motor(b, kv, rm, i0), prop=prop(pn))
                    r_ = row(robust_solve(p), prop=pn, family=fam, rbat_case=rbat_label)
                    real_rows.append(r_)
                    print("    " + fmt(r_))
    write_csv("datasheet_motors.csv", real_rows)

    # --- Study 4: sensitivity of the candidate in the YAML --------------------------------
    candidate_sensitivity(base)


def section_re_solve(p: Params) -> dict:
    """
    Re-solve with Reynolds number based on blade section speed at 75% radius,
    sqrt(v_ax^2 + (0.75*pi*n*d)^2), instead of flight speed (solver P4).
    solver.py is not modified: P4 is the only place mu appears, so scaling mu by the
    speed ratio and iterating to consistency gives the same result.
    """
    r = robust_solve(p)
    factor = 1.0
    for _ in range(8):
        s = r["state"]
        d = p.prop.diameter_m
        factor = math.hypot(s["v_ax"], 0.75 * math.pi * s["n"] * d) / s["v"]
        r = robust_solve(dc.replace(p, mu=p.mu / factor))
    r["re_factor"] = factor
    return r


def candidate_sensitivity(base: Params) -> None:
    """One-at-a-time changes around the YAML candidate (motor + prop as written in the YAML)."""
    ref = robust_solve(base)
    v0 = ref["derived"]["v_mph"]
    print(f"\nStudy 4: sensitivity around the YAML candidate "
          f"({base.prop.model}, Kv {base.Kv:.0f}, Rm {base.Rm*1e3:.1f} mohm, I0 {base.I0} A, Rbat {base.Rbat})")
    print("  reference: " + fmt(row(ref, prop=base.prop.model)))

    cases: list[tuple[str, Params]] = [
        ("Rbat 0.020 (example yaml)", dc.replace(base, Rbat=0.020)),
        ("Rbat 0.030", dc.replace(base, Rbat=0.030)),
        ("Rbat 0.040 (est. 2 x HP Plus 2400)", dc.replace(base, Rbat=0.040)),
        ("Rbat 0.050 (est. 2 x HCL-RS 1600), Ah 1.6", dc.replace(base, Rbat=0.050, Ah_rating=1.6)),
        ("Voc 47.4 (3.95 V/cell, part-way through a run)", dc.replace(base, Voc=47.4)),
        ("CdA 0.004", dc.replace(base, CdA=0.004)),
        ("CdA 0.008", dc.replace(base, CdA=0.008)),
        ("mass 1.9 kg (packs + motors + frame)", with_mass(base, 1.9)),
        ("I0 x3 (iron loss at flight RPM)", with_motor(base, base.Kv, base.Rm, 3.0 * base.I0)),
        ("Rm x1.3 (hot copper)", with_motor(base, base.Kv, 1.3 * base.Rm, base.I0)),
        ("Kv -5%", with_motor(base, 0.95 * base.Kv, base.Rm, base.I0)),
        ("Kv +5%", with_motor(base, 1.05 * base.Kv, base.Rm, base.I0)),
        ("eta_bus 0.95", dc.replace(base, eta_bus=0.95)),
    ]
    rows = [row(ref, case="reference", prop=base.prop.model)]
    for label, p in cases:
        r = robust_solve(p)
        rr = row(r, case=label, prop=p.prop.model)
        rows.append(rr)
        if not rr.get("solved"):
            print(f"  {label:48s} no physical root")
            continue
        print(f"  {label:48s} {rr['v_mph']:6.1f} mph ({100*(rr['v_mph']/v0-1):+5.1f}%)  "
              f"Ibat {rr['I_bat']:5.1f} A ({rr['C_rate']:3.0f}C)  Im {rr['I_m']:5.1f} A  "
              f"Vcell {rr['V_cell']:.2f}  rpm {rr['rpm']:6.0f}  Mtip {rr['M_tip']:.2f}"
              f"{'  RANGE-WARN' if rr['range_warnings'] else ''}")

    rs = section_re_solve(base)
    rr = row(rs, case="Re from blade section speed", prop=base.prop.model)
    rows.append(rr)
    v = base.prop.validity
    print(f"  {'Re from blade section speed (x%.2f)' % rs['re_factor']:48s} {rr['v_mph']:6.1f} mph "
          f"({100*(rr['v_mph']/v0-1):+5.1f}%)  Ibat {rr['I_bat']:5.1f} A  Re {rr['Re']:.0f} "
          f"(fit range {v['Re_min']:.0f}-{v['Re_max']:.0f}){'  RANGE-WARN' if rr['range_warnings'] else ''}")
    write_csv("candidate_sensitivity.csv", rows)

    # same Re check for the other two props at their ~200 A windings
    for pn, kv in (("7x11E", 700.0), ("7x15E", 640.0)):
        law_rm = {700.0: 0.04059, 640.0: 0.06713}[kv]
        law_i0 = {700.0: 1.35, 640.0: 1.10}[kv]
        p = dc.replace(with_motor(base, kv, law_rm, law_i0), prop=prop(pn))
        a, b_ = robust_solve(p), section_re_solve(p)
        print(f"  Re check {pn} Kv {kv:.0f}: {a['derived']['v_mph']:.1f} -> {b_['derived']['v_mph']:.1f} mph, "
              f"Ibat {a['state']['I_bat']:.0f} -> {b_['state']['I_bat']:.0f} A, Re x{b_['re_factor']:.2f} = "
              f"{b_['state']['Re']:.0f} (fit max {p.prop.validity['Re_max']:.0f})"
              f"{'  RANGE-WARN' if b_['warnings'] else ''}")


if __name__ == "__main__":
    main()
