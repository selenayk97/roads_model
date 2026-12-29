"""Three small checks for the road erosion model.

1. Rain depth is conserved by the sub-storm weights (L1).
2. Fines mass closes: the change in stored fines plus the export through the
   bottom and right edges is zero (M1).
3. Active-layer depth and fines mass are consistent, and continuous at the
   threshold Maf_crit, for equal and for unequal porosities (L2).

Run with pytest (python -m pytest roads_model/tests) or directly:
    python roads_model/tests/test_model_checks.py
Landlab, numpy and the roads_model utilities must be importable.
"""
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utilities.oft_params import substorm_bins  # noqa: E402

RHO_S = 2650.0
DITCH_COLS = 9


# --------------------------------------------------------------------------
# 1. rain depth is conserved
# --------------------------------------------------------------------------
def test_substorm_bins_conserve_rain_depth():
    for n in (5, 10):
        frac, p_prime = substorm_bins(n)
        assert np.isclose(frac.sum(), 1.0, atol=1e-12), f"n={n}: fractions sum to {frac.sum()}"
        assert np.isclose((frac * p_prime).sum(), 1.0, atol=1e-9), \
            f"n={n}: rain depth is {(frac * p_prime).sum()} of the daily total"
        assert np.all(np.diff(p_prime) > 0), f"n={n}: intensities should increase with bin"


# --------------------------------------------------------------------------
# helper: a small road grid with the real components
# --------------------------------------------------------------------------
def build(phi_c=0.35, phi_f=0.35, nrows=40, seed=0):
    from landlab.components import (
        DepressionFinderAndRouter,
        FlowAccumulator,
        OverlandFlowTransporter,
        TruckPassErosion,
    )
    from utilities.erodible_grid import Erodible_Grid

    np.random.seed(seed)
    S = 0.1
    ncols_road = 65
    ncols = ncols_road + DITCH_COLS
    center = int(np.ceil(ncols_road / 2 - 1 + DITCH_COLS))
    eg = Erodible_Grid(nrows=nrows, ncols=ncols, spacing=0.1475, full_tire=False,
                       long_slope=S, lat_slope=0.04, road_peak=center, ditch=True)
    mg, z, road_flag, n = eg()
    for name, v in (("active__depth", 0.019), ("surfacing__depth", 0.23), ("ballast__depth", 2.0)):
        mg.add_ones(name, at="node")[:] = v
    mg.at_node["Faf0"] = np.full(mg.number_of_nodes, 0.5)

    df = DepressionFinderAndRouter(mg, reroute_flow=True)
    df.map_depressions()
    fa = FlowAccumulator(mg, surface="topographic__elevation", flow_director="FlowDirectorD8")
    tpe = TruckPassErosion(mg, center, 7, False, truck_num=15, compression=3e-3,
                           u_ps=2.7e-4, porosity_c=phi_c, porosity_f=phi_f)
    oft = OverlandFlowTransporter(
        mg, porosity_c=phi_c, porosity_f=phi_f, d50=2.5e-5, d50_ditch=1e-3,
        longitudinal_slope=S, tau_c=0.071, tau_c_ditch=0.567, n_t_ditch=0.7,
        n_f_ditch=0.05, row=10, flow_accumulator=fa, depression_finder=df,
        ditch_treatment="dw")
    return mg, tpe, oft, fa, df, center


def set_rain(mg, fa, df, mm_per_hr):
    mg.at_node["water__unit_flux_in"] = np.ones(mg.number_of_nodes) * mm_per_hr * 2.77778e-7
    fa.accumulate_flow()
    df.map_depressions()


# --------------------------------------------------------------------------
# 2. fines mass closes
# --------------------------------------------------------------------------
def test_fines_mass_closes():
    mg, tpe, oft, fa, df, center = build()
    right_total = 0.0
    for day in range(3):
        tpe.run_one_step()
        set_rain(mg, fa, df, 60.0)           # heavy enough that sediment also leaves the right edge
        maf = mg.at_node["active__mass_fines"]
        M0 = maf.sum()
        oft.run_one_step(0.3)
        right_total += oft.right_by_row.sum()
        exported = oft.bottom_by_col.sum() + oft.right_by_row.sum()
        resid = (maf.sum() - M0) + exported
        assert oft.bottom_by_col.sum() > 0, "nothing left the bottom edge, so the check is not testing it"
        assert abs(resid) < 1e-9 * max(M0, 1.0), f"day {day}: mass leak {resid:.3e} kg"
    assert right_total > 0, "nothing left the right edge, so the check is not testing it"


# --------------------------------------------------------------------------
# 3. active-layer depth vs fines mass, and continuity at Maf_crit
# --------------------------------------------------------------------------
def expected_saf(maf, sac, phi_c, phi_f, area):
    """Fines depth: pore filling below Maf_crit, overfill above it."""
    maf_crit = phi_c * sac * (1 - phi_f) * RHO_S * area
    below = maf / (phi_c * (1 - phi_f) * RHO_S * area)
    above = maf / ((1 - phi_f) * RHO_S * area) + sac * (1 - phi_c)
    return np.where(maf > maf_crit, above, below), maf_crit


def _depth_check(phi_c, phi_f):
    mg, tpe, oft, fa, df, center = build(phi_c, phi_f)
    area = mg.dx * mg.dy
    road = mg.nodes[1:-1, DITCH_COLS:-1].flatten()
    sac = mg.at_node["active__depth_coarse"]
    saf = mg.at_node["active__depth_fines"]
    maf = mg.at_node["active__mass_fines"]
    pc = mg.at_node["phi_c_a"]
    pf = mg.at_node["phi_f_a"]
    set_rain(mg, fa, df, 0.0)               # no flow, so run_one_step only recomputes depths

    maf_crit = pc[road] * sac[road] * (1 - pf[road]) * RHO_S * area
    prev = None
    for mult in (0.5, 0.999, 1.0, 1.001, 1.5, 2.0):
        maf[road] = mult * maf_crit
        oft.run_one_step(1e-3)
        want, crit = expected_saf(maf[road], sac[road], pc[road], pf[road], area)
        assert np.allclose(saf[road], want, rtol=1e-9), \
            f"phi_c={phi_c}, phi_f={phi_f}, Maf = {mult} x Maf_crit: depth does not match the mass"
        if mult > 1.0:                       # round trip: depth back to mass
            back = (saf[road] - sac[road] * (1 - pc[road])) * (1 - pf[road]) * RHO_S * area
            assert np.allclose(back, maf[road], rtol=1e-9), "depth -> mass round trip fails"
        d = saf[road].mean()
        if prev is not None:
            assert d >= prev - 1e-12, "fines depth should not decrease as fines mass increases"
        prev = d
    # continuity: at the threshold the fines depth equals the coarse depth
    maf[road] = maf_crit
    oft.run_one_step(1e-3)
    assert np.allclose(saf[road], sac[road], rtol=1e-6), \
        f"phi_c={phi_c}, phi_f={phi_f}: depth jumps at Maf_crit"


def test_active_depth_matches_mass_equal_porosity():
    _depth_check(0.35, 0.35)


def test_active_depth_matches_mass_unequal_porosity():
    _depth_check(0.33, 0.28)


# --------------------------------------------------------------------------
if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS  {name}")
            except Exception as exc:        # report all, do not stop at the first
                failed += 1
                print(f"FAIL  {name}: {type(exc).__name__}: {exc}")
    sys.exit(1 if failed else 0)
