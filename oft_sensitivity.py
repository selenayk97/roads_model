"""Headless sensitivity / ensemble runs of the road erosion model (checklist item M2).

`run_one(P)` repeats the physics of oft_Ditch.py without plots or GIFs and returns
daily budgets; the experiment below varies one setting at a time around the
baseline and repeats each with several seeds, in parallel. Settings live in
utilities/oft_params.py, so this script and oft_Ditch.py cannot disagree about defaults.

Run:  python oft_sensitivity.py            (the full experiment, results in output/sensitivity_<time>/)
      python oft_sensitivity.py --anchor   (one baseline run, to compare with oft_Ditch.py)

Check against the driver: `run_one(Params(spinup_days=0))` must give the same cutslope
export as oft_Ditch.py with spinup_days = 0 (same seed, same settings).
"""
import argparse
import dataclasses
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from utilities.oft_params import Params, substorm_bins  # noqa: E402

RAIN_GAUGES = ["RG_BISH05_mm", "RG_BISH12_mm", "RG_DEL0103_mm", "RG_KID1316_mm", "RG_KID46_mm",
               "RG_MEL05_mm", "RG_MEL14_mm", "RG_NASE0104_mm", "RG_NASE05i_mm", "RG_NEWS1920_mm"]
D50 = [0.00001, 0.000025, 0.000035, 0.000045, 0.0001, 0.001]          # [m]
TAU_C_JULIEN = [0.029, 0.071, 0.088, 0.106, 0.146, 0.567]            # [Pa]
DITCH = {"bare": (0.3, 0.50), "rk": (0.3, 0.0), "sg": (0.3, 0.25),   # treatment: (Manning n, initial fines fraction)
         "hg": (0.6, 1.0), "dw": (0.7, 1.0), "st": (0.6, 1.0)}


def run_one(P):
    """One model run for settings P. Returns daily series for the analysis window."""
    from landlab import RasterModelGrid  # noqa: F401  (ensures landlab is importable first)
    from landlab.components import (DepressionFinderAndRouter, FlowAccumulator,
                                    OverlandFlowTransporter, TruckPassErosion)
    from utilities.erodible_grid import Erodible_Grid

    t0 = time.time()
    np.random.seed(P.seed)

    # ---- rainfall ----
    gauge = RAIN_GAUGES[P.rain_gauge_idx]
    start_index = P.intensity_index - P.spinup_days
    if start_index < 0:
        raise ValueError("spinup_days reaches back before the start of the rainfall record")
    intensity_run = pd.read_csv(os.path.join(HERE, "input/WY2023_RG_daily_intensity.csv"))[gauge].iloc[start_index:].values
    dt_run = pd.read_csv(os.path.join(HERE, "input/WY2023_RG_daily_dt.csv"))[gauge].iloc[start_index:].values / 24
    n_days = P.run_duration + P.spinup_days
    frac_arr, p_prime_arr = substorm_bins(P.n_substorms)

    # ---- grid, as in oft_Ditch.py ----
    ditch_cols, ncols, center = P.ditch_cols, P.ncols, P.center
    eg = Erodible_Grid(nrows=P.nrows, ncols=ncols, spacing=P.cell_spacing, full_tire=P.full_tire,
                       long_slope=P.S, lat_slope=P.lat_slope, road_peak=center, ditch=True)
    mg, z, road_flag, _ = eg()
    road = np.where(road_flag == 1)[0]
    ditch = np.where(road_flag == 0)[0]
    z[road] += P.noise_amplitude * np.random.rand(len(z[road]))
    for name, v in (("active__depth", P.Sa_ini), ("surfacing__depth", P.Ss_ini), ("ballast__depth", P.Sb_ini)):
        mg.add_ones(name, at="node")[:] = v

    ditch_n, faf0_ditch = DITCH[P.ditch_treatment]
    faf0 = mg.at_node["Faf0"] = np.ones(mg.number_of_nodes)
    faf0[ditch] = faf0_ditch
    n_left, n_right = center - ditch_cols, ncols - 1 - center
    ramp_up, ramp_down = np.linspace(0.35, 0.75, n_left), np.linspace(0.75, 0.35, n_right)
    for k in range(n_left):
        faf0[mg.nodes[:, ditch_cols + k].flatten()] = ramp_up[k]
    for k in range(n_right):
        faf0[mg.nodes[:, center + k].flatten()] = ramp_down[k]

    # ---- components ----
    df = DepressionFinderAndRouter(mg, reroute_flow=True)
    df.map_depressions()
    fa = FlowAccumulator(mg, surface="topographic__elevation", flow_director="FlowDirectorD8")
    tpe = TruckPassErosion(mg, center, P.half_width, P.full_tire, truck_num=P.truck_num_ini,
                           F_sf0=P.F_sf0, F_bc0=P.F_bc0, scat_loss=P.scat_loss,
                           porosity_c=P.porosity_c, porosity_f=P.porosity_f, compression=P.compression,
                           u_ps=P.u_ps, phi_limit=P.phi_limit, long_var=None, long_var_amp=P.long_var_amp,
                           long_var_harmonics=P.long_var_harmonics, long_var_phases=P.long_var_phases)
    oft = OverlandFlowTransporter(mg, porosity_f=P.porosity_f, porosity_c=P.porosity_c,
                                  d50=D50[P.road_size_idx], d50_ditch=D50[P.ditch_size_idx],
                                  longitudinal_slope=P.S, tau_c=TAU_C_JULIEN[P.road_size_idx],
                                  tau_c_ditch=TAU_C_JULIEN[P.ditch_size_idx], n_c=P.n_c, n_f=P.n_f,
                                  n_t_ditch=ditch_n, n_f_ditch=P.ditch_grain_n, row=P.row,
                                  flow_accumulator=fa, depression_finder=df,
                                  ditch_treatment=P.ditch_treatment, reuse_hydrology=P.reuse_hydrology,
                                  dt_init=P.dt_init, slope_floor=P.slope_floor,
                                  integrator=P.integrator, min_slope=P.min_slope)

    # ---- daily loop ----
    ditch_out = np.zeros(n_days)        # columns 0..ditch_cols-1 of the bottom row
    rut_out = np.zeros(n_days)          # ditch edge to crown
    fill_out = np.zeros(n_days)         # beyond the crown plus the right edge
    ditch_in = np.zeros(n_days)         # road into ditch
    for i in range(n_days):
        tpe.run_one_step()
        intensity = intensity_run[i]
        if np.isnan(intensity) or intensity <= 0:
            continue                                         # dry day: only trucks run
        for j, storm_frac in enumerate(frac_arr):
            rain = p_prime_arr[j] * intensity * 2.77778e-7   # mm/hr -> m/s
            mg.at_node["water__unit_flux_in"] = np.ones(mg.number_of_nodes) * rain
            fa.accumulate_flow()
            df.map_depressions()
            oft.run_one_step(storm_frac * dt_run[i])
            b = oft.bottom_by_col
            ditch_out[i] += b[:ditch_cols].sum()
            rut_out[i] += b[ditch_cols:center + 1].sum()
            fill_out[i] += b[center + 1:].sum() + oft.right_by_row.sum()
            ditch_in[i] += oft.lat_total

    w = slice(P.spinup_days, None)
    cut = (ditch_out + rut_out)[w]
    rainy = (np.nan_to_num(intensity_run[:n_days]) > 0)[w]
    return dict(cutslope_daily=cut, fillslope_daily=fill_out[w], ditch_inflow_daily=ditch_in[w],
                cutslope_total=cut.sum(), fillslope_total=fill_out[w].sum(),
                ditch_inflow_total=ditch_in[w].sum(), rainy_days=int(rainy.sum()),
                maf_total=float(mg.at_node["active__mass_fines"].sum()), wall_s=time.time() - t0)


def _job(args):
    label, kwargs = args
    P = Params(**kwargs)
    r = run_one(P)
    return label, kwargs, r


# ---------------------------------------------------------------------------
# EXPERIMENT: one setting at a time around the baseline, same seeds for every
# setting (common random numbers), so differences are due to the setting.
# ---------------------------------------------------------------------------
BASE_SEEDS = list(range(10))        # baseline ensemble: shows run-to-run (seed) spread
OAT_SEEDS = list(range(5))          # each varied setting
VARIANTS = {                        # label -> settings that differ from the baseline
    "dt_init=1000": dict(dt_init=1000),
    "dt_init=2500": dict(dt_init=2500),
    "slope_floor=0.25": dict(slope_floor=0.25),
    "slope_floor=1.0": dict(slope_floor=1.0),
    "n_substorms=5": dict(n_substorms=5),
    "spinup_days=0": dict(spinup_days=0),
    "spinup_days=20": dict(spinup_days=20),
}


def build_jobs():
    jobs = [("baseline", dict(seed=s)) for s in BASE_SEEDS]
    for label, kw in VARIANTS.items():
        jobs += [(label, dict(kw, seed=s)) for s in OAT_SEEDS]
    return jobs


def parse_jobs(spec):
    """'dt_init=500:0-9,dt_init=250:0-4' -> [(label, {setting: value, seed: s}), ...]

    Each item is name=value[+name=value...]:seeds, where seeds is a range like 0-9 or a single number.
    """
    fields = {f.name: f.type for f in dataclasses.fields(Params)}
    jobs = []
    for item in spec.split(","):
        setting, seeds = item.split(":")
        over = {}
        for part in setting.split("+"):          # several settings at once: 'reuse_hydrology=True+dt_init=1000'
            name, value = part.split("=")
            cast = {"int": int, "float": float, "bool": lambda v: v == "True", "str": str}[fields[name].__name__ if not isinstance(fields[name], str) else fields[name]]
            over[name] = cast(value)
        lo, _, hi = seeds.partition("-")
        for seed in range(int(lo), int(hi or lo) + 1):
            jobs.append((setting, {**over, "seed": seed}))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", help="run only these, e.g. 'dt_init=500:0-9,dt_init=250:0-4' (instead of the full experiment)")
    ap.add_argument("--anchor", action="store_true", help="one baseline run with spinup_days=0, for comparison with oft_Ditch.py")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    if args.anchor:
        r = run_one(Params(spinup_days=0))
        print(f"cutslope total {r['cutslope_total']:.4f} kg | fillslope {r['fillslope_total']:.4f} | "
              f"ditch inflow {r['ditch_inflow_total']:.4f} | wall {r['wall_s']:.1f} s")
        return

    stamp = time.strftime("%Y%m%d_%H%M%S")
    outdir = os.path.join(HERE, "output", f"sensitivity_{stamp}")
    os.makedirs(outdir, exist_ok=True)
    jobs = parse_jobs(args.jobs) if args.jobs else build_jobs()
    print(f"{len(jobs)} runs on {args.workers} workers -> {outdir}", flush=True)
    rows, daily = [], {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for label, kw, r in ex.map(_job, jobs):
            rows.append(dict(setting=label, seed=kw["seed"], cutslope_kg=r["cutslope_total"],
                             fillslope_kg=r["fillslope_total"], ditch_inflow_kg=r["ditch_inflow_total"],
                             maf_total_kg=r["maf_total"], rainy_days=r["rainy_days"], wall_s=r["wall_s"]))
            daily[f"{label}|{kw['seed']}"] = r["cutslope_daily"]
            print(f"done {label} seed {kw['seed']}: cutslope {r['cutslope_total']:.2f} kg ({r['wall_s']:.0f} s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(outdir, "runs.csv"), index=False)
    np.savez(os.path.join(outdir, "cutslope_daily.npz"), **daily)
    print(f"saved {outdir}")


if __name__ == "__main__":
    main()
