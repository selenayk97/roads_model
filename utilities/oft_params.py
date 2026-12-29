"""Run settings and rainfall discretization shared by oft_Ditch.py and oft_sensitivity.py."""
from dataclasses import dataclass, asdict  # noqa: F401  (asdict is re-exported)

import numpy as np


@dataclass(frozen=True)
class Params:
    """Every tunable setting of this run. Sizes and indices that follow from
    them (ncols, center, cell_area) are properties, so they cannot drift."""
    # run
    run_duration: int = 37            # [days] in the analysis window; ~4 months
    spinup_days: int = 10             # [days] run before the window so the start state is not the initial condition; 0 = none
    seed: int = 0
    intensity_index: int = 40         # first row of the analysis window in the rainfall files
    site_name: str = "MEL13"
    rain_gauge_idx: int = 6           # index into rain_gauge_list
    # site
    S: float = 0.1                    # longitudinal slope
    porosity_c: float = 0.35
    porosity_f: float = 0.35
    # initial layer depths [m]
    Sa_ini: float = 0.019
    Ss_ini: float = 0.23
    Sb_ini: float = 2
    # traffic
    truck_num_ini: int = 15
    # roughness
    n_c: float = 0.05
    n_f: float = 0.015
    # grain size / critical shear stress (indices into the lists below)
    road_size_idx: int = 1
    ditch_size_idx: int = 5
    ditch_grain_n: float = 0.05
    ditch_treatment: str = "dw"
    # grid (half tire width node spacing)
    cell_spacing: float = 0.1475      # [m]
    ditch_cols: int = 9
    nrows: int = 540
    ncols_road: int = 65
    row: int = 10                     # row used for cross-sections and node tracking
    half_width: int = 7
    full_tire: bool = False
    lat_slope: float = 0.04
    noise_amplitude: float = 0.003
    # numerics
    reuse_hydrology: bool = True      # True: route flow once per RK4 step (about 1.7x faster, a few % difference in results)
    dt_init: float = 1000             # [s] largest time step (5000 gave ~35% less export; 1000 is within ~6% of 250)
    min_slope: float = 1e-3           # [m/m] smallest slope used in the hydraulics (ditch depth ~ slope**(-3/13))
    integrator: str = "rk4"           # "rk4" or "euler" (forward Euler: one right-hand-side evaluation per step)
    slope_floor: float = 0.5          # road shear uses max(flooded slope, slope_floor * S); a tuning knob
    n_substorms: int = 10             # sub-storm bins per rainy day (10 or 5)
    # TruckPassErosion
    scat_loss: float = 8e-4
    compression: float = 3e-3
    u_ps: float = 2.7e-4
    phi_limit: float = 0.28
    F_sf0: float = 1
    F_bc0: float = 0.5
    long_var_amp: float = 0.05
    long_var_harmonics: tuple = (4, 5)
    long_var_phases: tuple = (0.0, 0.0)

    @property
    def ncols(self):                  # total columns, ditch included
        return self.ncols_road + self.ditch_cols

    @property
    def center(self):                 # crown column
        return int(np.ceil(self.ncols_road/2 - 1 + self.ditch_cols))

    @property
    def cell_area(self):
        return self.cell_spacing**2


# CDF edges of the 10 within-day rainfall bins (last edge is 1, so fractions sum to 1)
_EDGES_10 = np.array([0, .25, .50, .60, .656, .711, .767, .822, .878, .933, 1.0])


def substorm_bins(n_substorms=10):
    """Split a rainy day into `n_substorms` bins of an exponential intensity distribution.

    Returns (frac_arr, p_prime_arr): each bin's share of the day, and its mean
    intensity in units of the daily mean. frac_arr * p_prime_arr sums to 1, so the
    daily rain depth is conserved. 5 bins merge neighbouring pairs of the 10.
    """
    if n_substorms == 10:
        edges = _EDGES_10
    elif n_substorms == 5:
        edges = _EDGES_10[::2]
    else:
        raise ValueError("n_substorms must be 10 or 5")
    frac_arr = np.diff(edges)
    x_lo = -np.log1p(-edges[:-1])
    x_hi = np.append(-np.log1p(-edges[1:-1]), np.inf)

    def G(x):
        out = np.zeros_like(x, dtype=float)       # G(inf) = 0: the last bin has no upper term
        fin = np.isfinite(x)
        out[fin] = (x[fin] + 1)*np.exp(-x[fin])
        return out

    p_prime_arr = (G(x_lo) - G(x_hi)) / frac_arr
    assert np.isclose((frac_arr * p_prime_arr).sum(), 1.0)   # rain depth is conserved
    return frac_arr, p_prime_arr
