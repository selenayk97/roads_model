#%%
# IMPORT PACKAGES
# ==========================================================================
import os
import shutil
import sys
import time
import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import landlab
from landlab import RasterModelGrid, imshow_grid
from landlab.components import (
    OverlandFlowTransporter,
    FlowAccumulator,
    TruckPassErosion,
    DepressionFinderAndRouter,
)

np.set_printoptions(threshold=np.inf)

# Make `utilities` importable regardless of where this file lives or what
# directory the notebook/kernel's working directory happens to be. Adjust
# the number of ".." if you move this file to a different folder depth --
# each ".." goes up one directory level from THIS file's own location.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)
_historical_csv_confirmed = set()
from utilities.erodible_grid import Erodible_Grid
from utilities.oft_params import substorm_bins

#%% CONSTANTS/CONFIGURATION THAT DO NOT DEPEND ON RANDOM SEED
# ==========================================================================
# DEFAULT RANDOM SEED
# ==========================================================================
seed = 42
np.random.seed(seed)

# ==========================================================================
# PHYSICAL CONSTANTS
# ==========================================================================
rho_w=1000 #[kg/m^3]
rho_s=2650 #[kg/m^3]
g=9.81     #[m/s^2]

# ==========================================================================
# RUN DURATION (can be changed per realization)
# ==========================================================================
run_duration = 32 #[days]; ~4 months

# ==========================================================================
# MODEL RUN STARTING INDEX
# ==========================================================================
intensity_index = 39

# ==========================================================================
# SITE AND RAIN GAGE
# ==========================================================================
site_name = "BISH01"
rain_gage_list = ["RG_BISH05_mm","RG_BISH12_mm","RG_DEL0103_mm","RG_KID0105_mm",\
    "RG_KID1316_mm","RG_KID46_mm","RG_MEL05_mm","RG_MEL14_mm",\
    "RG_NASE0104_mm","RG_NASE05i_mm","RG_NEWS1920_mm", "RG_TOUT0405_mm"
    ]
rain_gage = rain_gage_list[0]

# all_data.csv names this gauge RG_NASE05 in some rows, but the rainfall files
# call it RG_NASE05i
RAIN_GAGE_ALIASES = {"RG_NASE05_mm": "RG_NASE05i_mm"}

# ==========================================================================
# SITE-SPECIFIC PARAMETERS
# ==========================================================================
#Call parameters from .csv file
all_data = pd.read_csv(os.path.join(PROJECT_ROOT, "input/all_data.csv"))
site_params = all_data.loc[all_data["Site"] == site_name].iloc[0]
S = site_params["S"]
porosity_c = 0.35
porosity_f = 0.35

# ==========================================================================
# RAINFALL INTENSITY AND DURATION
# ==========================================================================
rainfall_path_intensity = "input/WY2022_RG_daily_intensity.csv"
rainfall_path_dt = "input/WY2022_RG_daily_dt.csv"

# ==========================================================================
# INITIAL ROAD LAYER DEPTHS
# ==========================================================================
Sa_ini = 0.019 # active depth in m
Ss_ini = 0.23 # surfacing depth in m
Sb_ini = 2    # ballast depth in m

# ==========================================================================
# INITIALNUMBER OF TRUCK PASSES
# ==========================================================================
truck_num_ini = pd.read_csv(os.path.join(PROJECT_ROOT, "input/all_data.csv")).loc[all_data["Site"] == site_name,\
     "truck_num_ini"].values[0]

# ==========================================================================
# ROAD ROUGHNESS VALUES
# ==========================================================================
n_c = 0.05
n_f = 0.015

# ==========================================================================
# ROAD D50, D95, AND TAU_C
# ==========================================================================
d50 = [0.00001,0.000025,0.000035,0.000045, 0.0001, 0.001] #[m] 
tau_c_julien = [0.029, 0.071, 0.088, 0.106, 0.146, 0.567] #[Pa]
tau_c_03 = [0.005,0.012,0.017,0.022,0.049, 0.486] #[Pa]
tau_c_05 = [0.008,0.020,0.028,0.036,0.081, 0.809] #[Pa]

d50_road = d50[1]
tau_c_road = tau_c_julien[1]
d95=0.019 #[m]

#Define ditch specific parameters
ditch_n = None      #updated later
ditch_grain_n = 0.05       #update
d50_ditch=d50[5]
tau_c_ditch=tau_c_julien[5]
ditch_slope = S         #update
ditch_treatment = "dw"

# ==========================================================================
# GRID GEOMETRY
# ==========================================================================
cell_spacing = 0.1475 # cell width or length dimension in meters
cell_area = cell_spacing**2
ditch_cols = 9
nrows = 540 # number of rows in the grid
ncols_road = 65  # number of columns in the grid (with DITCH)
ncols = ncols_road + ditch_cols  # total number of columns in the grid (with DITCH)
row = 16
center = int(np.ceil(ncols_road/2-1+ditch_cols))
half_width = 7 
full_tire = False


#%% RAINFALL INTENSITY DISTRIBUTION FUNCTIONS & POISSON MODEL
# ==========================================================================
# SUBSTORM BINS (same as oft_Ditch.py): fraction of storm duration and
# intensity multiplier (relative to the storm mean) for each substorm
# ==========================================================================
frac_arr, p_prime_arr = substorm_bins(10)

# ==========================================================================
# STOCHASTIC RAINFALL GENERATOR (Poisson model)
# ==========================================================================
def create_array_poisson(size, zero_prob, lam, rng):
    """
    size      = length of array
    zero_prob = probability there is no rainfall on a given day
    lam       = mean of the Poisson distribution used for intensity
    rng       = a numpy.random.Generator (e.g. from np.random.default_rng(seed))
                -- passed explicitly so rainfall randomness can be
                controlled independently of other random draws (like the
                road-surface noise), instead of sharing the global
                np.random state with everything else.
    """
    is_zero = rng.random(size) < zero_prob
    arr = rng.poisson(lam, size=size)
    arr[is_zero] = 0
    return arr

# %% 

# ==========================================================================
# SINGLE-REALIZATION SIMULATION
# ==========================================================================
def run_realization(seed=seed, run_duration=run_duration,
                save_plots=False, verbose=True, return_grid=False,
                rainfall_source="historical", rain_seed=None, grid_seed=None,
                porosity_c=porosity_c, porosity_f=porosity_f,
                truck_num_ini=truck_num_ini, S=S, u_ps=2.7e-4, u_pb=2.3e-6,
                F_af0=0.50, F_sf0=1, F_bc0=0.5, scat_loss=8e-4, compression=3e-3,
                tau_c_road=tau_c_road, n_c=n_c, n_f=n_f, d50_road=d50_road,
                ditch_n=ditch_n, ditch_grain_n = ditch_grain_n, d50_ditch=d50_ditch,
                tau_c_ditch=tau_c_ditch, ditch_slope=ditch_slope, ditch_treatment=ditch_treatment,
                rain_zero_prob=0.6, rain_lam=7, rain_duration_mean=8, rain_gage=rain_gage, tot_sed=None,
                phi_limit=0.28, wy=None, total_trucks=None, site=site_name, rain_start=None, rain_end=None,
                historical_csv_path_intensity=rainfall_path_intensity, lat_slope=0.04,
                historical_csv_path_dt=rainfall_path_dt, k_detach=None):
    """
    Run one full realization of the road erosion model.

    Parameters
    ----------
    seed : int
        Default random seed for this realization, used for BOTH rainfall
        and grid noise unless rain_seed/grid_seed are given explicitly.
    run_duration : int
        Number of days to simulate.
    save_plots : bool
        If True, saves the daily diagnostic maps/images and builds GIFs, and
        also creates the initial DEM plot. Leave False for ensemble runs.
    verbose : bool
        If True, prints per-day rainfall/status messages.
    return_grid : bool
        If True, includes the Landlab grid object and a few extra arrays in
        the returned dict. Automatically turned on if save_plots=True.
    rainfall_source : "poisson" | "historical" | "equilibrium"
        Which rainfall generator to use. Only "poisson" varies with the seed.
    rain_seed : int, optional
        Seed for the rainfall random draws specifically. Defaults to `seed`.
    grid_seed : int, optional
        Seed for the road-surface noise specifically. Defaults to `seed`.
    porosity_c, porosity_f : float
        Coarse/fine sediment porosity, passed to both TruckPassErosion and
        OverlandFlowTransporter. Defaults match the module-level constants.
    truck_num_ini : float
        Number of truck passes per day, passed to TruckPassErosion. May be
        fractional (the leftover fraction is carried to later days).
    F_af0, F_sf0, F_bc0, scat_loss : float
        TruckPassErosion parameters (initial active-layer fines fraction,
        surfacing fines fraction, ballast coarse fraction, and scatter-loss
        rate). Defaults match what was previously hardcoded in the
        TruckPassErosion(...) call.
    tau_c_road, n_c, n_f, d50_road : float
        OverlandFlowTransporter parameters (critical shear stress, coarse
        and fine Manning's roughness, and median grain size). Defaults
        match the module-level constants.
    compression : float
        TruckPassErosion parameter: amount by which porosity decreases
        per truck pass, in layers where phi_c >= phi_limit (0.31).
    S : float
        Road/longitudinal slope gradient, used by both Erodible_Grid (to
        build the grid) and OverlandFlowTransporter. Defaults to the
        module-level value read from parameters_WY2024.csv for site_name.
    u_ps : float
        TruckPassErosion parameter -- pumping rate from the surfacing
        layer to the active layer, per truck pass [kg/truck].
    u_pb : float
        TruckPassErosion parameter -- pumping rate from the ballast layer
        to the surfacing layer, per truck pass [kg/truck].
    rain_zero_prob : float
        Probability a given day has no rainfall at all (rainfall_source=
        "poisson" only). Lower value = more days with rain.
    rain_lam : float
        Mean of the Poisson distribution used for rainfall intensity on
        rainy days [mm/hr] (rainfall_source="poisson" only).
    rain_duration_mean : float
        Mean of the Poisson distribution used for storm duration on rainy
        days [hr] (rainfall_source="poisson" only).
    F_af0 : float
        Has no effect: TruckPassErosion takes the initial active-layer fines
        fraction from the "Faf0" grid field, which is set below.
    ditch_n : float
        Has no effect, by decision: it is replaced by the value for
        `ditch_treatment` (bare/rk/sg 0.3, hg/st 0.6, dw 0.7), the same table
        as oft_Ditch.py. The `n_t` column in input/all_data.csv disagrees for
        bare (0.05) and sg (0.10) and is deliberately not used.
    k_detach : float or None
        OverlandFlowTransporter parameter: detachment coefficient of the road
        surface [s/m], which limits how fast fines are released. None (default)
        means no limit.
    historical_csv_path_intensity : str
        Path to the CSV file containing rainfall intensity data for the
        "historical" rainfall source. Every call prints the resolved path,
        the file's last-modified timestamp, and its column names/first few
        values -- use this to directly confirm which file and version is
        actually being read.
    historical_csv_path_dt : str
        Path to the CSV file containing storm duration data for the
        "historical" rainfall source. Every call prints the resolved path,
        the file's last-modified timestamp, and its column names/first few
        values -- use this to directly confirm which file and version is
        actually being read.

    Returns
    -------
    dict of results/summary arrays for this realization. Also includes the
    parameter values actually used, for traceability across a sweep.
    """
    return_grid = return_grid or save_plots
    if rain_seed is None:
        rain_seed = seed
    if grid_seed is None:
        grid_seed = seed

    # independent generator for rainfall -- does NOT touch the global
    # np.random state, so it can vary (or stay fixed) completely separately
    # from the grid noise below
    rng_rain = np.random.default_rng(rain_seed)

    # ==========================================================================
    # RAINFALL INTENSITY AND DURATION
    # ==========================================================================
    if rainfall_source == "historical":
        gage_col = str(np.atleast_1d(rain_gage)[0])
        if not gage_col.endswith('_mm'):
            gage_col += '_mm'
        gage_col = RAIN_GAGE_ALIASES.get(gage_col, gage_col)
        intensity = pd.read_csv(historical_csv_path_intensity, index_col=0, parse_dates=True)
        intensity_run_dur = intensity[gage_col].loc[rain_start:rain_end].values
        dt_hours = pd.read_csv(historical_csv_path_dt, index_col=0, parse_dates=True)
        dt_hours_run_dur = dt_hours[gage_col].loc[rain_start:rain_end].values

        # missing rain must not pass as a dry spell: NaN would skip transport
        # and return 0 kg of sediment
        n_missing = int((np.isnan(intensity_run_dur[:run_duration])
                         | np.isnan(dt_hours_run_dur[:run_duration])).sum())
        if n_missing:
            raise ValueError(f"{gage_col}: rainfall missing on {n_missing} of {run_duration} days")

    elif rainfall_source == "constant":
        # Constant-intensity run. Also identical every realization.
        intensity_run_dur = np.ones(run_duration) * 10
        dt_hours_run_dur = np.array([4 if x != 0 else 0 for x in intensity_run_dur])

    elif rainfall_source == "poisson":
        # stochastically generated rainfall run
        #   change the 3rd argument (lam) to change average intensity [mm/hr]
        #   change the first argument to rng_rain.poisson below to change
        #   average storm duration [hrs]
        intensity_run_dur = create_array_poisson(run_duration, rain_zero_prob, rain_lam, rng_rain)
        dt_hours_run_dur = np.array(
            [rng_rain.poisson(rain_duration_mean, 1).item() if x != 0 else 0 for x in intensity_run_dur]
        )

    else:
        raise ValueError(
            f"Unrecognized rainfall_source: {rainfall_source!r}. "
            f"Must be exactly 'historical', 'constant', or 'poisson' "
            f"(check for typos, extra whitespace, or wrong case)."
        )

    dt = np.array(dt_hours_run_dur) / 24  # convert dt to days

    # ==========================================================================
    # CREATE GRID; ADD FIELDS; ADD RANDOM NOISE
    # ==========================================================================
    # NOTE: Erodible_Grid (and the road-noise line below) rely on the
    # legacy global np.random state, not an injected Generator -- seeding
    # it here with grid_seed keeps this fully independent of rain_seed
    # above (which uses its own separate Generator, rng_rain).
    np.random.seed(grid_seed)
    
    eg = Erodible_Grid(nrows=nrows, ncols=ncols,\
    spacing=cell_spacing, full_tire=full_tire, \
    long_slope=S, lat_slope=lat_slope, road_peak=center, ditch=True)

    mg, z, road_flag, n = eg() 

    noise_amplitude=0.003
    road = np.where(road_flag==1)[0]
    ditch = np.where(road_flag==0)[0]

    random=np.random.rand(
        len(z[road])
    )
    z[road] += noise_amplitude * random

    active_depth = mg.add_ones('active__depth', at='node')
    active_depth *= Sa_ini
    surf_depth = mg.add_ones('surfacing__depth', at='node')
    surf_depth *= Ss_ini
    ball_depth = mg.add_ones('ballast__depth', at='node')
    ball_depth *= Sb_ini
    
    # ------ DEFINE GRADIENT FAF0 ------
    mg.at_node['Faf0'] = np.ones(mg.number_of_nodes)
    if ditch_treatment == "bare":
        ditch_n = 0.3
        mg.at_node['Faf0'][ditch] = 0.5
    elif ditch_treatment=="rk":
        ditch_n = 0.3
        mg.at_node['Faf0'][ditch] = 0
    elif ditch_treatment == "sg":
        ditch_n = 0.3
        mg.at_node['Faf0'][ditch] = 0.25
    elif ditch_treatment == "hg":
        ditch_n = 0.6
        mg.at_node['Faf0'][ditch] = 1
    elif ditch_treatment == "dw":
        ditch_n = 0.7
        mg.at_node['Faf0'][ditch] = 1
    elif ditch_treatment == "st":
        ditch_n = 0.6
        mg.at_node['Faf0'][ditch] = 1
    else:
        raise ValueError(
            f"Unrecognized ditch_treatment: {ditch_treatment!r}. "
            f"Must be one of 'bare', 'rk', 'sg', 'hg', 'dw', 'st'."
        )

    # crown-peaked ramp over the road columns, derived from the grid geometry
    n_left = center - ditch_cols          # columns ditch_cols .. center-1
    n_right = ncols - 1 - center          # columns center .. ncols-2
    ramp_up = np.linspace(0.35, 0.75, n_left)
    ramp_down = np.linspace(0.75, 0.35, n_right)
    for k, i in enumerate(range(ditch_cols, center)):
        mg.at_node['Faf0'][mg.nodes[:,i].flatten()] = ramp_up[k]
    for k, i in enumerate(range(center, ncols - 1)):
        mg.at_node['Faf0'][mg.nodes[:,i].flatten()] = ramp_down[k]

    # ------ LOCATION INDICES ------
    ruts = [mg.nodes[1:-1, center-half_width-3:center-4], mg.nodes[1:-1, center+5:center+half_width+4]]
    half_road = mg.nodes[1:-1, ditch_cols:center+1]          
    full_road = mg.nodes[1:-1, ditch_cols:-1].flatten() 

    #confirm the road indices/grid are correct
    def _cols(nodes):
        c = np.unique(np.asarray(nodes) % mg.number_of_node_columns)
        return f"cols {c.min()}-{c.max()} ({c.size} columns)"

    flag2d = road_flag.reshape(mg.shape)
    z2d = mg.at_node['topographic__elevation'].reshape(mg.shape)
    road_cols = np.where(flag2d.all(axis=0))[0]
    ditch_cols_found = np.where(~flag2d.any(axis=0))[0]
    mean_z = z2d[1:-1, :].mean(axis=0) - (mg.node_y.reshape(mg.shape)[1:-1, :]*S).mean(axis=0)  # remove the along-road slope

    if verbose:
        #crown should=center;ruts should have same # of cols;ditch nodes in full_road should be false
        print(f"Grid: {mg.number_of_node_rows} rows x {mg.number_of_node_columns} columns, dx = {mg.dx} m")
        print(f"Ditch columns:  {ditch_cols_found.min()}-{ditch_cols_found.max()}   lowest ditch column = {ditch_cols_found[np.argmin(mean_z[ditch_cols_found])]}")
        print(f"Road columns:              {road_cols.min()}-{road_cols.max()}")
        print(f"Crown (highest) column:    {road_cols[np.argmax(mean_z[road_cols])]}   | center = {center}")
        print(f"ruts[0] (left rut):        {_cols(ruts[0])}")
        print(f"ruts[1] (right rut):       {_cols(ruts[1])}")
        print(f"half_road: {_cols(half_road)}")
        print(f"full_road: {_cols(full_road)}| any ditch node in full_road: {bool((~road_flag[full_road]).any())}")
        print(f"Rows used by ruts/full_road: {ruts[0][0,0] // mg.number_of_node_columns}-{ruts[0][-1,0]\
            // mg.number_of_node_columns} | {full_road[0] // mg.number_of_node_columns}-{full_road[-1]\
            // mg.number_of_node_columns}")

    if save_plots:
        fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(3, 6))
        imshow_grid(mg, z, plot_name='Synthetic road', var_name='Elevation', var_units='m',\
            grid_units=('m', 'm'), cmap='terrain', color_for_closed='black', vmin=0, vmax=5)
        plt.xlabel('Road width (m)')
        plt.ylabel('Road length (m)')
        plt.tight_layout()
        plt.show()

    # ------ PRE-RUN VARIABLES, FOR LATER COMPARISON ------
    X = mg.node_x.reshape(mg.shape)
    Y = mg.node_y.reshape(mg.shape)
    Z = z.reshape(mg.shape)
    xsec_pre = mg.at_node['topographic__elevation'][mg.nodes[row,:].flatten()].copy()
    
    # ------ PREP ARRAYS/LISTS ------
    mask = road_flag
    intensity_arr=[]
    dt_arr = []
    dz_arr=[]
    dz_arr_cum = []

    sa_arr = np.zeros(run_duration)
    ss_arr = np.zeros(run_duration)
    sb_arr = np.zeros(run_duration)

    Ma = np.zeros(run_duration)
    Maf = np.zeros(run_duration)
    Mac = np.zeros(run_duration)
    Ms = np.zeros(run_duration)
    Msf = np.zeros(run_duration)
    Msc = np.zeros(run_duration)
    Mb = np.zeros(run_duration)
    Mbf = np.zeros(run_duration)
    Mbc = np.zeros(run_duration)

    mass_fillslope_rut_outflow = np.zeros(run_duration)
    mass_ditch_inflow = np.zeros(run_duration)
    mass_ditch_rut_outflow = np.zeros(run_duration)
    cutslope_mass = np.zeros(run_duration)
    
    mass_ditch_outflow = np.zeros(run_duration)   # kg/day the ditch could carry
    
    road_shear_frac_arr = np.zeros(run_duration)
    road_shear_cum_arr = np.zeros(run_duration)
    road_shear_i = np.zeros(full_road.size, dtype=bool)
    road_shear_cum = np.zeros(full_road.size, dtype=bool)

    avg_shear_stress_ruts = []
    avg_shear_stress_road = []
    avg_n_ruts = []
    avg_n_road = []
    tpe_load_ruts = []
    fs_avg_ruts = []
    fs_avg_road = []

    truck_num = 0 

    # ------ INITIALIZE LANDLAB COMPONENTS (fresh per realization) ------
    df = DepressionFinderAndRouter(mg, reroute_flow=True)
    df.map_depressions()

    fa = FlowAccumulator(
        mg,
        surface='topographic__elevation',
        flow_director="FlowDirectorD8",
        runoff_rate=intensity_run_dur[0] * 2.77778e-7 #16*2.77778e-7,
    )
    tpe = TruckPassErosion(
        mg, center, half_width,full_tire, 
        truck_num=truck_num_ini, F_sf0=F_sf0, 
        F_bc0=F_bc0, scat_loss=scat_loss, porosity_c=porosity_c, 
        porosity_f=porosity_f, compression=compression,
        u_ps=u_ps, u_pb=u_pb, phi_limit=phi_limit, long_var=None, long_var_amp=0.05,
        long_var_harmonics=(4, 5), long_var_phases=(0.0, 0.0),
    )

    oft = OverlandFlowTransporter(
        mg, porosity_f=porosity_f, porosity_c=porosity_c, 
        d50=d50_road, d50_ditch=d50_ditch, longitudinal_slope=S, 
        tau_c=tau_c_road, tau_c_ditch=tau_c_ditch,
        n_c=n_c, n_f=n_f, n_t_ditch=ditch_n, n_f_ditch=ditch_grain_n,
        row=row,flow_accumulator=fa, depression_finder=df,
        ditch_treatment=ditch_treatment, k_detach=k_detach,
    )

    # ------ MAIN LOOP BOOKKEEPING ------
    z_ini_cum = mg.at_node['topographic__elevation'].copy()
    Ma_ini_cum = mg.at_node['active__mass'].copy()
    Ms_ini_cum = mg.at_node['surfacing__mass'].copy()
    Mb_ini_cum = mg.at_node['ballast__mass'].copy()
    active_init = mg.at_node['active__depth'][full_road].copy()
    surfacing_init = mg.at_node['surfacing__depth'][full_road].copy()
    ballast_init = mg.at_node['ballast__depth'][full_road].copy()
    
    # ------ RUTS ONLY LAYER STATES (mean per rut node) ------
    rut_fields = {
        "Maf_ruts": "active__mass_fines",
        "Mac_ruts": "active__mass_coarse",
        "Msf_ruts": "surfacing__mass_fines",
        "Msc_ruts": "surfacing__mass_coarse",
        "Mbf_ruts": "ballast__mass_fines",
        "Mbc_ruts": "ballast__mass_coarse",
    }
    rut_series = {k: np.zeros(run_duration) for k in rut_fields}
    rut_ini = {k: np.nanmean(mg.at_node[f][ruts]) for k, f in rut_fields.items()}
    faf_ratio_ruts = np.zeros(run_duration)   # Saf:Sac, same quantity as the fine_frac map
    faf_ratio_ruts_ini = np.nanmean(mg.at_node['active__depth_fines'][ruts]
                                    / mg.at_node['active__depth_coarse'][ruts])

    if save_plots:
        # every plotting run gets its own folder; earlier runs are kept
        out_dir = os.path.join(PROJECT_ROOT, 'output',
                               time.strftime("%Y%m%d_%H%M%S") + f"_seed{seed}")
        os.makedirs(out_dir, exist_ok=True)

        fig = plt.figure(figsize=(12,6))
        Sac, Saf = mg.at_node['active__depth_coarse'], mg.at_node['active__depth_fines']
        fine_frac = np.where(Sac > 0, Saf/np.where(Sac > 0, Sac, 1.0), 1.0)
        mg.add_field('fine_frac', fine_frac, at='node', units='m-', clobber=True)
        plt.subplot(131)
        im = imshow_grid(mg,'fine_frac', var_name='Fine fraction', var_units='-', 
                        plot_name='Fine fraction in\nactive layer, t = 0 days',
                        grid_units=('m','m'), cmap='tab20b', vmin=0.2, vmax=1.2, shrink=0.9)
        plt.xlabel('Road width (m)')
        plt.ylabel('Road length (m)')

        plt.subplot(132)
        im = imshow_grid(mg,'drainage_area', var_name='Drainage area', 
                        plot_name='Drainage area, t = 0 days',
                        var_units='# of nodes', grid_units=('m','m'), 
                        cmap='viridis', vmin=0, vmax=8, shrink=0.9)
        plt.xlabel('Road width (m)')
        plt.ylabel('Road length (m)')

        plt.subplot(133)
        im = imshow_grid(mg,'surface_water__discharge', var_name='Surface water discharge', var_units='m^3/s', 
                        plot_name='Surface water discharge,\nt = 0 days',
                        grid_units=('m','m'), cmap='Blues', vmin=0, vmax=1e-5, shrink=0.9)
        plt.xlabel('Road width (m)')
        plt.ylabel('Road length (m)')

        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, 'plots_0_days.png'), \
            bbox_inches='tight', dpi=300)
        plt.close()

    # ==========================================================================
    # START MODEL LOOP
    # ==========================================================================
    start = time.time()
    for i in range(0, run_duration): # daily time step
        z_ini = mg.at_node['topographic__elevation'].copy()
        tpe.run_one_step()
        truck_num += tpe.truck_num
        intensity = intensity_run_dur[i]  # use the i-th day's intensity
        dt_day = dt[i] # use the i-th day's time step

        # ==========================================================================
        # NO RAINFALL
        # ==========================================================================
        if intensity <= 0:
            if verbose:
                print(f"Day {i}: No rainfall")
            rain_m_per_s = intensity * 2.77778e-7 # conversion to m/s
            mg.at_node['water__unit_flux_in'] = np.ones(mg.number_of_nodes) * rain_m_per_s
            fa.accumulate_flow()
            df.map_depressions()

            intensity_arr.append(0)
            dt_arr.append(0)

            dz = z - z_ini
            dz_arr.append(dz[full_road].sum())
            dz_cum = z - z_ini_cum
            dz_arr_cum.append(dz_cum[full_road].sum())

            road_shear_cum_arr[i] = road_shear_cum_arr[i-1]

            avg_shear_stress_ruts.append(0)
            avg_shear_stress_road.append(0)
            avg_n_ruts.append(np.nanmean(mg.at_node['total__roughness'][ruts]))
            avg_n_road.append(np.nanmean(mg.at_node['total__roughness'][full_road]))
            fs_avg_ruts.append(np.nanmean(mg.at_node['shear_stress__partitioning'][ruts]))
            fs_avg_road.append(np.nanmean(mg.at_node['shear_stress__partitioning'][full_road]))
            tpe_load_ruts.append((tpe.sed_added[full_road]).sum())
            
            sa_arr[i] = np.sum(mg.at_node['active__depth'][full_road])
            ss_arr[i] = np.sum(mg.at_node['surfacing__depth'][full_road])
            sb_arr[i] = np.sum(mg.at_node['ballast__depth'][full_road])
            Ma[i] = np.sum(mg.at_node['active__mass'])
            Maf[i] = np.sum(mg.at_node['active__mass_fines'])
            Mac[i] = np.sum(mg.at_node['active__mass_coarse'])
            Ms[i] = np.sum(mg.at_node['surfacing__mass'])
            Msf[i] = np.sum(mg.at_node['surfacing__mass_fines'])
            Msc[i] = np.sum(mg.at_node['surfacing__mass_coarse'])
            Mb[i] = np.sum(mg.at_node['ballast__mass'])
            Mbf[i] = np.sum(mg.at_node['ballast__mass_fines'])
            Mbc[i] = np.sum(mg.at_node['ballast__mass_coarse'])
            
            # oft._Maf_plot.append(mg.at_node['active__mass_fines'][mg.nodes[row, :]]/mg.at_node['active__mass_coarse'][mg.nodes[row, :]])
            # oft._t_plot.append(86400)
        # ==========================================================================
        # RAINFALL
        # ==========================================================================
        else:
            intensity_arr.append(intensity)
            if verbose:
                print(f"Day {i}: Average Intensity = {intensity:.2f} mm/hr")
            dt_arr.append(dt_day)
            if verbose:
                print(f"Day {i}: Length of Storm = {dt_day:.2f} day")

            road_shear_i[:] = 0

            # ==========================================================================
            # DISCRETIZE RAINFALL
            # ==========================================================================
            for j, storm_frac in enumerate(frac_arr):
                intensity_dist = p_prime_arr[j]*intensity
                dt_frac = storm_frac*dt_day
                #=================================Calculate overland flow transport=================================
                rain_m_per_s = intensity_dist * 2.77778e-7 # conversion to m/s
                mg.at_node['water__unit_flux_in'] = np.ones(mg.number_of_nodes) * rain_m_per_s
                fa.accumulate_flow()
                df.map_depressions()
                oft.run_one_step(dt_frac)
                b = oft.bottom_by_col

                mass_ditch_outflow[i] += b[:ditch_cols].sum() # columns 0-8, ditch outlet
                mass_ditch_rut_outflow[i] += b[ditch_cols:center+1].sum() # columns 9-41, ditch edge to crown
                mass_fillslope_rut_outflow[i] += b[center+1:].sum() # beyond the crown
                mass_fillslope_rut_outflow[i] += oft.right_by_row.sum() # off the right (fillslope) edge
                mass_ditch_inflow[i] += oft.lat_total # road into ditch, for comparison

                mg.at_node['shear_stress'] = oft.shear_stress
                road_shear = oft.shear_stress[full_road].flatten()

                exceeds = road_shear >= tau_c_road
                road_shear_i |= exceeds
                road_shear_cum |= exceeds

            road_shear_frac_arr[i] = road_shear_i.mean()
            road_shear_cum_arr[i] = road_shear_cum.mean()

            mg.at_node['shear_stress'] = oft.shear_stress
            avg_shear_stress_ruts.append(np.nanmean(mg.at_node['shear_stress'][ruts]))
            avg_shear_stress_road.append(np.nanmean(mg.at_node['shear_stress'][full_road]))


            cutslope_mass[i] = mass_ditch_outflow[i] + mass_ditch_rut_outflow[i]
            
            dz = z-z_ini
            dz_arr.append(dz[full_road].sum())
            dz_cum = z-z_ini_cum
            dz_arr_cum.append(dz_cum[full_road].sum()) 
            
            avg_n_ruts.append(np.nanmean(mg.at_node['total__roughness'][ruts]))
            avg_n_road.append(np.nanmean(mg.at_node['total__roughness'][full_road]))     
            fs_avg_ruts.append(np.nanmean(mg.at_node['shear_stress__partitioning'][ruts]))
            fs_avg_road.append(np.nanmean(mg.at_node['shear_stress__partitioning'][full_road]))
            tpe_load_ruts.append((tpe.sed_added[full_road]).sum())
            sa_arr[i] = np.sum(mg.at_node['active__depth'][full_road])
            ss_arr[i] = np.sum(mg.at_node['surfacing__depth'][full_road])
            sb_arr[i] = np.sum(mg.at_node['ballast__depth'][full_road])

            Ma[i] = np.sum(mg.at_node['active__mass'])
            Maf[i] = np.sum(mg.at_node['active__mass_fines'])
            Mac[i] = np.sum(mg.at_node['active__mass_coarse'])
            Ms[i] = np.sum(mg.at_node['surfacing__mass'])
            Msf[i] = np.sum(mg.at_node['surfacing__mass_fines'])
            Msc[i] = np.sum(mg.at_node['surfacing__mass_coarse'])
            Mb[i] = np.sum(mg.at_node['ballast__mass'])
            Mbf[i] = np.sum(mg.at_node['ballast__mass_fines'])
            Mbc[i] = np.sum(mg.at_node['ballast__mass_coarse'])

        if save_plots and i % 5 == 0:   # figures only when plotting, every 5th day
            #==================================
            # FIGURES FOR GIF CREATION - 1ST GIF
            #==================================
            fig = plt.figure(figsize=(12,6))
            Sac, Saf = mg.at_node['active__depth_coarse'], mg.at_node['active__depth_fines']
            fine_frac = np.where(Sac > 0, Saf/np.where(Sac > 0, Sac, 1.0), 1.0)
            mg.add_field('fine_frac', fine_frac, at='node', units='m-', clobber=True)
            plt.subplot(141)
            im = imshow_grid(mg,'fine_frac', var_name='Fine fraction', var_units='-', 
                            plot_name='Fine fraction in\nactive layer, t = %i days' %(i+1),
                            grid_units=('m','m'), cmap='tab20b', vmin=0.2, vmax=1.2, shrink=0.9)
            plt.xlabel('Road width (m)')
            plt.ylabel('Road length (m)')

            mg.add_field('da_nodes', mg.at_node['drainage_area']/cell_area, at='node', clobber=True)
            plt.subplot(143)
            im = imshow_grid(mg,'da_nodes', var_name='Drainage area', 
                            plot_name='Drainage area,\nt = %i days' %(i+1),
                            var_units='# of nodes', grid_units=('m','m'), 
                            cmap='viridis', vmin=0, vmax=100, shrink=0.9)
            plt.xlabel('Road width (m)')
            plt.ylabel('Road length (m)')

            mg.add_field('dz_cum', dz_cum, at='node', units='m', clobber=True)
            plt.subplot(142)
            im = imshow_grid(mg,'dz_cum', var_name='Cumulative dz', var_units='m', 
                            plot_name='Elevation change,\nt = %i days' %(i+1),
                            grid_units=('m','m'), cmap='RdBu', vmin=-0.0009, vmax=0.0009, shrink=0.9)
            plt.xlabel('Road width (m)')
            plt.ylabel('Road length (m)')

            plt.subplot(144)
            im = imshow_grid(mg,'surface_water__discharge', var_name='Surface water discharge', var_units='m^3/s', 
                            plot_name='Surface water discharge,\nt = %i days' %(i+1),
                            grid_units=('m','m'), cmap='Blues', vmin=0, vmax=1e-5, shrink=0.9)
            plt.xlabel('Road width (m)')
            plt.ylabel('Road length (m)')

            plt.tight_layout()
            plt.savefig(os.path.join(out_dir, 'plots_%i_days.png' %(i+1)), \
                    bbox_inches='tight', dpi=300) #full road plots for Saf:Sac, dz_cum, and discharge
            plt.close()

            #==================================
            # FIGURES FOR GIF CREATION - 2ND GIF
            #==================================
            fig = plt.figure(figsize=(4,7))
            plt.subplot(321,)
            im1 = imshow_grid(mg,'dz_cum', cmap='RdBu', plot_name="Upper Left",
                vmin=-0.0009, vmax=0.0009, grid_units=('m','m'), allow_colorbar=False)
            plt.xlim(0,6.03875)
            plt.ylim(73.75,79.65)

            plt.subplot(323,)
            im2 = imshow_grid(mg,'dz_cum', cmap='RdBu', plot_name="Middle Left",
                vmin=-0.0009, vmax=0.0009, grid_units=('m','m'), allow_colorbar=False)
            plt.xlim(0,6.03875)
            plt.ylim(33.925,39.825)

            plt.subplot(325)
            im3 = imshow_grid(mg,'dz_cum', cmap='RdBu', plot_name="Lower Left",
                vmin=-0.0009, vmax=0.0009, grid_units=('m','m'), allow_colorbar=False)
            plt.xlim(0,6.03875)
            plt.ylim(0,5.9)

            plt.subplot(322)
            im4 = imshow_grid(mg,'dz_cum', cmap='RdBu', plot_name="Upper Right",
                vmin=-0.0009, vmax=0.0009, grid_units=('m','m'), allow_colorbar=False)
            plt.xlim(6.03875,10.75)
            plt.ylim(73.75,79.65)

            plt.subplot(324)
            im5 = imshow_grid(mg,'dz_cum', cmap='RdBu', plot_name="Middle Right",
                vmin=-0.0009, vmax=0.0009, grid_units=('m','m'), allow_colorbar=False)
            plt.xlim(6.03875,10.75)
            plt.ylim(33.925,39.825)

            plt.subplot(326)
            im6 = imshow_grid(mg,'dz_cum', cmap='RdBu', plot_name="Lower Right",
                vmin=-0.0009, vmax=0.0009, grid_units=('m','m'), allow_colorbar=False)
            plt.xlim(6.03875,10.75)
            plt.ylim(0,5.9)

            fig.suptitle('Elevation change,\nt = %i days' %(i+1))
            plt.tight_layout()
            cax = plt.axes((1, 0.075, 0.075, 0.8))
            plt.colorbar(cax=cax, extend="both", label="Cumulative dz ($m$)")
            plt.savefig(os.path.join(out_dir, 'subplots_%i_days.png' %(i+1)), bbox_inches='tight') #zoomed in subplots for dz_cum
            plt.close()

            #==================================
            # FIGURES FOR GIF CREATION - 3RD GIF
            #==================================
            fig = plt.figure(figsize=(4,7))
            plt.subplot(321,)
            im1 = imshow_grid(mg,'fine_frac', cmap='tab20b', plot_name="Upper Left",
                vmin=0.2, vmax=1.2, grid_units=('m','m'), allow_colorbar=False)
            plt.xlim(0,6.03875)
            plt.ylim(73.75,79.65)

            plt.subplot(323,)
            im2 = imshow_grid(mg,'fine_frac', cmap='tab20b', plot_name="Middle Left",
                vmin=0.2, vmax=1.2, grid_units=('m','m'), allow_colorbar=False)
            plt.xlim(0,6.03875)
            plt.ylim(33.925,39.825)

            plt.subplot(325)
            im3 = imshow_grid(mg,'fine_frac', cmap='tab20b', plot_name="Lower Left",
                vmin=0.2, vmax=1.2, grid_units=('m','m'), allow_colorbar=False)
            plt.xlim(0,6.03875)
            plt.ylim(0,5.9)

            plt.subplot(322)
            im4 = imshow_grid(mg,'fine_frac', cmap='tab20b', plot_name="Upper Right",
                vmin=0.2, vmax=1.2, grid_units=('m','m'), allow_colorbar=False)
            plt.xlim(6.03875,10.75)
            plt.ylim(73.75,79.65)

            plt.subplot(324)
            im5 = imshow_grid(mg,'fine_frac', cmap='tab20b', plot_name="Middle Right",
                vmin=0.2, vmax=1.2, grid_units=('m','m'), allow_colorbar=False)
            plt.xlim(6.03875,10.75)
            plt.ylim(33.925,39.825)

            plt.subplot(326)
            im6 = imshow_grid(mg,'fine_frac', cmap='tab20b', plot_name="Lower Right",
                vmin=0.2, vmax=1.2, grid_units=('m','m'), allow_colorbar=False)
            plt.xlim(6.03875,10.75)
            plt.ylim(0,5.9)

            fig.suptitle('Fine fraction,\nt = %i days' %(i+1))
            plt.tight_layout()
            cax = plt.axes((1, 0.075, 0.075, 0.8))
            plt.colorbar(cax=cax, extend="max", label="Ratio of fines to coarse in active layer ($-$)")
            plt.savefig(os.path.join(out_dir, 'fubplots_%i_days.png' %(i+1)), bbox_inches='tight') #zoomed in subplots for Saf:Sac
            plt.close()

            #==================================
            # FIGURES FOR GIF CREATION - 4TH GIF
            #==================================
            fig = plt.figure(figsize=(4,7))
            plt.subplot(321,)
            im1 = imshow_grid(mg,'surface_water__discharge', cmap='Blues', plot_name="Upper Left",
                vmin=0, vmax=1e-5, grid_units=('m','m'), allow_colorbar=False)
            plt.xlim(0,6.03875)
            plt.ylim(73.75,79.65)

            plt.subplot(323,)
            im2 = imshow_grid(mg,'surface_water__discharge', cmap='Blues', plot_name="Middle Left",
                vmin=0, vmax=1e-5, grid_units=('m','m'), allow_colorbar=False)
            plt.xlim(0,6.03875)
            plt.ylim(33.925,39.825)

            plt.subplot(325)
            im3 = imshow_grid(mg,'surface_water__discharge', cmap='Blues', plot_name="Lower Left",
                vmin=0, vmax=1e-5, grid_units=('m','m'), allow_colorbar=False)
            plt.xlim(0,6.03875)
            plt.ylim(0,5.9)

            plt.subplot(322)
            im4 = imshow_grid(mg,'surface_water__discharge', cmap='Blues', plot_name="Upper Right",
                vmin=0, vmax=1e-5, grid_units=('m','m'), allow_colorbar=False)
            plt.xlim(6.03875,10.75)
            plt.ylim(73.75,79.65)

            plt.subplot(324)
            im5 = imshow_grid(mg,'surface_water__discharge', cmap='Blues', plot_name="Middle Right",
                vmin=0, vmax=1e-5, grid_units=('m','m'), allow_colorbar=False)
            plt.xlim(6.03875,10.75)
            plt.ylim(33.925,39.825)

            plt.subplot(326)
            im6 = imshow_grid(mg,'surface_water__discharge', cmap='Blues', plot_name="Lower Right",
                vmin=0, vmax=1e-5, grid_units=('m','m'), allow_colorbar=False)
            plt.xlim(6.03875,10.75)
            plt.ylim(0,5.9)

            fig.suptitle('Surface Water Discharge,\nt = %i days' %(i+1))
            plt.tight_layout()
            cax = plt.axes((1, 0.075, 0.075, 0.8))
            plt.colorbar(cax=cax, extend="max", label="Discharge ($m^3/s$)")
            plt.savefig(os.path.join(out_dir, 'hubplots_%i_days.png' %(i+1)), bbox_inches='tight') #zoomed in subplots for discharge
            plt.close()
                    # ruts-only layer states, recorded every day (rain or no rain)
        
        for k, f in rut_fields.items():
            rut_series[k][i] = np.nanmean(mg.at_node[f][ruts])
        faf_ratio_ruts[i] = np.nanmean(mg.at_node['active__depth_fines'][ruts]
                                    / mg.at_node['active__depth_coarse'][ruts])

    wall_time = time.time() - start
    if verbose:
        print("Wall time for run:", wall_time, "s")

    # ==========================================================================
    # FINAL CALCS FOR PLOTS
    # ==========================================================================
    cum_out_ditch = mass_ditch_outflow.cumsum()

    # ==========================================================================
    # GIF CREATION
    # ==========================================================================
    if save_plots:
        from PIL import Image
        import glob
        import re

        images_p=[]
        images_s=[]
        images_h=[]
        images_f=[]
        for file in glob.glob(os.path.join(out_dir, 'p*.png')):
            images_p.append(file)
        for file in glob.glob(os.path.join(out_dir, 's*.png')):
            images_s.append(file)
        for file in glob.glob(os.path.join(out_dir, 'h*.png')):
            images_h.append(file)
        for file in glob.glob(os.path.join(out_dir, 'f*.png')):
            images_f.append(file)

        def day_number(filename):
            return int(re.search(r"_(\d+)_days", os.path.basename(filename)).group(1))

        images_p = sorted(images_p, key=day_number)
        images_s = sorted(images_s, key=day_number)
        images_h = sorted(images_h, key=day_number)
        images_f = sorted(images_f, key=day_number)

        # Create a list of image objects
        image_list_p = [Image.open(file) for file in images_p]
        image_list_s = [Image.open(file) for file in images_s]
        image_list_h = [Image.open(file) for file in images_h]
        image_list_f = [Image.open(file) for file in images_f]

        # Save the first image as a GIF file
        image_list_p[1].save(
                    os.path.join(out_dir, 'plots.gif'),
                    save_all=True,
                    append_images=image_list_p[2:], # append rest of the images
                    duration=1000, # in milliseconds
                    loop=0)

        image_list_s[0].save(
                    os.path.join(out_dir, 'subplots.gif'),
                    save_all=True,
                    append_images=image_list_s[1:], # append rest of the images
                    duration=1000, # in milliseconds
                    loop=0)

        image_list_h[0].save(
                    os.path.join(out_dir, 'subplots_h.gif'),
                    save_all=True,
                    append_images=image_list_h[1:], # append rest of the images
                    duration=1000, # in milliseconds
                    loop=0)

        image_list_f[0].save(
                    os.path.join(out_dir, 'subplots_f.gif'),
                    save_all=True,
                    append_images=image_list_f[1:], # append rest of the images
                    duration=1000, # in milliseconds
                    loop=0)

    result = {
        "seed": seed,
        "rain_seed": rain_seed,
        "grid_seed": grid_seed,
        "run_duration": run_duration,
        "out_dir": out_dir if save_plots else None,
        # parameters used for this realization -- kept for traceability
        # across a parameter sweep
        "porosity_c": porosity_c, "porosity_f": porosity_f,
        "total_trucks": total_trucks,
        "truck_num_ini": truck_num_ini,
        "F_af0": F_af0, "F_sf0": F_sf0, "F_bc0": F_bc0, "scat_loss": scat_loss,
        "tau_c_road": tau_c_road, "n_c": n_c, "n_f": n_f, "d50_road": d50_road,
        "compression": compression, "k_detach": k_detach,
        "intensity_run_dur": np.array(intensity_arr),
        "dt": np.array(dt_arr),
        "tot_sed":tot_sed,
        "total_rainfall": np.sum(np.multiply(intensity_arr, dt_arr)*24),  #mm
        "wall_time": wall_time,
        "fine_sediment_pumped_kg": mg.at_node['sediment__pumped'].sum(),
        "fine_sediment_scattered_kg": mg.at_node['sediment__scattered'].sum(),
        "sediment_added_kg": mg.at_node['sediment__added'].sum(),
        "mass_ditch_inflow": mass_ditch_inflow,
        "mass_ditch_rut_outflow": mass_ditch_rut_outflow,
        "mass_fillslope_rut_outflow": mass_fillslope_rut_outflow,
        "cutslope_mass": cutslope_mass,
        "mass_ditch_outflow": mass_ditch_outflow,
        "cum_out_ditch": cum_out_ditch,
        "dz_arr": np.array(dz_arr),
        "dz_arr_cum": np.array(dz_arr_cum),
        "sa_arr": sa_arr, "ss_arr": ss_arr, "sb_arr": sb_arr,
        "Ma": Ma, "Maf": Maf, "Mac": Mac,
        "Ms": Ms, "Msf": Msf, "Msc": Msc,
        "Mb": Mb, "Mbf": Mbf, "Mbc": Mbc,
        "road_shear_frac_arr": road_shear_frac_arr,
        "road_shear_cum_arr": road_shear_cum_arr,
        "avg_shear_stress_ruts": avg_shear_stress_ruts,
        "avg_shear_stress_road": avg_shear_stress_road,
        "avg_n_ruts": avg_n_ruts,
        "avg_n_road": avg_n_road,
        "tpe_load_ruts": tpe_load_ruts,
        "fs_avg_ruts": fs_avg_ruts,
        "fs_avg_road": fs_avg_road,
        "S": S, "u_ps": u_ps, "u_pb": u_pb,
        "rain_zero_prob": rain_zero_prob, "rain_lam": rain_lam,
        "rain_duration_mean": rain_duration_mean,
        "historical_csv_path_intensity": historical_csv_path_intensity,
        "historical_csv_path_duration": historical_csv_path_dt,
        **rut_series,
        "rut_ini": rut_ini,
        "faf_ratio_ruts": faf_ratio_ruts,
        "faf_ratio_ruts_ini": faf_ratio_ruts_ini,
    }

    if return_grid:
        result.update({
            "mg": mg,
            "X": X,
            "xsec_pre": xsec_pre,
            "active_init": active_init,
            "surfacing_init": surfacing_init,
            "ballast_init": ballast_init,
        })

    return result

#%%    
# ==========================================================================
# FULL DIAGNOSTIC PLOTS FOR ONE REALIZATION
# (equivalent to the original script's bottom section -- call this on a
#  result from run_realization(..., save_plots=True) or return_grid=True)
# ==========================================================================
def plot_cross_section(result, row=row):
    """
    Plot just the road cross-section (before vs. after, by layer) for one
    realization -- lighter-weight than plot_full_diagnostics() when that's
    all you want.

    `result` must come from a call to run_realization(..., return_grid=True)
    -- the grid itself isn't stored in ensemble results (return_grid=False
    there, to save memory across 100+ runs), so to view a specific seed's
    cross-section after the fact, re-run just that one realization with
    return_grid=True. Since results are fully deterministic given the same
    seed (and the same parameter values, if it came from the sweep), this
    reproduces the exact same realization -- it does not require having
    kept anything from the original ensemble run.

    row : which grid row to slice across (default 100, matching the row
        used elsewhere in this script for the road cross-section).
    """
    mg = result["mg"]
    X = result["X"]
    xsec_pre = result["xsec_pre"]

    xsec_active = mg.at_node['topographic__elevation'][mg.nodes[row, :].flatten()]
    xsec_surf = mg.at_node['surfacing__elevation'][mg.nodes[row, :].flatten()]
    xsec_ball = mg.at_node['ballast__elevation'][mg.nodes[row, :].flatten()]

    plt.figure(figsize=(8, 3), layout='tight')
    plt.plot(X[row], xsec_pre, color='gray', linestyle='-.', label='Before')
    plt.plot(X[row], xsec_active, color='black', linestyle='-', label='After - Active elevation')
    plt.plot(X[row], xsec_surf, color='magenta', linestyle='-', label='After - Surfacing elevation')
    plt.plot(X[row], xsec_ball, color='cyan', linestyle='-', label='After - Ballast elevation')
    plt.xlim(0, 10.8)
    plt.xlabel('Road width (m)')
    plt.ylabel('Elevation (m)')
    plt.title(f"Cross section -- seed={result['seed']}, row={row}")
    plt.legend()
    plt.show()
    
#%% 
def plot_full_diagnostics(result, row=row):
    mg = result["mg"]
    X = result["X"]
    xsec_pre = result["xsec_pre"]
    active_init = result["active_init"]
    surfacing_init = result["surfacing_init"]
    ballast_init = result["ballast_init"]
    run_duration = result["run_duration"]

    xsec_active = mg.at_node['topographic__elevation'][mg.nodes[row, :].flatten()]
    xsec_surf = mg.at_node['surfacing__elevation'][mg.nodes[row, :].flatten()]
    xsec_ball = mg.at_node['ballast__elevation'][mg.nodes[row, :].flatten()]

    plt.figure(figsize=(8, 3), layout='tight')
    plt.plot(X[row], xsec_pre, color='gray', linestyle='-.', label='Before')
    plt.plot(X[row], xsec_active, color='black', linestyle='-', label='After - Active elevation')
    plt.plot(X[row], xsec_surf, color='magenta', linestyle='-', label='After - Surfacing elevation')
    plt.plot(X[row], xsec_ball, color='cyan', linestyle='-', label='After - Ballast elevation')
    plt.xlim(0, 10.8)
    plt.xlabel('Road width (m)')
    plt.ylabel('Elevation (m)')
    plt.legend()
    plt.show()

    fig, ax = plt.subplots(2, 1)
    ax[0].bar(range(0, run_duration), np.multiply(result["intensity_run_dur"], np.multiply(result["dt"], 24)))
    ax[0].set_xlabel('Day'); ax[0].set_ylabel('Rainfall [mm]'); ax[0].set_xlim(0, run_duration)
    ax[1].plot(range(0, run_duration), result["intensity_run_dur"])
    ax[1].set_xlabel('Day'); ax[1].set_ylabel('Rainfall intensity [mm/hr]'); ax[1].set_xlim(0, run_duration)
    plt.suptitle(r'%s' % site_name)
    plt.tight_layout()
    plt.show()

    print("Total rainfall,", run_duration, "days:", 
        np.round(np.sum(np.multiply(result["intensity_run_dur"], np.multiply(result["dt"], 24))), 2), 'mm')
    print( 'Fine sediment pumped:',np.round(result['fine_sediment_pumped_kg'],2), 'kg')
    print('Fine sediment made available due to scattering:',np.round(result['fine_sediment_scattered_kg'],2), 'kg')
    print('Total sediment added to the active layer:', np.round(result["sediment_added_kg"], 2), 'kg')
    print('Cumulative sediment load into ditch:',np.round(result['mass_ditch_inflow'].sum(),2), 'kg')
    print('Cumulative sediment load from ditch:',np.round(result['mass_ditch_outflow'].sum(),2), 'kg')
    print('Cumulative sediment load from cutslope side ruts (half bottom of road):', 
        np.round(result['mass_ditch_rut_outflow'].sum(),2), 'kg')
    print(
        'Cumulative sediment load from cutslope side of road (experiment match):', 
        np.round((result['mass_ditch_outflow'] + result['mass_ditch_rut_outflow']).sum(),2), 'kg')

    fig, ax = plt.subplots(2, 1, figsize=(5,8), sharex=True)
    ax[0].plot(-result['mass_ditch_outflow'], c='green')
    ax[0].set_ylabel(r'$\Delta$ mass between time steps [$kg$]')
    ax[0].plot(np.zeros(len(range(0,run_duration))), '--', color='gray')
    ax[0].set_xlim(0,run_duration-1)
    ax[0].set_title('(a) Ditch sediment output (per time step)')
    ax[1].plot(-(result['mass_ditch_rut_outflow']), c='black')
    ax[1].plot(np.zeros(len(range(0,run_duration))), '--', color='gray')
    ax[1].set_xlabel('Day')
    ax[1].set_ylabel(r'$\Delta$ mass between time steps [$kg$]')
    ax[1].set_xlim(0,run_duration-1)
    ax[1].set_title('(b) Rut sediment output (per time step)')
    plt.tight_layout()
    plt.show()

    fig, ax = plt.subplots(2,1,figsize=(5,8), sharex=True)
    ax[0].plot(-result['cum_out_ditch'], c='green')
    ax[0].set_ylabel('Cumulative mass change - \nditch [$kg$]')
    ax[0].plot(np.zeros(len(range(0,run_duration))), '--', color='gray')
    ax[0].set_title('(a) Ditch sediment output (cumulative)')
    ax[0].set_xlim(0,run_duration-1)
    ax[1].plot(-(result['mass_ditch_rut_outflow']).cumsum(), c='black')
    ax[1].plot(np.zeros(len(range(0,run_duration))), '--', color='gray')
    ax[1].set_xlabel('Day')
    ax[1].set_ylabel('Cumulative mass change - \nhalf road [$kg$]')
    ax[1].set_xlim(0,run_duration)
    ax[1].set_title('(b) Rut sediment output (cumulative)')
    ax[1].set_xlim(0,run_duration-1)
    plt.tight_layout()
    plt.show()

    plt.plot(range(0, run_duration), result["tpe_load_ruts"])
    plt.xlabel('Day')
    plt.ylabel('Cumulative sediment load to the active layer in the ruts \nfrom TPE [$kg$]')
    plt.xlim(0, run_duration)
    plt.show()

# ==========================================================================
# SAFE HISTOGRAM HELPER
# np.histogram can fail with "Too many bins for data range" not just when
# a dataset is exactly flat, but also when it varies by an amount too tiny
# for floating-point precision to divide into that many distinct bin edges
# (e.g. values that agree to 10+ significant figures). 
# ==========================================================================
def safe_hist(ax, arr, bins, color, label, xlabel="kg"):
    arr = np.asarray(arr, dtype=float)
    data_range = arr.max() - arr.min()
    scale = max(abs(arr.mean()), 1e-12)  # avoid divide-by-zero if mean is 0

    plotted = False
    if data_range > 1e-8 * scale:  # range is meaningfully larger than float noise
        try:
            ax.hist(arr, bins=bins, color=color)
            plotted = True
        except ValueError:
            plotted = False

    if not plotted:
        ax.axvline(arr.mean(), color=color, linewidth=2)
        ax.set_xlim(arr.mean() - 1, arr.mean() + 1)
        ax.text(0.5, 0.5, "no meaningful variation\nacross realizations",
                ha="center", va="center", transform=ax.transAxes,
                fontsize=9, color="gray")

    ax.set_title(label, fontsize=10)
    ax.set_xlabel(xlabel)
