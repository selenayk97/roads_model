#%%
# IMPORT PACKAGES
#==================================
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import landlab
from landlab import RasterModelGrid, imshow_grid
from landlab.components import (OverlandFlowTransporter, 
                               FlowAccumulator, 
                               TruckPassErosion, 
                               DepressionFinderAndRouter)
np.set_printoptions(threshold=np.inf)
from utilities.erodible_grid import Erodible_Grid

#%%
# RUN SETTINGS (single source of truth: utilities/oft_params.py)
#==================================
from dataclasses import asdict
from utilities.oft_params import Params, substorm_bins

P = Params()

#%% 
# DEFINING PARAMETERS
#==================================
# SPECIFY RUN DURATION
#==================================
spinup_days = P.spinup_days                   # days run before the analysis window
run_duration = P.run_duration + spinup_days   # days the model runs; cut back to the window after the loop

#==================================
# PHYSICAL CONSTANTS
#==================================
rho_w=1000 #[kg/m^3]
rho_s=2650 #[kg/m^3]
g=9.81     #[m/s^2]

#==================================
# DEFINE SITE AND RAIN GAUGE
#==================================
site_name = P.site_name
rain_gauge_list = ["RG_BISH05_mm","RG_BISH12_mm","RG_DEL0103_mm",\
    "RG_KID1316_mm","RG_KID46_mm","RG_MEL05_mm","RG_MEL14_mm",\
    "RG_NASE0104_mm","RG_NASE05i_mm","RG_NEWS1920_mm"]
rain_gauge = rain_gauge_list[P.rain_gauge_idx]

#==================================
# SPECIFY SITE PARAMETERS
#==================================
#Call parameters from .csv file
parameters = pd.read_csv("input/parameters_WY2024.csv")
site_params = parameters.loc[parameters["Site Name"] == site_name].iloc[0]
S = P.S
porosity_c = P.porosity_c
porosity_f = P.porosity_f

#==================================
# MODEL RUN STARTING INDEX
#==================================
intensity_index = P.intensity_index          # first day of the analysis window
start_index = intensity_index - spinup_days  # first day actually simulated
assert start_index >= 0, 'spinup_days reaches back before the start of the rainfall record'

#==================================
# SET RANDOM SEED
#==================================
seed = P.seed
np.random.seed(seed)

#%%
# RAINFALL INTENSITY AND DURATION
#==================================
#Read in actual data and index for specified rain gauge and starting index
#intensity = pd.read_csv("input/WY2023_RG_daily_intensity.csv")
#intensity_run_dur = intensity[rain_gauge].iloc[intensity_index:].values
#dt_hours = pd.read_csv("input/WY2023_RG_daily_dt.csv")
#dt_hours_run_dur = dt_hours[rain_gauge].iloc[intensity_index:].values 

data = pd.read_csv("/Users/goddamnit/github/roads_model/input/Case Low.csv")

def find_col(df, keyword):
        matches = [c for c in df.columns if keyword.lower() in c.lower()]
        if not matches:
            raise KeyError(f"No column containing '{keyword}' found. Actual columns: {df.columns.tolist()}")
        return matches[0]

intensity_col = find_col(data, "intensity")
dt_col_name = find_col(data, "dt")

data["_date"] = pd.to_datetime(data["Day"]).dt.date
step_hours = data[dt_col_name].iloc[0] / 60  # this file's row spacing (60 -> 1 hour/row)

daily = data.groupby("_date").apply(
    lambda g: pd.Series({
            "depth_mm": (g[intensity_col] * step_hours).sum(),
            "wet_hours": (g[intensity_col] > 0).sum() * step_hours,
        })
    ).reset_index()

daily["avg_intensity"] = (daily["depth_mm"] / daily["wet_hours"].replace(0, np.nan)).fillna(0)

#intensity_run_dur = daily["avg_intensity"].values
#dt_hours_run_dur = daily["wet_hours"].values

#Equilibrium run
intensity = np.zeros(run_duration)
intensity[:] = 2 #[mm/hr]; every other day has rainfall
intensity_run_dur = intensity.copy()
dt_hours = np.array([4 if x!=0 else 0 for x in intensity])
dt_hours_run_dur = dt_hours.copy()

#Convert to dt to days
dt = np.array(dt_hours_run_dur)/24

#%%
# INITIALIZE ROAD LAYER DEPTHS
#==================================
Sa_ini = P.Sa_ini # active depth in m
Ss_ini = P.Ss_ini # surfacing depth in m
Sb_ini = P.Sb_ini # ballast depth in m

#==================================
# NUMBER OF TRUCK PASSES
#==================================
truck_num_ini = P.truck_num_ini

#==================================
# ROUGHNESS VALUES
#==================================
n_c = P.n_c
n_f = P.n_f

#==================================
# DEFINE D50, D95, AND TAU_C
#==================================
d50 = [0.00001,0.000025,0.000035,0.000045, 0.0001, 0.001] #[m] 
tau_c_julien = [0.029, 0.071, 0.088, 0.106, 0.146, 0.567] #[Pa]
tau_c_03 = [0.005,0.012,0.017,0.022,0.049, 0.486] #[Pa]
tau_c_05 = [0.008,0.020,0.028,0.036,0.081, 0.809] #[Pa]

d50_road = d50[P.road_size_idx]
tau_c_road = tau_c_julien[P.road_size_idx]
d95=0.019 #[m]

#Define ditch specific parameters
ditch_n = None      #updated later
ditch_grain_n = P.ditch_grain_n
d50_ditch=d50[P.ditch_size_idx]
tau_c_ditch=tau_c_julien[P.ditch_size_idx]
ditch_slope = S         #update
ditch_treatment = P.ditch_treatment


# %% 
# CREATE GRID; ADD FIELDS; ADD RANDOM NOISE
#==================================
#Parameters for grid creation
cell_spacing = P.cell_spacing # cell width or length dimension in meters
cell_area = P.cell_area
ditch_cols = P.ditch_cols
nrows = P.nrows # number of rows in the grid
ncols_road = P.ncols_road  # number of road columns (without DITCH)
ncols = P.ncols  # total number of columns in the grid (with DITCH)
row = P.row
#We're using half tire width for node spacing
center = P.center
half_width = P.half_width
full_tire = P.full_tire

eg = Erodible_Grid(nrows=nrows, ncols=ncols,\
    spacing=cell_spacing, full_tire=full_tire, \
    long_slope=S, lat_slope=P.lat_slope, road_peak=center, ditch=True)

mg, z, road_flag, n = eg() 

noise_amplitude=P.noise_amplitude
road = np.where(road_flag==1)[0]
ditch = np.where(road_flag==0)[0]


random=np.random.rand(
    len(z[road])
)
z[road] += noise_amplitude * random #z is the road elevation

#Add depth fields that will update in the components; these are the initial conditions
active_depth = mg.add_ones('active__depth', at='node')
active_depth *= Sa_ini
surf_depth = mg.add_ones('surfacing__depth', at='node')
surf_depth *= Ss_ini
ball_depth = mg.add_ones('ballast__depth', at='node')
ball_depth *= Sb_ini

# DEFINE GRADIENT FAF0
mg.at_node['Faf0'] = np.ones(mg.number_of_nodes)
if ditch_treatment == "bare":
    ditch_n = 0.3
    mg.at_node['Faf0'][ditch] = 0.50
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

n_left = center - ditch_cols        # road columns from the ditch edge up to the crown
n_right = ncols - 1 - center        # crown to the last road column
ramp_up = np.linspace(0.35, 0.75, n_left)     # ditch edge -> crown, endpoints included
ramp_down = np.linspace(0.75, 0.35, n_right)  # crown -> fillslope edge, endpoints included
for k in range(n_left):
    mg.at_node['Faf0'][mg.nodes[:, ditch_cols + k].flatten()] = ramp_up[k]
for k in range(n_right):
    mg.at_node['Faf0'][mg.nodes[:, center + k].flatten()] = ramp_down[k]

# %% Pre-define location indices
ruts = [mg.nodes[1:-1, center-half_width-3:center-4], mg.nodes[1:-1, center+5:center+half_width+4]]#[mg.nodes[1:-1, 26-8:40-8], mg.nodes[1:-1, 41-8:55-8]]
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

#crown should=center;ruts should have same # of cols;ditch nodes in full_road should be false
print(f"Grid: {mg.number_of_node_rows} rows x {mg.number_of_node_columns} columns, dx = {mg.dx} m")
print(f"Ditch columns:  {ditch_cols_found.min()}-{ditch_cols_found.max()}   lowest ditch column = {ditch_cols_found[np.argmin(mean_z[ditch_cols_found])]}")
print(f"Road columns:              {road_cols.min()}-{road_cols.max()}")
print(f"Crown (highest) column:    {road_cols[np.argmax(mean_z[road_cols])]}   | center = {center}")
print(f"ruts[0] (left rut):        {_cols(ruts[0])}")
print(f"ruts[1] (right rut):       {_cols(ruts[1])}")
print(f"half_road: {_cols(half_road)}")
print(f"full_road: {_cols(full_road)}| any ditch node in full_road: {bool((~road_flag[full_road]).any())}")
print(f"Rows used by ruts/full_road: {ruts[0][0,0] // mg.number_of_node_columns}-{ruts[0][-1,0] // mg.number_of_node_columns} of {mg.number_of_node_rows-1}")

# %% DEM plot
fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(3, 6))
imshow_grid(mg, z, plot_name='Synthetic road', var_name='Elevation', var_units='m',\
    grid_units=('m', 'm'), cmap='terrain', color_for_closed='black', vmin=0, vmax=5)
plt.xlabel('Road width (m)')
plt.ylabel('Road length (m)')
plt.tight_layout()
plt.show()

# %% Save some pre-run variables for comparison later
X = mg.node_x.reshape(mg.shape)
Y = mg.node_y.reshape(mg.shape)
Z = z.reshape(mg.shape)

xsec_pre = mg.at_node['topographic__elevation'][mg.nodes[row,:].flatten()].copy()
#%% 
# PREP OUTPUT ARRAYS/LISTS
#==================================
mask = road_flag
intensity_arr=[]
dt_arr = []
dz_arr=[]
dz_arr_cum = []

phi_f_a_ruts_min = []# np.zeros(run_duration)

#Depths for each layer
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

#Flux/mass arrays
mass_fillslope_rut_outflow = np.zeros(run_duration)
mass_ditch_inflow = np.zeros(run_duration)
mass_ditch_rut_outflow = np.zeros(run_duration)
total_road_mass = np.zeros(run_duration)
road_mass_change_oft = np.zeros(run_duration)

# ditch line outputs, one value per day
mass_ditch_outflow = np.zeros(run_duration)   # kg/day the ditch could carry
flow_L = np.zeros(run_duration)               # water leaving the grid each day [L]
flow_ditch_L = np.zeros(run_duration)         # ... through the ditch outlet (row 0, ditch columns) [L]
flow_road_L = np.zeros(run_duration)          # ... through the road's downslope end (row 0, road columns) [L]
flow_fill_L = np.zeros(run_duration)          # ... over the fillslope edge (last column) [L]
ditch_discharge_max = np.zeros(run_duration)   # largest ditch discharge during the day [m^3/s]
ditch_shear_max = np.zeros(run_duration)       # largest ditch shear stress during the day [Pa]

#
road_shear_frac_arr = np.zeros(run_duration)
road_shear_cum_arr = np.zeros(run_duration)
road_shear_i = np.zeros(full_road.size, dtype=bool)     # one flag per road node, same order as full_road
road_shear_cum = np.zeros(full_road.size, dtype=bool)

# shear stresses (averages)
avg_shear_stress_ruts = []
avg_shear_stress_road = []

# manning's roughness averages
avg_n_ruts = []
avg_n_road = []

# sediment load in the ruts due to TPE
tpe_load_ruts = []

# shear stress partitioning coefficient averages
fs_avg_ruts = []
fs_avg_road = []

truck_num = 0     
# %% 
# INITIALIZE LANDLAB COMPONENTS
#==================================
df = DepressionFinderAndRouter(mg, reroute_flow = True)
df.map_depressions()

fa = FlowAccumulator(
                    mg, 
                    surface='topographic__elevation',
                    flow_director="FlowDirectorD8", 
                    )

tpe = TruckPassErosion(
                    mg, 
                    center, 
                    half_width,
                    full_tire, 
                    truck_num=truck_num_ini,
                    F_sf0=P.F_sf0,
                    F_bc0=P.F_bc0, 
                    scat_loss=P.scat_loss, 
                    porosity_c=porosity_c, 
                    porosity_f=porosity_f,
                    compression=P.compression,
                    u_ps=P.u_ps,
                    phi_limit=P.phi_limit, long_var=None, long_var_amp=P.long_var_amp,
                    long_var_harmonics=P.long_var_harmonics, long_var_phases=P.long_var_phases,
                    )

oft = OverlandFlowTransporter(
                            mg, 
                            porosity_f=porosity_f, 
                            porosity_c=porosity_c, 
                            d50=d50_road, 
                            d50_ditch=d50_ditch,
                            longitudinal_slope=S, 
                            tau_c=tau_c_road, 
                            tau_c_ditch=tau_c_ditch,
                            n_c=n_c, 
                            n_f=n_f,
                            n_t_ditch=ditch_n,
                            n_f_ditch=ditch_grain_n,
                            row=row,
                            flow_accumulator=fa,
                            depression_finder=df,
                            ditch_treatment=ditch_treatment,
                            reuse_hydrology=P.reuse_hydrology,
                            dt_init=P.dt_init,
                            slope_floor=P.slope_floor,
                            integrator=P.integrator,
                            min_slope=P.min_slope,
                            )

#%%
# INITIAL SURFACE PLOT
#==================================
#==================================
# CREATE OUTPUT FOLDER
#==================================
import json
import os
import re
import shutil

run_id = time.strftime("%Y%m%d_%H%M%S")      # every run gets its own folder; earlier runs are kept
outdir = os.path.join("output", run_id)
os.makedirs(outdir, exist_ok=True)
try:
    shutil.copy(__file__, os.path.join(outdir, "oft_Ditch_snapshot.py"))   # records every parameter literal
except NameError:
    pass  # interactive cell: there is no __file__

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
plt.savefig(os.path.join(outdir, 'plots_0_days.png'), \
    bbox_inches='tight', dpi=100) #full road plots for Saf:Sac, dz_cum, and discharge
plt.close()

#%% 
# PER STORM INTENSITY DIST
#==================================
frac_arr, p_prime_arr = substorm_bins(P.n_substorms)   # bin shares of the day and their relative intensities

#%% 
# MAIN MODEL LOOP
#==================================
# INITIAL DEPTHS AND MASSES FOR DIFF
#==================================
z_ini_cum = mg.at_node['topographic__elevation'].copy()
Ma_ini_cum = mg.at_node['active__mass'].copy()
Ms_ini_cum = mg.at_node['surfacing__mass'].copy()
Mb_ini_cum = mg.at_node['ballast__mass'].copy()
active_init = mg.at_node['active__depth'][full_road].copy()
surfacing_init = mg.at_node['surfacing__depth'][full_road].copy()
ballast_init = mg.at_node['ballast__depth'][full_road].copy()

#==================================
# START MODEL LOOP
#==================================
start = time.time()
for i in range(0, run_duration): # daily time step
    if i == spinup_days and spinup_days > 0:
        # analysis window starts: restart cumulative baselines and sediment counters
        z_ini_cum = mg.at_node['topographic__elevation'].copy()
        Ma_ini_cum = mg.at_node['active__mass'].copy()
        Ms_ini_cum = mg.at_node['surfacing__mass'].copy()
        Mb_ini_cum = mg.at_node['ballast__mass'].copy()
        active_init = mg.at_node['active__depth'][full_road].copy()
        surfacing_init = mg.at_node['surfacing__depth'][full_road].copy()
        ballast_init = mg.at_node['ballast__depth'][full_road].copy()
        xsec_pre = mg.at_node['topographic__elevation'][mg.nodes[row,:].flatten()].copy()
        for name in ('sediment__added', 'sediment__pumped', 'sediment__scattered'):
            mg.at_node[name][:] = 0.0
    z_ini = mg.at_node['topographic__elevation'].copy()
    tpe.run_one_step()
    truck_num += tpe.truck_num
    phi_f_a_ruts_min.append(mg.at_node['phi_f_a'][mg.nodes[row, :]])
    intensity = intensity_run_dur[i]  # use the i-th day's intensity
    dt_day = dt[i] # use the i-th day's time step

    if np.isnan(intensity):
        print(f"Day {i}: rainfall intensity is NaN (missing data); treated as no rainfall")
        intensity = 0.0

    #==================================
    # NO RAINFALL
    #==================================
    if intensity <= 0:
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

        #Append shear stress vectors
        avg_shear_stress_ruts.append(0)
        avg_shear_stress_road.append(0)

        #Append manning's roughness vectors
        avg_n_ruts.append(np.nanmean(mg.at_node['total__roughness'][ruts]))
        avg_n_road.append(np.nanmean(mg.at_node['total__roughness'][full_road]))

        #Append shear stress partitioning coefficient
        fs_avg_ruts.append(np.nanmean(mg.at_node['shear_stress__partitioning'][ruts]))
        fs_avg_road.append(np.nanmean(mg.at_node['shear_stress__partitioning'][full_road]))

        #Append TPE loading
        tpe_load_ruts.append((tpe.sed_added[full_road]).sum())
        
        #For plotting layer depths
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
        
        oft.Maf_plot.append(mg.at_node['active__mass_fines'][mg.nodes[row, :]]/mg.at_node['active__mass_coarse'][mg.nodes[row, :]])
        oft.t_plot.append(86400)

    #==================================
    # RAINFALL
    #==================================
    else:
        intensity_arr.append(intensity)
        print(f"Day {i}: Average Intensity = {intensity:.2f} mm/hr")
        dt_arr.append(dt_day)
        print(f"Day {i}: Length of Storm = {dt_day:.2f} day")
        
        road_shear_i[:] = 0

        #==================================
        # DISCRETIZE RAINFALL
        # ==================================
        for j, storm_frac in enumerate(frac_arr):
            intensity_dist = p_prime_arr[j]*intensity
            dt_frac = storm_frac*dt_day
            #============Calculate overland flow transport===========#
            rain_m_per_s = intensity_dist * 2.77778e-7 # conversion to m/s
            mg.at_node['water__unit_flux_in'] = np.ones(mg.number_of_nodes) * rain_m_per_s
            fa.accumulate_flow()
            df.map_depressions()
            # water leaving the grid this sub-step [L]; taken before oft.run_one_step re-routes flow
            Qd = mg.at_node['surface_water__discharge']
            to_L = dt_frac*86400*1000                                   # m^3/s -> litres for this sub-step
            flow_L[i]       += Qd[mg.boundary_nodes].sum()*to_L
            flow_ditch_L[i] += Qd[mg.nodes[0, :ditch_cols]].sum()*to_L  # same columns as the ditch sediment outlet
            flow_road_L[i]  += Qd[mg.nodes[0, ditch_cols:]].sum()*to_L
            flow_fill_L[i]  += Qd[mg.nodes[1:, ncols-1]].sum()*to_L
            oft.run_one_step(dt_frac)
            b = oft.bottom_by_col                              # kg, already time-integrated

            mass_ditch_outflow[i]          += b[:ditch_cols].sum()             # columns 0-8, ditch outlet
            mass_ditch_rut_outflow[i]      += b[ditch_cols:center+1].sum()     # columns 9-41, ditch edge to crown
            mass_fillslope_rut_outflow[i]  += b[center+1:].sum()               # beyond the crown
            mass_fillslope_rut_outflow[i]  += oft.right_by_row.sum()           # right (fillslope) edge, kg

            mass_ditch_inflow[i]           += oft.lat_total                    # road into ditch, for comparison

            mg.at_node['shear_stress'] = oft.shear_stress
            road_shear = oft.shear_stress[full_road].flatten()

            exceeds = road_shear >= tau_c_road
            road_shear_i |= exceeds
            road_shear_cum |= exceeds

        road_shear_frac_arr[i] = road_shear_i[road_shear_i==True].sum()/len(road_shear_i)
        road_shear_cum_arr[i] = road_shear_cum[road_shear_cum==True].sum()/len(road_shear_cum)

        mg.at_node['shear_stress'] = oft.shear_stress
        avg_shear_stress_ruts.append(np.nanmean(mg.at_node['shear_stress'][ruts]))
        avg_shear_stress_road.append(np.nanmean(mg.at_node['shear_stress'][full_road]))

        road_mass_change_oft[i] = mass_ditch_inflow[i] + mass_ditch_rut_outflow[i]
        total_road_mass[i] = mass_ditch_inflow[i] + mass_ditch_rut_outflow[i] +\
             mass_fillslope_rut_outflow[i]
        
        dz = z-z_ini # calculate elevation change at each daily time step
        dz_arr.append(dz[full_road].sum())

        dz_cum = z-z_ini_cum # calculate cumulative elevation change
        dz_arr_cum.append(dz_cum[full_road].sum()) 
        
        oft.Maf_plot.append(mg.at_node['active__mass_fines'][mg.nodes[row, :]]/mg.at_node['active__mass_coarse'][mg.nodes[row, :]])
        oft.t_plot.append((1-dt_day)*86400)

        #Append manning's n vectors
        avg_n_ruts.append(np.nanmean(mg.at_node['total__roughness'][ruts]))
        avg_n_road.append(np.nanmean(mg.at_node['total__roughness'][full_road]))

        #Append shear stress partitioning coefficient vectors        
        fs_avg_ruts.append(np.nanmean(mg.at_node['shear_stress__partitioning'][ruts]))
        fs_avg_road.append(np.nanmean(mg.at_node['shear_stress__partitioning'][full_road]))
        
        #Append TPE loading
        tpe_load_ruts.append((tpe.sed_added[full_road]).sum())
    
        #For plotting layer depths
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
        
    # Draw and save figures only on the days they are saved (every 5th day)
    if i % 5 == 0:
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

        # plt.subplot(142)
        # im = imshow_grid(mg,'drainage_area', var_name='Drainage area', 
        #                 plot_name='Drainage area, t = %i days' %(i+1),
        #                 var_units='# of nodes', grid_units=('m','m'), 
        #                 cmap='viridis', vmin=0, vmax=2, shrink=0.9)
        # plt.xlabel('Road width (m)')
        # plt.ylabel('Road length (m)')

    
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
        plt.savefig(os.path.join(outdir, 'plots_%i_days.png' %(i+1)), \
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
        plt.savefig(os.path.join(outdir, 'subplots_%i_days.png' %(i+1)), bbox_inches='tight') #zoomed in subplots for dz_cum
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
        plt.savefig(os.path.join(outdir, 'fubplots_%i_days.png' %(i+1)), bbox_inches='tight') #zoomed in subplots for Saf:Sac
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
        plt.savefig(os.path.join(outdir, 'hubplots_%i_days.png' %(i+1)), bbox_inches='tight') #zoomed in subplots for discharge
        plt.close()

wall_time = time.time() - start
print("Wall time for run:", wall_time, "s")

#%%
# SAVE RESULTS (before any plotting, so a plotting error cannot lose the run)
#==================================
np.savez(os.path.join(outdir, "results.npz"),
         # fluxes and budgets, one value per day
         mass_ditch_outflow=mass_ditch_outflow,
         mass_ditch_rut_outflow=mass_ditch_rut_outflow,
         mass_fillslope_rut_outflow=mass_fillslope_rut_outflow,
         mass_ditch_inflow=mass_ditch_inflow,
         flow_L=flow_L, flow_ditch_L=flow_ditch_L, flow_road_L=flow_road_L, flow_fill_L=flow_fill_L,
         road_mass_change_oft=road_mass_change_oft,
         total_road_mass=total_road_mass,
         # forcing
         intensity=np.array(intensity_arr), dt=np.array(dt_arr),
         # diagnostics
         dz=np.array(dz_arr), dz_cum=np.array(dz_arr_cum),
         road_shear_frac=road_shear_frac_arr, road_shear_cum=road_shear_cum_arr,
         avg_shear_stress_ruts=np.array(avg_shear_stress_ruts),
         avg_shear_stress_road=np.array(avg_shear_stress_road),
         avg_n_ruts=np.array(avg_n_ruts), avg_n_road=np.array(avg_n_road),
         fs_avg_ruts=np.array(fs_avg_ruts), fs_avg_road=np.array(fs_avg_road),
         tpe_load_ruts=np.array(tpe_load_ruts),
         sa=sa_arr, ss=ss_arr, sb=sb_arr,
         Ma=Ma, Maf=Maf, Mac=Mac, Ms=Ms, Msf=Msf, Msc=Msc, Mb=Mb, Mbf=Mbf, Mbc=Mbc,
         phi_f_a_row=np.array(phi_f_a_ruts_min),
         Maf_plot=np.array(oft.Maf_plot), t_plot=np.array(oft.t_plot),
         xsec_pre=xsec_pre,
         seed=seed, spinup_days=spinup_days)
with open(os.path.join(outdir, "params.json"), "w") as f:
    json.dump(dict(run_id=run_id, rain_gauge=rain_gauge, **asdict(P),
                   ncols=P.ncols, center=P.center,
                   d50_road=d50_road, tau_c_road=tau_c_road,
                   d50_ditch=d50_ditch, tau_c_ditch=tau_c_ditch,
                   wall_time_s=wall_time), f, indent=2, default=str)
print("Saved results to", outdir)

#%%
# CUT BACK TO THE ANALYSIS WINDOW (results.npz above keeps the full series)
#==================================
w = slice(spinup_days, None)
mass_ditch_outflow = mass_ditch_outflow[w]
mass_ditch_rut_outflow = mass_ditch_rut_outflow[w]
mass_fillslope_rut_outflow = mass_fillslope_rut_outflow[w]
mass_ditch_inflow = mass_ditch_inflow[w]
flow_L = flow_L[w]
flow_ditch_L = flow_ditch_L[w]
flow_road_L = flow_road_L[w]
flow_fill_L = flow_fill_L[w]
road_mass_change_oft = road_mass_change_oft[w]
total_road_mass = total_road_mass[w]
intensity_arr = intensity_arr[w]
dt_arr = dt_arr[w]
tpe_load_ruts = tpe_load_ruts[w]
phi_f_a_ruts_min = phi_f_a_ruts_min[w]
run_duration = P.run_duration      # from here on, run_duration means the analysis window

#%% 
# FINAL CALCS FOR PLOTS
#==================================
cum_out_ditch = mass_ditch_outflow.cumsum()
#%% 
# GIF CREATION
#==================================
from PIL import Image
import glob

path = outdir + os.sep
images_p=[]
images_s=[]
images_h=[]
images_f=[]
for file in glob.glob(path+'p*.png'):
    images_p.append(file)
for file in glob.glob(path+'s*.png'):
    images_s.append(file)
for file in glob.glob(path+'h*.png'):
    images_h.append(file)
for file in glob.glob(path+'f*.png'):
    images_f.append(file)

def number_p(filename):
    return int(re.search(r'_(\d+)_days', os.path.basename(filename)).group(1))

def number_s(filename):
    return int(re.search(r'_(\d+)_days', os.path.basename(filename)).group(1))

def number_h(filename):
    return int(re.search(r'_(\d+)_days', os.path.basename(filename)).group(1))

def number_f(filename):
    return int(re.search(r'_(\d+)_days', os.path.basename(filename)).group(1))

images_p = sorted(images_p, key=number_p)
images_s = sorted(images_s, key=number_s)
images_h = sorted(images_h, key=number_h)
images_f = sorted(images_f, key=number_f)

# Create a list of image objects
image_list_p = [Image.open(file) for file in images_p]
image_list_s = [Image.open(file) for file in images_s]
image_list_h = [Image.open(file) for file in images_h]
image_list_f = [Image.open(file) for file in images_f]

# Save the first image as a GIF file
image_list_p[1].save(
            os.path.join(outdir, 'plots.gif'),
            save_all=True,
            append_images=image_list_p[2:], # append rest of the images
            duration=1000, # in milliseconds
            loop=0)

image_list_s[0].save(
            os.path.join(outdir, 'subplots.gif'),
            save_all=True,
            append_images=image_list_s[1:], # append rest of the images
            duration=1000, # in milliseconds
            loop=0)

image_list_h[0].save(
            os.path.join(outdir, 'subplots_h.gif'),
            save_all=True,
            append_images=image_list_h[1:], # append rest of the images
            duration=1000, # in milliseconds
            loop=0)

image_list_f[0].save(
            os.path.join(outdir, 'subplots_f.gif'),
            save_all=True,
            append_images=image_list_f[1:], # append rest of the images
            duration=1000, # in milliseconds
            loop=0)


#%%
# CROSS SECTION PLOT
#==================================
xsec_active = mg.at_node['topographic__elevation'][mg.nodes[row,:].flatten()]
xsec_surf =  mg.at_node['surfacing__elevation'][mg.nodes[row,:].flatten()] 
xsec_ball = mg.at_node['ballast__elevation'][mg.nodes[row,:].flatten()]

plt.figure(figsize=(8,3), layout='tight')
plt.plot(X[row], xsec_pre, color='gray', linestyle='-.', label='Before')
plt.plot(X[row], xsec_active, color ='black', linestyle='-', label = 'After - Active elevation')
plt.plot(X[row], xsec_surf, color ='magenta', linestyle='-', label = 'After - Surfacing elevation')
plt.plot(X[row], xsec_ball, color ='cyan', linestyle='-', label = 'After - Ballast elevation ')
plt.xlim(0,10.8)
plt.xlabel('Road width (m)')
plt.ylabel('Elevation (m)')
plt.title(r'Cross-section, row=%i' %row)
plt.legend()
plt.show()

#%% 
# RAINFALL PLOTS
#==================================
fig, ax = plt.subplots(2,1)
ax[0].bar(range(0,run_duration), np.multiply(intensity_arr,np.multiply(dt_arr,24)))
ax[0].set_xlabel('Day')
ax[0].set_ylabel('Rainfall [mm]')
ax[0].set_xlim(0,run_duration)

ax[1].plot(range(0,run_duration), intensity_arr)
ax[1].set_xlabel('Day')
ax[1].set_ylabel('Rainfall intensity [mm/hr]')
ax[1].set_xlim(0,run_duration)
plt.suptitle(r'%s' %site_name)
plt.tight_layout()
plt.show()

#%% 
# IMPORTANT MODEL OUTPUT
#==================================
print(
    "Total rainfall,",
    run_duration, "days:", 
    np.round(np.sum(np.multiply(intensity_arr,np.multiply(dt_arr,24))), 2), 'mm'
    )
print(
    'Fine sediment pumped:', 
    np.round(mg.at_node['sediment__pumped'].sum(),2), 'kg'
    )
print(
    'Fine sediment made available due to scattering:', 
    np.round(mg.at_node['sediment__scattered'].sum(),2), 'kg'
    )
print(
    'Total sediment added to the active layer:', 
    np.round(mg.at_node['sediment__added'].sum(),2), 'kg'
    )
print(
    'Cumulative sediment load into ditch:', 
    np.round((mass_ditch_inflow).sum(),2), 'kg'
    )
print(
    'Cumulative sediment load from ditch:', 
    np.round((mass_ditch_outflow).sum(),2), 'kg'
    )
print(
    'Cumulative sediment load from cutslope side ruts (half bottom of road):', 
    np.round((mass_ditch_rut_outflow).sum(),2), 'kg' 
    )
print(
    'Cumulative sediment load from cutslope side of road (experiment match):', 
    np.round((mass_ditch_outflow + mass_ditch_rut_outflow).sum(),2), 'kg' 
    )
print(f"Total flow out of the model (analysis window): {flow_L.sum():,.0f} L")
print(f"  Ditch outlet (row 0, columns 0-{ditch_cols-1}):      {flow_ditch_L.sum():,.0f} L")
print(f"  Road downslope end (row 0, columns {ditch_cols}+):   {flow_road_L.sum():,.0f} L")
print(f"  Fillslope edge (last column):               {flow_fill_L.sum():,.0f} L")
print(f"  Other boundary nodes (should be ~0):        {flow_L.sum() - flow_ditch_L.sum() - flow_road_L.sum() - flow_fill_L.sum():,.0f} L")
#%%
# DITCH RESULTS
fig, ax = plt.subplots(2, 1, figsize=(5,8), sharex=True)
ax[0].plot(-mass_ditch_outflow, c='green')
ax[0].set_ylabel(r'$\Delta$ mass between time steps [$kg$]')
ax[0].plot(np.zeros(len(range(0,run_duration))), '--', color='gray')
ax[0].set_xlim(0,run_duration-1)
ax[0].set_title('(a) Ditch sediment output (per time step)')

ax[1].plot(-(mass_ditch_rut_outflow), c='black')
ax[1].plot(np.zeros(len(range(0,run_duration))), '--', color='gray')
ax[1].set_xlabel('Day')
ax[1].set_ylabel(r'$\Delta$ mass between time steps [$kg$]')
ax[1].set_xlim(0,run_duration-1)
ax[1].set_title('(b) Rut sediment output (per time step)')

plt.tight_layout()
plt.show()

#%% 
# CUMULATIVE MASS AND ELEV CHANGE
#==================================
# DITCH RESULTS
fig, ax = plt.subplots(2,1,figsize=(5,8), sharex=True)
ax[0].plot(-cum_out_ditch, c='green')
ax[0].set_ylabel('Cumulative mass change - \nditch [$kg$]')
ax[0].plot(np.zeros(len(range(0,run_duration))), '--', color='gray')
ax[0].set_title('(a) Ditch sediment output (cumulative)')
ax[0].set_xlim(0,run_duration-1)

ax[1].plot(-(mass_ditch_rut_outflow).cumsum(), c='black')
ax[1].plot(np.zeros(len(range(0,run_duration))), '--', color='gray')
ax[1].set_xlabel('Day')
ax[1].set_ylabel('Cumulative mass change - \nhalf road [$kg$]')
ax[1].set_xlim(0,run_duration)
ax[1].set_title('(b) Rut sediment output (cumulative)')
ax[1].set_xlim(0,run_duration-1)

plt.tight_layout()
plt.show()

#%% 
# TPE loading
#==================================
# plot sediment load to the active layer in the ruts from truck passes
plt.plot(tpe_load_ruts)
plt.xlabel('Day')
plt.ylabel('Cumulative sediment load to the active layer in the ruts \nfrom TPE [$kg$]')
plt.xlim(0,run_duration-1)
plt.show()

# %%
# NODE TRACKING PLOT
#==================================  
t = np.array(oft.t_plot).cumsum()/86400
Maf_atnode = np.array(oft.Maf_plot)

cmap=plt.get_cmap('viridis')
norm = plt.Normalize(26, 28)
for x in range(26, 28):
    plt.plot(t, Maf_atnode[:,x], label=x, color=cmap(norm(x)))
    plt.xlabel("Duration (days)")
    plt.ylabel("$M_{af}:M_{ac}$ at given node")
    plt.title(r'row=%i' %row)
    plt.legend(ncols=3)
plt.show()

# %%
# PHI LIMIT PLOTS
#==================================
fig, ax = plt.subplots()
cmap = plt.get_cmap("viridis")
norm = plt.Normalize(22, 42)

day = range(0, run_duration)

for x in range(22, 42):
    plt.plot(day, np.array(phi_f_a_ruts_min)[:, x], label=x, color=cmap(norm(x)))

ax.axhline(P.phi_limit, color="black", linestyle="--", linewidth=1, label=f"phi_limit = {P.phi_limit}")
plt.xlabel("Duration (days)")
plt.ylabel(r"$\phi_{f,a}$ at given node")
plt.title(r'row=%i' %row)
plt.legend(ncols=3)
plt.tight_layout()
plt.show()
#%%
# DISPLAY GIFS
#==================================  
from IPython.display import Image as IPImage, display   # not 'Image': that would shadow PIL.Image
display(IPImage(filename=os.path.join(outdir, "plots.gif")))
display(IPImage(filename=os.path.join(outdir, "subplots.gif")))
display(IPImage(filename=os.path.join(outdir, "subplots_h.gif")))
display(IPImage(filename=os.path.join(outdir, "subplots_f.gif")))

# %%
