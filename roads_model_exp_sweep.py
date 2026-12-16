#%%
from roads_model_exp import *

#%% 
# ==========================================================================
# RUN EXPERIMENTAL MODEL -- feed in experimental parameters to the model
# (e.g, slope, truck_num_ini, scat_loss, etc.) and run a single realization
# for each set of parameters. Final log-log plots will be shown for slope,
# truck_num_ini, rock quality, and rainfall (surrogate for flow).
# ==========================================================================

data_df = pd.read_csv("input/all_data.csv", index_col=0)

rid = data_df.index.values[0:450]  # run the first 450

sweep_results = {}
for i, value in enumerate(rid):
    name = value
    print(f"\n=== {name} ===")

    runs = []
    
    wy = data_df.loc[data_df.index == value, "wy"].to_numpy()
    site_name = data_df.loc[data_df.index == value, "Site"].to_numpy()
    truck_num_ini = data_df.loc[data_df.index == value, "truck_num_ini"].to_numpy()
    total_trucks = data_df.loc[data_df.index == value, "total_trucks"].to_numpy()
    S = data_df.loc[data_df.index == value, "S"].to_numpy()
    lat_slope = data_df.loc[data_df.index == value, "xS"].to_numpy()
    u_ps = data_df.loc[data_df.index == value, "u_ps"].to_numpy()
    scat_loss = data_df.loc[data_df.index == value, "scat_loss"].to_numpy()
    compression = data_df.loc[data_df.index == value, "compression"].to_numpy()
    SBeg = pd.to_datetime(data_df.loc[data_df.index == value, "SBeg"].values[0])
    SEnd = pd.to_datetime(data_df.loc[data_df.index == value, "SEnd"].values[0])
    run_duration = (SEnd - SBeg).days
    rain_gage = data_df.loc[data_df.index == value, "rg"].to_numpy()

    if wy == 2022:
        rainfall_path_intensity = PROJECT_ROOT+"/input/WY2022_RG_daily_intensity.csv"
        rainfall_path_dt = PROJECT_ROOT+"/input/WY2022_RG_daily_dt.csv"
    elif wy == 2023:
        rainfall_path_intensity = PROJECT_ROOT+"/input/WY2023_RG_daily_intensity.csv"
        rainfall_path_dt = PROJECT_ROOT+"/input/WY2023_RG_daily_dt.csv"
    elif wy == 2024:
        rainfall_path_intensity = PROJECT_ROOT+"/input/WY2024_RG_daily_intensity.csv"
        rainfall_path_dt = PROJECT_ROOT+"/input/WY2024_RG_daily_dt.csv"
    elif wy == 2025:
        rainfall_path_intensity = PROJECT_ROOT+"/input/WY2025_RG_daily_intensity.csv"
        rainfall_path_dt = PROJECT_ROOT+"/input/WY2025_RG_daily_dt.csv"

    res = run_realization(seed=42, run_duration=run_duration,
                save_plots=False, verbose=False, return_grid=False,
                rainfall_source="historical", rain_seed=None, grid_seed=None,
                porosity_c=porosity_c, porosity_f=porosity_f,
                truck_num_ini=truck_num_ini[0], total_trucks=total_trucks[0], S=S[0], u_ps=u_ps[0], u_pb=2.3e-6,
                F_af0=0.50, F_sf0=1, F_bc0=0.5, scat_loss=scat_loss[0], compression=compression[0],
                tau_c_road=tau_c_road, n_c=n_c, n_f=n_f, d50_road=d50_road,
                rain_zero_prob=0.6, rain_lam=7, rain_duration_mean=8, rain_gage=rain_gage, 
                phi_limit=0.28, wy=wy, site=site_name, rain_start=SBeg, rain_end=SEnd,
                historical_csv_path_intensity=rainfall_path_intensity, lat_slope=lat_slope[0],
                historical_csv_path_dt=rainfall_path_dt)


    runs.append(res)
    print(f"  Experimental run {i+1}/{len(rid)}: duration = {res['wall_time']:.2f} sec")
    sweep_results[name] = runs


#%%
# ------ compare total_road_mass across parameter settings ------
sweep_labels = list(sweep_results.keys())
sweep_road_mass = [
    np.array([r["total_road_mass"].sum() for r in sweep_results[name]])
    for name in sweep_labels
]

#%%
# ------ cutslope-only sediment mass, same structure as above ------
# cum_road_mass_change_oft is already the cutslope side only (mass_ditch_inflow
# + mass_ditch_rut_outflow) -- see run_realization for details.
sweep_cutslope_mass = [
    np.array([r["cum_road_mass_change_oft"][-1] for r in sweep_results[name]])
    for name in sweep_labels
]

sweep_rainfall = [np.array([
        r['total_rainfall'] for r in sweep_results[name]])
        for name in sweep_labels
    ]

sweep_traffic = [np.array([
        r['truck_num_ini'] for r in sweep_results[name]])
        for name in sweep_labels
    ]

sweep_total_traffic = [np.array([
        r['total_trucks'] for r in sweep_results[name]])
        for name in sweep_labels
    ]

sweep_rut_mass = [np.array([
        r['mass_ditch_rut_outflow'].cumsum()[-1] for r in sweep_results[name]])
        for name in sweep_labels
    ]

sweep_ditch_mass = [np.array([
        r['mass_ditch_inflow'].cumsum()[-1] for r in sweep_results[name]])
        for name in sweep_labels
    ]
#%%
print(f"\n--- Summary ---")
print(f"{'Setting':<28}{'Rainfall (mm)':<16}{'Total mass':>16}{'Cutslope mass':>20}{'Ditch mass':>16}{'Rut mass':>16}")
for name, rain, arr, arr_cut, arr_ditch, arr_rut in zip(sweep_labels, sweep_rainfall, sweep_road_mass, sweep_cutslope_mass, sweep_ditch_mass, sweep_rut_mass):
    print(f"{name:<28}{rain.mean():<16.2f}{arr.mean():>16.2f}{arr_cut.mean():>20.2f}{arr_ditch.mean():>16.2f}{arr_rut.mean():>16.2f}")


#%% NOT HELPFUL WITH LOTS OF RUNS
# # boxplot: distribution of total_road_mass under each parameter setting
# fig, ax = plt.subplots(figsize=(10, 5))
# ax.boxplot(sweep_road_mass, tick_labels=sweep_labels)
# ax.set_ylabel("Total road mass, water-transported [kg]")
# ax.set_title(f"Effect of model parameters on sediment output ")
# plt.xticks(rotation=30, ha="right")
# plt.tight_layout()
# plt.show()

# #%%
# # boxplot: cutslope-only sediment mass under each parameter setting
# fig, ax = plt.subplots(figsize=(10, 5))
# ax.boxplot(sweep_cutslope_mass, tick_labels=sweep_labels)
# ax.set_ylabel("Cutslope-side road mass, water-transported [kg]")
# ax.set_title(f"Effect of model parameters on CUTSLOPE-ONLY sediment output ")
# plt.xticks(rotation=30, ha="right")
# plt.tight_layout()
# plt.show()

# #%%
# # side-by-side comparison: total vs. cutslope-only, per setting
# fig, ax = plt.subplots(figsize=(10, 5))
# x = np.arange(len(sweep_labels))
# width = 0.35
# total_means = [arr.mean() for arr in sweep_road_mass]
# cutslope_means = [arr.mean() for arr in sweep_cutslope_mass]
# ax.bar(x - width/2, total_means, width, label="Total road mass")
# ax.bar(x + width/2, cutslope_means, width, label="Cutslope-only mass")
# ax.set_xticks(x)
# ax.set_xticklabels(sweep_labels, rotation=30, ha="right")
# ax.set_ylabel("Sediment mass [kg]")
# ax.set_title("Total vs. cutslope-only sediment output, by parameter setting")
# ax.legend()
# plt.tight_layout()
# plt.show()
#%%
# ------ sediment vs. rainfall, colored by parameter setting ------
# Since every setting reuses the same seed pool, each point pair across
# settings saw the SAME rainfall -- this shows whether the relationship
# between rainfall and sediment output shifts depending on the
# parameter value, not just whether the totals shift.
fig, ax = plt.subplots(figsize=(8, 6))
cmap = plt.get_cmap("viridis")
for i, name in enumerate(sweep_labels):
    runs = sweep_results[name]
    rain = np.array([
        np.sum(np.multiply(r["intensity_run_dur"], np.multiply(r["dt"], 24)))
        for r in runs
    ])
    mass = np.array([r["total_road_mass"].sum() for r in runs])
    color = cmap(i / max(len(sweep_labels) - 1, 1))
    ax.scatter(rain, mass, color=color, label=name, alpha=0.7)
ax.set_xlabel("Total rainfall [mm]")
ax.set_ylabel("Total road mass, water-transported [kg]")
ax.set_title("Sediment vs. rainfall, by parameter setting")
# ax.legend()
plt.tight_layout()
plt.show()


#%%
# ------ paired comparison: same storm sequence across settings ------
# One line per seed, connecting its result across all parameter values
# -- directly visualizes "holding the same rainfall fixed, how does
# sediment output change as the parameter changes?"
sweep_param_values = [sweep_total_traffic[i].mean() for i, name in enumerate(sweep_labels)]
# sweep_param_values = [0.1 if v == 0 else v for v in sweep_param_values]
fig, ax = plt.subplots(figsize=(8, 6))
mean_by_setting = [arr for arr in sweep_road_mass]
ax.scatter(sweep_param_values, mean_by_setting, color="red", 
        marker="o", label="Mean")

# ------ quantify the relationship: linear fit across every individual
# realization (not just the means), so the fit reflects the full
# spread of outcomes at each setting, not an artificially smoothed
# summary. ------
all_x = np.array(sweep_param_values)
all_y = np.array(sweep_road_mass)
slope_fit, intercept_fit = np.polyfit(all_x, all_y, 1)
y_pred = slope_fit * all_x + intercept_fit
ss_res = np.sum((all_y - y_pred) ** 2)
ss_tot = np.sum((all_y - all_y) ** 2)
r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")

x_line = np.array([min(sweep_param_values), max(sweep_param_values)])
ax.plot(x_line, slope_fit * x_line + intercept_fit, color="black",
        linestyle="--", linewidth=1.5,
        label=f"Linear fit (slope={slope_fit}, R²={r_squared})")

print(f"\n--- Relationship between total traffic and total road mass ---")
print(f"  slope (Δkg per unit Total traffic): {slope_fit}")
print(f"  intercept: {intercept_fit}")
print(f"  R² (based on every individual realization, n={len(all_x)}): {r_squared}")
if r_squared < 0.3:
    print(f"  NOTE: low R² -- total traffic explains only a small share of the "
        f"variation; rainfall/grid-noise randomness likely dominates over "
        f"this parameter's effect at the tested values.")

ax.set_xlabel("Total traffic")
ax.set_ylabel("Total road mass, water-transported [kg]")
ax.set_title(f"Sediment output vs. Total traffic, paired by rainfall seed")
ax.legend()
plt.tight_layout()
plt.show()


#%%
# ------ log-log version, with a power-law fit ------
# Log scales need strictly positive values on both axes -- skip if
# either the parameter or any sediment value isn't positive (e.g.
# SWEEP_PARAM includes 0 or negative values, or some realization
# produced exactly 0 kg of sediment).
fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(sweep_param_values, mean_by_setting, color="red", 
           marker="o", label="Mean")

# power-law fit: y = a * x^b  <=>  log(y) = log(a) + b*log(x)
# -- same idea as the linear fit above, just done in log-log space
all_y = all_y[all_x > 0]  # only keep positive x values
all_x = all_x[all_x > 0]  # only keep positive x values

log_x = np.log10(all_x)
log_y = np.log10(all_y)
b_fit, log_a_fit = np.polyfit(log_x, log_y, 1)
a_fit = 10 ** log_a_fit
log_y_pred = b_fit * log_x + log_a_fit
ss_res_log = np.sum((log_y - log_y_pred) ** 2)
ss_tot_log = np.sum((log_y - log_y.mean()) ** 2)
r_squared_log = 1 - ss_res_log / ss_tot_log if ss_tot_log > 0 else float("nan")

x_line = np.array([min(sweep_param_values), max(sweep_param_values)])
ax.plot(x_line, a_fit * x_line ** b_fit, color="black", linestyle="--",
        linewidth=1.5, label=f"Power-law fit (slope/exponent b={b_fit}, R²={r_squared_log})")

print(f"\n--- Power-law fit: total road mass = a * total traffic^b ---")
print(f"  a = {a_fit}, b (exponent) = {b_fit}")
print(f"  R² (log-log space, n={len(all_x)}): {r_squared_log}")

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel(f"total traffic (log scale)")
ax.set_ylabel("Total road mass, water-transported [kg] (log scale)")
ax.set_title(f"Sediment output vs. total traffic -- log-log")
ax.legend()
plt.tight_layout()
plt.show()

#%%
fig, ax = plt.subplots(figsize=(8, 6))
mean_cutslope_by_setting = [arr.mean() for arr in sweep_cutslope_mass]
ax.scatter(sweep_param_values, mean_cutslope_by_setting, color="orange",
    marker="o", label="Mean (cutslope only)")

all_x = np.array(sweep_param_values)
all_y_cutslope = np.array(sweep_cutslope_mass)
all_y_cutslope = all_y_cutslope[all_x > 0]  # only keep positive x values
all_x = all_x[all_x > 0] 

log_x_cut = np.log10(all_x)
log_y_cut = np.log10(all_y_cutslope)
b_fit_cut, log_a_fit_cut = np.polyfit(log_x_cut, log_y_cut, 1)
a_fit_cut = 10 ** log_a_fit_cut
log_y_pred_cut = b_fit_cut * log_x_cut + log_a_fit_cut
ss_res_cut = np.sum((log_y_cut - log_y_pred_cut) ** 2)
ss_tot_cut = np.sum((log_y_cut - log_y_cut.mean()) ** 2)
r_squared_cut = 1 - ss_res_cut / ss_tot_cut if ss_tot_cut > 0 else float("nan")

x_line = np.array([min(sweep_param_values), max(sweep_param_values)])
ax.plot(x_line, a_fit_cut * x_line ** b_fit_cut, color="black", linestyle="--",
    linewidth=1.5, label=f"Power-law fit (slope/exponent b={b_fit_cut}, R²={r_squared_cut})")

print(f"\n--- Power-law fit: cutslope-only mass = a * Total traffic^b ---")
print(f"  a = {a_fit_cut:}, b (exponent) = {b_fit_cut:}")
print(f"  R² (log-log space, n={len(all_x)}): {r_squared_cut:}")

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel(f"Total traffic (log scale)")
ax.set_ylabel("Cutslope-only road mass [kg] (log scale)")
ax.set_title(f"Cutslope-only sediment output vs. Total traffic -- log-log")
ax.legend()
plt.tight_layout()
plt.show()
# %%
