#%%
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed

from roads_model_exp import *

#%% 
# ==========================================================================
# RUN EXPERIMENTAL MODEL -- feed in experimental parameters to the model
# (e.g, slope, truck_num_ini, scat_loss, etc.) and run a single realization
# for each set of parameters. Final log-log plots will be shown for slope,
# truck_num_ini, rock quality, and rainfall (surrogate for flow).
# ==========================================================================

data_df = pd.read_csv(os.path.join(PROJECT_ROOT, "input/all_data.csv"), index_col=0)

rid = data_df.index.values[::4]   # every 4th row of the file: the first month of each site-year
n_workers = max(1, min(14, (os.cpu_count() or 1) - 2))   # rows run at the same time
k_detach = None   # limit on how fast the road releases fines [s/m]; None = no limit

def run_row(value):
    """Run the model for one row of all_data.csv. Returns (row id, result dict)."""
    wy = data_df.loc[data_df.index == value, "wy"].to_numpy()
    site_name = data_df.loc[data_df.index == value, "Site"].to_numpy()
    total_trucks = data_df.loc[data_df.index == value, "total_trucks"].to_numpy()
    S = data_df.loc[data_df.index == value, "S"].to_numpy()
    lat_slope = data_df.loc[data_df.index == value, "xS"].to_numpy()
    u_ps = data_df.loc[data_df.index == value, "u_ps"].to_numpy()
    scat_loss = data_df.loc[data_df.index == value, "scat_loss"].to_numpy()
    compression = data_df.loc[data_df.index == value, "compression"].to_numpy()
    SBeg = pd.to_datetime(data_df.loc[data_df.index == value, "SBeg"].values[0])
    SEnd = pd.to_datetime(data_df.loc[data_df.index == value, "SEnd"].values[0])
    run_duration = (SEnd - SBeg).days
    # trucks per day over the actual period, fraction kept (the CSV's truck_num_ini
    # is total_trucks/30 rounded, which is 0 for many low-traffic rows)
    truck_num_ini = total_trucks / run_duration
    rain_gage = data_df.loc[data_df.index == value, "rg"].to_numpy()
    ditch_n = data_df.loc[data_df.index == value, "n_t"].to_numpy()
    ditch_treatment = data_df.loc[data_df.index == value, "dltrt"].to_numpy()
    ditch_slope = S[0]
    tot_sed = data_df.loc[data_df.index == value, "TotSed"].to_numpy()


    ditch_grain_n = 0.05
    d50_ditch=d50[5]
    tau_c_ditch=tau_c_julien[5]

    wy_i = int(wy[0])
    rainfall_path_intensity = os.path.join(PROJECT_ROOT, f"input/WY{wy_i}_RG_daily_intensity.csv")
    rainfall_path_dt = os.path.join(PROJECT_ROOT, f"input/WY{wy_i}_RG_daily_dt.csv")

    res = run_realization(seed=42, run_duration=run_duration,
                save_plots=False, verbose=False, return_grid=False,
                rainfall_source="historical", rain_seed=None, grid_seed=None,
                porosity_c=porosity_c, porosity_f=porosity_f,
                truck_num_ini=truck_num_ini[0], total_trucks=total_trucks[0], S=S[0], u_ps=u_ps[0], u_pb=2.3e-6,
                F_af0=0.50, F_sf0=1, F_bc0=0.5, scat_loss=scat_loss[0], compression=compression[0],
                tau_c_road=tau_c_road, n_c=n_c, n_f=n_f, d50_road=d50_road,
                ditch_n=ditch_n[0], ditch_grain_n = ditch_grain_n, d50_ditch=d50_ditch,
                tau_c_ditch=tau_c_ditch, ditch_slope=ditch_slope, ditch_treatment=ditch_treatment[0],
                rain_zero_prob=0.6, rain_lam=7, rain_duration_mean=8, rain_gage=rain_gage, tot_sed=tot_sed,
                phi_limit=0.28, wy=wy, site=site_name, rain_start=SBeg, rain_end=SEnd,
                historical_csv_path_intensity=rainfall_path_intensity, lat_slope=lat_slope[0],
                historical_csv_path_dt=rainfall_path_dt, k_detach=k_detach)
    return value, res


# "fork" so this also works from a notebook/interactive cell, where the worker
# processes cannot re-import run_row
sweep_results = {}
skipped = []   # (row id, error type, message) for rows that failed
with ProcessPoolExecutor(n_workers, mp_context=mp.get_context("fork")) as pool:
    futures = {pool.submit(run_row, value): value for value in rid}
    for i, fut in enumerate(as_completed(futures)):
        name = futures[fut]
        try:
            res = fut.result()[1]
            sweep_results[name] = [res]
            print(f"  {i+1}/{len(rid)} {name}: duration = {res['wall_time']:.2f} sec", flush=True)
        except Exception as exc:   # e.g. the row's rain gauge is missing for its water year
            skipped.append((str(name), type(exc).__name__, str(exc)[:80]))
            print(f"  {i+1}/{len(rid)} SKIPPED {name}: {type(exc).__name__}: {str(exc)[:80]}", flush=True)

# rows finish in any order; put them back in file order
sweep_results = {name: sweep_results[name] for name in rid if name in sweep_results}

if skipped:
    print(f"\n{len(skipped)} of {len(rid)} rows skipped:")
    for row in skipped:
        print("  ", row)

#%%
# ------ experiment mass (TotSed from all_data.csv) for each setting ------
sweep_labels = list(sweep_results.keys())
sweep_tot_sed = [
    np.array([r["tot_sed"].sum() for r in sweep_results[name]])
    for name in sweep_labels
]

#%%
# ------ cutslope-only sediment mass, same structure as above ------
# cutslope_mass is the cutslope side only: ditch outlet outflow plus half-road
# outflow (columns up to the crown) -- see run_realization for details.
sweep_cutslope_mass = [
    np.array([r["cutslope_mass"].sum() for r in sweep_results[name]])
    for name in sweep_labels
]

#%%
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
        r['mass_ditch_outflow'].cumsum()[-1] for r in sweep_results[name]])
        for name in sweep_labels
    ]
#%%
print(f"\n--- Summary ---")
print(f"{'Setting':<28}{'Rainfall (mm)':<16}{'Experiment mass':>20}{'Cutslope mass':>20}{'Ditch mass':>16}{'Rut mass':>16}")
for name, rain, arr, arr_cut, arr_ditch, arr_rut in zip(sweep_labels, sweep_rainfall, sweep_tot_sed, sweep_cutslope_mass, sweep_ditch_mass, sweep_rut_mass):
    print(f"{name:<28}{rain.mean():<16.2f}{arr.mean():>16.2f}{arr_cut.mean():>20.2f}{arr_ditch.mean():>16.2f}{arr_rut.mean():>16.2f}")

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
    mass = np.array([r["cutslope_mass"].sum() for r in runs])
    color = cmap(i / max(len(sweep_labels) - 1, 1))
    ax.scatter(rain, mass, color=color, label=name, alpha=0.7)
ax.set_xlabel("Total rainfall [mm]")
ax.set_ylabel("Cutslope road mass, water-transported [kg]")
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
mean_by_setting = [arr.mean() for arr in sweep_cutslope_mass]
ax.scatter(sweep_param_values, mean_by_setting, color="red", 
        marker="o", label="Mean")

# ------ quantify the relationship: linear fit across every individual
# realization (not just the means), so the fit reflects the full
# spread of outcomes at each setting, not an artificially smoothed
# summary. ------
all_x = np.repeat(sweep_param_values, [len(a) for a in sweep_cutslope_mass])   # one point per realization
all_y = np.concatenate(sweep_cutslope_mass)
slope_fit, intercept_fit = np.polyfit(all_x, all_y, 1)
y_pred = slope_fit * all_x + intercept_fit
ss_res = np.sum((all_y - y_pred) ** 2)
ss_tot = np.sum((all_y - all_y.mean()) ** 2)
r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")

x_line = np.array([min(sweep_param_values), max(sweep_param_values)])
ax.plot(x_line, slope_fit * x_line + intercept_fit, color="black",
        linestyle="--", linewidth=1.5,
        label=f"Linear fit (slope={slope_fit}, R²={r_squared})")

print(f"\n--- Relationship between total traffic and cutslope road mass ---")
print(f"  slope (Δkg per unit Total traffic): {slope_fit}")
print(f"  intercept: {intercept_fit}")
print(f"  R² (based on every individual realization, n={len(all_x)}): {r_squared}")
if r_squared < 0.3:
    print(f"  NOTE: low R² -- total traffic explains only a small share of the "
        f"variation; rainfall/grid-noise randomness likely dominates over "
        f"this parameter's effect at the tested values.")

ax.set_xlabel("Total traffic")
ax.set_ylabel("Cutslope road mass, water-transported [kg]")
ax.set_title(f"Sediment output vs. Total traffic, paired by rainfall seed")
ax.legend()
plt.tight_layout()
plt.show()


#%%
fig, ax = plt.subplots(figsize=(8, 6))
mean_cutslope_by_setting = [arr.mean() for arr in sweep_cutslope_mass]
ax.scatter(sweep_param_values, mean_cutslope_by_setting, color="orange",
    marker="o", label="Mean (cutslope only)")

all_x = np.repeat(sweep_param_values, [len(a) for a in sweep_cutslope_mass])
all_y_cutslope = np.concatenate(sweep_cutslope_mass)
keep = (all_x > 0) & (all_y_cutslope > 0)   # log10 needs positive values on both axes
if (~keep).any():
    print(f"  log-log fit: dropped {(~keep).sum()} of {keep.size} realizations with zero/negative traffic or cutslope mass")
all_y_cutslope = all_y_cutslope[keep]
all_x = all_x[keep]

log_x_cut = np.log10(all_x)
log_y_cut = np.log10(all_y_cutslope)
b_fit_cut, log_a_fit_cut = np.polyfit(log_x_cut, log_y_cut, 1)
a_fit_cut = 10 ** log_a_fit_cut
log_y_pred_cut = b_fit_cut * log_x_cut + log_a_fit_cut
ss_res_cut = np.sum((log_y_cut - log_y_pred_cut) ** 2)
ss_tot_cut = np.sum((log_y_cut - log_y_cut.mean()) ** 2)
r_squared_cut = 1 - ss_res_cut / ss_tot_cut if ss_tot_cut > 0 else float("nan")

x_line = np.array([all_x.min(), all_x.max()])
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
#%%
# ------ modelled vs. measured sediment, one point per row ------
measured = np.array([arr.mean() for arr in sweep_tot_sed])
modelled = np.array([arr.mean() for arr in sweep_cutslope_mass])
row_slope = np.array([sweep_results[name][0]["S"] for name in sweep_labels])
keep = (measured > 0) & (modelled > 0)   # log axes need positive values
print(f"\n--- Modelled vs. measured sediment ---")
print(f"  plotted {keep.sum()} of {keep.size} rows; {(~keep).sum()} left out (zero or missing on either axis)")

if keep.any():
    ratio = modelled[keep] / measured[keep]
    print(f"  median modelled/measured = {np.median(ratio):.2f}; within a factor of 10: {np.mean(np.abs(np.log10(ratio)) <= 1):.0%}")

    fig, ax = plt.subplots(figsize=(8, 6.5))
    lims = [min(measured[keep].min(), modelled[keep].min()) / 1.5,
            max(measured[keep].max(), modelled[keep].max()) * 1.5]
    ax.plot(lims, lims, color="0.35", linewidth=1.5, label="1:1", zorder=1)
    slope_cmap = plt.matplotlib.colors.LinearSegmentedColormap.from_list(
        "slope_blues", plt.get_cmap("Blues")(np.linspace(0.35, 1.0, 256)))   # one hue, darker = steeper
    pts = ax.scatter(measured[keep], modelled[keep], c=row_slope[keep], cmap=slope_cmap,
                     s=50, edgecolor="white", linewidth=0.8, zorder=2)
    fig.colorbar(pts, ax=ax, label="Road slope [m/m]")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect("equal")
    ax.grid(True, color="0.92", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Measured sediment, TotSed [kg]")
    ax.set_ylabel("Modelled cutslope sediment [kg]")
    ax.set_title("Modelled vs. measured sediment")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.show()
# %%
