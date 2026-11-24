"""
Runs the model-parameter sweep (porosity, TPE settings, etc.) across
multiple mini Monte Carlo ensembles.
Requires oft_model_core.py in the same folder (imports run_realization()
and the plotting/analysis helpers from it).
"""
#%%
from oft_model_core import *

#%%
# ==========================================================================
# PARAMETER SWEEP -- run the ensemble multiple times with DIFFERENT model
# parameters (porosity, TPE truck/scatter settings, roughness, critical
# shear stress, etc.), instead of varying only the rainfall. Each parameter
# setting gets its own mini Monte Carlo ensemble (same pool of seeds
# reused across settings -- "common random numbers" -- so differences
# between settings aren't confounded by also getting different rainfall).
# ==========================================================================
if __name__ == "__main__":
    N_REALIZATIONS_PER_SETTING = 3   # rainfall/grid realizations per parameter setting
    SWEEP_RUN_DURATION = 30

    # Rainfall source for the sweep
    SWEEP_RAINFALL_SOURCE = "historical"

    # =========================================================================
    # SINGLE-PARAMETER RANGE SWEEP -- just set the parameter name and the
    # list (or range) of values to test it at. The sweep is built for you.
    #
    #   SWEEP_PARAM  = the run_realization() keyword argument to vary
    #   SWEEP_VALUES = the values to test it at
    #
    # Examples:
    #   SWEEP_VALUES = [0.5, 0.6, 0.7]            # explicit list
    #   SWEEP_VALUES = np.arange(0.5, 0.8, 0.1)   # CAUTION: floating-point step
    #                                              # sizes can add a stray extra
    #                                              # value (e.g. this can produce
    #                                              # 0.5, 0.6, 0.7, 0.7999999999999999)
    #   SWEEP_VALUES = np.linspace(0.3, 0.7, 5)   # safer: exact count, no float drift
    #
    # Can change the following: porosity_c, porosity_f, scat_loss, tau_c_road,
    # truck_num_ini, n_c, n_f, d50_road, F_af0, F_bc0, F_sf0, compression, u_ps, S, u_pb
    # rain_zero_prob, rain_lam, rain_duration_mean
    # =========================================================================
    RUN_SINGLE_PARAM_SWEEP =False         # set False to skip the SWEEP_PARAM sweep below
    RUN_TWO_PARAM_SWEEP = True  # set True to run the two parameter sweep
 
    if RUN_SINGLE_PARAM_SWEEP:

        SWEEP_PARAM = "S"  # the run_realization() keyword argument to varyy
    #may or may not have to update code with type as int (truck_num for example)
        SWEEP_VALUES = [0.05, 0.13]  # the values to test it at
        PARAM_OVERRIDES = {"truck_num_ini": 50}

        PARAM_SWEEP = [
         {"name": f"{SWEEP_PARAM}={v:g}", SWEEP_PARAM: v, **PARAM_OVERRIDES}
            for v in SWEEP_VALUES
        ]

    # ---- Alternative: comparing several DIFFERENT parameters at once ----
    # instead of one parameter across a range, uncomment this style instead:
    # PARAM_SWEEP = [
    #     {"name": "Baseline"},
    #     {"name": "High porosity", "porosity_c": 0.5, "porosity_f": 0.5},
    #     {"name": "Low porosity", "porosity_c": 0.2, "porosity_f": 0.2},
    #     {"name": "More truck passes", "truck_num_ini": 10},
    #     {"name": "Fewer truck passes", "truck_num_ini": 1},
    #     {"name": "High scatter loss", "scat_loss": 0.02},
    #     {"name": "Low critical shear stress", "tau_c_road": 0.05},
    # ]

        sweep_results = {}
        xsec_results = {}     # name -> list of per-seed cross-section / rut-depth data
        XSEC_ROW = 100        # must match the row stored in xsec_pre in the core
        RUT_COLS = {"left rut": (18, 32), "right rut": (33, 47)}   # same windows as `ruts` in the core

        for params in PARAM_SWEEP:
            name = params.get("name", "unnamed")
            kwargs = {k: v for k, v in params.items() if k != "name"}
            print(f"\n=== Parameter setting: {name} ({kwargs if kwargs else 'defaults'}) ===")

            runs = []
            xsecs = []
            for i in range(N_REALIZATIONS_PER_SETTING):
            # same seed pool (0..N-1) reused for every parameter setting,
            # so each setting sees the same set of rainfall/noise draws
                res = run_realization(
                    seed=i, run_duration=SWEEP_RUN_DURATION,
                    save_plots=False, verbose=False, return_grid=True,
                    rainfall_source=SWEEP_RAINFALL_SOURCE, **kwargs,
                )

                # ---- cross-section + rut depth, taken from this run's final grid ----
                mg = res["mg"]
                nodes = mg.nodes[XSEC_ROW, :].flatten()
                post = mg.at_node["topographic__elevation"][nodes].copy()
                pre = res["xsec_pre"]
                lowering = pre - post                       # + = lower than start
                xsecs.append({
                    "x": res["X"][XSEC_ROW].copy(), "pre": pre.copy(), "post": post,
                    "lowering": lowering,
                    "depth_max":  {r: lowering[c0:c1].max()  * 1000 for r, (c0, c1) in RUT_COLS.items()},
                    "depth_mean": {r: lowering[c0:c1].mean() * 1000 for r, (c0, c1) in RUT_COLS.items()},
                })
                # drop the big grid objects so 10 realizations x many settings stay small
                for k in ("mg", "X", "xsec_pre", "active_init", "surfacing_init", "ballast_init"):
                    res.pop(k, None)

                runs.append(res)
            sweep_results[name] = runs
            xsec_results[name] = xsecs

        # ------ cross-section + rut depth across parameter settings ------
        xs_names = list(xsec_results.keys())
        colors = plt.cm.viridis(np.linspace(0, 0.9, len(xs_names)))
        CROP = slice(10, 55)
        first = xsec_results[xs_names[0]][0]

        print(f"\n--- Rut depth at row {XSEC_ROW}, mm lower than start "
              f"({N_REALIZATIONS_PER_SETTING} realizations, mean +/- std) ---")
        print(f"{'Setting':<28}{'Left max':>14}{'Right max':>14}{'Left mean':>14}{'Right mean':>14}")
        for n in xs_names:
            g = lambda key, r: np.array([d[key][r] for d in xsec_results[n]])
            print(f"{n:<28}"
                  f"{g('depth_max','left rut').mean():>8.2f}+/-{g('depth_max','left rut').std():<4.1f}"
                  f"{g('depth_max','right rut').mean():>8.2f}+/-{g('depth_max','right rut').std():<4.1f}"
                  f"{g('depth_mean','left rut').mean():>8.2f}+/-{g('depth_mean','left rut').std():<4.1f}"
                  f"{g('depth_mean','right rut').mean():>8.2f}+/-{g('depth_mean','right rut').std():<4.1f}")

        fig, ax = plt.subplots(1, 3, figsize=(18, 5), gridspec_kw={"width_ratios": [2, 2, 1.3]})

        # left: cross-section, solid = after, dashed = each setting's own starting surface
        for n, c in zip(xs_names, colors):
            d = xsec_results[n][0]                       # seed 0
            ax[0].plot(d["x"][CROP], d["pre"][CROP], "--", color=c, alpha=0.6)
            ax[0].plot(d["x"][CROP], d["post"][CROP], color=c, label=n)
            # middle: elevation change (ruts go down, berms go up)
            ax[1].plot(d["x"][CROP], -d["lowering"][CROP] * 1000, color=c, label=n)
        ax[0].set_title(f"Cross-section, row {XSEC_ROW} (seed 0)\nsolid = after, dashed = start")
        ax[0].set_xlabel("x (m)"); ax[0].set_ylabel("elevation (m)"); ax[0].legend(fontsize=8)

        ax[1].set_title("Change in elevation from start (ruts go down, berms go up)")
        ax[1].set_xlabel("x (m)"); ax[1].set_ylabel("elevation change (mm)")
        ax[1].axhline(0, color="gray", lw=0.8)
        ax[1].text(0.02, 0.04, "lower than start", transform=ax[1].transAxes, color="gray")
        ax[1].text(0.02, 0.93, "higher than start", transform=ax[1].transAxes, color="gray")
        ax[1].legend(fontsize=8)
        first = xsec_results[xs_names[0]][0]
        for rut, (c0, c1) in RUT_COLS.items():
            ax[1].axvspan(first["x"][c0], first["x"][c1 - 1], color="gray", alpha=0.08)

        # right: max rut depth (positive number) by setting, mean +/- std across realizations
        w = 0.8 / len(RUT_COLS)
        for k, rut in enumerate(RUT_COLS):
            m = [np.mean([d["depth_max"][rut] for d in xsec_results[n]]) for n in xs_names]
            s = [np.std([d["depth_max"][rut] for d in xsec_results[n]]) for n in xs_names]
            ax[2].bar(np.arange(len(xs_names)) + k * w, m, w, yerr=s, capsize=3, label=rut)
        ax[2].set_xticks(np.arange(len(xs_names)) + w / 2)
        ax[2].set_xticklabels(xs_names, rotation=30, ha="right")
        ax[2].set_ylabel("max rut depth (mm)"); ax[2].set_title("Rut depth by setting")
        ax[2].legend()

        plt.tight_layout(); plt.show()

        # ------ compare total_road_mass across parameter settings ------
        sweep_labels = list(sweep_results.keys())
        sweep_road_mass = [
            np.array([r["total_road_mass"].sum() for r in sweep_results[name]])
            for name in sweep_labels
        ]

    # ------ cutslope-only sediment mass, same structure as above ------
    # cum_road_mass_change_oft is already the cutslope side only (mass_ditch_inflow
    # + mass_ditch_rut_outflow) -- see run_realization for details.
        sweep_cutslope_mass = [
            np.array([r["cum_road_mass_change_oft"][-1] for r in sweep_results[name]])
            for name in sweep_labels
        ]

        print(f"\n--- Parameter sweep summary ({N_REALIZATIONS_PER_SETTING} realizations each) ---")
        print(f"{'Setting':<28}{'Mean total mass':>16}{'Std':>10}{'Mean cutslope mass':>20}{'Std':>10}")
        for name, arr, arr_cut in zip(sweep_labels, sweep_road_mass, sweep_cutslope_mass):
            print(f"{name:<28}{arr.mean():>16.2f}{arr.std():>10.2f}{arr_cut.mean():>20.2f}{arr_cut.std():>10.2f}")

    # boxplot: distribution of total_road_mass under each parameter setting
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.boxplot(sweep_road_mass, tick_labels=sweep_labels)
        ax.set_ylabel("Total road mass, water-transported [kg]")
        ax.set_title(f"Effect of model parameters on sediment output "
                 f"({N_REALIZATIONS_PER_SETTING} realizations per setting)")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.show()

    # boxplot: cutslope-only sediment mass under each parameter setting
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.boxplot(sweep_cutslope_mass, tick_labels=sweep_labels)
        ax.set_ylabel("Cutslope-side road mass, water-transported [kg]")
        ax.set_title(f"Effect of model parameters on CUTSLOPE-ONLY sediment output "
                    f"({N_REALIZATIONS_PER_SETTING} realizations per setting)")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.show()

    # side-by-side comparison: total vs. cutslope-only, per setting
        fig, ax = plt.subplots(figsize=(10, 5))
        x = np.arange(len(sweep_labels))
        width = 0.35
        total_means = [arr.mean() for arr in sweep_road_mass]
        cutslope_means = [arr.mean() for arr in sweep_cutslope_mass]
        ax.bar(x - width/2, total_means, width, label="Total road mass")
        ax.bar(x + width/2, cutslope_means, width, label="Cutslope-only mass")
        ax.set_xticks(x)
        ax.set_xticklabels(sweep_labels, rotation=30, ha="right")
        ax.set_ylabel("Sediment mass [kg]")
        ax.set_title("Total vs. cutslope-only sediment output, by parameter setting")
        ax.legend()
        plt.tight_layout()
        plt.show()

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
        ax.legend()
        plt.tight_layout()
        plt.show()

    # ------ paired comparison: same storm sequence across settings ------
    # One line per seed, connecting its result across all parameter values
    # -- directly visualizes "holding the same rainfall fixed, how does
    # sediment output change as the parameter changes?"
        if all(SWEEP_PARAM in params for params in PARAM_SWEEP):
            sweep_param_values = [params[SWEEP_PARAM] for params in PARAM_SWEEP]
            fig, ax = plt.subplots(figsize=(8, 6))
            for seed_idx in range(N_REALIZATIONS_PER_SETTING):
                mass_by_setting = [
                    sweep_results[name][seed_idx]["total_road_mass"].sum()
                    for name in sweep_labels
                ]
                ax.plot(sweep_param_values, mass_by_setting, color="gray", alpha=0.3, marker="o")
            mean_by_setting = [arr.mean() for arr in sweep_road_mass]
            ax.plot(sweep_param_values, mean_by_setting, color="red", linewidth=2,
                    marker="o", label="Mean")

        # ------ quantify the relationship: linear fit across every individual
        # realization (not just the means), so the fit reflects the full
        # spread of outcomes at each setting, not an artificially smoothed
        # summary. ------
            all_x = np.repeat(sweep_param_values, N_REALIZATIONS_PER_SETTING)
            all_y = np.concatenate(sweep_road_mass)
            slope_fit, intercept_fit = np.polyfit(all_x, all_y, 1)
            y_pred = slope_fit * all_x + intercept_fit
            ss_res = np.sum((all_y - y_pred) ** 2)
            ss_tot = np.sum((all_y - all_y.mean()) ** 2)
            r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")

            x_line = np.array([min(sweep_param_values), max(sweep_param_values)])
            ax.plot(x_line, slope_fit * x_line + intercept_fit, color="black",
                    linestyle="--", linewidth=1.5,
                    label=f"Linear fit (slope={slope_fit:.4g}, R²={r_squared:.3f})")

            print(f"\n--- Relationship between {SWEEP_PARAM} and total road mass ---")
            print(f"  slope (Δkg per unit {SWEEP_PARAM}): {slope_fit:.4f}")
            print(f"  intercept: {intercept_fit:.4f}")
            print(f"  R² (based on every individual realization, n={len(all_x)}): {r_squared:.4f}")
            if r_squared < 0.3:
                print(f"  NOTE: low R² -- {SWEEP_PARAM} explains only a small share of the "
                    f"variation; rainfall/grid-noise randomness likely dominates over "
                    f"this parameter's effect at the tested values.")

            ax.set_xlabel(SWEEP_PARAM)
            ax.set_ylabel("Total road mass, water-transported [kg]")
            ax.set_title(f"Sediment output vs. {SWEEP_PARAM}, paired by rainfall seed")
            ax.legend()
            plt.tight_layout()
            plt.show()

        # ------ log-log version, with a power-law fit ------
        # Log scales need strictly positive values on both axes -- skip if
        # either the parameter or any sediment value isn't positive (e.g.
        # SWEEP_PARAM includes 0 or negative values, or some realization
        # produced exactly 0 kg of sediment).
            if all(v > 0 for v in sweep_param_values) and all(all_y > 0):
                fig, ax = plt.subplots(figsize=(8, 6))
                for seed_idx in range(N_REALIZATIONS_PER_SETTING):
                    mass_by_setting = [
                        sweep_results[name][seed_idx]["total_road_mass"].sum()
                        for name in sweep_labels
                    ]
                    ax.plot(sweep_param_values, mass_by_setting, color="gray", alpha=0.3, marker="o")
                ax.plot(sweep_param_values, mean_by_setting, color="red", linewidth=2,
                        marker="o", label="Mean")
 
            # power-law fit: y = a * x^b  <=>  log(y) = log(a) + b*log(x)
            # -- same idea as the linear fit above, just done in log-log space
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
                        linewidth=1.5, label=f"Power-law fit (slope/exponent b={b_fit:.3g}, R²={r_squared_log:.3f})")
 
                print(f"\n--- Power-law fit: total road mass = a * {SWEEP_PARAM}^b ---")
                print(f"  a = {a_fit:.4f}, b (exponent) = {b_fit:.4f}")
                print(f"  R² (log-log space, n={len(all_x)}): {r_squared_log:.4f}")
 
                ax.set_xscale("log")
                ax.set_yscale("log")
                ax.set_xlabel(f"{SWEEP_PARAM} (log scale)")
                ax.set_ylabel("Total road mass, water-transported [kg] (log scale)")
                ax.set_title(f"Sediment output vs. {SWEEP_PARAM} -- log-log")
                ax.legend()
                plt.tight_layout()
                plt.show()
            else:
                print(f"\nSkipped log-log plot: {SWEEP_PARAM} or total road mass includes "
                    f"zero/negative values, which can't be shown on a log scale.")

                # ------ cutslope-only log-log version, with its own power-law fit ------
            all_y_cutslope = np.concatenate(sweep_cutslope_mass)
            if all(v > 0 for v in sweep_param_values) and all(all_y_cutslope > 0):
                fig, ax = plt.subplots(figsize=(8, 6))
                for seed_idx in range(N_REALIZATIONS_PER_SETTING):
                    mass_by_setting_cut = [
                        sweep_results[name][seed_idx]["cum_road_mass_change_oft"][-1]
                        for name in sweep_labels
                    ]
                    ax.plot(sweep_param_values, mass_by_setting_cut, color="gray", alpha=0.3, marker="o")
                mean_cutslope_by_setting = [arr.mean() for arr in sweep_cutslope_mass]
                ax.plot(sweep_param_values, mean_cutslope_by_setting, color="orange", linewidth=2,
                        marker="o", label="Mean (cutslope only)")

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
                        linewidth=1.5, label=f"Power-law fit (slope/exponent b={b_fit_cut:.3g}, R²={r_squared_cut:.3f})")

                print(f"\n--- Power-law fit: cutslope-only mass = a * {SWEEP_PARAM}^b ---")
                print(f"  a = {a_fit_cut:.4f}, b (exponent) = {b_fit_cut:.4f}")
                print(f"  R² (log-log space, n={len(all_x)}): {r_squared_cut:.4f}")

                ax.set_xscale("log")
                ax.set_yscale("log")
                ax.set_xlabel(f"{SWEEP_PARAM} (log scale)")
                ax.set_ylabel("Cutslope-only road mass [kg] (log scale)")
                ax.set_title(f"Cutslope-only sediment output vs. {SWEEP_PARAM} -- log-log")
                ax.legend()
                plt.tight_layout()
                plt.show()
            else:
                print(f"\nSkipped cutslope-only log-log plot: {SWEEP_PARAM} or cutslope mass "
                    f"includes zero/negative values, which can't be shown on a log scale.")
        
        # ------ additional metric sweeps: fines fraction, road condition,
        # shear behavior, TPE load -- same paired-line style as the mass
        # sweep above, just swapping in a different scalar per realization ------
        def plot_metric_sweep(get_value, ylabel, title):
            """
            Line plot of a scalar metric extracted from each realization's
            result dict, across SWEEP_VALUES. Every realization gets its own
            line (colored by seed), so you can see the full spread rather
            than just a mean trend.

            get_value : function(result_dict) -> float
            """
            x = np.array(SWEEP_VALUES)
            values_by_setting = np.array([
                [get_value(res) for res in sweep_results[name]] for name in sweep_labels
            ])  # shape (n_settings, n_seeds)

            n_seeds = values_by_setting.shape[1]
            cmap = plt.get_cmap("viridis")
            fig, ax = plt.subplots(figsize=(7, 5))

            for seed_idx in range(n_seeds):
                color = cmap(seed_idx / max(n_seeds - 1, 1))
                ax.plot(x, values_by_setting[:, seed_idx], color=color, alpha=0.8,
                        marker="o", markersize=3, linewidth=1, label=f"seed {seed_idx}")

            ax.set_xlabel(SWEEP_PARAM)
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            # legend gets crowded past ~15 seeds -- drop it and rely on the
            # colorbar-style gradient (low seed = dark purple, high seed =
            # yellow) instead
            if n_seeds <= 15:
                ax.legend(fontsize=7, ncol=2)
            plt.tight_layout()
            plt.show()

        if all(SWEEP_PARAM in params for params in PARAM_SWEEP):
            # ------ sediment composition / supply ------
            plot_metric_sweep(lambda res: res["Maf"][-1] / res["Ma"][-1],
                               ylabel="Fines fraction in active layer [-]",
                               title=f"Active-layer fines fraction vs. {SWEEP_PARAM}")

            plot_metric_sweep(lambda res: res["fine_sediment_pumped_kg"],
                               ylabel="Fine sediment pumped [kg]",
                               title=f"Fine sediment pumped vs. {SWEEP_PARAM}")

            plot_metric_sweep(lambda res: res["fine_sediment_scattered_kg"],
                               ylabel="Fine sediment scattered [kg]",
                               title=f"Fine sediment scattered vs. {SWEEP_PARAM}")

            plot_metric_sweep(lambda res: res["sediment_added_kg"],
                               ylabel="Sediment added to active layer [kg]",
                               title=f"Sediment added vs. {SWEEP_PARAM}")

            # ------ physical road condition ------
            plot_metric_sweep(lambda res: res["cum_road_elev_change_dz"][-1],
                               ylabel="Cumulative elevation change [m]",
                               title=f"Net road elevation change vs. {SWEEP_PARAM}")

            plot_metric_sweep(lambda res: (res["sa_arr"][-1] - res["sa_arr"][0]) / (nrows * ncols) * 1000,
                               ylabel="Active-layer depth change [mm]",
                               title=f"Active-layer depth change vs. {SWEEP_PARAM}")

            plot_metric_sweep(lambda res: (res["ss_arr"][-1] - res["ss_arr"][0]) / (nrows * ncols) * 1000,
                               ylabel="Surfacing-layer depth change [mm]",
                               title=f"Surfacing-layer depth change vs. {SWEEP_PARAM}")

            plot_metric_sweep(lambda res: (res["sb_arr"][-1] - res["sb_arr"][0]) / (nrows * ncols) * 1000,
                               ylabel="Ballast-layer depth change [mm]",
                               title=f"Ballast-layer depth change vs. {SWEEP_PARAM}")

            # ------ hydraulics / shear behavior ------
            plot_metric_sweep(lambda res: res["road_shear_cum_arr"][-1],
                               ylabel="Fraction of road exceeding $\\tau_c$ [-]",
                               title=f"Shear-stress exceedance vs. {SWEEP_PARAM}")
            
            # peak shear stress reached at any point during the run
            # Peak mean shear stress, full road vs. truck_num_ini (with tau_c reference line)
            x = np.array(SWEEP_VALUES)
            values_by_setting = np.array([
                [np.max(res["avg_shear_stress_ruts"]) for res in sweep_results[name]]
                for name in sweep_labels
            ])
            n_seeds = values_by_setting.shape[1]
            cmap = plt.get_cmap("viridis")
            fig, ax = plt.subplots(figsize=(7, 5))
            for seed_idx in range(n_seeds):
                color = cmap(seed_idx / max(n_seeds - 1, 1))
                ax.plot(x, values_by_setting[:, seed_idx], color=color, alpha=0.8,
                        marker="o", markersize=3, linewidth=1, label=f"seed {seed_idx}")
            ax.axhline(0.03, color="black", linestyle="--", linewidth=1, label=r"$\tau_c$ = 0.03") #UPDATE TAU_C
            ax.set_xlabel(SWEEP_PARAM)
            ax.set_ylabel("Peak mean shear stress, ruts only [Pa]")
            ax.set_title("Peak mean shear stress vs. truck_num_ini")
            ax.legend(fontsize=7, ncol=2)
            plt.tight_layout()
            plt.show()
            
            plot_metric_sweep(lambda res: res["avg_n_road"][-1],
                               ylabel="Mean roughness, full road [-]",
                               title=f"Roughness vs. {SWEEP_PARAM}")

            plot_metric_sweep(lambda res: res["fs_avg_ruts"][-1],
                               ylabel="Mean shear-stress partitioning fs, ruts only [-]",
                               title=f"Shear partitioning vs. {SWEEP_PARAM}")

            # ------ TPE-specific ------
            plot_metric_sweep(lambda res: res["tpe_load_ruts"][-1],
                               ylabel="Cumulative TPE load to ruts [kg]",
                               title=f"TPE sediment load to ruts vs. {SWEEP_PARAM}")

            # ------ RUTS ONLY: layer mass states (mean kg per rut node, end of run) ------
            for key, label in [
                ("Maf_ruts", "Active-layer fines"),
                ("Mac_ruts", "Active-layer coarse"),
                ("Msf_ruts", "Surfacing-layer fines"),
                ("Msc_ruts", "Surfacing-layer coarse"),
                ("Mbf_ruts", "Ballast-layer fines"),
                ("Mbc_ruts", "Ballast-layer coarse"),
            ]:
                plot_metric_sweep(lambda res, k=key: res[k][-1],
                                  ylabel=f"{label} mass in ruts, end of run [kg/node]",
                                  title=f"{label} mass (ruts) vs. {SWEEP_PARAM}")

            # ------ RUTS ONLY: change from the true initial state ------
            for key, label in [
                ("Maf_ruts", "Active-layer fines"),
                ("Mac_ruts", "Active-layer coarse"),
                ("Msf_ruts", "Surfacing-layer fines"),
                ("Msc_ruts", "Surfacing-layer coarse"),
            ]:
                plot_metric_sweep(lambda res, k=key: res[k][-1] - res["rut_ini"][k],
                                  ylabel=f"{label} mass change in ruts [kg/node]",
                                  title=f"{label} mass change (ruts) vs. {SWEEP_PARAM}")

            # ------ RUTS ONLY: fines fractions ------
            plot_metric_sweep(lambda res: res["Maf_ruts"][-1] / (res["Maf_ruts"][-1] + res["Mac_ruts"][-1]),
                              ylabel="Fines mass fraction, active layer, ruts [-]",
                              title=f"Active-layer fines fraction (ruts) vs. {SWEEP_PARAM}")

            plot_metric_sweep(lambda res: res["Msf_ruts"][-1] / (res["Msf_ruts"][-1] + res["Msc_ruts"][-1]),
                              ylabel="Fines mass fraction, surfacing layer, ruts [-]",
                              title=f"Surfacing-layer fines fraction (ruts) vs. {SWEEP_PARAM}")

            plot_metric_sweep(lambda res: res["Mbf_ruts"][-1] / (res["Mbf_ruts"][-1] + res["Mbc_ruts"][-1]),
                              ylabel="Fines mass fraction, ballast layer, ruts [-]",
                              title=f"Ballast-layer fines fraction (ruts) vs. {SWEEP_PARAM}")

            # Saf:Sac in the ruts -- the same quantity as your fine_frac map
            plot_metric_sweep(lambda res: res["faf_ratio_ruts"][-1],
                              ylabel="Saf:Sac in ruts, end of run [-]",
                              title=f"Active-layer Saf:Sac (ruts) vs. {SWEEP_PARAM}")

            plot_metric_sweep(lambda res: res["faf_ratio_ruts"][-1] - res["faf_ratio_ruts_ini"],
                              ylabel="Change in Saf:Sac in ruts [-]",
                              title=f"Change in Saf:Sac (ruts) vs. {SWEEP_PARAM}")

            # ------ RUTS ONLY: partitioning and roughness (already saved by the core) ------
            plot_metric_sweep(lambda res: np.nanmean(res["fs_avg_ruts"]),
                              ylabel="Mean fs over the run, ruts only [-]",
                              title=f"Run-mean shear partitioning (ruts) vs. {SWEEP_PARAM}")

            plot_metric_sweep(lambda res: np.nanmin(res["fs_avg_ruts"]),
                              ylabel="Minimum fs during the run, ruts only [-]",
                              title=f"Minimum shear partitioning (ruts) vs. {SWEEP_PARAM}")

            plot_metric_sweep(lambda res: res["avg_n_ruts"][-1],
                              ylabel="Mean roughness n, ruts only, end of run [-]",
                              title=f"Roughness in ruts vs. {SWEEP_PARAM}")
            
            # ------ porosity decay time series, ALL settings and ALL seeds on one figure ------
            fig, ax = plt.subplots(figsize=(8, 5))
            cmap = plt.get_cmap("viridis")
            for i, name in enumerate(sweep_labels):
                runs = sweep_results[name]
                color = cmap(i / max(len(sweep_labels) - 1, 1))
                for seed_idx, res in enumerate(runs):
                    ax.plot(range(res["run_duration"]), res["phi_f_a_ruts_min"], color=color,
                            alpha=0.4, linewidth=0.8,
                            label=name if seed_idx == 0 else None)  # one legend entry per setting
            ax.axhline(0.28, color="black", linestyle="--", linewidth=1, label="phi_limit = 0.28") #UPDATE PHI LIMIT
            ax.set_xlabel("Day")
            ax.set_ylabel("Min Active-layer fine porosity in ruts [-]")
            ax.set_title("Porosity decay vs. day, all settings and seeds")
            ax.legend(fontsize=7, ncol=2)
            plt.tight_layout()
            plt.show()

            # ---- scattered/total and pumped/total, one graph, every seed ----
            x = np.array(SWEEP_VALUES)

            def frac(key, res):
                total = res["sediment_added_kg"]
                total = res["sediment_added_kg"]    
                return res[key] / total if total > 0 else np.nan

            scat_frac = np.array([[frac("fine_sediment_scattered_kg", r) for r in sweep_results[name]]
                                for name in sweep_labels])      # shape (n_settings, n_seeds)
            pump_frac = np.array([[frac("fine_sediment_pumped_kg", r) for r in sweep_results[name]]
                                for name in sweep_labels])

            # sanity check: the two fractions should add to 1 (total = scattered + pumped)
            print("max |scattered/total + pumped/total - 1| =",
                np.nanmax(np.abs(scat_frac + pump_frac - 1)))

            fig, ax = plt.subplots(figsize=(7, 5))
            for seed_idx in range(scat_frac.shape[1]):
                ax.plot(x, scat_frac[:, seed_idx], color="tab:orange", alpha=0.5,
                    marker="o", markersize=3, linewidth=1,
                    label="Scattered / total" if seed_idx == 0 else None)
                ax.plot(x, pump_frac[:, seed_idx], color="tab:blue", alpha=0.5,
                    marker="o", markersize=3, linewidth=1,
                    label="Pumped / total" if seed_idx == 0 else None)
                ax.set_xlabel(SWEEP_PARAM)
                ax.set_ylabel("Fraction of total sediment added to active layer [-]")
                ax.set_title(f"Scattered vs. pumped share of added sediment vs. {SWEEP_PARAM}")
                ax.set_ylim(0, 1)
                ax.legend(fontsize=8)
                plt.tight_layout()
                plt.show()

            # ------ shear partitioning (fs) vs. fines state in the ruts ------
            # x = fines measure, y = fs_avg_ruts, colored by SWEEP_PARAM.
            # per_day=False -> one point per run (end of run)
            # per_day=True  -> every day of every run (shows the within-run relationship)
            def scatter_vs_fs(get_x, xlabel, title, per_day=False):
                vals = np.array(SWEEP_VALUES, dtype=float)
                cmap = plt.get_cmap("viridis")
                norm = plt.Normalize(vals.min(), vals.max())
                fig, ax = plt.subplots(figsize=(7, 5))
                xs_all, ys_all = [], []
                for name, v in zip(sweep_labels, vals):
                    for res in sweep_results[name]:
                        x = np.asarray(get_x(res), dtype=float)
                        y = np.asarray(res["fs_avg_ruts"], dtype=float)
                        if not per_day:
                            x, y = np.atleast_1d(x[-1]), np.atleast_1d(y[-1])
                        ok = np.isfinite(x) & np.isfinite(y)
                        ax.scatter(x[ok], y[ok], color=cmap(norm(v)),
                                   alpha=0.5 if per_day else 0.7, s=8 if per_day else 25)
                        xs_all.append(x[ok]); ys_all.append(y[ok])
                xs_all, ys_all = np.concatenate(xs_all), np.concatenate(ys_all)
                r = np.corrcoef(xs_all, ys_all)[0, 1] if xs_all.std() > 0 and ys_all.std() > 0 else np.nan
                fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, label=SWEEP_PARAM)
                ax.set_xlabel(xlabel)
                ax.set_ylabel("Mean shear-stress partitioning fs, ruts only [-]")
                ax.set_title(f"{title}  (r = {r:.2f}, n = {len(xs_all)})")
                plt.tight_layout()
                plt.show()

            # end of run: one point per run
            scatter_vs_fs(lambda res: res["Maf_ruts"],
                          "Active-layer fines mass in ruts, Maf [kg/node]",
                          "fs vs. Maf (end of run)")
            scatter_vs_fs(lambda res: res["faf_ratio_ruts"],
                          "Saf:Sac in ruts [-]",
                          "fs vs. Saf:Sac (end of run)")

            # every day of every run
            scatter_vs_fs(lambda res: res["Maf_ruts"],
                          "Active-layer fines mass in ruts, Maf [kg/node]",
                          "fs vs. Maf (all days)", per_day=True)
            scatter_vs_fs(lambda res: res["faf_ratio_ruts"],
                          "Saf:Sac in ruts [-]",
                          "fs vs. Saf:Sac (all days)", per_day=True)

        else:
            print("\nSkipped additional metric sweeps: this PARAM_SWEEP isn't a single "
                  "SWEEP_PARAM range (e.g. you're using the 'several different "
                  "parameters at once' style), so there's no single x-axis to plot against.")
                  
    if RUN_TWO_PARAM_SWEEP:
        # =========================================================================
        # TWO PARAMETER SWEEP
        # =========================================================================
        GRID_PARAM_1 = "u_ps"
        GRID_VALUES_1 = np.linspace(2.5e-6, 2.5e-3, 10)
 
        GRID_PARAM_2 = "truck_num_ini"
        GRID_VALUES_2 = [1, 2, 3, 4, 6, 8, 10, 20, 30, 40, 50]
 
        N_REALIZATIONS_PER_GRID_CELL = 5   # same role as N_REALIZATIONS_PER_SETTING

        # one flat PARAM_SWEEP-style list: every combination of the two parameters
        GRID_SWEEP = [
            {"name": f"{GRID_PARAM_1}={v1:g}, {GRID_PARAM_2}={v2:g}",
             GRID_PARAM_1: v1, GRID_PARAM_2: v2}
            for v1 in GRID_VALUES_1
            for v2 in GRID_VALUES_2
        ]
        print(f"Two-parameter sweep: {len(GRID_SWEEP)} settings x "
              f"{N_REALIZATIONS_PER_GRID_CELL} realizations = "
              f"{len(GRID_SWEEP) * N_REALIZATIONS_PER_GRID_CELL} runs")

        grid_results = {}
        for params in GRID_SWEEP:
            name = params["name"]
            kwargs = {k: v for k, v in params.items() if k != "name"}
            print(f"\n=== Parameter setting: {name} ===")

            runs = []
            for i in range(N_REALIZATIONS_PER_GRID_CELL):
                # same seed pool (0..N-1) reused for every setting
                res = run_realization(
                    seed=i, run_duration=SWEEP_RUN_DURATION,
                    save_plots=False, verbose=False, return_grid=False,
                    rainfall_source=SWEEP_RAINFALL_SOURCE, **kwargs,
                )
                runs.append(res)
            grid_results[(params[GRID_PARAM_1], params[GRID_PARAM_2])] = runs

        # =====================================================================
        # RESULTS -- same style as the single-parameter sweep:
        #   thin line per seed + bold mean line, one colour per GRID_PARAM_1 value,
        #   GRID_PARAM_2 on the x-axis.
        # =====================================================================
        cmap = plt.get_cmap("viridis")
        colors = {v1: cmap(i / max(len(GRID_VALUES_1) - 1, 1))
                  for i, v1 in enumerate(GRID_VALUES_1)}

        def cell_values(get_value):
            """{(v1, v2): np.array over seeds} for any per-run scalar."""
            return {key: np.array([get_value(r) for r in runs], dtype=float)
                    for key, runs in grid_results.items()}

        def plot_grid_metric(get_value, ylabel, title, logy=False, hline=None, hline_label=None):
            vals = cell_values(get_value)
            fig, ax = plt.subplots(figsize=(8, 6))
            for v1 in GRID_VALUES_1:
                arr = np.array([vals[(v1, v2)] for v2 in GRID_VALUES_2])   # (n_v2, n_seeds)
                for s in range(arr.shape[1]):
                    ax.plot(GRID_VALUES_2, arr[:, s], color=colors[v1], alpha=0.2, linewidth=0.8)
                ax.plot(GRID_VALUES_2, np.nanmean(arr, axis=1), color=colors[v1],
                        marker="o", linewidth=2, label=f"{GRID_PARAM_1}={v1:.1e}")
            if hline is not None:
                ax.axhline(hline, color="black", linestyle="--", linewidth=1, label=hline_label)
            if logy:
                ax.set_yscale("log")
            ax.set_xlabel(GRID_PARAM_2)
            ax.set_ylabel(ylabel)
            ax.set_title(f"{title} vs. {GRID_PARAM_2}, by {GRID_PARAM_1}")
            ax.legend(fontsize=8)
            plt.tight_layout()
            plt.show()

        def plot_grid_loglog(get_value, ylabel, title):
            """Log-log, per-seed lines + mean, and a power-law fit per GRID_PARAM_1 value
            (fit to every individual realization, like the single-parameter sweep)."""
            vals = cell_values(get_value)
            fig, ax = plt.subplots(figsize=(8, 6))
            x_all = np.array(GRID_VALUES_2, dtype=float)
            for v1 in GRID_VALUES_1:
                arr = np.array([vals[(v1, v2)] for v2 in GRID_VALUES_2])   # (n_v2, n_seeds)
                for s in range(arr.shape[1]):
                    ax.plot(x_all, arr[:, s], color=colors[v1], alpha=0.2, linewidth=0.8)
                label = f"{GRID_PARAM_1}={v1:.1e}"
                ax.plot(x_all, np.nanmean(arr, axis=1), color=colors[v1], marker="o",
                        linewidth=2, label=label)
                xs = np.repeat(x_all, arr.shape[1]); ys = arr.ravel()
                ok = np.isfinite(ys) & (ys > 0) & (xs > 0)
                if ok.sum() >= 3 and np.unique(xs[ok]).size >= 2:
                    b, log_a = np.polyfit(np.log10(xs[ok]), np.log10(ys[ok]), 1)
                    pred = b * np.log10(xs[ok]) + log_a
                    ss_tot = np.sum((np.log10(ys[ok]) - np.log10(ys[ok]).mean()) ** 2)
                    r2 = 1 - np.sum((np.log10(ys[ok]) - pred) ** 2) / ss_tot if ss_tot > 0 else np.nan
                    xl = np.array([x_all.min(), x_all.max()])
                    ax.plot(xl, 10 ** log_a * xl ** b, color=colors[v1], linestyle="--",
                            label=f"   fit: b={b:.3g}, R²={r2:.3f}")
                else:
                    print(f"  (log-log: skipped fit for {GRID_PARAM_1}={v1:g} -- zero/negative values)")
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.set_xlabel(f"{GRID_PARAM_2} (log scale)")
            ax.set_ylabel(f"{ylabel} (log scale)")
            ax.set_title(f"{title} vs. {GRID_PARAM_2}, by {GRID_PARAM_1} -- log-log")
            ax.legend(fontsize=7)
            plt.tight_layout()
            plt.show()

        def plot_grid_heatmap(get_value, label, title):
            """Mean over seeds for every (GRID_PARAM_1, GRID_PARAM_2) cell."""
            vals = cell_values(get_value)
            M = np.array([[np.nanmean(vals[(v1, v2)]) for v2 in GRID_VALUES_2]
                          for v1 in GRID_VALUES_1])
            fig, ax = plt.subplots(figsize=(1.0 + 0.8 * len(GRID_VALUES_2), 1.5 + 0.6 * len(GRID_VALUES_1)))
            im = ax.imshow(M, origin="lower", aspect="auto", cmap="viridis")
            ax.set_xticks(range(len(GRID_VALUES_2))); ax.set_xticklabels([f"{v:g}" for v in GRID_VALUES_2])
            ax.set_yticks(range(len(GRID_VALUES_1))); ax.set_yticklabels([f"{v:.0e}" for v in GRID_VALUES_1])
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    ax.text(j, i, f"{M[i, j]:.3g}", ha="center", va="center", fontsize=7,
                            color="white" if M[i, j] < np.nanmean(M) else "black")
            fig.colorbar(im, ax=ax, label=label)
            ax.set_xlabel(GRID_PARAM_2); ax.set_ylabel(GRID_PARAM_1)
            ax.set_title(title)
            plt.tight_layout()
            plt.show()

        # ------ summary table (mean +/- std over seeds for every cell) ------
        tot = cell_values(lambda r: r["total_road_mass"].sum())
        cut = cell_values(lambda r: r["cum_road_mass_change_oft"][-1])
        print(f"\n--- Two-parameter sweep summary ({N_REALIZATIONS_PER_GRID_CELL} realizations each) ---")
        print(f"{GRID_PARAM_1:>12}{GRID_PARAM_2:>16}{'Mean total':>12}{'Std':>9}{'Mean cutslope':>15}{'Std':>9}")
        for v1 in GRID_VALUES_1:
            for v2 in GRID_VALUES_2:
                print(f"{v1:>12.2e}{v2:>16g}{np.nanmean(tot[(v1, v2)]):>12.2f}{np.nanstd(tot[(v1, v2)]):>9.2f}"
                      f"{np.nanmean(cut[(v1, v2)]):>15.2f}{np.nanstd(cut[(v1, v2)]):>9.2f}")

        # ------ sediment output: linear, log-log with fits, and heatmaps ------
        f_total = lambda r: r["total_road_mass"].sum()
        f_cut = lambda r: r["cum_road_mass_change_oft"][-1]
        plot_grid_metric(f_total, "Total road mass, water-transported [kg]", "Total road mass")
        plot_grid_metric(f_cut, "Cutslope-only road mass [kg]", "Cutslope-only mass")
        plot_grid_loglog(f_total, "Total road mass [kg]", "Total road mass")
        plot_grid_loglog(f_cut, "Cutslope-only road mass [kg]", "Cutslope-only mass")
        plot_grid_heatmap(f_total, "Mean total road mass [kg]", "Mean total road mass")
        plot_grid_heatmap(f_cut, "Mean cutslope-only mass [kg]", "Mean cutslope-only mass")

        # ------ estimated threshold (biggest jump between neighbouring GRID_PARAM_2 values) ------
        print(f"\n--- Estimated {GRID_PARAM_2} threshold, by {GRID_PARAM_1} ---")
        print(f"{GRID_PARAM_1:>14}{'estimated threshold':>22}")
        for v1 in GRID_VALUES_1:
            means = [np.nanmean(tot[(v1, v2)]) for v2 in GRID_VALUES_2]
            j = int(np.argmax(np.diff(means)))
            print(f"{v1:>14.1e}{(GRID_VALUES_2[j] + GRID_VALUES_2[j + 1]) / 2:>22.2f}")

        # ------ all the other metrics, same set as the single-parameter sweep ------
        def share(num_key):
            return lambda r: r[num_key] / r["sediment_added_kg"] if r["sediment_added_kg"] > 0 else np.nan

        mm = lambda key: (lambda r: (r[key][-1] - r[key][0]) / (nrows * ncols) * 1000)

        GRID_METRICS = [
            # (function, ylabel, title)
            (lambda r: r["Maf"][-1] / r["Ma"][-1], "Fines fraction in active layer [-]", "Active-layer fines fraction"),
            (lambda r: r["fine_sediment_pumped_kg"], "Fine sediment pumped [kg]", "Fine sediment pumped"),
            (lambda r: r["fine_sediment_scattered_kg"], "Fine sediment scattered [kg]", "Fine sediment scattered"),
            (lambda r: r["sediment_added_kg"], "Sediment added to active layer [kg]", "Sediment added"),
            (share("fine_sediment_pumped_kg"), "Pumped / total added [-]", "Pumped share of added sediment"),
            (share("fine_sediment_scattered_kg"), "Scattered / total added [-]", "Scattered share of added sediment"),
            (lambda r: r["cum_road_elev_change_dz"][-1], "Cumulative elevation change [m]", "Net road elevation change"),
            (mm("sa_arr"), "Active-layer depth change [mm]", "Active-layer depth change"),
            (mm("ss_arr"), "Surfacing-layer depth change [mm]", "Surfacing-layer depth change"),
            (mm("sb_arr"), "Ballast-layer depth change [mm]", "Ballast-layer depth change"),
            (lambda r: r["road_shear_cum_arr"][-1], "Fraction of road exceeding tau_c [-]", "Shear-stress exceedance"),
            (lambda r: r["avg_n_road"][-1], "Mean roughness, full road [-]", "Roughness"),
            (lambda r: r["fs_avg_ruts"][-1], "Mean shear partitioning fs, ruts only [-]", "Shear partitioning (ruts)"),
            (lambda r: r["tpe_load_ruts"][-1], "Cumulative TPE load to ruts [kg]", "TPE sediment load to ruts"),
        ]
        for fn, ylabel, title in GRID_METRICS:
            plot_grid_metric(fn, ylabel, title)

        # peak ruts shear stress, with the tau_c reference line 
        plot_grid_metric(lambda r: np.max(r["avg_shear_stress_ruts"]),
                         "Peak mean shear stress, ruts only [Pa]", "Peak ruts shear stress",
                         hline=0.03, hline_label=r"$\tau_c$ = 0.03") #UPDATE TAU_C

        # ruts-only layer states (need the ruts-only keys added to the core)
        _first = next(iter(grid_results.values()))[0]
        if "Maf_ruts" in _first:
            RUTS_METRICS = [
                (lambda r: r["Maf_ruts"][-1] / (r["Maf_ruts"][-1] + r["Mac_ruts"][-1]),
                 "Fines mass fraction, active layer, ruts [-]", "Active-layer fines fraction (ruts)"),
                (lambda r: r["Msf_ruts"][-1] / (r["Msf_ruts"][-1] + r["Msc_ruts"][-1]),
                 "Fines mass fraction, surfacing layer, ruts [-]", "Surfacing-layer fines fraction (ruts)"),
                (lambda r: r["faf_ratio_ruts"][-1], "Saf:Sac in ruts [-]", "Active-layer Saf:Sac (ruts)"),
                (lambda r: r["Maf_ruts"][-1] - r["rut_ini"]["Maf_ruts"],
                 "Active-layer fines mass change in ruts [kg/node]", "Active-layer fines change (ruts)"),
                (lambda r: r["Msc_ruts"][-1] - r["rut_ini"]["Msc_ruts"],
                 "Surfacing-layer coarse mass change in ruts [kg/node]", "Surfacing-layer coarse change (ruts)"),
            ]
            for fn, ylabel, title in RUTS_METRICS:
                plot_grid_metric(fn, ylabel, title)
        else:
            print("\n(Skipped ruts-only layer plots: this core doesn't save the *_ruts keys yet.)")
 
#%%
# ------ optional: view a road cross-section for one specific seed ------
# Works after EITHER the main ensemble or the sweep above (or standalone,
# without running either) -- just re-runs that one seed with
# return_grid=True so the grid is available to plot from.
#
# From the main ensemble (baseline parameters, whatever PARAM_OVERRIDES was):
seed_to_view = 1
PARAM_OVERRIDES = {"long_var":"both"}
detailed = run_realization(seed=seed_to_view, run_duration=SWEEP_RUN_DURATION,
                            save_plots=False, verbose=True, return_grid=True,
                            rainfall_source="historical", **PARAM_OVERRIDES)
plot_cross_section(detailed)
#%%
# From a specific sweep setting -- pass the SAME parameter value(s) that
# setting used, so it's an exact match to what actually ran:
# seed_to_view = 5
detailed = run_realization(seed=seed_to_view, run_duration=SWEEP_RUN_DURATION,
                             save_plots=False, verbose=True, return_grid=True,
                             rainfall_source=SWEEP_RAINFALL_SOURCE, **PARAM_OVERRIDES)
plot_cross_section(detailed)

#%%
# ------ optional: view the daily-map GIFs for one specific seed ------
# save_plots=True is REQUIRED here (unlike the cross-section example
# above) -- the GIF-building code only runs when save_plots=True, since
# it needs the daily PNGs saved to disk first. This is much slower than
# everything else in this script (a matplotlib figure gets saved to
# disk every single simulated day), so keep run_duration short for a
# first look. The four GIFs (plots.gif, subplots.gif, subplots_h.gif,
# subplots_f.gif) get saved to your current working directory, and
# output/ gets wiped and rebuilt each time this runs.
#
from IPython.display import Image, display
#
seed_to_view = 1
detailed = run_realization(seed=seed_to_view, run_duration=30,
                             save_plots=True, verbose=True, return_grid=True,
                             rainfall_source="poisson")

display(Image(filename=os.path.join(PROJECT_ROOT, "output/plots.gif")))
display(Image(filename=os.path.join(PROJECT_ROOT, "output/subplots.gif")))
display(Image(filename=os.path.join(PROJECT_ROOT, "output/subplots_h.gif")))
display(Image(filename=os.path.join(PROJECT_ROOT, "output/subplots_f.gif")))

# %%
import numpy as np, matplotlib.pyplot as plt
from oft_model_core import run_realization

TRUCKS, DAYS, SEEDS = 10, 30, range(5)
AMPS = [0.05, 0.15, 0.30]
LV = "both"            # or "F_af0" / "both"
COLS = {"left track": 25, "right track": 40}   # middle of each rut window

def cutslope(r):
    return (r["mass_ditch_inflow"] + r["mass_ditch_rut_outflow"]).sum()

def elev(r):
    mg = r["mg"]; return mg.at_node["topographic__elevation"].reshape(mg.shape)

kw = dict(run_duration=DAYS, truck_num_ini=TRUCKS, verbose=False)

# baseline (seed 0, with grid) and cutslope for all seeds
base0 = run_realization(0, return_grid=True, long_var=None, **kw)
base_cs = [cutslope(run_realization(s, long_var=None, **kw)) for s in SEEDS]

fig, ax = plt.subplots(1, 3, figsize=(16, 4.5), gridspec_kw={"width_ratios": [2, 2, 1.3]})
cs_mean, cs_sd = [np.mean(base_cs)], [np.std(base_cs)]

for amp in AMPS:
    r0 = run_realization(0, return_grid=True, long_var=LV, long_var_amp=amp, **kw)
    dz = (elev(r0) - elev(base0)) * 1000          # mm; same noise cancels out
    for a, (name, c) in zip(ax[:2], COLS.items()):
        a.plot(dz[:, c], label=f"amp {amp:g}")
        a.set_title(f"{name}: elevation change vs. baseline")
        a.set_xlabel("row (along road)"); a.set_ylabel("change from baseline, dz (mm)")
    cs = [cutslope(run_realization(s, long_var=LV, long_var_amp=amp, **kw)) for s in SEEDS]
    cs_mean.append(np.mean(cs)); cs_sd.append(np.std(cs))

ax[0].legend()
ax[2].errorbar([0] + AMPS, cs_mean, yerr=cs_sd, fmt="o-", capsize=3)
ax[2].set_xlabel("amplitude"); ax[2].set_ylabel("cutslope sediment (kg)")
ax[2].set_title("Effect on sediment")
plt.tight_layout(); plt.show()

# %%
