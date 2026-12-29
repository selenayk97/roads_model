"""
Sensitivity analysis for the road erosion model (Morris screening + Sobol).

Usage
-----
    python sensitivity.py morris          # cheap screening, run this first
    python sensitivity.py sobol           # full variance-based test, on the parameters that matter
    python sensitivity.py analyze morris  # redo the analysis/plots from the saved CSV
    python sensitivity.py analyze sobol
    python sensitivity.py test            # run with a toy model to check the plumbing

Edit three things:
  1. PROBLEM        - the parameters and their ranges
  2. TREATMENTS     - ditch treatments and their n_t
  3. run_model()    - where your model gets called

Treatment (bare / grass / rock) is categorical, so the analysis is repeated
inside each treatment instead of putting it into Sobol as a number.
"""
import sys, os, csv, time
import numpy as np
from concurrent.futures import ProcessPoolExecutor

from SALib.sample import morris as morris_sample
try:
    from SALib.sample import sobol as sobol_sample      # SALib >= 1.5
except ImportError:
    sobol_sample = None
    from SALib.sample import saltelli
from SALib.analyze import sobol as sobol_analyze, morris as morris_analyze

OUT = "sens_out"
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- 1. PARAMETERS
# Names are placeholders: rename to match your script. Ranges are examples only.
PROBLEM = {
    "names": [
        "eq_intensity",    # rain intensity [mm/hr]
        "eq_storm_hr",     # storm length [hr/day]
        "truck_num_ini",   # truck passes per day
        "k_c_mult",        # multiplies k_cs and k_cb (coarse breakdown). LOWER = more durable rock
        "tau_c_road",      # critical shear stress [Pa]
        "d50_road",        # median grain size [m]
        "S",               # road slope
        "n_f",             # Manning n, fines
        "F_af0",           # initial fines fraction in the active layer
        "scat_loss",       # scatter loss per truck pass
    ],
    "bounds": [
        [1.0, 20.0],
        [1.0, 6.0],
        [5, 100],
        [0.25, 4.0],
        [0.008, 0.146],
        [1e-5, 1e-4],
        [0.02, 0.10],
        [0.010, 0.030],
        [0.2, 0.8],
        [8e-5, 8e-4],
    ],
}
# Parameters that span orders of magnitude are better sampled in log space.
LOG_PARAMS = {"k_c_mult", "d50_road", "scat_loss"}

# ---------------------------------------------------------------- 2. TREATMENTS
# The no-ditch model has no ditch, so there is a single case. For the ditch
# model use e.g. {"bare": 0.05, "grass": 0.1, "rock": 0.3} (ditch n_t).
TREATMENTS = {"no_ditch": None}

# ---------------------------------------------------------------- 3. OUTPUTS
OUTPUTS = ["flow_L", "sediment_kg", "mean_elev_change_m"]   # keep in sync with run_model()
MAIN_OUTPUT = "sediment_kg"                                 # the one used for the plots


def run_model(p, n_t):
    """One 30-day run through oft_model_core.run_realization()."""
    import oft_model_core as core
    r = core.run_realization(
        seed=0, run_duration=30, save_plots=False, verbose=False,
        rainfall_source="equilibrium",
        eq_intensity=p["eq_intensity"], eq_storm_hr=p["eq_storm_hr"],
        truck_num_ini=int(round(p["truck_num_ini"])),
        k_cs=6e-7 * p["k_c_mult"], k_cb=2e-7 * p["k_c_mult"],
        tau_c_road=p["tau_c_road"], d50_road=p["d50_road"], S=p["S"],
        n_f=p["n_f"], F_af0=p["F_af0"], scat_loss=p["scat_loss"],
    )
    return {"flow_L": float(r["total_flow_L"]),
            "sediment_kg": float(np.sum(r["total_road_mass"])),
            "mean_elev_change_m": float(r["cum_road_elev_change_dz"][-1])}


def toy_model(p, n_t):
    """Stand-in with known structure, only to test the plumbing."""
    rain = p["eq_intensity"] * p["eq_storm_hr"] * 30
    supply = p["truck_num_ini"] * p["k_c_mult"] * p["F_af0"]
    shear = max(p["S"] * 1000 * 9.81 * 0.001 * p["eq_intensity"] - p["tau_c_road"] * 10, 0)
    cap = 1e3 * shear / p["d50_road"] ** 0.3 * p["n_f"]
    return {"flow_L": rain * 737.4 * 1.17,
            "sediment_kg": min(supply, cap * rain) + 100 * p["scat_loss"],
            "mean_elev_change_m": 0.001 * supply ** 0.5}


# ---------------------------------------------------------------- plumbing
def to_values(x):
    """Sampled row -> dict, with log-space parameters converted back."""
    d = {}
    for name, v in zip(PROBLEM["names"], x):
        d[name] = 10 ** v if name in LOG_PARAMS else v
    return d


def make_problem():
    prob = {"num_vars": len(PROBLEM["names"]), "names": PROBLEM["names"], "bounds": []}
    for n, (lo, hi) in zip(PROBLEM["names"], PROBLEM["bounds"]):
        prob["bounds"].append([np.log10(lo), np.log10(hi)] if n in LOG_PARAMS else [lo, hi])
    return prob


def _one(args):
    i, x, n_t, model = args
    try:
        r = (toy_model if model == "toy" else run_model)(to_values(x), n_t)
        return i, [r[k] for k in OUTPUTS]
    except Exception as e:                      # a failed run should not kill the sweep
        print(f"run {i} failed: {e}", flush=True)
        return i, [np.nan] * len(OUTPUTS)


def sample(method, n):
    prob = make_problem()
    if method == "morris":
        return prob, morris_sample.sample(prob, N=n, num_levels=4, seed=1)
    if sobol_sample is not None:
        return prob, sobol_sample.sample(prob, n, calc_second_order=False, seed=1)
    return prob, saltelli.sample(prob, n, calc_second_order=False)


def run_all(method, n, model, workers):
    prob, X = sample(method, n)
    for tname, n_t in TREATMENTS.items():
        f = f"{OUT}/{method}_{tname}.csv"
        if os.path.exists(f):
            print(f"{f} exists, skipping run (delete it to rerun)")
            continue
        print(f"{method} / {tname}: {len(X)} runs on {workers} workers", flush=True)
        t0 = time.time()
        Y = np.full((len(X), len(OUTPUTS)), np.nan)
        with ProcessPoolExecutor(workers) as ex:
            for k, (i, y) in enumerate(ex.map(_one, [(i, x, n_t, model) for i, x in enumerate(X)], chunksize=4)):
                Y[i] = y
                if k % 200 == 0:
                    print(f"  {k}/{len(X)}  {time.time()-t0:.0f}s", flush=True)
        with open(f, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(PROBLEM["names"] + OUTPUTS)
            for x, y in zip(X, Y):
                w.writerow(list(to_values(x).values()) + list(y))
        np.save(f"{OUT}/{method}_{tname}_X.npy", X)


def load(method, tname):
    d = np.genfromtxt(f"{OUT}/{method}_{tname}.csv", delimiter=",", names=True)
    X = np.load(f"{OUT}/{method}_{tname}_X.npy")
    return X, {o: d[o] for o in OUTPUTS}


def analyze(method):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    prob = make_problem()
    names = PROBLEM["names"]
    res = {}
    for tname in TREATMENTS:
        X, Y = load(method, tname)
        y = Y[MAIN_OUTPUT]
        ok = ~np.isnan(y)
        if not ok.all():
            print(f"{tname}: {np.sum(~ok)} failed runs; Sobol/Morris need all runs, fix them first")
            return
        if method == "morris":
            r = morris_analyze.analyze(prob, X, y, num_levels=4, seed=1)
            res[tname] = r
            rows = sorted(zip(names, r["mu_star"], r["mu_star_conf"], r["sigma"]), key=lambda t: -t[1])
            print(f"\n{tname}  (mu* = overall effect, sigma = interaction/nonlinearity)")
            for n, m, c, s in rows: print(f"  {n:18s} mu*={m:10.3g} +/-{c:8.2g}  sigma={s:10.3g}")
        else:
            r = sobol_analyze.analyze(prob, y, calc_second_order=False, seed=1)
            res[tname] = r
            rows = sorted(zip(names, r["S1"], r["S1_conf"], r["ST"], r["ST_conf"]), key=lambda t: -t[3])
            print(f"\n{tname}  (S1 alone, ST with interactions; sum S1 = {np.sum(r['S1']):.2f})")
            for n, s1, c1, st, ct in rows: print(f"  {n:18s} S1={s1:6.3f}+/-{c1:5.3f}  ST={st:6.3f}+/-{ct:5.3f}")
        with open(f"{OUT}/{method}_{tname}_indices.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            if method == "morris":
                w.writerow(["parameter", "mu_star", "mu_star_conf", "sigma"])
                for row in zip(names, r["mu_star"], r["mu_star_conf"], r["sigma"]): w.writerow(row)
            else:
                w.writerow(["parameter", "S1", "S1_conf", "ST", "ST_conf"])
                for row in zip(names, r["S1"], r["S1_conf"], r["ST"], r["ST_conf"]): w.writerow(row)

    # --- figure: one panel per treatment, parameters in the same order
    order = np.argsort(-np.mean([res[t]["mu_star"] if method == "morris" else res[t]["ST"] for t in res], axis=0))
    fig, axs = plt.subplots(1, len(res), figsize=(4.2 * len(res), 4.2), sharey=True)
    axs = np.atleast_1d(axs)
    ypos = np.arange(len(names))
    for ax, (tname, r) in zip(axs, res.items()):
        if method == "morris":
            ax.barh(ypos, r["mu_star"][order], xerr=r["mu_star_conf"][order], color="#4C78A8")
            ax.set_xlabel(r"$\mu^*$ (mean absolute effect)")
        else:
            ax.barh(ypos - 0.2, r["S1"][order], 0.4, xerr=r["S1_conf"][order], color="#4C78A8", label="S1 (alone)")
            ax.barh(ypos + 0.2, r["ST"][order], 0.4, xerr=r["ST_conf"][order], color="#E45756", label="ST (with interactions)")
            ax.set_xlim(0, 1)
            ax.set_xlabel("Sobol index")
        ax.set_title(tname)
        ax.set_yticks(ypos); ax.set_yticklabels([names[i] for i in order]); ax.invert_yaxis()
        ax.spines[["top", "right"]].set_visible(False)
    if method == "sobol": axs[0].legend(frameon=False, loc="lower right")
    fig.suptitle(f"{'Morris screening' if method == 'morris' else 'Sobol indices'}: {MAIN_OUTPUT}", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(f"{OUT}/{method}_{MAIN_OUTPUT}.pdf")
    fig.savefig(f"{OUT}/{method}_{MAIN_OUTPUT}.png", dpi=200)
    print(f"\nsaved {OUT}/{method}_{MAIN_OUTPUT}.pdf/.png and *_indices.csv")


if __name__ == "__main__":
    a = sys.argv[1:] or ["test"]
    workers = max(1, (os.cpu_count() or 2) - 0)
    if a[0] == "analyze":
        analyze(a[1])
    elif a[0] == "test":
        OUT = "sens_test"; os.makedirs(OUT, exist_ok=True)
        run_all("morris", 40, "toy", workers); analyze("morris")
        run_all("sobol", 512, "toy", workers); analyze("sobol")
    elif a[0] == "morris":
        run_all("morris", 20, "real", workers); analyze("morris")   # 20 x (k+1) runs per treatment
    elif a[0] == "sobol":
        run_all("sobol", 512, "real", workers); analyze("sobol")    # 512 x (k+2) runs per treatment
