# evaluate.py
# Reads the test predictions of every run and baseline and writes the result
# tables: MAE, RMSE and MAPE (masked like the authors' code: targets equal to
# 0 are left out) for all test windows and per deviation bin, at 15, 30 and
# 60 minutes and averaged over the 12 steps. Trained configurations are the
# mean and standard deviation over their seeds.
#
# Then the paired tests: for two models we average the error of every test
# window over the seeds, keep every 12th window (no overlap), and run the
# Wilcoxon signed-rank test per bin, with a Holm correction. The 95% interval
# of the MAE difference comes from a block bootstrap over test days.
#
# Run:  python evaluate.py PEMS08 ~/uc_ssdl/runs bins_PEMS08.npz results/PEMS08

import sys
import os
import glob
import numpy as np
from scipy.stats import wilcoxon

dataset, runs, bins_file, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
os.makedirs(out, exist_ok=True)
bins = np.load(bins_file)
BIN_NAMES = ["low", "medium", "high"]
HORIZONS = {"15min": [2], "30min": [5], "60min": [11], "avg": list(range(12))}
rng = np.random.default_rng(0)


def load_runs():
    # returns {config: [ (pred, true), ... one per seed ]}
    found = {}
    for f in sorted(glob.glob(os.path.join(runs, dataset + "_*", "test_predictions.npz"))):
        name = os.path.basename(os.path.dirname(f))[len(dataset) + 1:]
        config = name.rsplit("_s", 1)[0] if "_s" in name and name.rsplit("_s", 1)[1].isdigit() else name
        d = np.load(f)
        # the repro run (authors' own script) counts t from the first test window
        t = d["t"] + bins["t"][0] if d["t"][0] == 0 else d["t"]
        assert np.array_equal(t, bins["t"]), name
        found.setdefault(config, []).append((d["pred"], d["true"]))
    return found


def metrics(pred, true, windows, steps):
    p = pred[windows][:, steps]
    y = true[windows][:, steps]
    m = y != 0
    e = p[m] - y[m]
    return np.abs(e).mean(), np.sqrt((e ** 2).mean()), np.abs(e / y[m]).mean() * 100


def window_mae(pred, true):
    # MAE of every test window (all steps and sensors), shape (windows,)
    m = true != 0
    err = np.where(m, np.abs(pred - true), 0.0)
    return err.sum(axis=(1, 2)) / m.sum(axis=(1, 2))


all_runs = load_runs()
print("configurations found:", {k: len(v) for k, v in all_runs.items()})
groups = {"all": np.arange(len(bins["t"]))}
for k, name in enumerate(BIN_NAMES):
    groups[name] = np.where(bins["bin_in"] == k)[0]

# table of metrics
# sensors: "all", and "no_copies" without the sensors whose test period is a
# copy of the week before (extra check, see deviation_bins.py)
num_sensors = next(iter(all_runs.values()))[0][1].shape[2]
SENSOR_SETS = {"all": np.arange(num_sensors),
               "no_copies": np.setdiff1d(np.arange(num_sensors), bins["copy_sensors"])}
rows = []
for sname, sens in SENSOR_SETS.items():
    for config, seeds in all_runs.items():
        for g, idx in groups.items():
            for h, steps in HORIZONS.items():
                vals = np.array([metrics(p[..., sens], y[..., sens], idx, steps) for p, y in seeds])   # seeds x 3
                mean, std = vals.mean(axis=0), vals.std(axis=0)
                rows.append([config, len(seeds), g, h, *mean, *std, sname])
with open(os.path.join(out, "metrics.csv"), "w") as f:
    f.write("config,seeds,group,horizon,MAE,RMSE,MAPE,MAE_std,RMSE_std,MAPE_std,sensors\n")
    for r in rows:
        f.write(",".join(str(x) if not isinstance(x, float) else f"{x:.4f}" for x in r) + "\n")

# paired tests
every12 = np.arange(0, len(bins["t"]), 12)
day = bins["t"] // 288


def paired_tests(pairs, sens, filename):
    # one Wilcoxon test and one bootstrap interval per pair and bin, Holm over the file
    mean_err = {c: np.mean([window_mae(p[..., sens], y[..., sens]) for p, y in s], axis=0) for c, s in all_runs.items()}
    tests = []
    for a, b in pairs:
        if a not in mean_err or b not in mean_err:
            continue
        for g, idx in groups.items():
            # windows whose targets are all missing have no error and are left out
            idx = idx[np.isfinite(mean_err[a][idx] - mean_err[b][idx])]
            sel = np.intersect1d(idx, every12)
            diff = mean_err[a][sel] - mean_err[b][sel]
            p = wilcoxon(diff).pvalue
            # block bootstrap over test days of the MAE difference (all windows of the group)
            d_all = mean_err[a][idx] - mean_err[b][idx]
            days = np.unique(day[idx])
            boot = []
            for _ in range(2000):
                pick = rng.choice(days, len(days), replace=True)
                boot.append(np.concatenate([d_all[day[idx] == d] for d in pick]).mean())
            lo, hi = np.percentile(boot, [2.5, 97.5])
            tests.append([a, b, g, len(sel), d_all.mean(), lo, hi, np.mean(diff < 0), p])
    # Holm correction over all tests in this file
    order = np.argsort([t[-1] for t in tests])
    m = len(tests)
    running = 0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * tests[i][-1]))
        tests[i].append(running)
    with open(os.path.join(out, filename), "w") as f:
        f.write("model_a,model_b,group,n_windows,mae_diff_a_minus_b,ci_low,ci_high,share_a_wins,p_wilcoxon,p_holm\n")
        for t in tests:
            f.write(",".join(str(x) if isinstance(x, (str, int, np.integer)) else f"{x:.4g}" for x in t) + "\n")
    print("wrote", os.path.join(out, filename), len(tests), "tests")


pairs = [("backbone", "fixed")]                                 # RQ1
pairs += [(a, "fixed") for a in ["last", "roll3", "expand", "tod"]]   # RQ2
pairs += [(c, "fixed") for c in all_runs if c.startswith("chronos")]  # RQ3
paired_tests(pairs, SENSOR_SETS["all"], "tests.csv")

# extra runs after the meeting with Jay (2 Dec): the next-hour anchor, the
# train-only anchor, no early stop before epoch 100, and Chronos against the
# next-hour anchor. Kept in their own file so tests.csv stays as it was.
extra = [("fixed_next", "fixed"), ("fixed_train", "fixed"), ("fixed_long", "fixed"),
         ("chronos_c2_future_fixed", "fixed_next"), ("chronos_c2_week", "fixed_next"),
         ("chronos_c2_future_fixed", "fixed"), ("chronos_c2_week", "fixed")]
paired_tests(extra, SENSOR_SETS["all"], "tests_extra.csv")
paired_tests(extra, SENSOR_SETS["no_copies"], "tests_extra_no_copies.csv")
print("wrote", os.path.join(out, "metrics.csv"))
