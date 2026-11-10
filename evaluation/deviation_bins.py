# deviation_bins.py
# The model-free deviation score D(t) of every test window (Equation 2 of the
# proposal) and the low / medium / high bins, cut within each hour of the day.
#
#   D(t) = mean over (step, sensor) of |X - R| / mu_n
#   R    = median of the valid values of the same weekly slot over the training days
#   mu_n = mean of the valid training values of sensor n
#
# We also compute
#   - the same score on the target hour (to see how often the two bins differ)
#   - the score with the fixed anchor of the paper in place of R (robustness check)
#   - D per sensor (mean over the test windows), for Moran's I
#
# Run (from the ST-SSDL folder):  python deviation_bins.py PEMS08 data_g27/PEMS08_fixed out.npz

import sys
import os
import numpy as np

dataset = sys.argv[1]
fixed_dir = sys.argv[2]          # our "fixed" window files (they hold t and the fixed anchor)
out_file = sys.argv[3]

STEPS_PER_DAY = 288
STEPS_PER_WEEK = 2016
T = 12

if dataset == "PEMS08":
    values = np.load("PEMS08/PEMS08.npz")["data"][..., 0].astype(float)
    first_weekday = 4       # 1 July 2016 was a Friday
else:
    import pandas as pd
    values = pd.read_hdf("METRLA/metr-la.h5", "df").values.astype(float)
    first_weekday = 3       # 1 March 2012 was a Thursday
num_steps, num_sensors = values.shape
x_nan = np.where(values == 0, np.nan, values)

steps = np.arange(num_steps)
time_of_day = steps % STEPS_PER_DAY
weekday = (first_weekday + steps // STEPS_PER_DAY) % 7
slot = weekday * STEPS_PER_DAY + time_of_day

# training days = the full days covered by the training windows
train_t = np.load(os.path.join(fixed_dir, "trainhis.npz"))["t"]
train_days = (train_t.max() + T + 1) // STEPS_PER_DAY
in_train = steps < train_days * STEPS_PER_DAY
print(dataset, "training days for R and mu:", train_days)

R_slot = np.full((STEPS_PER_WEEK, num_sensors), np.nan)
for s in range(STEPS_PER_WEEK):
    R_slot[s] = np.nanmedian(x_nan[in_train & (slot == s)], axis=0)
R = R_slot[slot]
mu = np.nanmean(x_nan[in_train], axis=0)

test = np.load(os.path.join(fixed_dir, "testhis.npz"))
t_test = test["t"]
# the fixed anchor of the paper at every step (channel 2 of the window files)
A_fix = np.full((num_steps, num_sensors), np.nan)
for name in ["train", "val", "test"]:
    f = np.load(os.path.join(fixed_dir, name + "his.npz"))
    A_fix[f["t"]] = f["x"][:, -1, :, 2]
A_fix[A_fix == 0] = np.nan


def score(ref, first, last):
    # mean of |X - ref| / mu over the steps first..last and all sensors
    x = x_nan[first:last + 1]
    r = ref[first:last + 1]
    d = np.abs(x - r) / mu
    return np.nanmean(d), np.nanmean(d, axis=0)


D_in = np.zeros(len(t_test))
D_target = np.zeros(len(t_test))
D_fixref = np.zeros(len(t_test))
D_sensor = np.zeros((len(t_test), num_sensors))
for i, t in enumerate(t_test):
    D_in[i], D_sensor[i] = score(R, t - T + 1, t)
    D_target[i], _ = score(R, t + 1, t + T)
    D_fixref[i], _ = score(A_fix, t - T + 1, t)


def bins_per_hour(D, hour):
    # cut every hour of the day into three equal parts by D: 0 low, 1 medium, 2 high
    # windows without any valid value (D is NaN, e.g. sensor outages) get -1
    b = np.full(len(D), -1, dtype=int)
    for h in range(24):
        idx = np.where((hour == h) & np.isfinite(D))[0]
        order = idx[np.argsort(D[idx], kind="stable")]
        parts = np.array_split(order, 3)
        for k in range(3):
            b[parts[k]] = k
    return b


hour = time_of_day[t_test] // 12
bin_in = bins_per_hour(D_in, hour)
bin_target = bins_per_hour(D_target, hour)
bin_fixref = bins_per_hour(D_fixref, hour)

valid = bin_in >= 0
print("windows without any valid input value (left out of the bins):", int((~valid).sum()))
print("windows per bin:", np.bincount(bin_in[valid]))
both = valid & (bin_target >= 0)
print("share of windows whose target-hour bin differs: %.3f" % np.mean(bin_in[both] != bin_target[both]))
both = valid & (bin_fixref >= 0)
print("share of windows whose bin with the fixed anchor as reference differs: %.3f" % np.mean(bin_in[both] != bin_fixref[both]))
global_cut = np.quantile(D_in[valid], [1 / 3, 2 / 3])
low_global = valid & (D_in <= global_cut[0])
night = hour < 6
print("one global cut instead: share of the low bin between 00:00 and 06:00: %.2f" % night[low_global].mean())
print("mean D per bin:", [round(D_in[bin_in == k].mean(), 3) for k in range(3)])

# sensors whose test period is a copy of the week before (filled-in data in
# PEMS08): share of test steps with the same value as one week earlier
first = t_test[0] - T + 1
same = (values[first:] == values[first - STEPS_PER_WEEK:num_steps - STEPS_PER_WEEK]).mean(axis=0)
copy_sensors = np.where(same >= 0.99)[0]
print("sensors whose test period repeats the week before (>= 99%% of steps): %d" % len(copy_sensors), copy_sensors.tolist())

np.savez(out_file, copy_sensors=copy_sensors, same_as_last_week=same, t=t_test, hour=hour, D_in=D_in, D_target=D_target, D_fixref=D_fixref,
         bin_in=bin_in, bin_target=bin_target, bin_fixref=bin_fixref,
         D_sensor=np.nanmean(D_sensor, axis=0), mu=mu, train_days=train_days)
