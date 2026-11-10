# acf_moran.py
# Two short analyses with methods from the course.
#
# 1. ACF (as in Assignment 1): the autocorrelation function of every sensor,
#    up to two weeks, averaged over the sensors. We pick the prominent cycle
#    by the ACF score itself: the highest peak after the first hour, and we
#    compare the scores at one day (288 steps) and one week (2016 steps).
#
# 2. Moran's I (as in Assignment 2): spatial autocorrelation of the deviation
#    score per sensor over the sensor graph, with the adjacency matrix of the
#    dataset (the one the model uses) as spatial weights, row-standardised.
#    The p-value comes from 999 random permutations of the sensors.
#    We compute it for the mean score of every sensor over all test windows.
#
# Run (from the ST-SSDL folder):  python acf_moran.py PEMS08 bins_PEMS08.npz out_folder

import sys
import os
import pickle
import numpy as np

dataset, bins_file, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(0)

if dataset == "PEMS08":
    values = np.load("PEMS08/PEMS08.npz")["data"][..., 0].astype(float)
    with open("PEMS08/adj_PEMS08_distance.pkl", "rb") as f:
        adj = pickle.load(f)
else:
    import pandas as pd
    values = pd.read_hdf("METRLA/metr-la.h5", "df").values.astype(float)
    with open("METRLA/adj_mx.pkl", "rb") as f:
        adj = pickle.load(f, encoding="latin1")[2]
adj = np.asarray(adj, dtype=float)

# ---------- 1. ACF ----------
MAX_LAG = 2 * 2016
x = np.where(values == 0, np.nan, values)
acf = np.zeros(MAX_LAG + 1)
used = 0
for n in range(x.shape[1]):
    s = x[:, n]
    s = s - np.nanmean(s)
    s = np.nan_to_num(s)            # missing values count as the mean
    var = np.sum(s * s)
    if var == 0:
        continue
    # ACF with the FFT (the same as the sum over all pairs, just faster)
    L = len(s)
    f = np.fft.rfft(s, 2 * L)
    full = np.fft.irfft(f * np.conj(f))[:MAX_LAG + 1]
    acf += full / var
    used += 1
acf /= used

# peaks: local maxima after the first hour
peaks = [k for k in range(13, MAX_LAG) if acf[k] > acf[k - 1] and acf[k] >= acf[k + 1]]
peaks = sorted(peaks, key=lambda k: -acf[k])[:5]
lines = [f"ACF averaged over {used} sensors, lags up to {MAX_LAG} steps ({MAX_LAG / 288:.0f} days)",
         f"ACF at 1 day (288 steps): {acf[288]:.3f}",
         f"ACF at 1 week (2016 steps): {acf[2016]:.3f}",
         f"ACF at 2 weeks (4032 steps): {acf[4032]:.3f}",
         "five highest peaks after the first hour (lag in steps, days, ACF):"]
lines += [f"  {k:5d}  {k / 288:5.2f} d  {acf[k]:.3f}" for k in peaks]
np.save(os.path.join(out, "acf.npy"), acf)

# ---------- 2. Moran's I ----------
W = (adj > 0).astype(float)
W = np.maximum(W, W.T)             # undirected
np.fill_diagonal(W, 0)
row = W.sum(axis=1, keepdims=True)
W = W / np.where(row > 0, row, 1)  # row-standardised


def morans_i(z):
    z = z - z.mean()
    return len(z) / W.sum() * (z @ W @ z) / (z @ z)


def moran_with_p(v):
    I = morans_i(v)
    perm = np.array([morans_i(rng.permutation(v)) for _ in range(999)])
    p = (1 + np.sum(perm >= I)) / 1000
    return I, p, perm.mean()


bins = np.load(bins_file)
# sensors without a score (no valid value in any test window) are left out
keep = np.isfinite(bins["D_sensor"])
W = W[np.ix_(keep, keep)]
row = W.sum(axis=1, keepdims=True)
W = W / np.where(row > 0, row, 1)  # row-standardised again
lines.append("")
lines.append(f"Moran's I of the deviation score per sensor ({W.shape[0]} sensors, "
             f"{int((W > 0).sum())} directed neighbour pairs, expected value under no pattern "
             f"{-1 / (W.shape[0] - 1):.4f})")
I, p, e = moran_with_p(bins["D_sensor"][keep])
lines.append(f"  all test windows: I = {I:.3f}, permutation p = {p:.3f}")
lines.append(f"  sensors left out (no score): {int((~keep).sum())}")
lines.append(f"  mean deviation per sensor: min {bins['D_sensor'][keep].min():.3f}, max {bins['D_sensor'][keep].max():.3f}")

text = "\n".join(lines)
print(text)
with open(os.path.join(out, "acf_moran.txt"), "w") as f:
    f.write(text + "\n")
