# baselines.py
# Forecasts that need no training, saved in the same format as the
# test_predictions.npz files of the trained runs:
#   HI           historical inertia: the last input hour is the forecast
#   anchor_<a>   the anchor of the next hour is the forecast (one per anchor)
#
# Run (from the ST-SSDL folder):  python baselines.py PEMS08 data_g27 ~/uc_ssdl/runs

import sys
import os
import numpy as np

dataset, data_root, runs = sys.argv[1], sys.argv[2], sys.argv[3]


def save(name, pred, true, t):
    folder = os.path.join(runs, f"{dataset}_{name}")
    os.makedirs(folder, exist_ok=True)
    np.savez_compressed(os.path.join(folder, "test_predictions.npz"),
                        pred=pred.astype(np.float32), true=true.astype(np.float32), t=t)
    mask = true != 0
    print(f"{name:16s} MAE over all test windows: {np.abs(pred - true)[mask].mean():.3f}")


f = np.load(os.path.join(data_root, f"{dataset}_fixed", "testhis.npz"))
true = f["y"][..., 0]
save("HI", f["x"][..., 0], true, f["t"])

for a in ["fixed", "last", "roll3", "expand", "tod"]:
    g = np.load(os.path.join(data_root, f"{dataset}_{a}", "testhis.npz"))
    assert np.array_equal(g["t"], f["t"])
    # channel 2 of y is the anchor at the 12 target steps
    pred = np.nan_to_num(g["y"][..., 2])
    save("anchor_" + a, pred, true, f["t"])
