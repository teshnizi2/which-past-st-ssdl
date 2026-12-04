# run_chronos.py
# Zero-shot Chronos forecasts for every test window (no fine-tuning),
# one series per sensor. Saved as test_predictions.npz like the trained runs,
# with the median (quantile 0.5) as the forecast.
#
# Variants (RQ3):
#   bolt_day        Chronos-Bolt small, context of one day (288 steps)
#   bolt_week       Chronos-Bolt small, context of one week (2016 steps)
#   c2_week         Chronos-2, context of one week, no covariate
#   c2_past_<a>     Chronos-2, one week, anchor <a> as a covariate over the context only
#   c2_future_<a>   Chronos-2, one week, anchor <a> over the context and the next hour
#   with <a> = fixed or roll3
#
# Run:  python run_chronos.py VARIANT DATA_ROOT RUNS_FOLDER [DATASET]
#   DATA_ROOT holds <DATASET>_fixed and <DATASET>_roll3 (our window files)
#   DATASET is PEMS08 (default) or METRLA

import sys
import os
import time
import numpy as np
import torch

variant, data_root, runs = sys.argv[1], sys.argv[2], sys.argv[3]
DS = sys.argv[4] if len(sys.argv) > 4 else "PEMS08"
BATCH = int(os.environ.get("CHRONOS_BATCH", "1024"))
H = 12

# full series of the value and the two anchors, rebuilt from the window files
if DS == "PEMS08":
    values = np.load(os.path.join(os.path.dirname(data_root.rstrip("/")), "PEMS08", "PEMS08.npz"))["data"][..., 0].astype(np.float32)
else:
    # METR-LA comes as an .h5 file; we take the values from our window files
    # with every window kept (METRLA_fixed_full), so no extra package is needed
    parts = [np.load(os.path.join(data_root, "METRLA_fixed_full", s + "his.npz")) for s in ["train", "val", "test"]]
    last = max(int(f["t"][-1]) for f in parts) + H
    values = np.zeros((last + 1, parts[0]["x"].shape[2]), dtype=np.float32)
    for f in parts:
        values[f["t"][:, None] + np.arange(-11, 1)] = f["x"][..., 0]
        values[f["t"][:, None] + np.arange(1, H + 1)] = f["y"][..., 0]
num_steps, num_sensors = values.shape


def anchor_series(name):
    a = np.full((num_steps, num_sensors), np.nan, dtype=np.float32)
    for split in ["train", "val", "test"]:
        f = np.load(os.path.join(data_root, f"{DS}_{name}", split + "his.npz"))
        a[f["t"]] = f["x"][:, -1, :, 2]
        a[f["t"][:, None] + np.arange(1, H + 1)] = f["y"][..., 2]
    return a


test = np.load(os.path.join(data_root, f"{DS}_fixed", "testhis.npz"))
t_test = test["t"]
true = test["y"][..., 0]
# zeros are missing values: Chronos takes NaN as missing
x_nan = np.where(values == 0, np.nan, values)

context_len = 288 if variant == "bolt_day" else 2016
anchor = None
if variant.startswith("c2_past_") or variant.startswith("c2_future_"):
    anchor = anchor_series(variant.split("_")[-1])
    anchor = np.nan_to_num(anchor, nan=np.nanmean(anchor))

if variant.startswith("bolt"):
    from chronos import BaseChronosPipeline
    pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-small", device_map="cuda", torch_dtype=torch.float32)
else:
    from chronos import Chronos2Pipeline
    pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cuda")

# all (window, sensor) pairs as one list of series
pairs = [(i, n) for i in range(len(t_test)) for n in range(num_sensors)]
pred = np.zeros((len(t_test), H, num_sensors), dtype=np.float32)
start = time.time()
for b0 in range(0, len(pairs), BATCH):
    chunk = pairs[b0:b0 + BATCH]
    if variant.startswith("bolt"):
        ctx = np.stack([x_nan[t_test[i] - context_len + 1:t_test[i] + 1, n] for i, n in chunk])
        q, _ = pipe.predict_quantiles(torch.tensor(ctx), prediction_length=H, quantile_levels=[0.5])
        med = q[..., 0].cpu().numpy()
    else:
        inputs = []
        for i, n in chunk:
            t = t_test[i]
            item = {"target": x_nan[t - context_len + 1:t + 1, n]}
            if anchor is not None:
                item["past_covariates"] = {"anchor": anchor[t - context_len + 1:t + 1, n]}
                if variant.startswith("c2_future_"):
                    item["future_covariates"] = {"anchor": anchor[t + 1:t + H + 1, n]}
            inputs.append(item)
        q, _ = pipe.predict_quantiles(inputs, prediction_length=H, quantile_levels=[0.5])
        med = np.stack([qq[0, :, 0].cpu().numpy() for qq in q])
    for (i, n), m in zip(chunk, med):
        pred[i, :, n] = m
    if b0 == 0 or (b0 // BATCH) % 50 == 0:
        done = b0 + len(chunk)
        print(f"{variant}: {done}/{len(pairs)} series, {time.time() - start:.0f}s", flush=True)

pred = np.nan_to_num(pred)
folder = os.path.join(runs, f"{DS}_chronos_{variant}")
os.makedirs(folder, exist_ok=True)
np.savez_compressed(os.path.join(folder, "test_predictions.npz"), pred=pred, true=true, t=t_test)
m = true != 0
print(f"{variant}: MAE {np.abs(pred - true)[m].mean():.3f}, time {time.time() - start:.0f}s")
with open(os.path.join(folder, "done.txt"), "w") as f:
    f.write(f"seconds {time.time() - start:.0f}\n")
