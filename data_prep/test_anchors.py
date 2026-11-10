# test_anchors.py
# Simple checks of make_anchors.py (run from the ST-SSDL folder):
#  1. the "fixed" files (made with --keep_first_week) are the same as the
#     files of the authors' script, in all three channels
#  2. the "last" anchor equals the value one week earlier (where it is not 0)
#  3. every variant has the same validation and test windows
#
#   python test_anchors.py PEMS08 data_g27

import sys
import os
import numpy as np
import functools
print = functools.partial(print, flush=True)

dataset = sys.argv[1]
root = sys.argv[2]
W = 2016

ok = True
for split in ["train", "val", "test"]:
    a = np.load(os.path.join(dataset, split + "his.npz"))            # authors
    b = np.load(os.path.join(root, dataset + "_fixed_full", split + "his.npz"))
    xa, xb = a["x"].astype(np.float64), b["x"]
    same_shape = xa.shape == xb.shape
    same = same_shape and all(np.allclose(xa[..., c], xb[..., c], equal_nan=True) for c in range(3))
    print(f"[1] {split}: authors {xa.shape}, ours {xb.shape}, equal: {same}")
    ok = ok and same

# [2] last-week anchor: channel 2 at step t equals the value at t - W
last = np.load(os.path.join(root, dataset + "_last", "testhis.npz"))
t = last["t"]
x = last["x"][:, -1, :, :].copy()
value_at = {}
for name in ["train", "val", "test"]:
    f = np.load(os.path.join(root, dataset + "_last", name + "his.npz"))
    v = f["x"][:, -1, :, 0].copy()             # value at the last input step (load once)
    for i, tt in enumerate(f["t"]):
        value_at[tt] = v[i]
checked, bad = 0, 0
for i in range(0, len(t), 97):
    if t[i] - W in value_at:
        before = value_at[t[i] - W]
        anchor = x[i, :, 2]
        m = before != 0
        checked += m.sum()
        bad += (~np.isclose(anchor[m], before[m])).sum()
print(f"[2] last-week anchor: {checked} values checked, {bad} differ")
ok = ok and bad == 0 and checked > 0

# [3] same val and test windows in every variant
for name in ["val", "test"]:
    ts = [np.load(os.path.join(root, f"{dataset}_{v}", name + "his.npz"))["t"]
          for v in ["fixed", "last", "roll3", "expand", "tod"]]
    same = all(np.array_equal(ts[0], z) for z in ts)
    ys = [np.load(os.path.join(root, f"{dataset}_{v}", name + "his.npz"))["y"][..., 0]
          for v in ["fixed", "roll3"]]
    print(f"[3] {name}: same windows in all five variants: {same}, same targets: {np.array_equal(ys[0], ys[1])}")
    ok = ok and same
tr = [len(np.load(os.path.join(root, f"{dataset}_{v}", "trainhis.npz"))["t"]) for v in ["fixed", "last", "roll3", "expand", "tod"]]
print("[3] training windows per variant:", tr)
ok = ok and len(set(tr)) == 1
print("ALL OK" if ok else "SOME CHECK FAILED")
