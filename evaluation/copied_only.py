# copied_only.py
# MAE on the copied sensors alone, and since when they repeat the previous week.
# MAE is pooled over valid readings, so the score of the copied sensors follows
# from the all-sensor and no-copies scores in metrics.csv and the two counts.
# Run:  python copied_only.py PEMS08.npz ../results/PEMS08/metrics.csv
import csv
import sys
import numpy as np

flow = np.load(sys.argv[1])["data"][..., 0]
steps = flow.shape[0]
DAY, WEEK = 288, 7 * 288
samples = steps - 23
n_test = round(samples * 0.2)
test_start = 11 + samples - n_test + 1
same = flow[WEEK:] == flow[:-WEEK]                     # step t+WEEK equals step t
copied = same[test_start - WEEK:].mean(axis=0) >= 0.99
first_inputs = np.arange(steps - 23)[-n_test:] + 11    # last input step of each test window
valid = sum((flow[t + 1:t + 13] != 0).sum(axis=0) for t in first_inputs)
n_copied, n_rest = valid[copied].sum(), valid[~copied].sum()
print(f"copied sensors: {copied.sum()}, share of valid test targets: {n_copied / (n_copied + n_rest):.3f}")

rows = {(r["config"], r["sensors"]): float(r["MAE"]) for r in csv.DictReader(open(sys.argv[2]))
        if r["group"] == "all" and r["horizon"] == "avg"}
for config in ["fixed_long", "expand_long", "roll3_long", "last_long", "tod_long", "backbone_long",
               "backbone_anchor_long",
               "fixed_next_long", "chronos_c2_future_fixed", "anchor_fixed"]:
    a, b = rows[config, "all"], rows[config, "no_copies"]
    print(f"{config:26s} all {a:.2f}  without copies {b:.2f}  copied only {(a * (n_copied + n_rest) - b * n_rest) / n_copied:.2f}")

print("\nshare of the copied sensors' readings equal to one week earlier, by day of the record")
for d in range(7, steps // DAY):
    print(f"day {d + 1}: {same[(d - 7) * DAY:(d - 6) * DAY][:, copied].mean():.3f}")
