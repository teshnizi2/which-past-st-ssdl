# anchor_age.py
# Two checks on the PEMS08 anchors that need no training:
#   1. does an average get worse as it gets older?
#   2. how much does the fixed average gain from holding the week it is scored on?
# Zeros count as missing.
# Run:  python anchor_age.py PEMS08.npz
import sys
import warnings
import numpy as np

warnings.filterwarnings("ignore", "Mean of empty slice")   # a slot with zeros only

DAY = 288
WEEK = 7 * DAY

flow = np.load(sys.argv[1])["data"][..., 0].astype(float)
flow[flow == 0] = np.nan
steps, sensors = flow.shape

# the split of the released code (windows of 12 steps in and 12 out)
samples = steps - 23
n_test = round(samples * 0.2)
n_train = round(samples * 0.6)
test_start = 11 + samples - n_test + 1        # first target step of the test windows
train_end = 11 + n_train - 1 + 12             # last target step of the training windows
fixed_end = 49 * DAY                          # the released code uses days 1-49

# copied sensors: same value as one week earlier in at least 99% of the test steps
raw = np.load(sys.argv[1])["data"][..., 0]
same = (raw[test_start:] == raw[test_start - WEEK:steps - WEEK]).mean(axis=0)
own = same < 0.99
print("sensors kept without copies:", int(own.sum()), "of", sensors)


def mae(pred, true):
    return np.nanmean(np.abs(pred - true))


# 1. age: mean of the same weekly slot over two weeks, the newer one h weeks old.
# Every h is scored on the same target steps (from week 7 to the end).
print("\n1. MAE of a two-week average by its age, targets from day 43 to day 62")
start = 6 * WEEK
for h in range(1, 6):
    a = flow[start - h * WEEK:steps - h * WEEK]
    b = flow[start - (h + 1) * WEEK:steps - (h + 1) * WEEK]
    pred = np.nanmean(np.stack([a, b]), axis=0)
    print(f"age {h} weeks: all {mae(pred, flow[start:]):.2f}   without copies {mae(pred[:, own], flow[start:][:, own]):.2f}")


# 2. the fixed average, with and without the week of the scored step
def slot_mean(rows):
    total = np.zeros((WEEK, sensors))
    count = np.zeros((WEEK, sensors))
    for t in rows:
        ok = ~np.isnan(flow[t])
        total[t % WEEK, ok] += flow[t, ok]
        count[t % WEEK, ok] += 1
    return total, count


total, count = slot_mean(range(fixed_end))
with np.errstate(invalid="ignore", divide="ignore"):
    fixed = total / count
train = np.arange(WEEK, train_end + 1)        # the first week is not trained on
val = np.arange(train_end + 1, test_start)
test = np.arange(test_start, steps)
for name, rows in [("training", train), ("validation", val), ("test", test)]:
    pred = fixed[rows % WEEK]
    line = f"\n2. fixed average on {name} steps: all {mae(pred, flow[rows]):.2f}, without copies {mae(pred[:, own], flow[rows][:, own]):.2f}"
    if name != "test":
        # take the scored value out of its own slot mean
        value = np.nan_to_num(flow[rows])
        has = ~np.isnan(flow[rows]) & (rows < fixed_end)[:, None]   # only values that are in the mean
        value = value * has
        with np.errstate(invalid="ignore", divide="ignore"):
            loo = (total[rows % WEEK] - value) / (count[rows % WEEK] - has)
        line += f"; with the scored week taken out: {mae(loo, flow[rows]):.2f}, without copies {mae(loo[:, own], flow[rows][:, own]):.2f}"
    print(line)

# the test period day by day for the fixed average (its newest day is day 49)
print("\n3. fixed average, test MAE by week after day 49")
for name, rows in [("test days up to day 56", test[test < 56 * DAY]), ("test days after day 56", test[test >= 56 * DAY])]:
    pred = fixed[rows % WEEK]
    print(f"{name}: all {mae(pred, flow[rows]):.2f}, without copies {mae(pred[:, own], flow[rows][:, own]):.2f}, steps {len(rows)}")
