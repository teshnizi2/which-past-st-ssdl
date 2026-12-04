# make_anchors.py
# Builds the window files (trainhis.npz, valhis.npz, testhis.npz) that the
# ST-SSDL training script reads, but with OUR anchor in channel 2.
#
# Channels per step, same as the authors' scripts:
#   0 = value (flow for PEMS08, speed for METRLA)
#   1 = time of day as a fraction of the day (0 ... 287/288)
#   2 = the anchor
#
# Anchors (see Section 2 of our proposal):
#   fixed   mean of the same weekly slot over the first 49 days (PEMS08) or
#           95 days (METRLA), exactly like the released code
#   last    the same slot one week earlier (k = 1)
#   roll3   mean of the same slot over the last three weeks (k = 3)
#   expand  mean of the same slot over all past weeks (k = all)
#   tod     mean of the same time of day over all past days (no weekday)
#   fixed_train  like fixed, but only over the steps that the training windows
#           use (the paper says train days; the released code also uses the
#           validation days). Test windows are the same in both.
# Zeros count as missing. If a past-only anchor has no valid past week, it
# takes the value of the tod anchor.
#
# Every variant drops the training windows whose first input step is in the
# first week, because there the past-only anchors have no past week. The
# validation and test windows are the same as in the released code.
#
# With --next_hour, channel 2 of each input step holds the anchor 12 steps
# (one hour) later, so the model sees the anchor of the hour it forecasts.
# This is what Chronos-2 gets as a future covariate.
#
# Run (from the ST-SSDL folder):
#   python make_anchors.py --dataset PEMS08 --anchor roll3 --out PEMS08_roll3
#   python make_anchors.py --dataset PEMS08 --anchor fixed --next_hour --out PEMS08_fixed_next

import argparse
import os
import numpy as np
import pandas as pd

STEPS_PER_DAY = 288
STEPS_PER_WEEK = 7 * STEPS_PER_DAY

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", choices=["PEMS08", "METRLA"], default="PEMS08")
parser.add_argument("--anchor", choices=["fixed", "fixed_train", "last", "roll3", "expand", "tod"], default="fixed")
parser.add_argument("--root", default=".", help="folder of the authors' repository")
parser.add_argument("--out", required=True)
parser.add_argument("--keep_first_week", action="store_true",
                    help="keep the first-week training windows (only for the anchor tests)")
parser.add_argument("--next_hour", action="store_true",
                    help="put the anchor of the forecast hour (12 steps later) in channel 2")
args = parser.parse_args()


def load_raw(dataset, root):
    # Returns the value matrix (steps, sensors) and the timestamps.
    if dataset == "PEMS08":
        values = np.load(os.path.join(root, "PEMS08", "PEMS08.npz"))["data"][..., 0]
        times = pd.date_range("2016-07-01 00:00:00", "2016-08-31 23:55:00", freq="5min")
        fixed_end = pd.Timestamp("2016-08-18 23:55:00")   # day 49, as in the released code
    else:
        df = pd.read_hdf(os.path.join(root, "METRLA", "metr-la.h5"), "df")
        values = df.values
        times = pd.DatetimeIndex(df.index)
        fixed_end = pd.Timestamp("2012-06-03 23:55:00")   # day 95, as in the released code
    values = values.astype(np.float64)
    assert len(times) == values.shape[0]
    return values, times, fixed_end


def fixed_anchor(values, slot, use):
    # mean of the non-zero values of each weekly slot, over the rows in `use`
    anchor_per_slot = np.full((STEPS_PER_WEEK, values.shape[1]), np.nan)
    for s in range(STEPS_PER_WEEK):
        rows = values[use & (slot == s)]
        rows = np.where(rows == 0, np.nan, rows)
        with np.errstate(invalid="ignore"):
            anchor_per_slot[s] = np.nanmean(rows, axis=0)
    return anchor_per_slot[slot]


def tod_anchor(values_nan, time_of_day):
    # running mean per time of day, read BEFORE the step is added
    num_steps, num_sensors = values_nan.shape
    total = np.zeros((STEPS_PER_DAY, num_sensors))
    count = np.zeros((STEPS_PER_DAY, num_sensors))
    out = np.full((num_steps, num_sensors), np.nan)
    for t in range(num_steps):
        h = time_of_day[t]
        out[t] = total[h] / np.where(count[h] > 0, count[h], np.nan)
        ok = ~np.isnan(values_nan[t])
        total[h, ok] += values_nan[t, ok]
        count[h, ok] += 1
    return out


def past_weeks_anchor(values_nan, k):
    # Equation 1 of the proposal: mean of the same slot over the last k weeks
    # (k = None means all past weeks). NaN where there is no valid past week.
    num_steps = values_nan.shape[0]
    out = np.full(values_nan.shape, np.nan)
    for t in range(STEPS_PER_WEEK, num_steps):
        weeks = np.arange(t - STEPS_PER_WEEK, -1, -STEPS_PER_WEEK)   # newest first
        if k is not None:
            weeks = weeks[:k]
        with np.errstate(invalid="ignore"):
            out[t] = np.nanmean(values_nan[weeks], axis=0)
    return out


def make_windows(data):
    # same as generate_graph_seq2seq_io_data_with_his in the released code:
    # a window for every last input step t, 12 steps in, 12 steps out
    x_offsets = np.arange(-11, 1)
    y_offsets = np.arange(1, 13)
    ts = np.arange(11, data.shape[0] - 12)
    x = np.stack([data[t + x_offsets] for t in ts])
    y = np.stack([data[t + y_offsets] for t in ts])
    return x, y, ts, x_offsets, y_offsets


def main():
    values, times, fixed_end = load_raw(args.dataset, args.root)
    num_steps, num_sensors = values.shape
    time_of_day = (times.hour * 60 + times.minute) // 5
    slot = times.weekday * STEPS_PER_DAY + time_of_day
    time_of_day = np.asarray(time_of_day)
    slot = np.asarray(slot)
    values_nan = np.where(values == 0, np.nan, values)

    print(args.dataset, "steps", num_steps, "sensors", num_sensors, "anchor", args.anchor)
    if args.anchor == "fixed":
        anchor = fixed_anchor(values, slot, np.asarray(times <= fixed_end))
    elif args.anchor == "fixed_train":
        # last step that any training window touches (its last target step),
        # with the same split as below
        num_train = round((num_steps - 23) * (0.6 if args.dataset == "PEMS08" else 0.7))
        last_train_step = (num_train - 1) + 11 + 12
        print("fixed_train uses steps 0 to", last_train_step, "=", times[last_train_step])
        anchor = fixed_anchor(values, slot, np.arange(num_steps) <= last_train_step)
    else:
        day = tod_anchor(values_nan, time_of_day)
        if args.anchor == "tod":
            anchor = day
        else:
            k = {"last": 1, "roll3": 3, "expand": None}[args.anchor]
            anchor = past_weeks_anchor(values_nan, k)
            missing = np.isnan(anchor)
            anchor[missing] = day[missing]
            print("steps x sensors that fell back to the tod anchor:", int(missing.sum()))

    tid = np.asarray((times - times.normalize()) / pd.Timedelta(days=1))
    data = np.stack([values, np.repeat(tid[:, None], num_sensors, axis=1), anchor], axis=-1)
    x, y, ts, x_offsets, y_offsets = make_windows(data)
    if args.next_hour:
        # input step t + o gets the anchor of step t + o + 12; the last window
        # ends 12 steps before the data ends, so these steps always exist
        x[..., 2] = np.stack([anchor[t + x_offsets + 12] for t in ts])

    # the same split as the released code
    num_samples = x.shape[0]
    num_test = round(num_samples * 0.2)
    train_share = 0.6 if args.dataset == "PEMS08" else 0.7
    num_train = round(num_samples * train_share)
    num_val = num_samples - num_test - num_train
    split = {
        "train": np.arange(0, num_train),
        "val": np.arange(num_train, num_train + num_val),
        "test": np.arange(num_samples - num_test, num_samples),
    }
    if not args.keep_first_week:
        first_input = ts[split["train"]] - 11
        dropped = int((first_input < STEPS_PER_WEEK).sum())
        split["train"] = split["train"][first_input >= STEPS_PER_WEEK]
        print("dropped first-week training windows:", dropped)

    os.makedirs(args.out, exist_ok=True)
    for name, idx in split.items():
        print(name, "windows", len(idx), "last input step from", ts[idx[0]], "to", ts[idx[-1]])
        np.savez_compressed(os.path.join(args.out, name + "his.npz"),
                            x=x[idx], y=y[idx], t=ts[idx],
                            x_offsets=x_offsets.reshape(-1, 1), y_offsets=y_offsets.reshape(-1, 1))


if __name__ == "__main__":
    main()
