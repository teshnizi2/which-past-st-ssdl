# plot_results.py
# Figures for the slides and the report from results/<DATASET>/metrics.csv
#   fig_bins_<DATASET>.pdf   MAE (average over 12 steps) per deviation bin, one bar per model
#
# Run:  python plot_results.py results/PEMS08/metrics.csv figures/fig_bins_PEMS08.pdf

import sys
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

src, out = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(src)))

# which models to show, in this order, with a readable name
MODELS = [("HI", "Hist. inertia"), ("anchor_roll3", "Anchor only (roll3)"),
          ("backbone", "Backbone (no SSDL)"), ("fixed", "ST-SSDL fixed"),
          ("last", "ST-SSDL last week"), ("roll3", "ST-SSDL roll3"),
          ("expand", "ST-SSDL expanding"), ("tod", "ST-SSDL time of day"),
          ("chronos_bolt_week", "Chronos-Bolt week"), ("chronos_c2_future_roll3", "Chronos-2 + roll3")]
BINS = ["low", "medium", "high"]
models = [(m, n) for m, n in MODELS if any(r["config"] == m for r in rows)]

fig, ax = plt.subplots(figsize=(7.0, 2.6))
width = 0.8 / len(models)
colors = plt.cm.tab10(np.arange(len(models)))
for j, (m, name) in enumerate(models):
    mae, std = [], []
    for b in BINS:
        r = [r for r in rows if r["config"] == m and r["group"] == b and r["horizon"] == "avg"
             and r.get("sensors", "all") == "all"][0]
        mae.append(float(r["MAE"]))
        std.append(float(r["MAE_std"]))
    x = np.arange(len(BINS)) + (j - (len(models) - 1) / 2) * width
    ax.bar(x, mae, width, yerr=std, label=name, color=colors[j], capsize=1.5)
ax.set_xticks(np.arange(len(BINS)))
ax.set_xticklabels([b + " deviation" for b in BINS])
ax.set_ylabel("MAE (avg. of 12 steps)")
ax.legend(fontsize=6.5, ncol=2, frameon=False)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(out)
print("saved", out)
