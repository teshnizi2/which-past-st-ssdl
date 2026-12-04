# plot_acf.py
# ACF averaged over the sensors (from acf_moran.py) for both datasets, up to two weeks.
# The highest peak after the first hour is marked with its ACF value.
#
# Run:  python plot_acf.py results/PEMS08/acf.npy results/METRLA/acf.npy figures/fig_acf.pdf

import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

pems, metr, out = sys.argv[1], sys.argv[2], sys.argv[3]

fig, ax = plt.subplots(figsize=(7.0, 2.4))
for path, name, color in [(pems, "PEMS08 (flow)", "#2A78D6"), (metr, "METR-LA (speed)", "#D97706")]:
    acf = np.load(path)
    days = np.arange(len(acf)) / 288
    ax.plot(days, acf, color=color, lw=1.0, label=name)
    # highest local maximum after the first hour
    k = max((i for i in range(13, len(acf) - 1) if acf[i] > acf[i - 1] and acf[i] >= acf[i + 1]),
            key=lambda i: acf[i])
    ax.plot(days[k], acf[k], "o", color=color, ms=4)
    ax.annotate(f"{acf[k]:.2f} at {days[k]:.0f} d", (days[k], acf[k]), textcoords="offset points",
                xytext=(4, 4), fontsize=7, color=color)
ax.set_xticks(range(0, 15))
ax.set_xlabel("lag (days)")
ax.set_ylabel("ACF (mean over sensors)")
ax.set_xlim(0, 14)
ax.grid(alpha=0.3)
ax.legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(out)
print("saved", out)
