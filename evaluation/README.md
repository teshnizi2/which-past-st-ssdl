# evaluation

The deviation score, the three bins (low, medium, high), MAE, RMSE and MAPE per bin and horizon, the Wilcoxon signed-rank test with the block bootstrap, and the ACF and Moran's I analyses.

`anchor_age.py PEMS08.npz`: does an average get worse with age, and how much does the fixed average gain from holding the scored week.
`copied_only.py PEMS08.npz ../results/PEMS08/metrics.csv`: scores on the copied sensors alone.
