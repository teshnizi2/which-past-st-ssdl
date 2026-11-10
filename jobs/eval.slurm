#!/bin/bash
#SBATCH --job-name=g27_eval
#SBATCH --partition=cpu-short
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --output=/home/s5014158/uc_ssdl/logs/%x_%j.out
# Deviation bins, baselines, ACF / Moran's I and the result tables for one dataset.
# Usage: sbatch eval.slurm PEMS08   (add "tables" as second argument to only redo the tables)
set -e
DS=$1
cd ~/uc_ssdl/ST-SSDL
PY=~/uc_ssdl/env39/bin/python
E=~/uc_ssdl/eval
if [ "$2" != "tables" ]; then
  $PY $E/deviation_bins.py $DS data_g27/${DS}_fixed $E/bins_${DS}.npz
  $PY $E/baselines.py $DS data_g27 ~/uc_ssdl/runs
  $PY $E/acf_moran.py $DS $E/bins_${DS}.npz $E/results_${DS}
fi
$PY $E/evaluate.py $DS ~/uc_ssdl/runs $E/bins_${DS}.npz $E/results_${DS}
