#!/bin/bash
#SBATCH --job-name=g27_prep
#SBATCH --partition=cpu-short
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --output=/home/s5014158/uc_ssdl/logs/%x_%j.out
# Builds the authors' window files and our five anchor variants, then runs the tests.
# Usage: sbatch prep_data.slurm PEMS08   (or METRLA)
set -e
DS=$1
cd ~/uc_ssdl/ST-SSDL
PY=~/uc_ssdl/env39/bin/python
if [ "$DS" = "PEMS08" ]; then
  $PY generate_training_data_his_PEMS.py --dataset PEMS08
else
  $PY generate_training_data_his_LA.py --dataset METRLA
fi
$PY data_g27/make_anchors.py --dataset $DS --anchor fixed --out data_g27/${DS}_fixed_full --keep_first_week
for A in fixed last roll3 expand tod; do
  $PY data_g27/make_anchors.py --dataset $DS --anchor $A --out data_g27/${DS}_$A
done
$PY data_g27/test_anchors.py $DS data_g27
