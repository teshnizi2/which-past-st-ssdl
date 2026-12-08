#!/bin/bash
#SBATCH --job-name=g27_chronos
#SBATCH --partition=gpu-l4-24g,gpu-a100-80g
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/home/s5014158/uc_ssdl/logs/%x_%j.out
# Zero-shot Chronos on the test windows of one dataset. The weights were downloaded
# on the login node before, so the job runs offline.
# Usage: sbatch chronos.slurm "bolt_day bolt_week c2_week c2_past_fixed ..." [METRLA]
DS=${2:-PEMS08}
export HF_HUB_OFFLINE=1
cd ~/uc_ssdl/ST-SSDL
nvidia-smi --query-gpu=name,memory.total --format=csv
for V in $1; do
  if [ -f ~/uc_ssdl/runs/${DS}_chronos_$V/done.txt ]; then echo "$V already done"; continue; fi
  ~/uc_ssdl/env_chronos/bin/python ~/uc_ssdl/fm/run_chronos.py $V data_g27 ~/uc_ssdl/runs $DS
done
