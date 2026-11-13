#!/bin/bash
#SBATCH --job-name=g27_test
#SBATCH --partition=cpu-short
#SBATCH --time=01:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=2
#SBATCH --output=/home/s5014158/uc_ssdl/logs/%x_%j.out
# Anchor tests only. Usage: sbatch test_anchors.slurm PEMS08
cd ~/uc_ssdl/ST-SSDL
~/uc_ssdl/env39/bin/python data_g27/test_anchors.py $1 data_g27
