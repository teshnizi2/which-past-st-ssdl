#!/bin/bash
#SBATCH --job-name=g27_smoke
#SBATCH --partition=testing
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/home/s5014158/uc_ssdl/logs/%x_%j.out
# Two epochs of ST-SSDL (roll3 anchor) and of the backbone on PEMS08, then a resume
# test, then one epoch on METRLA: checks that the code runs, and the time per epoch.
cd ~/uc_ssdl/ST-SSDL/model_g27
PY=~/uc_ssdl/env39/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv
R=~/uc_ssdl/smoke_$SLURM_JOB_ID; mkdir -p $R
$PY train_STSSDL.py --dataset PEMS08 --epochs 2 --keep_seed --seed 1 --data_dir ../data_g27/PEMS08_roll3 --save_dir $R/p08_roll3 2>&1 | grep -E "Epoch|Horizon|trainable|Inference|Error|error" 
$PY train_STSSDL.py --dataset PEMS08 --epochs 2 --keep_seed --seed 1 --no_ssdl --data_dir ../data_g27/PEMS08_fixed --save_dir $R/p08_backbone 2>&1 | grep -E "Epoch|Horizon|trainable|Inference|Error|error"
$PY train_STSSDL.py --dataset PEMS08 --epochs 3 --keep_seed --seed 1 --resume --no_ssdl --data_dir ../data_g27/PEMS08_fixed --save_dir $R/p08_backbone 2>&1 | grep -E "Resumed|Epoch|Horizon|Error|error"
$PY train_STSSDL.py --dataset METRLA --epochs 1 --keep_seed --seed 1 --data_dir ../data_g27/METRLA_roll3 --save_dir $R/la_roll3 2>&1 | grep -E "Epoch|Horizon|trainable|Inference|Error|error"
nvidia-smi --query-gpu=memory.used --format=csv
ls -la $R/*/
