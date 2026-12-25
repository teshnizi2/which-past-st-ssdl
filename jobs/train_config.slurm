#!/bin/bash
#SBATCH --job-name=g27_train
#SBATCH --partition=gpu-l4-24g,gpu-a100-80g
#SBATCH --gres=gpu:1
#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --output=%x_%j.out
# Trains one configuration with three seeds at the same time on one GPU
# (the models are small, so one GPU has room for three runs).
# Usage: sbatch train_config.slurm DATASET CONFIG
#   CONFIG = fixed | last | roll3 | expand | tod | backbone | repro | fixed_next | fixed_train | fixed_long
#   backbone_anchor = backbone with the fixed anchor as a second input (no deviation learning)
#   repro = the authors' own window files and their seed lines (step 1)
#   fixed_next  = fixed anchor of the forecast hour (make_anchors.py --next_hour)
#   fixed_train = fixed anchor over the training days only
#   fixed_long  = fixed anchor, but no early stop before epoch 100
#   <CONFIG>_long (backbone_long, last_long, roll3_long ...) = same as <CONFIG>, no early stop before epoch 100
DS=$1
CFG=$2
SEEDS=${3:-"1 2 3"}
cd ~/uc_ssdl/ST-SSDL/model_g27
PY=~/uc_ssdl/env39/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv
for S in $SEEDS; do
  RUN=~/uc_ssdl/runs/${DS}_${CFG}_s${S}
  if [ -f $RUN/done.txt ]; then echo "$RUN already done"; continue; fi
  EXTRA="--keep_seed --seed $S --resume"
  BASE=$CFG
  if [[ "$CFG" == *_long ]]; then
    BASE=${CFG%_long}
    EXTRA="$EXTRA --min_epochs 100"  # no early stop before epoch 100
  fi
  if [ "$CFG" = "repro" ]; then
    EXTRA="--resume"  # authors' data and seed lines
  elif [ "$BASE" = "backbone_anchor" ]; then
    EXTRA="$EXTRA --no_ssdl --anchor_input --data_dir ../data_g27/${DS}_fixed"
  elif [ "$BASE" = "backbone" ]; then
    EXTRA="$EXTRA --no_ssdl --data_dir ../data_g27/${DS}_fixed"
  else
    EXTRA="$EXTRA --data_dir ../data_g27/${DS}_${BASE}"
  fi
  mkdir -p $RUN
  echo "start $RUN with $EXTRA"
  $PY train_STSSDL.py --dataset $DS --save_dir $RUN $EXTRA > $RUN/stdout.txt 2>&1 &
  sleep 60  # do not load the data files of three runs at the same moment
done
wait
for S in $SEEDS; do tail -n 6 ~/uc_ssdl/runs/${DS}_${CFG}_s${S}/stdout.txt; done
