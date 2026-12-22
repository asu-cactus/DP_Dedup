#!/bin/bash
# Run one step of the accuracy-optimized pipeline on one <base, target> pair.
#
#   accuracy_optimized/run_pair.sh <iaod|target_start|merge> <pair json> <output dir>
#
# Run from the repository root.  The task is taken from the pair name: vit_* pairs are
# ViT-L/16 on CIFAR100, rob_* pairs are RoBERTa-base on QNLI.  Optional environment:
#   TEXT_DATA_DIR      root of the text datasets (default: the DP_Dedup default)
#   ROBERTA_TOKENIZER  tokenizer name or path (default: roberta-base)
# plus the variables read by the scripts themselves (IAOD_ALPHA, IAOD_BETA, MERGE_SAVE, ...).
set -euo pipefail
step=$1; pair=$2; out=$3
name=$(basename "$pair" .json)
mkdir -p "$out"
case $name in
  *vit*) args="--task_type vision_vit" ;;
  *rob*) args="--task_type text_qnli --few_shot_type prompt --max_seq_length 256 --per_device_eval_batch_size 32 --tokenizer_name ${ROBERTA_TOKENIZER:-roberta-base}"
         [ -n "${TEXT_DATA_DIR:-}" ] && args="$args --data_root_dir $TEXT_DATA_DIR" ;;
  *) echo "cannot tell the task from pair name $name" >&2; exit 1 ;;
esac
here=$(dirname "$0")
case $step in
  iaod)         IAOD_JSON=$pair IAOD_OUT=$out python "$here/iaod.py" $args --output_dir "$out/hf" ;;
  target_start) IAOD_JSON=$pair IAOD_OUT=$out python "$here/iaod_target_start.py" $args --output_dir "$out/hf" ;;
  merge)        MERGE_JSON=$pair MERGE_OUT=$out python "$here/merge_baselines.py" $args --output_dir "$out/hf" ;;
  *) echo "unknown step $step (iaod, target_start, merge)" >&2; exit 1 ;;
esac 2>&1 | tee -a "$out/run.log"
