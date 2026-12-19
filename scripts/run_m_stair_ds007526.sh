#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "${script_dir}/.." && pwd)"
cd "$repo_root"

gpu="${DS007526_GPU:-1}"
data_path="${DS007526_PATH:-./dataset/ds7526/}"
dataset=ds007526
entropy=0.015
balance=1.0
functional=0.01
temporal_args=(--temporal_conv_kernel_size 7)
fusion_args=(--channel_temporal_fusion_mode weighted --channel_temporal_fusion_lambda 0.3)
regularization_args=(--assignment_entropy_weight "$entropy" --assignment_balance_weight "$balance" --functional_module_weight "$functional")
run_tag="temporal-conv_${dataset}"
log_dir="./logs/m-stair/${dataset}/temporal-conv"
mkdir -p "$log_dir"
log_file="$log_dir/${run_tag}_$(date +%Y%m%d_%H%M%S)_$$.log"
echo "Starting $dataset M_STAIR on GPU $gpu. Log: $log_file"
CUDA_VISIBLE_DEVICES="$gpu" python -u run.py \
  --root_path "$data_path" --model M_STAIR --data "$dataset" \
  "${temporal_args[@]}" "${fusion_args[@]}" --experiment_tag "$run_tag" \
  --gpu 0 --num_workers 0 --seq_len 256 \
  --t_layer 6 --v_layer 6 --batch_size 32 --d_model 128 --dropout 0.0 \
  --patch_len 1 --augmentations flip0.8,frequency0.,jitter0.,mask0.0,channel0.4,drop0.0 \
  --learnable_prior_temperature 0.7 --assignment_init_std 0.01 \
  --assignment_learning_rate 3.5e-4 "${regularization_args[@]}" \
  --diagnose_assignments --measure_efficiency --lradj constant --itr 5 \
  --learning_rate 5e-5 --train_epochs 60 --patience 20 > "$log_file" 2>&1
