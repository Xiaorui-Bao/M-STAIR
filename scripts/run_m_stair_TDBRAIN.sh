#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "${script_dir}/.." && pwd)"
cd "$repo_root"

gpu="${TDBRAIN_GPU:-2}"
data_path="${TDBRAIN_PATH:-./dataset/TDBRAIN/}"
dataset=TDBRAIN
entropy=0.03
balance=1.0
functional=0.01
temporal_args=(--temporal_conv_kernel_size 3)
fusion_args=(--channel_temporal_fusion_mode weighted --channel_temporal_fusion_lambda 0.1)
regularization_args=(--assignment_entropy_weight "$entropy" --assignment_balance_weight "$balance" --functional_module_weight "$functional")
run_tag="temporal-conv_${dataset}"
log_dir="./logs/m-stair/${dataset}/temporal-conv"
mkdir -p "$log_dir"
log_file="$log_dir/${run_tag}_$(date +%Y%m%d_%H%M%S)_$$.log"
echo "Starting $dataset M_STAIR on GPU $gpu. Log: $log_file"
CUDA_VISIBLE_DEVICES="$gpu" python -u run.py \
  --root_path "$data_path" --model M_STAIR --data "$dataset" \
  "${temporal_args[@]}" "${fusion_args[@]}" --experiment_tag "$run_tag" \
  --gpu 0 --num_workers 0 --train_subject_ratio 1.0 \
  --t_layer 6 --v_layer 6 --batch_size 128 --d_model 128 --dropout 0.0 \
  --patch_len 6 --augmentations flip0.,frequency0.2,jitter0.,mask0.,channel0.,drop0.4 \
  --learnable_prior_temperature 1.0 --assignment_init_std 0.01 \
  --assignment_learning_rate 3e-4 "${regularization_args[@]}" \
  --diagnose_assignments --measure_efficiency --lradj constant --itr 5 \
  --learning_rate 1e-4 --train_epochs 60 --patience 60 > "$log_file" 2>&1
