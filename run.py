import argparse
import hashlib
import json
import os
import re
from datetime import datetime, timezone
import torch
from layers.Transformer_EncDec_MultiHead import validate_m_stair
import random
import numpy as np

EXPERIMENT_CONFIG_FIELDS = (
    "model",
    "data",
    "root_path",
    "seed",
    "train_subject_ratio",
    "seq_len",
    "enc_in",
    "num_class",
    "d_model",
    "t_layer",
    "v_layer",
    "patch_len",
    "dropout",
    "batch_size",
    "learning_rate",
    "lradj",
    "train_epochs",
    "patience",
    "augmentations",
    "loss",
    "use_amp",
    "num_workers",
    "use_multi_gpu",
    "learnable_prior_temperature",
    "assignment_init_std",
    "assignment_learning_rate",
    "assignment_entropy_weight",
    "assignment_balance_weight",
    "functional_module_weight",
    "assignment_graph_gate_init",
    "temporal_conv_kernel_size",
    "channel_temporal_fusion_mode",
    "channel_temporal_fusion_lambda",
)


def build_experiment_config(args):
    """Return the stable, non-secret configuration used for temporal identity."""
    config = {
        field: getattr(args, field, None)
        for field in EXPERIMENT_CONFIG_FIELDS
    }
    return config


def experiment_config_hash(config):
    """Return a deterministic short SHA-256 fingerprint for a config dict."""
    payload = json.dumps(
        config,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


def _safe_experiment_tag(tag, max_length=36):
    tag = re.sub(r"[^A-Za-z0-9._-]+", "-", str(tag or "")).strip("-._")
    if len(tag) <= max_length:
        return tag
    suffix = hashlib.sha256(tag.encode("utf-8")).hexdigest()[:8]
    return f"{tag[: max_length - 9]}-{suffix}"


def build_temporal_setting(args, config_hash):
    """Build a short readable temporal-experiment checkpoint directory name."""
    model_name = _safe_experiment_tag(args.model, max_length=24) or "model"
    data_name = _safe_experiment_tag(args.data, max_length=32) or "data"
    kernel_marker = f"_k{args.temporal_conv_kernel_size}"
    fusion_marker = f"_fweighted_lam{args.channel_temporal_fusion_lambda:.1f}".replace(".", "p")
    setting = (
        f"{model_name}_{data_name}{kernel_marker}"
        f"{fusion_marker}_s{args.seed}"
        f"_dm{args.d_model}_tl{args.t_layer}_vl{args.v_layer}"
        f"_cfg{config_hash}"
    )
    safe_tag = _safe_experiment_tag(getattr(args, "experiment_tag", ""))
    if safe_tag:
        setting = f"{setting}_{safe_tag}"
    if len(setting.encode("utf-8")) >= 180:
        raise ValueError("Generated checkpoint setting exceeds 180 UTF-8 bytes.")
    return setting


def reserve_temporal_experiment(args, checkpoints_root="./checkpoints"):
    """Atomically reserve a non-overwriting temporal experiment directory."""
    config = build_experiment_config(args)
    config_hash = experiment_config_hash(config)
    base_setting = build_temporal_setting(args, config_hash)
    model_root = os.path.join(checkpoints_root, args.model)
    os.makedirs(model_root, exist_ok=True)

    setting = base_setting
    candidate = os.path.join(model_root, setting)
    if os.path.exists(candidate):
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        suffix_base = f"run{run_id}p{os.getpid()}"
        attempt = 0
        while True:
            suffix = suffix_base if attempt == 0 else f"{suffix_base}n{attempt}"
            setting = f"{base_setting}_{suffix}"
            if len(setting.encode("utf-8")) >= 180:
                raise ValueError("Generated checkpoint setting exceeds 180 UTF-8 bytes.")
            candidate = os.path.join(model_root, setting)
            try:
                os.makedirs(candidate)
                break
            except FileExistsError:
                attempt += 1
    else:
        try:
            os.makedirs(candidate)
        except FileExistsError:
            return reserve_temporal_experiment(args, checkpoints_root)

    record = {
        "config_hash": config_hash,
        "setting": setting,
        "experiment_tag": getattr(args, "experiment_tag", ""),
        "config": config,
    }
    config_path = os.path.join(candidate, "experiment_config.json")
    with open(config_path, "x", encoding="utf-8") as config_file:
        json.dump(record, config_file, indent=2, sort_keys=True, ensure_ascii=False)
        config_file.write("\n")
    return setting, config_hash, config_path


def validate_training_args(args):
    validate_m_stair(args)
    args.channel_temporal_fusion_lambda = float(
        getattr(args, "channel_temporal_fusion_lambda", 0.5)
    )
    if not 0.0 <= args.channel_temporal_fusion_lambda <= 1.0:
        raise ValueError(
            "--channel_temporal_fusion_lambda must be between 0.0 and 1.0."
        )


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="M-STAIR")
    parser.add_argument(
        "--model",
        type=str,
        choices=["M_STAIR"],
        default="M_STAIR",
        help="model name, options: [M_STAIR]",
    )

    # data loader
    parser.add_argument(
        "--data", type=str, required=True, choices=["TDBRAIN", "ds004584", "ds007526"]
    )
    parser.add_argument(
        "--experiment_tag",
        type=str,
        default="",
        help="Optional experiment label",
    )
    parser.add_argument(
        "--root_path",
        type=str,
        default="./dataset/",
        help="root path of the data file",
    )
    parser.add_argument(
        "--train_subject_ratio",
        type=float,
        default=1.0,
        help=(
            "TDBRAIN only: subject-level ratio of training subjects to use. "
            "Validation and test subjects remain unchanged."
        ),
    )

    # forecasting task
    parser.add_argument("--seq_len", type=int, default=96, help="input sequence length")
    parser.add_argument("--patch_len", type=int, default=1, help="for cross_channel pacthing")
    parser.add_argument("--enc_in", type=int, default=7, help="encoder input size")
    parser.add_argument("--d_model", type=int, default=512, help="dimension of model")
    parser.add_argument("--t_layer", type=int, default=6, help="num of encoder layers")
    parser.add_argument("--v_layer", type=int, default=6, help="num of encoder layers")
    parser.add_argument("--dropout", type=float, default=0., help="dropout")
    parser.add_argument(
        "--temporal_conv_kernel_size",
        type=int,
        default=3,
        choices=(3, 5, 7),
        help="Window size K for temporal STAIR aggregation and redistribution",
    )
    parser.add_argument(
        "--channel_temporal_fusion_mode",
        type=str,
        default="weighted",
        choices=("weighted",),
    )
    parser.add_argument(
        "--channel_temporal_fusion_lambda",
        type=float,
        default=0.5,
        help=(
            "Fixed channel weight for --channel_temporal_fusion_mode=weighted; "
            "must be between 0.0 and 1.0"
        ),
    )
    parser.add_argument(
        "--learnable_prior_temperature",
        type=float,
        default=0.3,
        help="softmax temperature for LearnableSpatialSTAIR channel assignments",
    )
    parser.add_argument(
        "--diagnose_assignments",
        action="store_true",
        help="log per-layer channel assignment gradients and parameter changes",
    )
    parser.add_argument(
        "--assignment_init_std",
        type=float,
        default=0.01,
        help="small symmetry-breaking std for learnable assignment logits",
    )
    parser.add_argument(
        "--assignment_learning_rate",
        type=float,
        default=3e-4,
        help="learning rate used only for assignment_logits",
    )
    parser.add_argument(
        "--assignment_entropy_weight",
        type=float,
        default=0.05,
        help="weight for normalized assignment entropy minimization",
    )
    parser.add_argument(
        "--assignment_balance_weight",
        type=float,
        default=1.0,
        help="weight preventing all channels from collapsing into one region",
    )
    parser.add_argument(
        "--functional_module_weight",
        type=float,
        default=0.01,
        help=(
            "weight for EEG functional-module compactness/separation loss in "
            "region-aware channel branches"
        ),
    )
    parser.add_argument(
        "--assignment_graph_gate_init",
        type=float,
        default=-2.0,
        help="initial gate logit for assignment-derived channel graph residual",
    )
    
    # Augmentation
    parser.add_argument(
        "--augmentations",
        type=str,
        default="flip0.8,frequency0.,jitter0.,mask0.0,channel0.4,drop0.0",
        help="A comma-seperated list of augmentation types (none, jitter or scale). "
             "Randomly applied to each granularity. "
             "Append numbers to specify the strength of the augmentation, e.g., jitter0.1",
    )
    # optimization
    parser.add_argument(
        "--num_workers", type=int, default=16, help="data loader num workers"
    )
    parser.add_argument("--itr", type=int, default=1, help="experiments times")
    parser.add_argument("--train_epochs", type=int, default=10, help="train epochs")
    parser.add_argument(
        "--batch_size", type=int, default=32, help="batch size of train input data"
    )
    parser.add_argument(
        "--patience", type=int, default=3, help="early stopping patience"
    )
    parser.add_argument(
        "--measure_efficiency",
        action="store_true",
        help=(
            "after each seed's final TEST evaluation, measure total parameters, "
            "batch-size-1 latency, and batch-size-32 inference speed"
        ),
    )
    parser.add_argument(
        "--efficiency_warmup_steps",
        type=int,
        default=10,
        help="number of untimed inference warm-up iterations",
    )
    parser.add_argument(
        "--efficiency_measurement_steps",
        type=int,
        default=50,
        help="number of timed inference iterations for each batch size",
    )
    parser.add_argument(
        "--learning_rate", type=float, default=0.0001, help="optimizer learning rate"
    )
    parser.add_argument("--loss", type=str, choices=["CrossEntropyLoss"], default="CrossEntropyLoss", help="loss function")
    parser.add_argument(
        "--lradj", type=str, default="cosine", help="adjust learning rate"
    )
    parser.add_argument(
        "--use_amp",
        action="store_true",
        help="use automatic mixed precision training",
        default=False,
    )

    # GPU
    parser.add_argument("--use_gpu", type=bool, default=True, help="use gpu")
    parser.add_argument("--gpu", type=int, default=0, help="gpu")
    parser.add_argument(
        "--use_multi_gpu", action="store_true", help="use multiple gpus", default=False
    )
    parser.add_argument(
        "--devices", type=str, default="0,1,2,3", help="device ids of multiple gpus"
    )
    # parser.add_argument('--devices', type=str, default='0,1', help='device ids of multiple gpus')

    args = parser.parse_args()
    validate_training_args(args)
    args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False

    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(" ", "")
        device_ids = args.devices.split(",")
        args.device_ids = [int(id_) for id_ in device_ids]
        args.gpu = args.device_ids[0]

    # Import the training experiment only for an actual CLI run. Keeping route
    # validation importable lets tests verify CLI/direct-model consistency
    # without requiring dataset-loader dependencies.
    from exp.exp_classification import Exp_Classification

    Exp = Exp_Classification
    avg_metrics=[]
    means=[]
    stds=[]
    for ii in range(args.itr):
        seed = 42 + ii
        random.seed(seed)
        os.environ["PYTHONHASHSEED"] = str(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # comment out the following lines if you are using dilated convolutions, e.g., TCN
        # otherwise it will slow down the training extremely
        if args.model != "TCN":
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True


        # setting record of experiments
        args.seed = seed
        exp = Exp(args)  # dataset-derived dimensions are now final
        setting, config_hash, config_path = reserve_temporal_experiment(args)
        print(f"[ExperimentConfig] hash={config_hash} record={config_path}")
        print(
            ">>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>".format(setting)
        )
        exp.train(setting)

        print(
            ">>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<".format(setting)
        )
        metrics = exp.test(setting)
        avg_metrics.append(metrics)
        result_path = os.path.join(os.path.dirname(config_path), "test_metrics.json")
        with open(result_path, "x", encoding="utf-8") as result_file:
            json.dump({key: float(value) for key, value in metrics.items()}, result_file, indent=2)
            result_file.write("\n")
        torch.cuda.empty_cache()

    means=[np.mean([avg_metrics[i][j] for i in range(args.itr)]) for j in ('Accuracy', 'Precision', 'Recall', 'F1', 'AUROC','AUPRC')]
    stds=[np.std([avg_metrics[i][j] for i in range(args.itr)]) for j in ('Accuracy', 'Precision', 'Recall', 'F1', 'AUROC','AUPRC')]
    print(f'Mean accuracy: {means[0]:.4f}, precision: {means[1]:.4f},recall: {means[2]:.4f}, f1: {means[3]:.4f}, AUROC: {means[4]:.4f}, AUPRC: {means[5]:.4f}')
    print(f'Std accuracy: {stds[0]:.4f}, precision: {stds[1]:.4f},recall: {stds[2]:.4f}, f1: {stds[3]:.4f}, AUROC: {stds[4]:.4f}, AUPRC: {stds[5]:.4f}')
    if args.measure_efficiency:
        for key, label, unit, precision in (
            ("NumberOfParametersM", "Number of Parameters", "M", 6),
            (
                "InferenceLatencyMsPerSample",
                "Inference Latency (batch_size=1)",
                "ms/sample",
                6,
            ),
            (
                "InferenceSpeedSamplesPerSecond",
                "Inference Speed (batch_size=32)",
                "samples/s",
                2,
            ),
        ):
            values = np.asarray(
                [metrics[key] for metrics in avg_metrics], dtype=float
            )
            print(
                f"Mean {label}: {values.mean():.{precision}f} {unit}; "
                f"Std: {values.std():.{precision}f} {unit}"
            )
