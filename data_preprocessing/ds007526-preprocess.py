"""Preprocess OpenNeuro ds007526 for binary PD-vs-HC classification.

The output follows the layout consumed by :class:`DS007526Loader`::

    <output_root>/Feature/sub-001.npy   # [windows, 256, 60]
    <output_root>/Label/label.npy       # [subjects, 2]: class, integer id

Only the 60 scalp EEG channels are retained. EOG1--EOG4 and VREF are excluded.
By default only ``task-rest`` is used, because walking EEG contains a different
motion-artifact distribution and should not silently be mixed into a resting
EEG benchmark. Use ``--task both`` explicitly to concatenate both conditions.
"""

import argparse
import json
import os
from collections import Counter
from math import gcd

import numpy as np
import pandas as pd
from natsort import natsorted
from scipy.signal import butter, resample_poly, sosfiltfilt


DEFAULT_INPUT = "./OpenNeuro/ds007526/"
DEFAULT_OUTPUT = "./dataset/ds7526/"
TARGET_FS = 256
WINDOW_SECONDS = 1.0
LOWCUT = 0.5
HIGHCUT = 45.0
FILTER_ORDER = 4

# Fixed order from ds007526's 65-channel channels.tsv, excluding four EOG
# channels and the reference channel. Keeping one audited order for every
# subject is essential for the channel-region matrix used by M-STAIR.
DS007526_CHANNELS_60 = [
    "F10", "AF4", "F2", "FCz", "Fp2", "Fz", "FC1", "AFz", "F1", "Fp1",
    "AF3", "F3", "F5", "FC5", "FC3", "C1", "F9", "F7", "FT7", "C3",
    "CP1", "C5", "T9", "T7", "TP7", "CP5", "P5", "P3", "TP9", "P7",
    "P1", "P9", "PO3", "Pz", "O1", "POz", "Oz", "PO4", "O2", "P2",
    "CP2", "P4", "P10", "P8", "P6", "CP6", "TP10", "TP8", "C6", "C4",
    "C2", "T8", "FC4", "FC2", "T10", "FT8", "FC6", "F8", "F6", "F4",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Preprocess ds007526 into M-STAIR numpy files."
    )
    parser.add_argument("--input_root", default=DEFAULT_INPUT)
    parser.add_argument("--output_root", default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--task",
        choices=("rest", "walk", "both"),
        default="rest",
        help="EEG condition to use; rest is the recommended classification input.",
    )
    parser.add_argument("--target_fs", type=int, default=TARGET_FS)
    parser.add_argument("--window_seconds", type=float, default=WINDOW_SECONDS)
    parser.add_argument("--lowcut", type=float, default=LOWCUT)
    parser.add_argument("--highcut", type=float, default=HIGHCUT)
    parser.add_argument("--filter_order", type=int, default=FILTER_ORDER)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output files with the same names (unrelated files are untouched).",
    )
    return parser.parse_args()


def _find_task_set(eeg_dir, subject, task):
    exact = os.path.join(eeg_dir, f"{subject}_task-{task}_eeg.set")
    if os.path.isfile(exact):
        return exact
    matches = natsorted(
        os.path.join(eeg_dir, name)
        for name in os.listdir(eeg_dir)
        if f"task-{task}" in name and name.endswith("_eeg.set")
    )
    if not matches:
        raise FileNotFoundError(f"No task-{task} EEGLAB .set file in {eeg_dir}")
    if len(matches) != 1:
        raise ValueError(f"Expected one task-{task} .set file, found {matches}")
    return matches[0]


def _load_raw_eeglab(set_path):
    try:
        import mne
    except ImportError as error:
        raise RuntimeError(
            "MNE is required to read ds007526 EEGLAB files. "
            "Install dependencies with: pip install -r requirements.txt"
        ) from error
    return mne.io.read_raw_eeglab(set_path, preload=True, verbose="ERROR")


def _process_recording(
    set_path, target_fs, window_samples, lowcut, highcut, filter_order
):
    raw = _load_raw_eeglab(set_path)
    source_names = list(raw.ch_names)
    missing = [name for name in DS007526_CHANNELS_60 if name not in source_names]
    if missing:
        raise ValueError(f"missing required scalp channels: {missing}")

    source_fs = float(raw.info["sfreq"])
    if not 0 < lowcut < highcut < source_fs / 2:
        raise ValueError(
            f"Invalid band [{lowcut}, {highcut}] for source sampling rate {source_fs}."
        )
    picks = [source_names.index(name) for name in DS007526_CHANNELS_60]
    data = raw.get_data(picks=picks).T.astype(np.float32, copy=False)
    del raw

    sos = butter(
        filter_order, [lowcut, highcut], btype="band", fs=source_fs, output="sos"
    )
    data = sosfiltfilt(sos, data, axis=0).astype(np.float32)
    if abs(source_fs - target_fs) > 1e-9:
        src_int = int(round(source_fs))
        if abs(source_fs - src_int) > 1e-6:
            raise ValueError(f"Non-integer sampling rate {source_fs} is unsupported.")
        factor = gcd(src_int, target_fs)
        data = resample_poly(
            data, target_fs // factor, src_int // factor, axis=0
        ).astype(np.float32)

    window_count = data.shape[0] // window_samples
    if window_count == 0:
        raise ValueError("recording is shorter than one output window")
    return data[: window_count * window_samples].reshape(
        window_count, window_samples, len(DS007526_CHANNELS_60)
    )


def _binary_label(participants, subject):
    row = participants.loc[participants["participant_id"].astype(str) == subject]
    if row.empty:
        raise ValueError(f"{subject} is absent from participants.tsv")
    group = str(row.iloc[0]["group"]).strip().upper()
    if group == "HC":
        return 0
    if group == "PD":
        return 1
    raise ValueError(f"unsupported group {group!r} for {subject}")


def main():
    args = parse_args()
    input_root = os.path.abspath(args.input_root)
    output_root = os.path.abspath(args.output_root)
    if os.path.normcase(input_root) == os.path.normcase(output_root):
        raise ValueError("input_root and output_root must be different directories")
    if args.target_fs <= 0 or args.window_seconds <= 0:
        raise ValueError("target_fs and window_seconds must be positive")
    window_samples = int(round(args.target_fs * args.window_seconds))
    if not np.isclose(window_samples, args.target_fs * args.window_seconds):
        raise ValueError("window_seconds * target_fs must be an integer")

    participants_path = os.path.join(input_root, "participants.tsv")
    participants = pd.read_csv(participants_path, sep="\t", encoding="utf-8-sig")
    required_columns = {"participant_id", "group"}
    if not required_columns.issubset(participants.columns):
        raise ValueError(
            f"participants.tsv must contain {sorted(required_columns)}, "
            f"got {list(participants.columns)}"
        )
    subjects = natsorted(
        name
        for name in os.listdir(input_root)
        if name.startswith("sub-")
        and os.path.isdir(os.path.join(input_root, name, "eeg"))
    )
    if not subjects:
        raise FileNotFoundError(f"No sub-*/eeg directories under {input_root}")

    feature_dir = os.path.join(output_root, "Feature")
    label_dir = os.path.join(output_root, "Label")
    os.makedirs(feature_dir, exist_ok=True)
    os.makedirs(label_dir, exist_ok=True)
    tasks = ("rest", "walk") if args.task == "both" else (args.task,)

    kept = []
    skipped = []
    for subject in subjects:
        output_path = os.path.join(feature_dir, f"{subject}.npy")
        if os.path.exists(output_path) and not args.overwrite:
            raise FileExistsError(
                f"{output_path} already exists; pass --overwrite to replace outputs."
            )
        try:
            label = _binary_label(participants, subject)
            trials = []
            for task in tasks:
                set_path = _find_task_set(
                    os.path.join(input_root, subject, "eeg"), subject, task
                )
                trials.append(
                    _process_recording(
                        set_path=set_path,
                        target_fs=args.target_fs,
                        window_samples=window_samples,
                        lowcut=args.lowcut,
                        highcut=args.highcut,
                        filter_order=args.filter_order,
                    )
                )
            trials = np.concatenate(trials, axis=0)
            np.save(output_path, trials.astype(np.float32, copy=False))
            kept.append((subject, label, len(trials), os.path.basename(output_path)))
            print(f"[ds007526] {subject}: {len(trials)} windows, label={label}")
        except Exception as error:  # continue so one damaged recording is auditable
            skipped.append((subject, str(error)))
            print(f"[ds007526] {subject}: SKIPPED -> {error}")

    if not kept:
        raise RuntimeError("No ds007526 subjects were successfully preprocessed.")

    labels = np.asarray(
        [[label, index] for index, (_, label, _, _) in enumerate(kept, start=1)],
        dtype=np.int64,
    )
    np.save(os.path.join(label_dir, "label.npy"), labels)
    mapping = pd.DataFrame(
        {
            "subject_id": [item[0] for item in kept],
            "integer_id": labels[:, 1],
            "label": labels[:, 0],
            "group": ["PD" if item[1] else "HC" for item in kept],
            "feature_file": [item[3] for item in kept],
            "window_count": [item[2] for item in kept],
        }
    )
    mapping.to_csv(os.path.join(output_root, "subject_mapping.tsv"), sep="\t", index=False)
    pd.DataFrame(
        {"index": np.arange(len(DS007526_CHANNELS_60)), "name": DS007526_CHANNELS_60}
    ).to_csv(os.path.join(output_root, "channels.tsv"), sep="\t", index=False)
    metadata = {
        "dataset": "ds007526",
        "classification": {"0": "HC", "1": "PD"},
        "task": args.task,
        "target_sampling_frequency_hz": args.target_fs,
        "window_seconds": args.window_seconds,
        "window_samples": window_samples,
        "overlap": 0.0,
        "bandpass_hz": [args.lowcut, args.highcut],
        "filter": f"Butterworth SOS, order {args.filter_order}, zero phase",
        "channel_count": len(DS007526_CHANNELS_60),
        "excluded_channels": ["EOG1", "EOG2", "EOG3", "EOG4", "VREF"],
        "subjects_kept": len(kept),
        "subjects_skipped": [{"subject_id": s, "reason": r} for s, r in skipped],
    }
    with open(os.path.join(output_root, "preprocessing.json"), "w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)

    counts = Counter(item[1] for item in kept)
    print("=" * 60)
    print(f"output: {output_root}")
    print(f"subjects kept: {len(kept)}/{len(subjects)} (HC={counts[0]}, PD={counts[1]})")
    print(f"windows: {sum(item[2] for item in kept)}")
    print(f"feature shape: [windows, {window_samples}, {len(DS007526_CHANNELS_60)}]")
    if skipped:
        print(f"skipped subjects: {len(skipped)} (details in preprocessing.json)")


if __name__ == "__main__":
    main()
