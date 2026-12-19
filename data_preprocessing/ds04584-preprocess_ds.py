"""
Preprocess BIDS-EEGLAB continuous EEG datasets (ds004584 / ds004574) into the
.npy layout consumed by the M-STAIR data loaders.

Pipeline per subject (matching the task spec):
    1. Read EEGLAB `.set` (MATLAB v5) for nbchan/pnts/srate + chanlocs labels.
    2. Read `.fdt` (float32 raw data) via np.memmap, reshape [nbchan, pnts].
    3. Select the 63 canonical EEG channels by name (per channels.tsv), which
       automatically drops non-EEG auxiliary channels (Resp / X / Y / Z) that a
       minority of subjects carry.
    4. Band-pass filter 0.5-45 Hz (Butterworth, sosfiltfilt).
    5. Downsample 500 -> 256 Hz (scipy.signal.resample_poly).
    6. Segment into non-overlapping 1-second windows (256 samples), drop tail.
    7. Save <root>/Feature/sub-XXX.npy [n_trials, 256, 63] and
       <root>/Label/label.npy [n_subjects, 2] (col0=label 0/1, col1=subject 1..N).

IMPORTANT (verified against the actual data, not the original prompt's
assumption): the dominant montage in both datasets is NOT the pure 10-10 set
listed in the task sheet. 139/149 (ds004584) and 136/146 (ds004574) subjects use
`Iz`, `I1`, `I2` in place of `FT9`, `PO3`, `PO4`; a small minority (10 subjects)
use the pure 10-10 set, and ~30 subjects additionally carry non-EEG channels
(Resp, and one subject with X/Y/Z). We standardise on the majority 63-channel
montage and skip the 10 minority-montage subjects (their electrodes cannot be
merged into a single 63-channel model without mixing anatomically distinct
sites). This keeps the model's channel count fixed at 63.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from natsort import natsorted
from scipy import io as sio
from scipy.signal import butter, sosfiltfilt, resample_poly

TARGET_FS = 256
WINDOW = 256          # 1 second
LOWCUT = 0.5
HIGHCUT = 45.0
FILTER_ORDER = 4

# Canonical 63-channel EEG montage (majority of subjects). This is the standard
# 10-10 layout with the inion row Iz/I1/I2 substituted for FT9/PO3/PO4, in the
# exact order they appear in each subject's channels.tsv.
CANONICAL_63 = [
    "Fp1", "Fz", "F3", "F7", "Iz", "FC5", "FC1", "C3", "T7", "TP9",
    "CP5", "CP1", "P3", "P7", "O1", "Oz", "O2", "P4", "P8", "TP10",
    "CP6", "CP2", "Cz", "C4", "T8", "FT10", "FC6", "FC2", "F4", "F8",
    "Fp2", "AF7", "AF3", "AFz", "F1", "F5", "FT7", "FC3", "C1", "C5",
    "TP7", "CP3", "P1", "P5", "PO7", "I1", "POz", "I2", "PO8", "P6",
    "P2", "CPz", "CP4", "TP8", "C6", "C2", "FC4", "FT8", "F6", "AF8",
    "AF4", "F2", "FCz",
]
assert len(CANONICAL_63) == 63
assert len(set(CANONICAL_63)) == 63, "duplicate channel in CANONICAL_63"


def design_bandpass(fs, lowcut, highcut, order):
    return butter(order, [lowcut, highcut], btype="band", fs=fs, output="sos")


def downsample_factor(src_fs, dst_fs):
    from math import gcd

    g = gcd(int(src_fs), int(dst_fs))
    return int(dst_fs) // g, int(src_fs) // g


def load_channels_tsv(channels_tsv):
    df = pd.read_csv(channels_tsv, sep="\t")
    return list(df["name"].astype(str))


def find_set_fdt(eeg_dir):
    set_file = None
    for name in os.listdir(eeg_dir):
        if name.endswith("_eeg.set"):
            set_file = os.path.join(eeg_dir, name)
            break
    if set_file is None:
        raise FileNotFoundError(f"No *_eeg.set found in {eeg_dir}")
    fdt_file = set_file[:-4] + ".fdt"
    if not os.path.exists(fdt_file):
        raise FileNotFoundError(f"Missing .fdt for {set_file}")
    return set_file, fdt_file


def process_subject(root, sub_dir, sos, up, down, src_fs):
    eeg_dir = os.path.join(root, sub_dir, "eeg")
    channels_tsv = None
    for name in os.listdir(eeg_dir):
        if name.endswith("_channels.tsv"):
            channels_tsv = os.path.join(eeg_dir, name)
            break
    if channels_tsv is None:
        raise FileNotFoundError(f"No *_channels.tsv in {eeg_dir}")

    chan_names = load_channels_tsv(channels_tsv)

    # Map canonical 63 channels to their index in this subject's channel order.
    idx = []
    missing = []
    for c in CANONICAL_63:
        if c in chan_names:
            idx.append(chan_names.index(c))
        else:
            missing.append(c)
    if missing:
        raise ValueError(f"non-standard montage, missing {len(missing)} canonical "
                         f"channels: {missing}")

    set_file, fdt_file = find_set_fdt(eeg_dir)
    mat = sio.loadmat(set_file, squeeze_me=True, struct_as_record=False)
    nbchan = int(mat["nbchan"])
    pnts = int(mat["pnts"])
    srate = float(mat["srate"])
    if abs(srate - src_fs) > 1e-6:
        raise ValueError(f"unexpected srate {srate}")

    raw = np.memmap(fdt_file, dtype="float32", mode="r", shape=(nbchan, pnts))
    data = np.ascontiguousarray(raw[idx].T, dtype="float32")  # [pnts, 63]

    # Band-pass filter 0.5-45 Hz (per-channel, along time axis).
    data = sosfiltfilt(sos, data, axis=0).astype("float32")

    # Downsample 500 -> 256 Hz.
    data = resample_poly(data, up, down, axis=0).astype("float32")

    # Segment into non-overlapping 1-second windows.
    n_windows = data.shape[0] // WINDOW
    data = data[: n_windows * WINDOW]
    trials = data.reshape(n_windows, WINDOW, 63)
    return trials


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True, help="dataset id")
    parser.add_argument("--root_path", type=str, required=True, help="dataset root")
    parser.add_argument("--src_fs", type=float, default=500.0)
    args = parser.parse_args()

    root = args.root_path.rstrip("/\\")
    participants_tsv = os.path.join(root, "participants.tsv")
    if not os.path.exists(participants_tsv):
        print(f"[ERROR] missing {participants_tsv}")
        sys.exit(1)
    participants = pd.read_csv(participants_tsv, sep="\t")

    subject_dirs = natsorted(
        [
            d
            for d in os.listdir(root)
            if d.startswith("sub-") and os.path.isdir(os.path.join(root, d))
        ]
    )
    if not subject_dirs:
        print(f"[ERROR] no sub-* directories under {root}")
        sys.exit(1)

    feature_dir = os.path.join(root, "Feature")
    label_dir = os.path.join(root, "Label")
    os.makedirs(feature_dir, exist_ok=True)
    os.makedirs(label_dir, exist_ok=True)

    sos = design_bandpass(args.src_fs, LOWCUT, HIGHCUT, FILTER_ORDER)
    up, down = downsample_factor(args.src_fs, TARGET_FS)

    kept_subjects = []
    total_trials = 0
    class_counts = {0: 0, 1: 0}
    skipped = []

    for sub_dir in subject_dirs:
        try:
            trials = process_subject(root, sub_dir, sos, up, down, args.src_fs)
            np.save(os.path.join(feature_dir, f"{sub_dir}.npy"), trials.astype("float32"))
            row = participants.loc[participants["participant_id"] == sub_dir]
            group = str(row.iloc[0]["GROUP"])
            label = 1 if group == "PD" else 0
            total_trials += trials.shape[0]
            class_counts[label] += trials.shape[0]
            kept_subjects.append(sub_dir)
            print(f"[{args.data}] {sub_dir}: {trials.shape[0]} trials")
        except Exception as e:  # noqa: BLE001
            skipped.append((sub_dir, str(e)))
            print(f"[{args.data}] {sub_dir}: SKIPPED -> {e}")

    # Label array rows must follow natsorted subject order (matches Feature/).
    kept = set(kept_subjects)
    ordered_subjects = [s for s in subject_dirs if s in kept]
    label_array = np.zeros((len(ordered_subjects), 2), dtype=np.int64)
    for i, sub_dir in enumerate(ordered_subjects):
        row = participants.loc[participants["participant_id"] == sub_dir]
        group = str(row.iloc[0]["GROUP"])
        label_array[i, 0] = 1 if group == "PD" else 0
        label_array[i, 1] = i + 1
    np.save(os.path.join(label_dir, "label.npy"), label_array)

    print("=" * 60)
    print(f"[{args.data}] preprocessing done")
    print(f"  subjects kept   : {len(ordered_subjects)}/{len(subject_dirs)}")
    print(f"  total 1s trials : {total_trials}")
    print(f"  class distribution (trials): {class_counts} (0=Control/HC, 1=PD)")
    print(f"  label.npy shape : {label_array.shape}")
    pd_counts = label_array[:, 0].sum()
    print(f"  subjects kept PD/HC: {int(pd_counts)} PD / "
          f"{len(ordered_subjects) - int(pd_counts)} Control")
    if skipped:
        from collections import Counter
        reasons = Counter(s[1].split(":")[0] for s in skipped)
        print(f"  skipped subjects: {len(skipped)}  (reasons: {dict(reasons)})")


if __name__ == "__main__":
    main()
