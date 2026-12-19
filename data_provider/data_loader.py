import math
import os

import numpy as np
import pandas as pd
import torch
from natsort import natsorted
from sklearn.utils import shuffle
from torch.utils.data import Dataset

from data_provider.uea import normalize_batch_ts


class TDBRAINLoader(Dataset):
    def __init__(self, args, root_path, flag=None):
        self.root_path = root_path
        self.data_path = os.path.join(root_path, "Feature/")
        self.label_path = os.path.join(root_path, "Label/label.npy")

        train_group_1 = list(range(1, 18))
        train_group_2 = list(range(29, 46))
        train_subject_ratio = float(getattr(args, "train_subject_ratio", 1.0))
        if not 0 < train_subject_ratio <= 1.0:
            raise ValueError(
                "train_subject_ratio must be in (0, 1], "
                f"but got {train_subject_ratio}."
            )
        n_group_1 = math.ceil(len(train_group_1) * train_subject_ratio)
        n_group_2 = math.ceil(len(train_group_2) * train_subject_ratio)
        train_ids = train_group_1[:n_group_1] + train_group_2[:n_group_2]
        val_ids = [18, 19, 20, 21] + [46, 47, 48, 49]  # 8 patients, 4 positive 4 healthy
        test_ids = [22, 23, 24, 25] + [50, 51, 52, 53]  # 8 patients, 4 positive 4 healthy

        # list of IDs for training, val, and test sets
        self.train_ids, self.val_ids, self.test_ids = train_ids, val_ids, test_ids
        print(
            "[TDBRAINLoader] "
            f"flag={flag} train_subject_ratio={train_subject_ratio} "
            f"train_subjects={len(train_ids)} train_ids={train_ids} "
            f"val_ids={val_ids} test_ids={test_ids}"
        )

        self.X, self.y = self.load_tdbrain(self.data_path, self.label_path, flag=flag)

        # pre_process
        self.X = normalize_batch_ts(self.X)

        self.max_seq_len = self.X.shape[1]

    def load_tdbrain(self, data_path, label_path, flag=None):
        """
        Loads tdbrain data from npy files in data_path based on flag and ids in label_path
        Args:
            data_path: directory of data files
            label_path: directory of label.npy file
            flag: 'train', 'val', or 'test'
        Returns:
            X: (num_samples, seq_len, feat_dim) np.array of features
            y: (num_samples, ) np.array of labels
        """
        feature_list = []
        label_list = []
        filenames = []
        # The first column is the label; the second column is the patient ID
        subject_label = np.load(label_path)
        for filename in os.listdir(data_path):
            filenames.append(filename)
        filenames = natsorted(filenames)
        if flag == "TRAIN":
            ids = self.train_ids
            # print("train ids:", ids)
        elif flag == "VAL":
            ids = self.val_ids
            # print("val ids:", ids)
        elif flag == "TEST":
            ids = self.test_ids
            # print("test ids:", ids)
        else:
            ids = subject_label[:, 1]
            # print("all ids:", ids)

        for j in range(len(filenames)):
            trial_label = subject_label[j]
            path = data_path + filenames[j]
            subject_feature = np.load(path)
            for trial_feature in subject_feature:
                # load data by ids
                if j + 1 in ids:  # id starts from 1, not 0.
                    feature_list.append(trial_feature)
                    label_list.append(trial_label)
        # reshape and shuffle
        X = np.array(feature_list)
        y = np.array(label_list)
        X, y = shuffle(X, y, random_state=42)

        return X, y[:, 0]  # only use the first column (label)

    def __getitem__(self, index):
        return torch.from_numpy(self.X[index]), torch.from_numpy(
            np.asarray(self.y[index])
        )

    def __len__(self):
        return len(self.y)


class RestingEEGLoader(Dataset):
    """Loader for the preprocessed ds004584 dataset.

    Expected layout::

        <root_path>/Feature/*.npy      # [trials, time, 63]
        <root_path>/Label/label.npy   # [subjects, 2]: label, subject id

    Subjects are split per class (60/20/20) so that no subject contributes
    windows to more than one split.
    """

    def __init__(self, args, root_path, flag=None):
        self.root_path = root_path
        self.data_path = os.path.join(root_path, "Feature")
        self.label_path = os.path.join(root_path, "Label", "label.npy")

        self.train_ids, self.val_ids, self.test_ids = (
            self.load_train_val_test_list(self.label_path)
        )
        self.X, self.y = self.load_resting(
            self.data_path, self.label_path, flag=flag
        )
        self.X = normalize_batch_ts(self.X)
        self.max_seq_len = self.X.shape[1]

    @staticmethod
    def load_train_val_test_list(label_path, a=0.6, b=0.8):
        data_list = np.load(label_path)
        control_ids = list(data_list[data_list[:, 0] == 0, 1])
        pd_ids = list(data_list[data_list[:, 0] == 1, 1])

        train_ids = (
            control_ids[: int(a * len(control_ids))]
            + pd_ids[: int(a * len(pd_ids))]
        )
        val_ids = (
            control_ids[int(a * len(control_ids)) : int(b * len(control_ids))]
            + pd_ids[int(a * len(pd_ids)) : int(b * len(pd_ids))]
        )
        test_ids = (
            control_ids[int(b * len(control_ids)) :]
            + pd_ids[int(b * len(pd_ids)) :]
        )
        return train_ids, val_ids, test_ids

    def load_resting(self, data_path, label_path, flag=None):
        subject_label = np.load(label_path)
        filenames = natsorted(
            filename
            for filename in os.listdir(data_path)
            if filename.lower().endswith(".npy")
        )
        if len(filenames) != len(subject_label):
            raise ValueError(
                "Feature-file and label-row counts differ: "
                f"{len(filenames)} files versus {len(subject_label)} labels."
            )

        split_ids = {
            "TRAIN": self.train_ids,
            "VAL": self.val_ids,
            "TEST": self.test_ids,
        }
        ids = set(split_ids.get(flag, subject_label[:, 1]))

        feature_list = []
        label_list = []
        for filename, trial_label in zip(filenames, subject_label):
            subject_id = trial_label[1]
            if subject_id not in ids:
                continue
            subject_feature = np.load(os.path.join(data_path, filename))
            if subject_feature.ndim != 3 or subject_feature.shape[-1] != 63:
                raise ValueError(
                    f"{filename} must have shape [trials, time, 63], got "
                    f"{subject_feature.shape}."
                )
            feature_list.extend(subject_feature)
            label_list.extend([trial_label[0]] * len(subject_feature))

        if not feature_list:
            raise ValueError(f"No samples were loaded for split {flag!r}.")
        X = np.asarray(feature_list)
        y = np.asarray(label_list)
        return shuffle(X, y, random_state=42)

    def __getitem__(self, index):
        return torch.from_numpy(self.X[index]), torch.from_numpy(
            np.asarray(self.y[index])
        )

    def __len__(self):
        return len(self.y)


class DS007526Loader(RestingEEGLoader):
    """Subject-safe binary loader for preprocessed ds007526 data.

    The preprocessing manifest is used instead of blindly listing Feature/ so
    stale or unrelated numpy files cannot become paired with the wrong label.
    """

    CHANNEL_COUNT = 60

    def load_resting(self, data_path, label_path, flag=None):
        subject_label = np.load(label_path)
        mapping_path = os.path.join(self.root_path, "subject_mapping.tsv")
        if not os.path.isfile(mapping_path):
            raise FileNotFoundError(
                f"Missing {mapping_path}; run ds007526-preprocess.py first."
            )
        mapping = pd.read_csv(mapping_path, sep="\t")
        required = {"integer_id", "label", "feature_file"}
        if not required.issubset(mapping.columns):
            raise ValueError(
                f"subject_mapping.tsv must contain {sorted(required)}, "
                f"got {list(mapping.columns)}"
            )
        mapped_labels = mapping[["label", "integer_id"]].to_numpy(dtype=np.int64)
        if mapped_labels.shape != subject_label.shape or not np.array_equal(
            mapped_labels, subject_label
        ):
            raise ValueError("subject_mapping.tsv and Label/label.npy disagree")

        split_ids = {
            "TRAIN": self.train_ids,
            "VAL": self.val_ids,
            "TEST": self.test_ids,
        }
        ids = set(split_ids.get(flag, subject_label[:, 1]))
        feature_list = []
        label_list = []
        for row in mapping.itertuples(index=False):
            if row.integer_id not in ids:
                continue
            path = os.path.join(data_path, str(row.feature_file))
            subject_feature = np.load(path)
            if (
                subject_feature.ndim != 3
                or subject_feature.shape[-1] != self.CHANNEL_COUNT
            ):
                raise ValueError(
                    f"{path} must have shape [windows, time, "
                    f"{self.CHANNEL_COUNT}], got {subject_feature.shape}."
                )
            if not np.isfinite(subject_feature).all():
                raise ValueError(f"{path} contains NaN or infinite values")
            feature_list.extend(subject_feature)
            label_list.extend([int(row.label)] * len(subject_feature))

        if not feature_list:
            raise ValueError(f"No ds007526 samples were loaded for split {flag!r}.")
        X = np.asarray(feature_list, dtype=np.float32)
        y = np.asarray(label_list, dtype=np.int64)
        return shuffle(X, y, random_state=42)
