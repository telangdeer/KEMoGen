"""Leakage-safe AllSpeaker dataset for the 8-way motion emotion classifier."""

import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from utils.motion_io import beat_format_load


class AllSpeakerEmotionDataset(Dataset):
    """Load 165-D pose windows using a sequence-level stratified split.

    The metadata's original validation partition contains only neutral samples,
    so classifier train/validation data are derived exclusively from rows whose
    mode is ``train``. All windows from one source ``video_id`` remain in the
    same partition. The original test partition is untouched.
    """

    def __init__(
        self,
        meta_json,
        split,
        beat2_root,
        val_ratio=0.1,
        split_seed=2026,
        window_size=250,
    ):
        self.meta_json = Path(meta_json)
        self.beat2_root = Path(beat2_root)
        self.window_size = int(window_size)
        rows = json.loads(self.meta_json.read_text(encoding="utf-8"))
        if split == "test":
            self.rows = [row for row in rows if row.get("mode") == "test"]
        elif split in {"train", "val"}:
            train_rows = [row for row in rows if row.get("mode") == "train"]
            val_ids = self._stratified_validation_ids(train_rows, val_ratio, split_seed)
            if split == "val":
                self.rows = [row for row in train_rows if row["video_id"] in val_ids]
            else:
                self.rows = [row for row in train_rows if row["video_id"] not in val_ids]
        else:
            raise ValueError(f"Unsupported split: {split}")

        self.labels = [self._label(row) for row in self.rows]
        if not self.rows:
            raise ValueError(f"No samples found for split={split}")

    @staticmethod
    def _label(row):
        return int(str(row["emotion"]).split("_", 1)[0])

    @classmethod
    def _stratified_validation_ids(cls, rows, val_ratio, split_seed):
        groups = defaultdict(list)
        for row in rows:
            groups[cls._label(row)].append(row["video_id"])

        rng = random.Random(int(split_seed))
        val_ids = set()
        for label, video_ids in sorted(groups.items()):
            unique_ids = sorted(set(video_ids))
            rng.shuffle(unique_ids)
            count = max(1, int(round(len(unique_ids) * float(val_ratio))))
            if count >= len(unique_ids):
                count = max(1, len(unique_ids) - 1)
            val_ids.update(unique_ids[:count])
        return val_ids

    def _resolve_motion_path(self, raw_path, video_id):
        path = Path(raw_path)
        if path.exists():
            return path
        candidate = self.beat2_root / "smplxflame_30" / f"{video_id}.npz"
        if candidate.exists():
            return candidate
        raise FileNotFoundError(f"Motion file not found for {video_id}: {raw_path}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = self._resolve_motion_path(row["motion_path"], row["video_id"])
        data = beat_format_load(str(path), mask=None)
        start, end = int(row["start_idx"]), int(row["end_idx"])
        pose = np.asarray(data["poses"][start:end, :165], dtype=np.float32)

        if pose.shape[0] < self.window_size:
            if pose.shape[0] == 0:
                pose = np.zeros((self.window_size, 165), dtype=np.float32)
            else:
                pad = np.repeat(pose[-1:], self.window_size - pose.shape[0], axis=0)
                pose = np.concatenate([pose, pad], axis=0)
        else:
            pose = pose[: self.window_size]

        return {
            "motion": torch.from_numpy(pose),
            "emotion": torch.tensor(self._label(row), dtype=torch.long),
            "video_id": row["video_id"],
        }

    def class_counts(self):
        counts = np.bincount(self.labels, minlength=8)
        return counts.astype(int).tolist()

