#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Compute train-split statistics for BEAT2 body motion fields.

Stats are computed on unique motion files from the selected metadata split.
- pose: SMPL-X axis-angle poses, [T, 165]
- trans: global translation, [T, 3]
- foot_contact: binary contact values, [T, 4], summarized but not intended for z-score normalization
"""

import argparse
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(description="Compute BEAT2 body pose/trans/contact statistics.")
    parser.add_argument("--meta-path", default="./datasets/data_json/BEAT2_train.json")
    parser.add_argument("--output", default="./datasets/body_stats.npz")
    parser.add_argument("--split", default="train")
    parser.add_argument("--pose-dim", type=int, default=165)
    parser.add_argument("--trans-dim", type=int, default=3)
    parser.add_argument("--foot-dim", type=int, default=4)
    return parser.parse_args()


def update(sum_, sq_sum, count, x):
    x = np.asarray(x, dtype=np.float64)
    sum_ += x.sum(axis=0)
    sq_sum += np.square(x).sum(axis=0)
    count += x.shape[0]
    return count


def finish(sum_, sq_sum, count):
    mean = sum_ / count
    var = np.maximum(sq_sum / count - np.square(mean), 0.0)
    return mean.astype(np.float32), np.sqrt(var).astype(np.float32)


def foot_path_from_motion(motion_path):
    return motion_path.replace("smplxflame_30", "footcontact").replace(".npz", ".npy")


def main():
    args = parse_args()
    with open(args.meta_path, "r", encoding="utf-8") as f:
        items = json.load(f)

    motion_paths = sorted({item["motion_path"] for item in items if item.get("mode") == args.split})
    if not motion_paths:
        raise RuntimeError(f"No motion files found for split={args.split!r}")

    pose_sum = np.zeros(args.pose_dim, dtype=np.float64)
    pose_sq = np.zeros(args.pose_dim, dtype=np.float64)
    trans_sum = np.zeros(args.trans_dim, dtype=np.float64)
    trans_sq = np.zeros(args.trans_dim, dtype=np.float64)
    foot_sum = np.zeros(args.foot_dim, dtype=np.float64)
    foot_sq = np.zeros(args.foot_dim, dtype=np.float64)

    pose_count = trans_count = foot_count = 0
    foot_files = 0
    foot_missing = 0

    for motion_path in tqdm(motion_paths, desc="Computing body statistics"):
        with np.load(motion_path, allow_pickle=True) as data:
            poses = np.asarray(data["poses"], dtype=np.float64)
            trans = np.asarray(data["trans"], dtype=np.float64)

        if poses.ndim != 2 or poses.shape[1] != args.pose_dim:
            raise ValueError(f"{motion_path}: expected poses [T,{args.pose_dim}], got {poses.shape}")
        if trans.ndim != 2 or trans.shape[1] != args.trans_dim:
            raise ValueError(f"{motion_path}: expected trans [T,{args.trans_dim}], got {trans.shape}")

        pose_count = update(pose_sum, pose_sq, pose_count, poses)
        trans_count = update(trans_sum, trans_sq, trans_count, trans)

        fp = Path(foot_path_from_motion(motion_path))
        if fp.exists():
            foot = np.asarray(np.load(fp), dtype=np.float64)
            if foot.ndim != 2 or foot.shape[1] != args.foot_dim:
                raise ValueError(f"{fp}: expected foot_contact [T,{args.foot_dim}], got {foot.shape}")
            foot_count = update(foot_sum, foot_sq, foot_count, foot)
            foot_files += 1
        else:
            foot_missing += 1

    pose_mean, pose_std = finish(pose_sum, pose_sq, pose_count)
    trans_mean, trans_std = finish(trans_sum, trans_sq, trans_count)
    foot_mean, foot_std = finish(foot_sum, foot_sq, foot_count) if foot_count > 0 else (
        np.full(args.foot_dim, np.nan, dtype=np.float32),
        np.full(args.foot_dim, np.nan, dtype=np.float32),
    )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        pose_mean=pose_mean,
        pose_std=pose_std,
        pose_count=np.asarray(pose_count, dtype=np.int64),
        trans_mean=trans_mean,
        trans_std=trans_std,
        trans_count=np.asarray(trans_count, dtype=np.int64),
        foot_mean=foot_mean,
        foot_std=foot_std,
        foot_count=np.asarray(foot_count, dtype=np.int64),
        foot_files=np.asarray(foot_files, dtype=np.int64),
        foot_missing=np.asarray(foot_missing, dtype=np.int64),
        split=np.asarray(args.split),
    )

    print(f"Saved body statistics to {out}")
    print(f"Motion files: {len(motion_paths)}")
    print(f"Pose frames: {pose_count}")
    print(f"Pose mean range: [{pose_mean.min():.8f}, {pose_mean.max():.8f}], avg={pose_mean.mean():.8f}")
    print(f"Pose std range: [{pose_std.min():.8f}, {pose_std.max():.8f}], avg={pose_std.mean():.8f}")
    print(f"Trans frames: {trans_count}")
    print(f"Trans mean: {trans_mean.tolist()}")
    print(f"Trans std: {trans_std.tolist()}")
    print(f"Foot frames: {foot_count}, files={foot_files}, missing={foot_missing}")
    print(f"Foot mean/contact ratio: {foot_mean.tolist()}")
    print(f"Foot std: {foot_std.tolist()}")


if __name__ == "__main__":
    main()
