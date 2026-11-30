import argparse
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute per-dimension mean/std for BEAT2 SMPL-X expressions."
    )
    parser.add_argument(
        "--meta-path",
        default="./datasets/data_json/BEAT2_train.json",
        help="Metadata JSON containing motion_path and mode.",
    )
    parser.add_argument(
        "--output",
        default="./datasets/expression_stats.npz",
        help="Output NPZ path.",
    )
    parser.add_argument("--split", default="train")
    parser.add_argument("--expression-dim", type=int, default=100)
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.meta_path, "r", encoding="utf-8") as file:
        items = json.load(file)

    motion_paths = sorted({
        item["motion_path"]
        for item in items
        if item.get("mode") == args.split
    })
    if not motion_paths:
        raise RuntimeError(f"No motion files found for split={args.split!r}")

    total_count = 0
    total_sum = np.zeros(args.expression_dim, dtype=np.float64)
    total_square_sum = np.zeros(args.expression_dim, dtype=np.float64)

    for motion_path in tqdm(motion_paths, desc="Computing expression statistics"):
        with np.load(motion_path, allow_pickle=True) as data:
            expressions = np.asarray(data["expressions"], dtype=np.float64)
        if expressions.ndim != 2 or expressions.shape[1] != args.expression_dim:
            raise ValueError(
                f"{motion_path}: expected [T, {args.expression_dim}], "
                f"got {expressions.shape}"
            )

        total_count += expressions.shape[0]
        total_sum += expressions.sum(axis=0)
        total_square_sum += np.square(expressions).sum(axis=0)

    mean = total_sum / total_count
    variance = np.maximum(total_square_sum / total_count - np.square(mean), 0.0)
    std = np.sqrt(variance)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_path,
        mean=mean.astype(np.float32),
        std=std.astype(np.float32),
        count=np.asarray(total_count, dtype=np.int64),
        split=np.asarray(args.split),
    )
    print(f"Saved expression statistics to {output_path}")
    print(f"Frames: {total_count}")
    print(f"Std range: [{std.min():.8f}, {std.max():.8f}]")


if __name__ == "__main__":
    main()
