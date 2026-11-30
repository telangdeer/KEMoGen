from pathlib import Path

import numpy as np
import torch


def load_expression_stats(path, expression_dim, min_std=1e-6):
    stats_path = Path(path)
    if not stats_path.is_file():
        raise FileNotFoundError(
            f"Expression statistics not found: {stats_path}. "
            "Generate them with: python datasets/compute_expression_stats.py"
        )

    with np.load(stats_path) as stats:
        mean = np.asarray(stats["mean"], dtype=np.float32)
        std = np.asarray(stats["std"], dtype=np.float32)
    expected_shape = (expression_dim,)
    if mean.shape != expected_shape or std.shape != expected_shape:
        raise ValueError(
            f"Expression statistics must have shape {expected_shape}, "
            f"got mean={mean.shape}, std={std.shape}"
        )

    return mean, np.maximum(std, min_std)


def register_expression_stats(module, path, expression_dim, min_std=1e-6):
    mean, std = load_expression_stats(path, expression_dim, min_std=min_std)
    module.register_buffer(
        "expression_mean",
        torch.from_numpy(mean).view(1, 1, -1),
        persistent=False,
    )
    module.register_buffer(
        "expression_std",
        torch.from_numpy(std).view(1, 1, -1),
        persistent=False,
    )
