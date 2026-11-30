#!/usr/bin/env python
"""Build one leakage-free KET representative per emotion from train windows only."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from tqdm import tqdm


EMOTIONS = {
    0: "neutral",
    1: "happiness",
    2: "anger",
    3: "sadness",
    4: "contempt",
    5: "surprise",
    6: "fear",
    7: "disgust",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta_json", default="./all_speaker/data/beat2_s80_l250_all_speakers.json")
    parser.add_argument("--global_dir", default="./datasets/clip_embeddings_global_ket_all_speakers")
    parser.add_argument("--token_dir", default="./datasets/clip_embeddings_token_ket_all_speakers")
    parser.add_argument("--output_dir", default="./all_speaker/artifacts/train_only_ket")
    return parser.parse_args()


def normalized_rows(values):
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, 1e-8)


def main():
    args = parse_args()
    global_dir = Path(args.global_dir)
    token_dir = Path(args.token_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(args.meta_json, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    split_counts = Counter(str(item.get("mode", "")) for item in metadata)
    train_items = [item for item in metadata if item.get("mode") == "train"]
    groups = {emotion_id: [] for emotion_id in EMOTIONS}
    missing = []

    for item in tqdm(train_items, desc="Load train-only KET"):
        emotion_id = int(str(item["emotion"]).split("_", 1)[0])
        clip_id = f'{item["video_id"]}_{int(item["start_idx"])}'
        global_path = global_dir / f"{clip_id}.npy"
        token_path = token_dir / f"{clip_id}.npy"
        if not global_path.exists() or not token_path.exists():
            missing.append(clip_id)
            continue
        groups[emotion_id].append({
            "clip_id": clip_id,
            "video_id": item["video_id"],
            "global_path": str(global_path.resolve()),
            "token_path": str(token_path.resolve()),
            "vector": np.load(global_path).astype(np.float32).reshape(-1),
        })

    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} train KET embedding pairs; first entries: {missing[:10]}"
        )

    representatives = {}
    rows = []
    for emotion_id, emotion_name in EMOTIONS.items():
        group = groups[emotion_id]
        if not group:
            raise RuntimeError(f"No train items for emotion {emotion_name}")
        vectors = normalized_rows(np.stack([item["vector"] for item in group]))
        centroid = vectors.mean(axis=0, keepdims=True)
        centroid = normalized_rows(centroid)[0]
        similarities = vectors @ centroid
        best_idx = int(np.argmax(similarities))
        best = group[best_idx]
        record = {
            "emotion_id": emotion_id,
            "emotion_name": emotion_name,
            "source_split": "train",
            "source_train_id": best["clip_id"],
            "source_video_id": best["video_id"],
            "source_global_path": best["global_path"],
            "source_token_path": best["token_path"],
            "source_text": "",
            "cosine_to_train_centroid": float(similarities[best_idx]),
            "num_train_samples": len(group),
            "selection_method": "nearest_real_train_sample_to_normalized_emotion_centroid",
        }
        representatives[str(emotion_id)] = record
        rows.append(record)

    json_path = output_dir / "emotion_centroid_representatives.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(representatives, f, indent=2, ensure_ascii=False)
    with open(output_dir / "emotion_centroid_representatives.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    audit = {
        "meta_json": str(Path(args.meta_json).resolve()),
        "split_counts": dict(split_counts),
        "train_windows_used": sum(len(group) for group in groups.values()),
        "non_train_windows_used": 0,
        "missing_embedding_pairs": 0,
        "representative_source_splits": sorted({row["source_split"] for row in rows}),
    }
    with open(output_dir / "audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)

    print(f"Saved train-only representatives: {json_path}")
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    for row in rows:
        print(
            f'{row["emotion_name"]}: {row["source_train_id"]} '
            f'n={row["num_train_samples"]} cos={row["cosine_to_train_centroid"]:.6f}'
        )


if __name__ == "__main__":
    main()
