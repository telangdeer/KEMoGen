# -*- coding: utf-8 -*-
"""Panto-style KET representative selection used by KEMoGen tests."""

import csv
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch


EMOTION_NAME = {
    0: "neutral",
    1: "happiness",
    2: "anger",
    3: "sadness",
    4: "contempt",
    5: "surprise",
    6: "fear",
    7: "disgust",
}
EMOTION_ID = {name: idx for idx, name in EMOTION_NAME.items()}
EMOTION_ORDER = [EMOTION_NAME[idx] for idx in range(8)]


def canonical_split(value):
    text = str(value or "").strip().lower()
    if text in {"train", "training"}:
        return "train"
    if text in {"val", "valid", "validation", "dev"}:
        return "val"
    if text in {"test", "testing"}:
        return "test"
    return text


def normalize_emotion(raw):
    text = str(raw or "00_neutral").strip().lower()
    if "_" in text:
        maybe_id = text.split("_", 1)[0]
        if maybe_id.isdigit():
            return EMOTION_NAME.get(int(maybe_id), text.split("_")[-1])
    return text.replace("netural", "neutral")


def emotion_id_from_raw(raw):
    text = str(raw or "00_neutral").strip()
    maybe_id = text.split("_", 1)[0]
    if maybe_id.isdigit():
        return int(maybe_id)
    name = normalize_emotion(text)
    if name not in EMOTION_ID:
        raise ValueError(f"Unknown emotion label: {raw}")
    return EMOTION_ID[name]


def speaker_matches(video_id, speaker):
    return not speaker or str(video_id).split("_", 1)[0] == str(speaker)


def video_id_from_clip_id(clip_id):
    parts = str(clip_id).split("_")
    return "_".join(parts[:-1]) if parts and parts[-1].isdigit() else str(clip_id)


def l2_normalize(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norm, 1e-8)


def read_split_csv(path, speaker="2", exclude_type="additional"):
    split_by_video = {}
    if not path or not os.path.exists(path):
        return split_by_video
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames or []
        id_col = "id" if "id" in columns else ("video_id" if "video_id" in columns else columns[0])
        type_col = "type" if "type" in columns else None
        split_col = None
        for candidate in ["split", "mode", "train_test", "set"]:
            if candidate in columns:
                split_col = candidate
                break
        for row in reader:
            video_id = row.get(id_col)
            if not video_id or not speaker_matches(video_id, speaker):
                continue
            if type_col and exclude_type and row.get(type_col) == exclude_type:
                continue
            split = canonical_split(row.get(split_col)) if split_col else canonical_split(row.get(type_col))
            split_by_video[str(video_id)] = split
    return split_by_video


def read_metadata_csv(path):
    meta = {}
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            clip_id = row.get("id") or row.get("clip_id")
            if not clip_id:
                continue
            meta[clip_id] = {
                "emotion": row.get("emotion"),
                "emotion_name": normalize_emotion(row.get("emotion_name") or row.get("emotion")),
                "text": row.get("text", ""),
            }
    return meta


def load_train_items(global_dir, token_dir, metadata, split_by_video, train_split, speaker):
    items = []
    global_dir = Path(global_dir)
    token_dir = Path(token_dir)
    for global_path in sorted(global_dir.glob("*.npy")):
        clip_id = global_path.stem
        video_id = video_id_from_clip_id(clip_id)
        if not speaker_matches(video_id, speaker):
            continue
        if split_by_video and split_by_video.get(video_id) != canonical_split(train_split):
            continue
        token_path = token_dir / f"{clip_id}.npy"
        if not token_path.exists():
            continue
        meta = metadata.get(clip_id)
        if not meta:
            continue
        emotion_name = normalize_emotion(meta.get("emotion_name") or meta.get("emotion"))
        if emotion_name not in EMOTION_ID:
            continue
        items.append({
            "id": clip_id,
            "video_id": video_id,
            "emotion_id": EMOTION_ID[emotion_name],
            "emotion_name": emotion_name,
            "text": meta.get("text", ""),
            "global_path": str(global_path),
            "token_path": str(token_path),
            "global_vec": np.load(global_path).astype(np.float32).reshape(-1),
        })
    return items


def compute_panto_centroid_representatives(items):
    reps = {}
    for emotion_name in EMOTION_ORDER:
        group = [item for item in items if item["emotion_name"] == emotion_name]
        if not group:
            continue
        x = np.stack([item["global_vec"] for item in group]).astype(np.float32)
        x_norm = l2_normalize(x)
        centroid = l2_normalize(x_norm.mean(axis=0, keepdims=True))[0]
        sims = x_norm @ centroid
        best_idx = int(np.argmax(sims))
        best = group[best_idx]
        reps[best["emotion_id"]] = {
            "emotion_id": best["emotion_id"],
            "emotion_name": best["emotion_name"],
            "source_train_id": best["id"],
            "source_global_path": best["global_path"],
            "source_token_path": best["token_path"],
            "source_text": best["text"],
            "selection_method": "panto_nearest_real_sample_to_emotion_centroid",
            "cosine_to_centroid": float(sims[best_idx]),
            "distance_to_centroid": float(1.0 - sims[best_idx]),
            "num_train_samples_in_emotion": len(group),
        }
    missing = sorted(set(range(8)) - set(reps))
    if missing:
        raise RuntimeError(f"Missing centroid representatives for emotion ids: {missing}")
    return reps


@lru_cache(maxsize=16)
def get_panto_centroid_representatives(
    train_global_dir="./datasets/clip_embeddings_global_ket",
    train_token_dir="./datasets/clip_embeddings_token_ket",
    metadata="./datasets/clip_ket_visualization/clip_ket_metadata.csv",
    split_csv="./BEAT2/beat_english_v2.0.0/train_test_split.csv",
    speaker="2",
    train_split="train",
    exclude_split_type="additional",
):
    split_by_video = read_split_csv(split_csv, speaker=speaker, exclude_type=exclude_split_type)
    metadata_rows = read_metadata_csv(metadata)
    train_items = load_train_items(
        train_global_dir,
        train_token_dir,
        metadata_rows,
        split_by_video,
        train_split,
        speaker,
    )
    if not train_items:
        raise RuntimeError("No train KET items found. Check metadata, split csv, speaker, and embedding dirs.")
    return compute_panto_centroid_representatives(train_items)


def write_panto_representatives(out_dir, reps):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "panto_centroid_representatives.json", "w", encoding="utf-8") as f:
        json.dump({EMOTION_NAME[k]: v for k, v in sorted(reps.items())}, f, indent=2, ensure_ascii=False)
    fields = [
        "emotion_id", "emotion_name", "selection_method", "source_train_id",
        "cosine_to_centroid", "distance_to_centroid", "num_train_samples_in_emotion",
        "source_text", "source_global_path", "source_token_path",
    ]
    with open(out_dir / "panto_centroid_representatives.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for emotion_id in sorted(reps):
            writer.writerow({key: reps[emotion_id].get(key, "") for key in fields})


def print_panto_representatives(reps):
    for emotion_id in sorted(reps):
        rep = reps[emotion_id]
        print(
            f"{rep['emotion_name']}: {rep['source_train_id']} "
            f"cos={rep['cosine_to_centroid']:.6f} n={rep['num_train_samples_in_emotion']}"
        )


def load_panto_condition(rep, device):
    text_global = torch.from_numpy(np.load(rep["source_global_path"])).float().to(device)
    text_token = torch.from_numpy(np.load(rep["source_token_path"])).float().to(device)
    if text_global.dim() == 1:
        text_global = text_global.unsqueeze(0)
    if text_token.dim() == 2:
        text_token = text_token.unsqueeze(0)
    return text_global, text_token
