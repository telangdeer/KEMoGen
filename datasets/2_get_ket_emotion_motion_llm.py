# -*- coding: utf-8 -*-
"""
Generate KET descriptions from emotion + motion dynamics only.

This is a controlled replacement for 2_get_instructions_all.py:
- no semantic labels
- no transcript
- no action labels
- LLM is still used, but only to verbalize structured emotion/motion fields
- each item stores motion_dynamics, llm_prompt, and ket for reproducibility
"""

import argparse
import json
import os
import re
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import smplx
from tqdm import tqdm
from vllm import LLM, SamplingParams


EMOTION_NAME = {
    "00": "neutral",
    "01": "happiness",
    "02": "anger",
    "03": "sadness",
    "04": "contempt",
    "05": "surprise",
    "06": "fear",
    "07": "disgust",
}


SMPLX_GROUPS = {
    "root": slice(0, 3),
    "body": slice(3, 66),
    "jaw": slice(66, 69),
    "eyes": slice(69, 75),
    "left_hand": slice(75, 120),
    "right_hand": slice(120, 165),
}


REGION_ALIAS = {
    "root": "whole body",
    "body": "upper body",
    "jaw": "face",
    "eyes": "eyes",
    "left_hand": "left hand",
    "right_hand": "right hand",
}

SMPLX_TORSO_JOINTS = [0, 3, 6, 9, 12]
SMPLX_SHOULDER_JOINTS = [16, 17]
SMPLX_PERIPHERAL_JOINTS = [18, 19, 20, 21] + list(range(25, 55))
FORBIDDEN_KET_TERMS = (
    "intensity",
    "smoothness",
    "expansion",
    "dominant region",
    "dominant body region",
    "tempo",
    "motion dynamics",
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda_visible_devices", type=str, default="0")
    parser.add_argument("--model_path", type=str, default="./ckpt/Qwen2.5_7B")
    parser.add_argument("--beat2_root", type=str, default="./BEAT2/beat_english_v2.0.0")
    parser.add_argument("--input_json", type=str, default="./datasets/llm_raw_input/raw_for_llm.json")
    parser.add_argument("--output_json", type=str, default="./datasets/llm_raw_input/beat2_with_ket_emotion_motion_train.json")
    parser.add_argument("--prompt_jsonl", type=str, default=None)
    parser.add_argument("--skip_test_mode", action="store_true", help="Skip items whose mode/meta.mode is test.")
    parser.add_argument("--temperature", type=float, default=0.35)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--max_tokens", type=int, default=48)
    parser.add_argument("--seed", type=int, default=8013)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.8)
    trust_group = parser.add_mutually_exclusive_group()
    trust_group.add_argument("--trust_remote_code", dest="trust_remote_code", action="store_true")
    trust_group.add_argument("--no_trust_remote_code", dest="trust_remote_code", action="store_false")
    parser.set_defaults(trust_remote_code=True)
    parser.add_argument("--smplx_model_path", type=str, default="./evaltools/smplx_models")
    parser.add_argument("--smplx_device", type=str, default="cuda")
    parser.add_argument("--smplx_batch_size", type=int, default=512)
    parser.add_argument("--motion_cache_size", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None, help="Optional debug limit.")
    return parser.parse_args()


def normalize_emotion(raw_emotion):
    text = str(raw_emotion or "00_neutral").strip()
    match = re.match(r"^(\d{2})", text)
    if match:
        return EMOTION_NAME.get(match.group(1), text.split("_")[-1].lower())
    return text.lower().replace(" ", "_")


def item_mode(item):
    if "mode" in item:
        return item["mode"]
    meta = item.get("meta", {})
    if isinstance(meta, dict):
        return meta.get("mode")
    return None


def get_window_info(item):
    meta = item.get("meta", {})
    video_id = meta.get("video_id") or item.get("video_id")
    start = meta.get("start_idx", item.get("start_idx", 0))
    end = meta.get("end_idx", item.get("end_idx", start + 250))

    if video_id is None and "id" in item:
        parts = str(item["id"]).split("_")
        if len(parts) >= 4:
            video_id = "_".join(parts[:-1])
            start = int(parts[-1])
            end = start + 250

    if video_id is None:
        raise ValueError(f"Cannot infer video_id from item: {item.get('id', '<no id>')}")

    return str(video_id), int(start), int(end)


def compute_activity(block):
    if block.shape[0] < 2:
        return np.zeros(1, dtype=np.float32)
    # RMS makes activity values comparable across regions with different sizes.
    return np.sqrt(np.mean(np.square(np.diff(block, axis=0)), axis=-1))


class MotionFileCache:
    """Small LRU cache that avoids retaining the full motion dataset in memory."""

    def __init__(self, max_size=2):
        self.max_size = max(1, int(max_size))
        self.cache = OrderedDict()

    def load(self, path):
        path = Path(path)
        if path in self.cache:
            self.cache.move_to_end(path)
            return self.cache[path]

        with np.load(path, allow_pickle=True) as data:
            motion = {
                "poses": np.asarray(data["poses"], dtype=np.float32),
                "betas": np.asarray(data["betas"], dtype=np.float32),
            }
        self.cache[path] = motion
        self.cache.move_to_end(path)
        while len(self.cache) > self.max_size:
            self.cache.popitem(last=False)
        return motion


class MotionStatsExtractor:
    """Extract pose dynamics and spatial expansion from SMPL-X joints."""

    def __init__(self, model_path, device="cuda", batch_size=512):
        if not Path(model_path).exists():
            raise FileNotFoundError(f"SMPL-X model path does not exist: {model_path}")
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        self.device = torch.device(device)
        self.batch_size = max(1, int(batch_size))
        self.model = smplx.create(
            model_path=model_path,
            model_type="smplx",
            gender="NEUTRAL_2020",
            use_face_contour=False,
            num_betas=300,
            num_expression_coeffs=100,
            ext="npz",
            use_pca=False,
        ).to(self.device).eval()

    @staticmethod
    def _prepare_betas(betas, start, length):
        betas = np.asarray(betas, dtype=np.float32)
        if betas.ndim == 1:
            betas = np.repeat(betas[None, :], length, axis=0)
        elif betas.shape[0] >= start + length:
            betas = betas[start:start + length]
        else:
            betas = np.repeat(betas[:1], length, axis=0)

        if betas.shape[1] < 300:
            betas = np.pad(betas, ((0, 0), (0, 300 - betas.shape[1])))
        return betas[:, :300]

    def poses_to_joints(self, poses, betas):
        joints = []
        for start in range(0, len(poses), self.batch_size):
            pose_batch = torch.from_numpy(poses[start:start + self.batch_size]).to(self.device)
            beta_batch = torch.from_numpy(betas[start:start + self.batch_size]).to(self.device)
            size = len(pose_batch)
            zeros_3 = torch.zeros(size, 3, device=self.device)

            with torch.no_grad():
                output = self.model(
                    betas=beta_batch,
                    transl=zeros_3,
                    global_orient=zeros_3,
                    body_pose=pose_batch[:, 3:66],
                    jaw_pose=pose_batch[:, 66:69],
                    leye_pose=pose_batch[:, 69:72],
                    reye_pose=pose_batch[:, 72:75],
                    left_hand_pose=pose_batch[:, 75:120],
                    right_hand_pose=pose_batch[:, 120:165],
                    expression=torch.zeros(size, 100, device=self.device),
                    return_joints=True,
                )
            joints.append(output.joints[:, :55].detach().cpu().numpy())
        return np.concatenate(joints, axis=0).astype(np.float32)

    def extract(self, poses, betas, start):
        betas_slice = self._prepare_betas(betas, start, len(poses))
        joints = self.poses_to_joints(poses, betas_slice)
        return extract_raw_stats(poses, joints)


def collect_raw_motion_stats(items, beat2_root, extractor, cache_size):
    stats_by_index = [None] * len(items)
    motion_cache = MotionFileCache(cache_size)
    motion_root = Path(beat2_root) / "smplxflame_30"

    for idx, item in enumerate(tqdm(items, desc="Collect motion stats")):
        try:
            video_id, start, end = get_window_info(item)
            motion_data = motion_cache.load(motion_root / f"{video_id}.npz")
            poses = motion_data["poses"][start:end, :165]
            if len(poses) < 2:
                raise ValueError(f"Motion window has only {len(poses)} frame(s)")
            stats_by_index[idx] = extractor.extract(poses, motion_data["betas"], start)
        except Exception as error:
            item["_ket_error"] = f"motion_stats_failed: {type(error).__name__}: {error}"

    return stats_by_index


def percentile_thresholds(raw_stats):
    def values(key):
        arr = [
            stats[key]
            for stats in raw_stats
            if stats is not None and key in stats and np.isfinite(stats[key])
        ]
        return np.asarray(arr, dtype=np.float32)

    valid_stats = [stats for stats in raw_stats if stats is not None]
    frame_activity = [
        stats["_frame_activity"]
        for stats in valid_stats
        if len(stats["_frame_activity"])
    ]
    tempo_activity_threshold = (
        float(np.percentile(np.concatenate(frame_activity), 66))
        if frame_activity else 0.0
    )
    for stats in valid_stats:
        stats["tempo"] = float(np.mean(stats["_frame_activity"] > tempo_activity_threshold))

    thresholds = {"tempo_activity_threshold": tempo_activity_threshold}
    for key in ["activity_mean", "activity_peak", "acc_mean", "expansion", "tempo"]:
        arr = values(key)
        if len(arr) == 0:
            thresholds[key] = [0.0, 1.0]
        else:
            thresholds[key] = [float(np.percentile(arr, 33)), float(np.percentile(arr, 66))]
    return thresholds


def level(value, low, high, labels=("low", "moderate", "high")):
    if value < low:
        return labels[0]
    if value > high:
        return labels[2]
    return labels[1]


def compute_joint_expansion(joints):
    torso_center = joints[:, SMPLX_TORSO_JOINTS].mean(axis=1, keepdims=True)
    peripheral = joints[:, SMPLX_PERIPHERAL_JOINTS]
    distances = np.linalg.norm(peripheral - torso_center, axis=-1)
    left_shoulder, right_shoulder = SMPLX_SHOULDER_JOINTS
    shoulder_width = np.linalg.norm(
        joints[:, left_shoulder] - joints[:, right_shoulder],
        axis=-1,
    )
    normalized = distances.mean(axis=1) / np.maximum(shoulder_width, 1e-6)
    return float(normalized.mean())


def extract_raw_stats(poses_slice, joints):
    poses_slice = np.asarray(poses_slice, dtype=np.float32)
    if poses_slice.ndim != 2 or poses_slice.shape[0] < 2:
        raise ValueError("poses_slice must contain at least two frames")

    global_activity = np.linalg.norm(np.diff(poses_slice, axis=0), axis=1)
    if len(global_activity) > 1:
        global_acc = np.linalg.norm(np.diff(np.diff(poses_slice, axis=0), axis=0), axis=1)
    else:
        global_acc = np.zeros(1, dtype=np.float32)

    blocks = {name: poses_slice[:, slc] for name, slc in SMPLX_GROUPS.items()}
    region_means = {
        name: float(compute_activity(block).mean())
        for name, block in blocks.items()
    }

    return {
        "activity_mean": float(global_activity.mean()),
        "activity_peak": float(global_activity.max()),
        "acc_mean": float(global_acc.mean()),
        "expansion": compute_joint_expansion(joints),
        "tempo": 0.0,
        "region_means": region_means,
        "_frame_activity": global_activity,
    }


def describe_motion(raw_stats, thresholds):
    dominant = sorted(raw_stats["region_means"], key=raw_stats["region_means"].get, reverse=True)[:2]
    dominant_regions = [REGION_ALIAS.get(name, name.replace("_", " ")) for name in dominant]

    intensity = level(raw_stats["activity_mean"], *thresholds["activity_mean"])
    peak = level(raw_stats["activity_peak"], *thresholds["activity_peak"], labels=("soft", "clear", "strong"))
    expansion = level(raw_stats["expansion"], *thresholds["expansion"], labels=("compact", "moderate", "expanded"))

    acc_level = level(raw_stats["acc_mean"], *thresholds["acc_mean"], labels=("smooth", "mixed", "abrupt"))
    tempo = level(raw_stats["tempo"], *thresholds["tempo"], labels=("slow", "steady", "quick"))

    if acc_level == "smooth":
        smoothness = "smooth and continuous"
    elif acc_level == "abrupt":
        smoothness = "sharp and uneven"
    else:
        smoothness = "mixed with some sharp changes"

    return {
        "intensity": intensity,
        "peak_emphasis": peak,
        "smoothness": smoothness,
        "expansion": expansion,
        "dominant_regions": dominant_regions,
        "tempo": tempo,
        "raw": {
            "activity_mean": raw_stats["activity_mean"],
            "activity_peak": raw_stats["activity_peak"],
            "acc_mean": raw_stats["acc_mean"],
            "expansion": raw_stats["expansion"],
            "tempo": raw_stats["tempo"],
            "region_means": raw_stats["region_means"],
        },
    }


def build_llm_prompt(emotion, dynamics):
    regions = ", ".join(dynamics["dominant_regions"])
    return (
        "<|im_start|>system\n"
        "You are a motion description writer. Convert structured emotion and motion dynamics "
        "into one natural English sentence for motion generation conditioning.<|im_end|>\n"
        "<|im_start|>user\n"
        "Write one concise sentence describing visible body movement and emotional style.\n"
        "Rules:\n"
        "- Do not mention technical terms such as intensity, smoothness, expansion, dominant region, tempo, or labels.\n"
        "- Do not mention speech, transcript, action labels, objects, locations, or scene context.\n"
        "- Do not invent props or interactions.\n"
        "- Express the emotion through posture, movement quality, and body-part emphasis.\n\n"
        f"Emotion: {emotion}\n"
        "Motion dynamics:\n"
        f"- intensity: {dynamics['intensity']}\n"
        f"- peak emphasis: {dynamics['peak_emphasis']}\n"
        f"- smoothness: {dynamics['smoothness']}\n"
        f"- expansion: {dynamics['expansion']}\n"
        f"- dominant body regions: {regions}\n"
        f"- tempo: {dynamics['tempo']}\n\n"
        "Sentence:<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def clean_ket(text):
    text = text.strip().replace('"', "")
    text = text.split("\n")[0].strip()
    text = re.sub(r"^(Sentence:\s*)", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"\s+", " ", text)
    return text


def validate_ket(text):
    if not text:
        return "empty_generation"
    lowered = text.lower()
    found = [term for term in FORBIDDEN_KET_TERMS if term in lowered]
    if found:
        return f"contains_technical_terms: {', '.join(found)}"
    return None


def make_sampling_params(args):
    kwargs = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
    }
    try:
        return SamplingParams(**kwargs, seed=args.seed)
    except TypeError:
        return SamplingParams(**kwargs)


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices
    os.environ.setdefault("OMP_NUM_THREADS", "8")

    with open(args.input_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    input_count = len(data)

    if args.skip_test_mode:
        data = [item for item in data if item_mode(item) != "test"]

    if args.limit is not None:
        data = data[: args.limit]
    if not data:
        raise RuntimeError("No input items remain after filtering.")

    extractor = MotionStatsExtractor(
        args.smplx_model_path,
        device=args.smplx_device,
        batch_size=args.smplx_batch_size,
    )
    raw_stats = collect_raw_motion_stats(
        data,
        args.beat2_root,
        extractor,
        args.motion_cache_size,
    )
    motion_stats_count = sum(stats is not None for stats in raw_stats)
    thresholds = percentile_thresholds(raw_stats)

    prompts = []
    valid_indices = []

    for idx, item in enumerate(tqdm(data, desc="Build KET prompts")):
        if "_ket_error" in item or raw_stats[idx] is None:
            continue
        try:
            emotion = normalize_emotion(item.get("emotion", "00_neutral"))
            dynamics = describe_motion(raw_stats[idx], thresholds)
            llm_prompt = build_llm_prompt(emotion, dynamics)

            item["emotion_name"] = emotion
            item["motion_dynamics"] = dynamics
            item["llm_prompt"] = llm_prompt

            prompts.append(llm_prompt)
            valid_indices.append(idx)
        except Exception as error:
            item["_ket_error"] = f"prompt_build_failed: {type(error).__name__}: {error}"

    outputs = []
    if prompts:
        llm = LLM(
            model=args.model_path,
            gpu_memory_utilization=args.gpu_memory_utilization,
            trust_remote_code=args.trust_remote_code,
        )
        outputs = llm.generate(prompts, make_sampling_params(args))

    for item_idx, output in zip(valid_indices, outputs):
        ket = clean_ket(output.outputs[0].text)
        validation_error = validate_ket(ket)
        if validation_error:
            data[item_idx]["_ket_warning"] = f"generation_validation_warning: {validation_error}"
        data[item_idx]["ket"] = ket
        data[item_idx]["instruction"] = ket

    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    prompt_jsonl = args.prompt_jsonl
    if prompt_jsonl is None:
        prompt_jsonl = str(output_path.with_suffix(".prompts.jsonl"))
    with open(prompt_jsonl, "w", encoding="utf-8") as f:
        for item in data:
            if "llm_prompt" in item:
                f.write(json.dumps({
                    "id": item.get("id"),
                    "emotion": item.get("emotion"),
                    "emotion_name": item.get("emotion_name"),
                    "motion_dynamics": item.get("motion_dynamics"),
                    "llm_prompt": item.get("llm_prompt"),
                    "ket": item.get("ket"),
                }, ensure_ascii=False) + "\n")

    run_config_path = output_path.with_suffix(".run_config.json")
    with open(run_config_path, "w", encoding="utf-8") as f:
        json.dump({
            "model_path": args.model_path,
            "input_json": args.input_json,
            "output_json": args.output_json,
            "beat2_root": args.beat2_root,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
            "seed": args.seed,
            "skip_test_mode": args.skip_test_mode,
            "thresholds": thresholds,
            "expansion_method": "smplx_joint_distance_normalized_by_shoulder_width",
            "tempo_method": "ratio_above_global_frame_activity_p66",
            "region_activity_method": "rms",
            "smplx_model_path": args.smplx_model_path,
            "smplx_device": str(extractor.device),
            "smplx_batch_size": args.smplx_batch_size,
            "uses_semantics": False,
            "uses_transcript": False,
            "counts": {
                "input_items": input_count,
                "items_after_filtering": len(data),
                "motion_stats_succeeded": motion_stats_count,
                "prompts_built": len(prompts),
                "llm_outputs": len(outputs),
                "valid_ket": sum(bool(item.get("ket")) for item in data),
            },
        }, f, indent=2, ensure_ascii=False)

    print(f"Saved KET json: {output_path}")
    print(f"Saved prompt jsonl: {prompt_jsonl}")
    print(f"Saved run config: {run_config_path}")
    print(f"Input items: {input_count}")
    print(f"Items after --skip_test_mode/--limit: {len(data)}")
    print(f"Motion stats succeeded: {motion_stats_count}/{len(data)}")
    print(f"Prompts built: {len(prompts)}/{len(data)}")
    print(f"LLM outputs: {len(outputs)}/{len(prompts)}")
    print(f"Generated KET: {sum(bool(item.get('ket')) for item in data)}/{len(data)}")
    print(f"Items with errors: {sum('_ket_error' in item for item in data)}")
    print(f"Items with warnings: {sum('_ket_warning' in item for item in data)}")


if __name__ == "__main__":
    main()
