#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Evaluate a folder of generated BEAT2-format npz files against the speaker-2
test set.

The prediction folder can contain files such as:
  2_scott_0_1_1_output.npz
  2_scott_0_65_65.npz

The script matches predictions to ground-truth entries by video id
(`2_scott_0_x_x`). Motion metrics are computed for every matched file.
Face metrics are skipped per-file when either prediction or GT lacks
`expressions`. EmoAcc is computed by default with the standard speaker-2
emotion mapping inferred from file names.

Default example:
  python scripts/evaluate_npz_folder.py --pred_dir outputs/my_test_npz

Full example:
  python scripts/evaluate_npz_folder.py \
    --pred_dir outputs/my_test_npz \
    --beat2_root ./BEAT2/beat_english_v2.0.0 \
    --output_dir outputs/my_test_npz_eval

Disable EmoAcc only when the emotion classifier checkpoint is unavailable:
  python scripts/evaluate_npz_folder.py \
    --pred_dir outputs/my_test_npz \
    --no_emotion_acc
"""

import argparse
import csv
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaltools.mertic import BC, FGD, L1div, LVDFace, MSEFace
from utils.motion_io import beat_format_load
from utils.motion_rep_transfer import get_motion_rep_numpy
import utils.rotation_conversions as rc


VIDEO_ID_RE = re.compile(r"\d+_scott_\d+_\d+_\d+")
EMOTION_TO_ID = {
    "00_netural": 0,
    "00_neutral": 0,
    "neutral": 0,
    "01_happiness": 1,
    "happiness": 1,
    "02_anger": 2,
    "anger": 2,
    "03_sadness": 3,
    "sadness": 3,
    "04_contempt": 4,
    "contempt": 4,
    "05_surprise": 5,
    "surprise": 5,
    "06_fear": 6,
    "fear": 6,
    "07_disgust": 7,
    "disgust": 7,
}
VIDEO_NUM_TO_EMOTION_ID = {
    1: 0,
    2: 0,
    3: 0,
    4: 0,
    5: 0,
    6: 0,
    7: 0,
    8: 0,
    65: 1,
    73: 2,
    81: 3,
    87: 4,
    95: 5,
    103: 6,
    111: 7,
}
DEFAULT_EMOTION_CKPT = "./ckpt/motion_classfier_model.pth"
SCRIPT_VERSION = "evaluate_npz_folder_strict_emotion_acc_v2"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_dir", required=True, help="Folder containing generated .npz files.")
    parser.add_argument(
        "--gt_dir",
        default="./BEAT2/beat_english_v2.0.0/smplxflame_30",
        help=(
            "Folder containing GT .npz files. Defaults to <beat2_root>/smplxflame_30. "
            "If your 15 GT files are in one folder, pass that folder here."
        ),
    )
    parser.add_argument(
        "--meta_json",
        default=None,
        help=(
            "Optional BEAT2 metadata json. Not required for the simple 15-file evaluation; "
            "used only to provide emotion labels for EmoAcc or to override GT/audio paths."
        ),
    )
    parser.add_argument(
        "--beat2_root",
        default="BEAT2/beat_english_v2.0.0",
        help="Optional BEAT2 root used to rewrite GT/audio paths if meta paths are not valid.",
    )
    parser.add_argument("--output_dir", default=None, help="Where to write result files. Defaults to pred_dir/eval.")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--no_face", action="store_true", help="Skip MSEFace and LVDFace even when expressions exist.")
    parser.add_argument("--no_bc", action="store_true", help="Skip beat consistency.")
    parser.add_argument("--no_fgd", action="store_true", help="Skip FGD.")
    parser.add_argument("--no_div", action="store_true", help="Skip diversity.")
    parser.add_argument("--no_emotion_acc", action="store_true", help="Skip window-level EmoAcc.")
    parser.add_argument(
        "--emotion_classifier_ckpt",
        default=DEFAULT_EMOTION_CKPT,
        help=(
            "MotionEmotionClassifier checkpoint for window-level EmoAcc. "
            "Defaults to the standard server path."
        ),
    )
    parser.add_argument("--window_size", type=int, default=250)
    return parser.parse_args()


def extract_video_id(path_or_name):
    match = VIDEO_ID_RE.search(Path(path_or_name).stem)
    return match.group(0) if match else Path(path_or_name).stem.replace("_output", "")


def rewrite_paths(item, beat2_root):
    """Return a copy whose GT/audio paths exist on this machine when possible."""
    item = dict(item)
    root = Path(beat2_root)
    video_id = item["video_id"]

    motion_path = Path(item["motion_path"])
    audio_path = Path(item["audio_path"])

    if not motion_path.exists():
        candidate = root / "smplxflame_30" / f"{video_id}.npz"
        if candidate.exists():
            item["motion_path"] = str(candidate)
    if not audio_path.exists():
        candidate = root / "wave16k" / f"{video_id}.wav"
        if candidate.exists():
            item["audio_path"] = str(candidate)

    return item


def load_meta(meta_json, beat2_root):
    if meta_json is None:
        return {}
    with open(meta_json, "r", encoding="utf-8") as f:
        rows = json.load(f)
    unique = {}
    for row in rows:
        vid = row["video_id"]
        if vid not in unique:
            unique[vid] = rewrite_paths(row, beat2_root)
    return unique


def find_predictions(pred_dir):
    pred_dir = Path(pred_dir)
    mapping = {}
    for path in sorted(pred_dir.glob("*.npz")):
        vid = extract_video_id(path.name)
        if vid in mapping:
            print(f"[WARN] duplicate prediction for {vid}; keeping first: {mapping[vid]}")
            continue
        mapping[vid] = str(path)
    return mapping


def build_items_from_pred(pred_by_id, gt_dir, beat2_root):
    root = Path(beat2_root)
    gt_root = Path(gt_dir) if gt_dir else root / "smplxflame_30"
    wav_root = root / "wave16k"
    items = {}
    for vid in sorted(pred_by_id):
        gt_path = gt_root / f"{vid}.npz"
        audio_path = wav_root / f"{vid}.wav"
        items[vid] = {
            "video_id": vid,
            "motion_path": str(gt_path),
            "audio_path": str(audio_path),
        }
    return items


def npz_load_dict(path):
    data = np.load(path, allow_pickle=True)
    return {k: data[k] for k in data.files}


def load_motion(path, joint_mask=None):
    try:
        return beat_format_load(path, joint_mask)
    except Exception:
        return npz_load_dict(path)


def get_poses(data, path):
    if "poses" not in data:
        raise KeyError(f"{path} has no 'poses' field")
    poses = np.asarray(data["poses"], dtype=np.float32)
    if poses.ndim != 2 or poses.shape[1] < 165:
        raise ValueError(f"{path} poses should be [T, >=165], got {poses.shape}")
    return poses[:, :165]


def get_expressions(data):
    if "expressions" not in data:
        return None
    expr = np.asarray(data["expressions"], dtype=np.float32)
    if expr.ndim != 2 or expr.shape[0] == 0:
        return None
    return expr


def get_betas(gt_data, pred_data):
    if "betas" in gt_data:
        return np.asarray(gt_data["betas"], dtype=np.float32)
    if "betas" in pred_data:
        return np.asarray(pred_data["betas"], dtype=np.float32)
    return np.zeros((300,), dtype=np.float32)


def safe_avg(evaluator):
    try:
        return float(evaluator.avg())
    except Exception:
        return float("nan")


def safe_compute(evaluator):
    try:
        value = evaluator.compute()
        if hasattr(value, "item"):
            value = value.item()
        return float(value)
    except Exception:
        return float("nan")


def load_emotion_model(ckpt_path, device):
    if not ckpt_path:
        raise ValueError("EmoAcc is enabled, but --emotion_classifier_ckpt is empty.")
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Emotion classifier checkpoint not found: {ckpt_path}. "
            "Pass --emotion_classifier_ckpt /path/to/motion_classfier_model.pth, "
            "or pass --no_emotion_acc to disable EmoAcc."
        )
    try:
        from models import MotionEmotionClassifier
    except Exception:
        from models import MotionEmotionClassifier

    model = MotionEmotionClassifier.MotionEmotionClassifier(input_dim=165, num_classes=8).to(device)
    ckpt = torch.load(str(ckpt_path), map_location=device)
    state = ckpt.get("model_state_dict", ckpt)
    if list(state.keys())[0].startswith("module."):
        state = {k.replace("module.", ""): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def emotion_label_from_meta(item):
    raw = item.get("emotion") or item.get("emotion_name")
    if raw is not None:
        label = EMOTION_TO_ID.get(str(raw).lower())
        if label is not None:
            return label

    video_id = item.get("video_id", "")
    try:
        video_num = int(str(video_id).split("_")[-1])
    except ValueError:
        return None
    return VIDEO_NUM_TO_EMOTION_ID.get(video_num)


def compute_emotion_acc(pred_items, meta_by_id, emotion_model, device, window_size):
    if emotion_model is None:
        return float("nan"), 0, 0
    correct = 0
    total = 0
    print(f"[INFO] EmoAcc enabled: {len(pred_items)} files, window_size={window_size}")
    with torch.no_grad():
        for vid, pred_path in tqdm(pred_items, desc="EmoAcc"):
            label = emotion_label_from_meta(meta_by_id[vid])
            if label is None:
                print(f"[WARN] EmoAcc skipped for {vid}: cannot infer emotion label.")
                continue
            pred = npz_load_dict(pred_path)
            poses = get_poses(pred, pred_path)
            num_windows = max(1, int(math.ceil(len(poses) / window_size)))
            print(f"[INFO] EmoAcc {vid}: label={label}, frames={len(poses)}, windows={num_windows}")
            for idx in range(num_windows):
                start = idx * window_size
                end = min(start + window_size, len(poses))
                window = np.zeros((window_size, poses.shape[1]), dtype=np.float32)
                window[: end - start] = poses[start:end]
                logits = emotion_model(torch.from_numpy(window).float().unsqueeze(0).to(device))
                pred_label = int(torch.argmax(logits, dim=1).item())
                correct += int(pred_label == label)
                total += 1
    if total == 0:
        raise RuntimeError(
            "EmoAcc was enabled, but no windows were evaluated. "
            "Check that prediction file names contain ids like 2_scott_0_65_65.npz "
            "or provide metadata with an emotion field."
        )
    return correct / total, correct, total


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] script_version: {SCRIPT_VERSION}")
    print(f"[INFO] script_path: {Path(__file__).resolve()}")
    print(f"[INFO] emotion_classifier_ckpt: {args.emotion_classifier_ckpt}")
    print(f"[INFO] no_emotion_acc: {args.no_emotion_acc}")

    pred_dir = Path(args.pred_dir)
    out_dir = Path(args.output_dir) if args.output_dir else pred_dir / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_by_id = find_predictions(pred_dir)
    auto_meta = build_items_from_pred(pred_by_id, args.gt_dir, args.beat2_root)
    json_meta = load_meta(args.meta_json, args.beat2_root)
    meta_by_id = {**auto_meta, **json_meta}
    matched = [(vid, pred_by_id[vid]) for vid in sorted(pred_by_id) if vid in meta_by_id]
    missing_meta = [vid for vid in sorted(pred_by_id) if vid not in meta_by_id]

    print(f"Predictions found: {len(pred_by_id)}")
    print(f"Matched with meta: {len(matched)}")
    if missing_meta:
        print(f"[WARN] predictions without metadata: {missing_meta}")
    missing_gt = [vid for vid, _ in matched if not Path(meta_by_id[vid]["motion_path"]).exists()]
    if missing_gt:
        print("[WARN] matched predictions with missing GT npz:")
        for vid in missing_gt:
            print(f"  {vid}: {meta_by_id[vid]['motion_path']}")

    fgd = None if args.no_fgd else FGD(download_path="./emage_evaltools/")
    bc = None if args.no_bc else BC(download_path="./emage_evaltools/", sigma=0.3, order=7)
    div = None if args.no_div else L1div()
    lvd = None if args.no_face else LVDFace()
    mse = None if args.no_face else MSEFace()

    for evaluator in [fgd, bc, div, lvd, mse]:
        if evaluator is not None and hasattr(evaluator, "reset"):
            evaluator.reset()

    per_file_rows = []
    face_used = 0
    face_skipped = 0

    for vid, pred_path in tqdm(matched, desc="Metrics"):
        gt_item = meta_by_id[vid]
        gt_path = gt_item["motion_path"]
        audio_path = gt_item["audio_path"]

        row = {
            "video_id": vid,
            "pred_path": pred_path,
            "gt_path": gt_path,
            "audio_path": audio_path,
            "status": "ok",
            "frames_used": 0,
            "face_used": 0,
            "message": "",
        }

        try:
            gt = load_motion(gt_path, [True] * 55)
            pred = load_motion(pred_path, [True] * 55)
            motion_gt = get_poses(gt, gt_path)
            motion_pred = get_poses(pred, pred_path)
            t = min(len(motion_gt), len(motion_pred))
            if t <= 0:
                raise ValueError("empty motion sequence")
            motion_gt = motion_gt[:t]
            motion_pred = motion_pred[:t]
            betas = get_betas(gt, pred)
            row["frames_used"] = t

            if bc is not None or div is not None:
                motion_position_pred = get_motion_rep_numpy(
                    motion_pred,
                    device=device,
                    betas=betas,
                )["position"].reshape(t, -1)

                if div is not None:
                    div.compute(motion_position_pred)

                if bc is not None:
                    if t > 120 and Path(audio_path).exists():
                        audio_beat = bc.load_audio(
                            audio_path,
                            t_start=2 * 16000,
                            t_end=int((t - 60) / 30 * 16000),
                        )
                        motion_beat = bc.load_motion(
                            motion_position_pred,
                            t_start=60,
                            t_end=t - 60,
                            pose_fps=30,
                            without_file=True,
                        )
                        bc.compute(audio_beat, motion_beat, length=t - 120, pose_fps=30)
                    else:
                        row["message"] += "BC skipped: sequence <=120 frames or missing audio. "

            if fgd is not None:
                motion_gt_t = torch.from_numpy(motion_gt).float().to(device).unsqueeze(0)
                motion_pred_t = torch.from_numpy(motion_pred).float().to(device).unsqueeze(0)
                gt_6d = rc.axis_angle_to_rotation_6d(motion_gt_t.reshape(1, t, 55, 3)).reshape(1, t, 55 * 6)
                pred_6d = rc.axis_angle_to_rotation_6d(motion_pred_t.reshape(1, t, 55, 3)).reshape(1, t, 55 * 6)
                fgd.update(pred_6d, gt_6d)

            if lvd is not None and mse is not None:
                expr_gt = get_expressions(gt)
                expr_pred = get_expressions(pred)
                if expr_gt is None or expr_pred is None:
                    face_skipped += 1
                    row["message"] += "Face skipped: missing expressions. "
                else:
                    t_face = min(t, len(expr_gt), len(expr_pred))
                    if t_face <= 0:
                        face_skipped += 1
                        row["message"] += "Face skipped: empty expressions. "
                    else:
                        face_pred = get_motion_rep_numpy(
                            motion_pred[:t_face],
                            device=device,
                            expressions=expr_pred[:t_face],
                            expression_only=True,
                            betas=betas,
                        )["vertices"]
                        face_gt = get_motion_rep_numpy(
                            motion_gt[:t_face],
                            device=device,
                            expressions=expr_gt[:t_face],
                            expression_only=True,
                            betas=betas,
                        )["vertices"]
                        lvd.compute(face_pred, face_gt)
                        mse.compute(face_pred, face_gt)
                        face_used += 1
                        row["face_used"] = 1

        except Exception as exc:
            row["status"] = "failed"
            row["message"] += repr(exc)

        per_file_rows.append(row)

    if args.no_emotion_acc:
        emotion_acc, emo_correct, emo_total = float("nan"), 0, 0
        emotion_status = "disabled"
    else:
        emotion_model = load_emotion_model(args.emotion_classifier_ckpt, device)
        emotion_acc, emo_correct, emo_total = compute_emotion_acc(
            matched,
            meta_by_id,
            emotion_model,
            device,
            args.window_size,
        )
        emotion_status = "enabled"

    metrics = {
        "num_predictions": len(pred_by_id),
        "num_matched": len(matched),
        "num_failed": sum(1 for r in per_file_rows if r["status"] != "ok"),
        "face_used_files": face_used,
        "face_skipped_files": face_skipped,
        "fgd": safe_compute(fgd) if fgd is not None else float("nan"),
        "bc": safe_avg(bc) if bc is not None else float("nan"),
        "div": safe_avg(div) if div is not None else float("nan"),
        "lvd": safe_avg(lvd) if lvd is not None and face_used else float("nan"),
        "mse": safe_avg(mse) if mse is not None and face_used else float("nan"),
        "emotion_acc": emotion_acc,
        "emotion_correct_windows": emo_correct,
        "emotion_total_windows": emo_total,
        "emotion_acc_status": emotion_status,
        "emotion_classifier_ckpt": args.emotion_classifier_ckpt,
    }

    csv_path = out_dir / "per_file_eval.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_file_rows[0].keys()) if per_file_rows else [])
        if per_file_rows:
            writer.writeheader()
            writer.writerows(per_file_rows)

    json_path = out_dir / "metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    txt_path = out_dir / "result.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("====== Folder NPZ Evaluation ======\n")
        f.write(f"pred_dir: {pred_dir}\n")
        f.write(f"meta_json: {args.meta_json}\n")
        f.write(f"beat2_root: {args.beat2_root}\n")
        f.write(f"gt_dir: {args.gt_dir}\n")
        f.write(f"emotion_classifier_ckpt: {args.emotion_classifier_ckpt}\n")
        f.write(f"window_size: {args.window_size}\n\n")
        for key, value in metrics.items():
            f.write(f"{key}: {value}\n")

    print("\n====== Folder NPZ Evaluation ======")
    for key, value in metrics.items():
        print(f"{key}: {value}")
    print(f"\nSaved: {txt_path}")
    print(f"Saved: {json_path}")
    print(f"Saved: {csv_path}")


if __name__ == "__main__":
    main()
