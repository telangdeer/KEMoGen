#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Evaluate generated BEAT2 npz files with KEMoGen semantic metrics.

This keeps the folder-level workflow from test_ket_inference_pipeline:
  - match prediction npz files to GT/audio by video id
  - write result.txt, metrics.json, and per_file_eval.csv

Metric implementation follows the KEMoGen-local semantic metric implementation:
  - BC: BeatAlignment on first 55 SMPL-X joints xyz
  - div: L1Diversity on first 55 SMPL-X joints xyz
  - mse: KEMoGen semantic face l2 loss, mean squared error on expression-only vertices
  - lvd: KEMoGen semantic face lvel loss, L1 mean of the original velocity expression

FGD and EmoAcc follow test_ket_inference_pipeline/evaluate_npz_folder.py.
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


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from utils.motion_io import beat_format_load
except Exception:
    beat_format_load = None


SCRIPT_VERSION = "kemogen_semantic_metric_v1_bc_div_lvd_mse"
VIDEO_ID_RE = re.compile(r"\d+_scott_\d+_\d+_\d+")

DEFAULT_GT_DIR = "./BEAT2/beat_english_v2.0.0/smplxflame_30"
DEFAULT_BEAT2_ROOT = "./BEAT2/beat_english_v2.0.0"
DEFAULT_EMOTION_CKPT = "./ckpt/motion_classfier_model.pth"

SMPLX_MODEL_CANDIDATES = [
    "./evaltools/smplx_models/smplx/SMPLX_NEUTRAL_2020.npz",
    "./evaltools/smplx_models/smplx/SMPLX_NEUTRAL_2020.npz",
    "./BEAT2/beat_english_v2.0.0/smplx_models/smplx/SMPLX_NEUTRAL_2020.npz",
    "dataset/hub/smplx_models/smplx/SMPLX_NEUTRAL_2020.npz",
    "BEAT2/beat_english_v2.0.0/smplx_models/smplx/SMPLX_NEUTRAL_2020.npz",
]
MEAN_VEL_CANDIDATES = [
    "./BEAT2/beat_english_v2.0.0/weights/mean_vel_smplxflame_30.npy",
    "./BEAT2/beat_english_v2.0.0/weights/mean_vel_smplxflame_30.npy",
    "BEAT2/beat_english_v2.0.0/weights/mean_vel_smplxflame_30.npy",
    "dataset/BEAT2/beat_english_v2.0.0/weights/mean_vel_smplxflame_30.npy",
]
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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_dir", required=True, help="Folder containing generated .npz files.")
    parser.add_argument("--gt_dir", default=DEFAULT_GT_DIR, help="Folder containing GT .npz files.")
    parser.add_argument("--beat2_root", default=DEFAULT_BEAT2_ROOT, help="BEAT2 root containing wave16k.")
    parser.add_argument("--output_dir", default=None, help="Defaults to pred_dir/sem_metric_eval.")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--pose_fps", type=int, default=30)
    parser.add_argument("--audio_sr", type=int, default=16000)
    parser.add_argument("--align_mask", type=int, default=60)
    parser.add_argument("--bc_sigma", type=float, default=0.3)
    parser.add_argument("--bc_order", type=int, default=7)
    parser.add_argument("--smplx_model_path", default=None)
    parser.add_argument("--mean_vel_path", default=None)
    parser.add_argument("--emotion_classifier_ckpt", default=DEFAULT_EMOTION_CKPT)
    parser.add_argument("--window_size", type=int, default=250)
    parser.add_argument("--smplx_batch_size", type=int, default=512)
    parser.add_argument("--no_fgd", action="store_true")
    parser.add_argument("--no_emotion_acc", action="store_true")
    parser.add_argument("--no_bc", action="store_true")
    parser.add_argument("--no_div", action="store_true")
    parser.add_argument("--no_face", action="store_true", help="Skip face lvd/mse.")
    return parser.parse_args()


from evaltools.kemogen_semantic_metric import BeatAlignment, L1Diversity


def json_safe(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        return json_safe(value.item() if value.numel() == 1 else value.numpy())
    if isinstance(value, np.ndarray):
        return [json_safe(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


def resolve_path(user_path, candidates, label, required=True):
    if user_path:
        path = Path(user_path)
        if path.exists():
            return path
        if required:
            raise FileNotFoundError(f"{label} not found: {path}")
        return None
    for candidate in candidates:
        path = Path(candidate)
        if path.exists():
            return path
    if required:
        raise FileNotFoundError(f"{label} not found. Tried:\n  " + "\n  ".join(candidates))
    return None


def extract_video_id(path_or_name):
    match = VIDEO_ID_RE.search(Path(path_or_name).stem)
    return match.group(0) if match else Path(path_or_name).stem.replace("_output", "")


def find_predictions(pred_dir):
    out = {}
    for path in sorted(Path(pred_dir).glob("*.npz")):
        vid = extract_video_id(path.name)
        if vid in out:
            print(f"[WARN] duplicate prediction for {vid}; keeping first: {out[vid]}")
            continue
        out[vid] = str(path)
    return out


def build_items(pred_by_id, gt_dir, beat2_root):
    gt_root = Path(gt_dir)
    wav_root = Path(beat2_root) / "wave16k"
    return {
        vid: {
            "video_id": vid,
            "motion_path": str(gt_root / f"{vid}.npz"),
            "audio_path": str(wav_root / f"{vid}.wav"),
        }
        for vid in sorted(pred_by_id)
    }


def npz_dict(path):
    data = np.load(path, allow_pickle=True)
    return {k: data[k] for k in data.files}


def load_motion(path):
    if beat_format_load is not None:
        try:
            return beat_format_load(path, [True] * 55)
        except Exception:
            pass
    return npz_dict(path)


def poses_from(data, path):
    if "poses" not in data:
        raise KeyError(f"{path} has no poses")
    poses = np.asarray(data["poses"], dtype=np.float32)
    if poses.ndim != 2 or poses.shape[1] < 165:
        raise ValueError(f"{path} poses shape should be [T, >=165], got {poses.shape}")
    return poses[:, :165]


def expressions_from(data):
    expr = data.get("expressions", None)
    if expr is None:
        return None
    expr = np.asarray(expr, dtype=np.float32)
    if expr.ndim != 2 or expr.shape[0] == 0:
        return None
    return expr


def betas_from(gt, pred):
    if "betas" in gt:
        return np.asarray(gt["betas"], dtype=np.float32)
    if "betas" in pred:
        return np.asarray(pred["betas"], dtype=np.float32)
    return np.zeros((300,), dtype=np.float32)


def smplx_root_from_model_file(model_file):
    path = Path(model_file)
    if path.is_dir():
        if (path / "smplx").is_dir():
            return path
        if path.name.lower() == "smplx":
            return path.parent
        return path
    if path.parent.name.lower() == "smplx":
        return path.parent.parent
    return path.parent


def create_smplx_model(smplx_model_path, device):
    model_root = smplx_root_from_model_file(smplx_model_path)
    model = smplx.create(
        str(model_root),
        model_type="smplx",
        gender="NEUTRAL_2020",
        use_face_contour=False,
        num_betas=300,
        num_expression_coeffs=100,
        ext="npz",
        use_pca=False,
    ).eval().to(device)
    return model, model_root


def expanded_betas(betas, t, device):
    betas_np = np.asarray(betas, dtype=np.float32).reshape(-1, 300)
    return torch.from_numpy(betas_np[:1]).float().to(device).expand(t, -1)


def smplx_joints_55(smplx_model, poses, betas, device, batch_size):
    """Return first 55 SMPL-X joints xyz for KEMoGen semantic BC/DIV."""
    outs = []
    poses = np.asarray(poses, dtype=np.float32)
    t_total = poses.shape[0]
    for start in range(0, t_total, batch_size):
        end = min(start + batch_size, t_total)
        pose_t = torch.from_numpy(poses[start:end]).float().to(device)
        t = end - start
        zeros_trans = torch.zeros((t, 3), dtype=torch.float32, device=device)
        zeros_expr = torch.zeros((t, 100), dtype=torch.float32, device=device)
        with torch.no_grad():
            out = smplx_model(
                betas=expanded_betas(betas, t, device),
                transl=zeros_trans,
                expression=zeros_expr,
                jaw_pose=pose_t[:, 66:69],
                global_orient=pose_t[:, :3],
                body_pose=pose_t[:, 3:66],
                left_hand_pose=pose_t[:, 75:120],
                right_hand_pose=pose_t[:, 120:165],
                return_joints=True,
                leye_pose=pose_t[:, 69:72],
                reye_pose=pose_t[:, 72:75],
            )
        outs.append(out["joints"].detach().cpu().numpy().reshape(t, -1)[:, : 55 * 3])
    return np.concatenate(outs, axis=0)


def smplx_face_vertices(smplx_model, poses, expressions, betas, device, batch_size):
    """Expression-only face vertices for KEMoGen semantic face metrics."""
    outs = []
    poses = np.asarray(poses, dtype=np.float32)
    expressions = np.asarray(expressions, dtype=np.float32)
    t_total = min(len(poses), len(expressions))
    for start in range(0, t_total, batch_size):
        end = min(start + batch_size, t_total)
        pose_t = torch.from_numpy(poses[start:end]).float().to(device)
        expr_t = torch.from_numpy(expressions[start:end]).float().to(device)
        t = end - start
        zeros_trans = torch.zeros((t, 3), dtype=torch.float32, device=device)
        zeros_global = torch.zeros((t, 3), dtype=torch.float32, device=device)
        zeros_body = torch.zeros((t, 63), dtype=torch.float32, device=device)
        zeros_hand = torch.zeros((t, 45), dtype=torch.float32, device=device)
        zeros_eye = torch.zeros((t, 3), dtype=torch.float32, device=device)
        with torch.no_grad():
            out = smplx_model(
                betas=expanded_betas(betas, t, device),
                transl=zeros_trans,
                expression=expr_t,
                jaw_pose=pose_t[:, 66:69],
                global_orient=zeros_global,
                body_pose=zeros_body,
                left_hand_pose=zeros_hand,
                right_hand_pose=zeros_hand,
                return_verts=True,
                return_joints=True,
                leye_pose=zeros_eye,
                reye_pose=zeros_eye,
            )
        outs.append(out["vertices"].detach().cpu().numpy().reshape(t, -1))
    return np.concatenate(outs, axis=0)


def semtalk_face_metrics(face_pred, face_gt):
    """Return KEMoGen semantic face metrics (lvd/lvel, mse/l2)."""
    t = min(len(face_pred), len(face_gt))
    if t <= 0:
        return float("nan"), float("nan")
    face_pred = np.asarray(face_pred[:t], dtype=np.float32)
    face_gt = np.asarray(face_gt[:t], dtype=np.float32)
    mse = float(np.mean((face_pred - face_gt) ** 2))
    if t < 2:
        return float("nan"), mse

    # Keep the original lvel expression used by this evaluation protocol:
    # vel_loss(facial_rec[1:] - facial_tar[:-1], facial_tar[1:] - facial_tar[:-1])
    lvd = float(np.mean(np.abs((face_pred[1:] - face_gt[:-1]) - (face_gt[1:] - face_gt[:-1]))))
    return lvd, mse


def safe_compute(evaluator):
    try:
        value = evaluator.compute()
        if hasattr(value, "item"):
            value = value.item()
        return float(value)
    except Exception:
        return float("nan")


def emotion_label_from_item(item):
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


def compute_emotion_windows(pred_pose, label, emotion_model, device, window_size):
    correct = 0
    total = max(1, int(math.ceil(len(pred_pose) / window_size)))
    with torch.no_grad():
        for idx in range(total):
            start = idx * window_size
            end = min(start + window_size, len(pred_pose))
            window = np.zeros((window_size, pred_pose.shape[1]), dtype=np.float32)
            window[: end - start] = pred_pose[start:end]
            logits = emotion_model(torch.from_numpy(window).float().unsqueeze(0).to(device))
            pred_label = int(torch.argmax(logits, dim=1).item())
            correct += int(pred_label == label)
    return correct, total


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    global librosa, smplx, torch, tqdm
    import librosa
    import smplx
    import torch
    from tqdm import tqdm

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pred_dir = Path(args.pred_dir)
    out_dir = Path(args.output_dir) if args.output_dir else pred_dir / "sem_metric_eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    smplx_model_path = resolve_path(args.smplx_model_path, SMPLX_MODEL_CANDIDATES, "SMPL-X model")
    smplx_model, smplx_model_root = create_smplx_model(smplx_model_path, device)

    aligner = None
    mean_vel_path = ""
    if not args.no_bc:
        mean_vel_path = resolve_path(args.mean_vel_path, MEAN_VEL_CANDIDATES, "mean velocity file")
        avg_vel = np.load(str(mean_vel_path)).reshape(-1)
        if avg_vel.shape[0] != 55:
            raise ValueError(
                f"KEMoGen BC expects a 55-value mean velocity file, got shape {avg_vel.shape} "
                f"from {mean_vel_path}. Use weights/mean_vel_smplxflame_30.npy, not pose mean/std."
            )
        aligner = BeatAlignment(
            args.bc_sigma,
            args.bc_order,
            mean_velocity=avg_vel,
            upper_body=[3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21],
        )

    div = None if args.no_div else L1Diversity()
    fgd = None
    rc = None
    if not args.no_fgd:
        from evaltools.mertic import FGD
        import utils.rotation_conversions as rc

        fgd = FGD(download_path="./emage_evaltools/")
    if fgd is not None and hasattr(fgd, "reset"):
        fgd.reset()

    emotion_model = None
    if not args.no_emotion_acc:
        emotion_model = load_emotion_model(args.emotion_classifier_ckpt, device)

    pred_by_id = find_predictions(pred_dir)
    meta_by_id = build_items(pred_by_id, args.gt_dir, args.beat2_root)
    matched = [(vid, pred_by_id[vid]) for vid in sorted(pred_by_id)]

    print(f"[INFO] script_version: {SCRIPT_VERSION}")
    print(f"[INFO] script_path: {Path(__file__).resolve()}")
    print(f"[INFO] device: {device}")
    print(f"[INFO] predictions found: {len(pred_by_id)}")
    print(f"[INFO] matched files: {len(matched)}")
    print(f"[INFO] SMPL-X model: {smplx_model_path}")
    if mean_vel_path:
        print(f"[INFO] KEMoGen semantic BC mean velocity: {mean_vel_path}")
    print(f"[INFO] FGD enabled: {not args.no_fgd}")
    print(f"[INFO] EmoAcc enabled: {not args.no_emotion_acc}")

    rows = []
    load_failed = 0
    bc_weighted_sum = 0.0
    bc_weighted_frames = 0
    lvd_weighted_sum = 0.0
    mse_weighted_sum = 0.0
    face_weighted_frames = 0
    face_used = 0
    face_skipped = 0
    emo_correct = 0
    emo_total = 0
    metric_errors = {"fgd": 0, "bc": 0, "div": 0, "face": 0, "emotion": 0}

    for vid, pred_path in tqdm(matched, desc="KEMoGen semantic metrics"):
        item = meta_by_id[vid]
        row = {
            "video_id": vid,
            "pred_path": pred_path,
            "gt_path": item["motion_path"],
            "audio_path": item["audio_path"],
            "status": "ok",
            "frames_used": 0,
            "bc": "",
            "fgd_used": 0,
            "lvd": "",
            "mse": "",
            "emotion_windows": 0,
            "message": "",
        }

        try:
            gt_data = load_motion(item["motion_path"])
            pred_data = load_motion(pred_path)
            gt_pose = poses_from(gt_data, item["motion_path"])
            pred_pose = poses_from(pred_data, pred_path)
            t = min(len(gt_pose), len(pred_pose))
            if t <= 0:
                raise ValueError("empty sequence")
            gt_pose = gt_pose[:t]
            pred_pose = pred_pose[:t]
            betas = betas_from(gt_data, pred_data)
            row["frames_used"] = int(t)
        except Exception as exc:
            row["status"] = "failed_load"
            row["message"] += f"load failed: {repr(exc)} "
            rows.append(row)
            load_failed += 1
            continue

        joints_pred = None
        if div is not None or aligner is not None:
            try:
                joints_pred = smplx_joints_55(
                    smplx_model,
                    pred_pose,
                    betas,
                    device,
                    args.smplx_batch_size,
                )
            except Exception as exc:
                row["message"] += f"joints failed: {repr(exc)} "

        if div is not None:
            try:
                if joints_pred is None:
                    raise RuntimeError("joints unavailable")
                div.run(joints_pred.copy())
            except Exception as exc:
                metric_errors["div"] += 1
                row["message"] += f"div skipped: {repr(exc)} "

        if aligner is not None:
            try:
                if joints_pred is None:
                    raise RuntimeError("joints unavailable")
                if t <= 2 * args.align_mask:
                    raise RuntimeError(f"sequence too short for align_mask={args.align_mask}")
                audio_path = Path(item["audio_path"])
                if not audio_path.exists():
                    raise FileNotFoundError(str(audio_path))

                audio, sr = librosa.load(str(audio_path))
                audio = librosa.resample(audio, orig_sr=sr, target_sr=args.audio_sr)
                audio_eval = audio[: int(args.audio_sr / args.pose_fps * t)]
                a_offset = int(args.align_mask * (args.audio_sr / args.pose_fps))
                onset = aligner.load_audio(
                    audio_eval,
                    a_offset,
                    len(audio_eval) - a_offset,
                    without_file=True,
                    sr_audio=args.audio_sr,
                )
                beat = aligner.load_pose(
                    joints_pred,
                    args.align_mask,
                    t - args.align_mask,
                    args.pose_fps,
                    without_file=True,
                )
                bc = float(aligner.calculate_align(onset, beat, args.pose_fps))
                weight = t - 2 * args.align_mask
                bc_weighted_sum += bc * weight
                bc_weighted_frames += weight
                row["bc"] = bc
            except Exception as exc:
                metric_errors["bc"] += 1
                row["message"] += f"bc skipped: {repr(exc)} "

        if fgd is not None:
            try:
                gt_t = torch.from_numpy(gt_pose).float().to(device).unsqueeze(0)
                pred_t = torch.from_numpy(pred_pose).float().to(device).unsqueeze(0)
                gt_6d = rc.axis_angle_to_rotation_6d(gt_t.reshape(1, t, 55, 3)).reshape(1, t, 55 * 6)
                pred_6d = rc.axis_angle_to_rotation_6d(pred_t.reshape(1, t, 55, 3)).reshape(1, t, 55 * 6)
                fgd.update(pred_6d, gt_6d)
                row["fgd_used"] = 1
            except Exception as exc:
                metric_errors["fgd"] += 1
                row["message"] += f"fgd skipped: {repr(exc)} "

        if not args.no_face:
            try:
                gt_expr = expressions_from(gt_data)
                pred_expr = expressions_from(pred_data)
                if gt_expr is None or pred_expr is None:
                    raise RuntimeError("missing expressions")
                t_face = min(t, len(gt_expr), len(pred_expr))
                if t_face <= 0:
                    raise RuntimeError("empty expressions")

                face_pred = smplx_face_vertices(
                    smplx_model,
                    pred_pose[:t_face],
                    pred_expr[:t_face],
                    betas,
                    device,
                    args.smplx_batch_size,
                )
                face_gt = smplx_face_vertices(
                    smplx_model,
                    gt_pose[:t_face],
                    gt_expr[:t_face],
                    betas,
                    device,
                    args.smplx_batch_size,
                )
                lvd, mse = semtalk_face_metrics(face_pred, face_gt)
                row["lvd"] = lvd
                row["mse"] = mse
                if math.isfinite(lvd) and math.isfinite(mse):
                    lvd_weighted_sum += lvd * t_face
                    mse_weighted_sum += mse * t_face
                    face_weighted_frames += t_face
                face_used += 1
            except Exception as exc:
                face_skipped += 1
                metric_errors["face"] += 1
                row["message"] += f"face skipped: {repr(exc)} "

        if emotion_model is not None:
            try:
                label = emotion_label_from_item(item)
                if label is None:
                    raise RuntimeError("cannot infer emotion label")
                correct, total = compute_emotion_windows(
                    pred_pose,
                    label,
                    emotion_model,
                    device,
                    args.window_size,
                )
                emo_correct += correct
                emo_total += total
                row["emotion_windows"] = total
            except Exception as exc:
                metric_errors["emotion"] += 1
                row["message"] += f"emotion skipped: {repr(exc)} "

        rows.append(row)

    metrics = {
        "script_version": SCRIPT_VERSION,
        "num_predictions": len(pred_by_id),
        "num_matched": len(matched),
        "num_failed": load_failed,
        "metric_error_counts": metric_errors,
        "fgd": safe_compute(fgd) if fgd is not None else float("nan"),
        "bc": float(bc_weighted_sum / bc_weighted_frames) if bc_weighted_frames > 0 else float("nan"),
        "div": float(div.avg()) if div is not None and div.counter else float("nan"),
        "lvd": float(lvd_weighted_sum / face_weighted_frames) if face_weighted_frames > 0 else float("nan"),
        "mse": float(mse_weighted_sum / face_weighted_frames) if face_weighted_frames > 0 else float("nan"),
        "emotion_acc": float(emo_correct / emo_total) if emo_total > 0 else float("nan"),
        "emotion_correct_windows": emo_correct,
        "emotion_total_windows": emo_total,
        "emotion_acc_status": "disabled" if args.no_emotion_acc else "enabled",
        "face_used_files": face_used,
        "face_skipped_files": face_skipped,
        "bc_weighted_frames": bc_weighted_frames,
        "face_weighted_frames": face_weighted_frames,
        "metric_source": "KEMoGen semantic BC/div/lvd/mse plus test_ket FGD/EmoAcc",
        "fgd_source": "evaltools.mertic.FGD",
        "emotion_classifier_ckpt": "" if args.no_emotion_acc else args.emotion_classifier_ckpt,
        "joint_source": "smplx forward first 55 joints xyz",
        "face_source": "smplx expression-only vertices",
        "smplx_model_path": str(smplx_model_path),
        "smplx_model_root": str(smplx_model_root),
        "mean_vel_path": str(mean_vel_path),
    }

    safe_metrics = json_safe(metrics)
    safe_rows = [json_safe(row) for row in rows]

    csv_path = out_dir / "per_file_eval.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = list(safe_rows[0].keys()) if safe_rows else []
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if safe_rows:
            writer.writeheader()
            writer.writerows(safe_rows)

    json_path = out_dir / "metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(safe_metrics, f, indent=2, ensure_ascii=False, allow_nan=False)

    txt_path = out_dir / "result.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("====== KEMoGen Semantic NPZ Evaluation ======\n")
        f.write(f"script_version: {SCRIPT_VERSION}\n")
        f.write(f"pred_dir: {pred_dir}\n")
        f.write(f"gt_dir: {args.gt_dir}\n")
        f.write(f"beat2_root: {args.beat2_root}\n")
        for key, value in safe_metrics.items():
            f.write(f"{key}: {value}\n")

    print("\n====== KEMoGen Semantic NPZ Evaluation ======")
    for key, value in safe_metrics.items():
        print(f"{key}: {value}")
    print(f"\nSaved: {txt_path}")
    print(f"Saved: {json_path}")
    print(f"Saved: {csv_path}")


if __name__ == "__main__":
    main()
