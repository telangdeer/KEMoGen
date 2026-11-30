#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Windowed KEMoGen inference/evaluation.

Edit the constants in the "Model selection" block to choose the model/config/
checkpoint. Runtime randomness is controlled by --seed.
"""

import argparse
import csv
import importlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import librosa
import numpy as np
import torch
from omegaconf import OmegaConf
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.expression_stats import load_expression_stats
from utils.motion_io import beat_format_save
from utils.panto_ket import (
    EMOTION_NAME,
    emotion_id_from_raw,
    get_panto_centroid_representatives,
    load_panto_condition,
    print_panto_representatives,
    speaker_matches,
    write_panto_representatives,
)


# =========================================================
# Model selection: modify here when switching experiments.
# =========================================================
MODEL_MODULE = "models.KEMoGen_old"
MODEL_CLASS = "DiT"
CONFIG_PATH = "./configs/old_ablations/KEMoGen_old_full.yaml"
CKPT_PATH = "./outputs/KEMoGen_old_full_20260716-1808/checkpoints/val_generated_best/pytorch_model.bin"
OUTPUT_ROOT = "./outputs/inference/window_infer_eval/old_full"


# =========================================================
# KEMoGen-local references.
# =========================================================
TEST_META_JSONS = ["./datasets/data_json/BEAT2_train.json"]
BEAT2_ROOT = "./BEAT2/beat_english_v2.0.0"
GT_DIR = "./BEAT2/beat_english_v2.0.0/smplxflame_30"
SMPLX_MODEL_PATH = "./evaltools/smplx_models/smplx/SMPLX_NEUTRAL_2020.npz"
MEAN_VEL_PATH = "./BEAT2/beat_english_v2.0.0/weights/mean_vel_smplxflame_30.npy"
EMOTION_CLASSIFIER_CKPT = "./ckpt/motion_classfier_model.pth"
SEM_METRIC_SCRIPT = "./test_ket_inference_pipeline/sem_metric.py"
PANTOMATRIX_IMPORT_ROOT = "."

PANTO_TRAIN_GLOBAL_DIR = "./datasets/clip_embeddings_global_ket"
PANTO_TRAIN_TOKEN_DIR = "./datasets/clip_embeddings_token_ket"
PANTO_METADATA = "./datasets/clip_ket_visualization/clip_ket_metadata.csv"
PANTO_SPLIT_CSV = "./BEAT2/beat_english_v2.0.0/train_test_split.csv"
PANTO_SPEAKER = "2"
PANTO_TRAIN_SPLIT = "train"
PANTO_EXCLUDE_SPLIT_TYPE = "additional"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_module", type=str, default=MODEL_MODULE)
    parser.add_argument("--model_class", type=str, default=MODEL_CLASS)
    parser.add_argument("--config", type=str, default=CONFIG_PATH)
    parser.add_argument("--checkpoint", type=str, default=CKPT_PATH)
    parser.add_argument("--output_root", type=str, default=OUTPUT_ROOT)
    parser.add_argument("--seed", type=int, default=8013)
    parser.add_argument("--gpu", type=str, default="4")
    parser.add_argument("--split_name", type=str, default="test")
    parser.add_argument("--speaker", type=str, default=PANTO_SPEAKER)
    parser.add_argument("--ddim_steps", type=int, default=400)
    parser.add_argument("--ddim_eta", type=float, default=0.3)
    parser.add_argument("--guidance_scale", type=float, default=1.0)
    parser.add_argument("--overlap_frames", type=int, default=30)
    parser.add_argument("--max_sequences", type=int, default=None)
    parser.add_argument("--run_metrics", action="store_true", default=True)
    parser.add_argument("--no_metrics", dest="run_metrics", action="store_false")
    parser.add_argument("--no_face", action="store_true", help="Skip LVD/MSE in metric calculation.")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def repo_path(path):
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def set_global_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_test_list(split_name, speaker, max_sequences):
    data = []
    for path in TEST_META_JSONS:
        with open(repo_path(path), "r", encoding="utf-8") as f:
            data.extend(json.load(f))

    result = []
    seen = set()
    for item in data:
        video_id = str(item.get("video_id", ""))
        if item.get("mode") != split_name:
            continue
        if not video_id or video_id in seen or not speaker_matches(video_id, speaker):
            continue
        seen.add(video_id)
        result.append(item)
        if max_sequences is not None and len(result) >= max_sequences:
            break
    return result


def compute_segment_starts(total_audio_length, window_audio_len, stride_audio_len):
    if total_audio_length <= window_audio_len:
        return [0]
    starts = list(range(0, total_audio_length - window_audio_len + 1, stride_audio_len))
    last_start = total_audio_length - window_audio_len
    if starts[-1] != last_start:
        starts.append(last_start)
    return starts


def align_trans_by_mean(prev_trans, curr_trans, overlap_frames):
    if prev_trans is None or curr_trans is None:
        return curr_trans
    prev_anchor = prev_trans[:, -overlap_frames:, :].mean(dim=1, keepdim=True)
    curr_anchor = curr_trans[:, :overlap_frames, :].mean(dim=1, keepdim=True)
    return curr_trans + (prev_anchor - curr_anchor)


def blend_two_segments(prev_motion, prev_exp, prev_trans, curr_motion, curr_exp, curr_trans, overlap_frames):
    if prev_motion is None:
        return curr_motion, curr_exp, curr_trans

    overlap_frames = min(overlap_frames, prev_motion.shape[1], curr_motion.shape[1])
    if overlap_frames <= 0:
        motion = torch.cat([prev_motion, curr_motion], dim=1)
        exp = torch.cat([prev_exp, curr_exp], dim=1) if prev_exp is not None and curr_exp is not None else None
        trans = torch.cat([prev_trans, curr_trans], dim=1) if prev_trans is not None and curr_trans is not None else None
        return motion, exp, trans

    curr_trans = align_trans_by_mean(prev_trans, curr_trans, overlap_frames)
    alpha = torch.linspace(0.0, 1.0, overlap_frames, device=curr_motion.device, dtype=curr_motion.dtype).view(1, -1, 1)

    motion = torch.cat([
        prev_motion[:, :-overlap_frames, :],
        prev_motion[:, -overlap_frames:, :] * (1.0 - alpha) + curr_motion[:, :overlap_frames, :] * alpha,
        curr_motion[:, overlap_frames:, :],
    ], dim=1)

    exp = None
    if prev_exp is not None and curr_exp is not None:
        exp = torch.cat([
            prev_exp[:, :-overlap_frames, :],
            prev_exp[:, -overlap_frames:, :] * (1.0 - alpha) + curr_exp[:, :overlap_frames, :] * alpha,
            curr_exp[:, overlap_frames:, :],
        ], dim=1)

    trans = None
    if prev_trans is not None and curr_trans is not None:
        trans = torch.cat([
            prev_trans[:, :-overlap_frames, :],
            prev_trans[:, -overlap_frames:, :] * (1.0 - alpha) + curr_trans[:, :overlap_frames, :] * alpha,
            curr_trans[:, overlap_frames:, :],
        ], dim=1)
    return motion, exp, trans


def crop_to_frames(motion, exp, trans, target_frames):
    motion = motion[:, :target_frames, :] if motion is not None else None
    exp = exp[:, :target_frames, :] if exp is not None else None
    trans = trans[:, :target_frames, :] if trans is not None else None
    return motion, exp, trans


def build_model(cfg, device, model_module=MODEL_MODULE, model_class_name=MODEL_CLASS):
    module = importlib.import_module(model_module)
    model_class = getattr(module, model_class_name)
    kwargs = dict(
        motion_dim=cfg.model.motion_dim,
        expression_dim=cfg.model.expression_dim,
        trans_dim=cfg.model.trans_dim,
        foot_dim=cfg.model.foot_dim,
        latent_size=cfg.model.latent_size,
        dit_num=cfg.model.dit_num,
        head=cfg.model.head,
        diffusion_steps=cfg.model.diffusion_steps,
        num_speakers=1,
        text_dim=cfg.model.text_dim,
        dropout=cfg.model.dropout,
        text_drop_prob=cfg.model.text_drop_prob,
        use_cfg=cfg.model.use_cfg,
        use_ket=getattr(getattr(cfg, "ablation", {}), "use_ket", True),
        use_lea=getattr(getattr(cfg, "ablation", {}), "use_lea", True),
        use_gem=getattr(getattr(cfg, "ablation", {}), "use_gem", True),
        use_dual_audio_encoder=getattr(getattr(cfg, "ablation", {}), "use_dual_audio_encoder", True),
        use_label_as_ket=getattr(getattr(cfg, "ablation", {}), "use_label_as_ket", False),
    )
    if "posefoot_aux_transformer" in model_module:
        kwargs["aux_transformer_layers"] = getattr(cfg.model, "aux_transformer_layers", 4)
    model = model_class(**kwargs).to(device)
    return model


def load_checkpoint(model, ckpt_path):
    checkpoint = torch.load(repo_path(ckpt_path), map_location="cpu")
    state = checkpoint.get("model_state_dict", checkpoint)
    state = {key.replace("module.", "", 1): value for key, value in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        print(f"[WARN] checkpoint loaded with missing={len(missing)} unexpected={len(unexpected)}")
        if missing:
            print("  missing sample:", missing[:10])
        if unexpected:
            print("  unexpected sample:", unexpected[:10])
    model.eval()


def maybe_denorm_expression(cfg, expr):
    if not getattr(cfg.data, "expression_norm", False):
        return expr
    mean, std = load_expression_stats(
        getattr(cfg.data, "expression_stats_path", "./datasets/expression_stats.npz"),
        getattr(cfg.model, "expression_dim", expr.shape[-1]),
    )
    mean = torch.from_numpy(mean).to(expr.device, dtype=expr.dtype).view(1, 1, -1)
    std = torch.from_numpy(std).to(expr.device, dtype=expr.dtype).view(1, 1, -1)
    return expr * std + mean


@torch.no_grad()
def run_windowed_inference(cfg, model, device, test_list, reps, save_path, args):
    save_path = Path(save_path)
    save_path.mkdir(parents=True, exist_ok=True)
    manifest = []
    total_frames = 0
    start_time = time.time()

    fps = int(cfg.model.pose_fps)
    audio_sr = int(cfg.model.audio_sr)
    window_frames = int(cfg.model.test_length)
    overlap_frames = int(args.overlap_frames)
    stride_frames = window_frames - overlap_frames
    if stride_frames <= 0:
        raise ValueError("overlap_frames must be smaller than cfg.model.test_length")

    audio_samples_per_frame = audio_sr / fps
    window_audio_len = int(round(window_frames * audio_samples_per_frame))
    stride_audio_len = int(round(stride_frames * audio_samples_per_frame))

    for test_file in tqdm(test_list, desc="KEMoGen window inference"):
        video_id = test_file["video_id"]
        emotion_id = emotion_id_from_raw(test_file["emotion"])
        rep = reps[emotion_id]
        text_global, text_token = load_panto_condition(rep, device)
        speaker_id = torch.zeros(1, dtype=torch.long, device=device)
        emotion_tensor = torch.tensor([emotion_id], dtype=torch.long, device=device)

        audio, _ = librosa.load(test_file["audio_path"], sr=audio_sr)
        audio_tensor = torch.from_numpy(audio).float().unsqueeze(0).to(device)
        target_frames = int(np.ceil(audio_tensor.shape[1] / audio_samples_per_frame))
        segment_starts = compute_segment_starts(audio_tensor.shape[1], window_audio_len, stride_audio_len)

        merged_motion = None
        merged_exp = None
        merged_trans = None

        for audio_start in segment_starts:
            audio_end = audio_start + window_audio_len
            audio_segment = audio_tensor[:, audio_start:audio_end]
            if audio_segment.shape[1] < window_audio_len:
                pad_len = window_audio_len - audio_segment.shape[1]
                audio_segment = torch.nn.functional.pad(audio_segment, (0, pad_len))

            all_motion, expression = model.inference(
                audio=audio_segment,
                speaker_id=speaker_id,
                num_frames=window_frames,
                text_global_embedding=text_global,
                text_token_embedding=text_token,
                emotion_id=emotion_tensor,
                guidance_scale=args.guidance_scale,
                ddim_steps=args.ddim_steps,
                ddim_eta=args.ddim_eta,
            )
            expression = maybe_denorm_expression(cfg, expression)
            curr_motion = all_motion[:, :, :cfg.model.motion_dim]
            curr_trans = all_motion[:, :, cfg.model.motion_dim:cfg.model.motion_dim + cfg.model.trans_dim]
            curr_exp = expression

            merged_motion, merged_exp, merged_trans = blend_two_segments(
                merged_motion,
                merged_exp,
                merged_trans,
                curr_motion,
                curr_exp,
                curr_trans,
                overlap_frames,
            )

        motion_pred, expr_pred, trans_pred = crop_to_frames(merged_motion, merged_exp, merged_trans, target_frames)
        frames = motion_pred.shape[1]
        out_path = save_path / f"{video_id}_output.npz"
        beat_format_save(
            str(out_path),
            motion_pred[0].detach().cpu().numpy().reshape(frames, -1),
            upsample=30 // fps,
            expressions=expr_pred[0].detach().cpu().numpy().reshape(frames, -1) if expr_pred is not None else None,
            trans=trans_pred[0].detach().cpu().numpy().reshape(frames, -1) if trans_pred is not None else None,
        )
        manifest.append({
            "video_id": video_id,
            "emotion_id": emotion_id,
            "emotion_name": EMOTION_NAME.get(emotion_id, str(emotion_id)),
            "audio_path": test_file["audio_path"],
            "motion_path": str(out_path),
            "ket_source_train_id": rep["source_train_id"],
            "ket_source_global_path": rep["source_global_path"],
            "ket_source_token_path": rep["source_token_path"],
            "overlap_frames": overlap_frames,
        })
        total_frames += frames

    with open(save_path / "inference_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    with open(save_path / "inference_manifest.csv", "w", newline="", encoding="utf-8") as f:
        fields = list(manifest[0].keys()) if manifest else []
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(manifest)
    print(f"Saved {len(manifest)} sequences to {save_path}")
    print(f"Generated {total_frames / fps:.2f}s motion in {time.time() - start_time:.2f}s")


def run_metrics(pred_dir, args):
    metric_out = Path(pred_dir) / "eval_semtalk"
    cmd = [
        sys.executable,
        str(repo_path(SEM_METRIC_SCRIPT)),
        "--pred_dir",
        str(pred_dir),
        "--gt_dir",
        str(repo_path(GT_DIR)),
        "--beat2_root",
        str(repo_path(BEAT2_ROOT)),
        "--output_dir",
        str(metric_out),
        "--gpu",
        "0",
        "--smplx_model_path",
        str(repo_path(SMPLX_MODEL_PATH)),
        "--mean_vel_path",
        str(repo_path(MEAN_VEL_PATH)),
        "--emotion_classifier_ckpt",
        str(repo_path(EMOTION_CLASSIFIER_CKPT)),
    ]
    if args.no_face:
        cmd.append("--no_face")
    print("[INFO] Running metrics:")
    print(" ".join(cmd))
    env = os.environ.copy()
    pythonpath_items = [str(REPO_ROOT), PANTOMATRIX_IMPORT_ROOT]
    if env.get("PYTHONPATH"):
        pythonpath_items.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pythonpath_items)
    subprocess.run(cmd, check=True, cwd=str(REPO_ROOT), env=env)
    return metric_out


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    set_global_seed(args.seed)
    print(f"[INFO] GPU={args.gpu}")
    print(f"[INFO] SEED={args.seed}")
    print(f"[INFO] MODEL_MODULE={args.model_module}")
    print(f"[INFO] MODEL_CLASS={args.model_class}")
    print(f"[INFO] CONFIG_PATH={args.config}")
    print(f"[INFO] CKPT_PATH={args.checkpoint}")

    cfg = OmegaConf.load(repo_path(args.config))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = repo_path(args.output_root) / f"seed{args.seed}_{run_name}"
    if save_path.exists() and args.overwrite:
        shutil.rmtree(save_path)
    save_path.mkdir(parents=True, exist_ok=True)

    reps = get_panto_centroid_representatives(
        repo_path(PANTO_TRAIN_GLOBAL_DIR),
        repo_path(PANTO_TRAIN_TOKEN_DIR),
        repo_path(PANTO_METADATA),
        repo_path(PANTO_SPLIT_CSV),
        args.speaker,
        PANTO_TRAIN_SPLIT,
        PANTO_EXCLUDE_SPLIT_TYPE,
    )
    write_panto_representatives(save_path / "representatives", reps)
    print_panto_representatives(reps)

    model = build_model(cfg, device, args.model_module, args.model_class)
    load_checkpoint(model, args.checkpoint)

    test_list = load_test_list(args.split_name, args.speaker, args.max_sequences)
    if not test_list:
        raise RuntimeError("No test sequences found.")

    with open(save_path / "run_args.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)
    with open(save_path / "model_selection.json", "w", encoding="utf-8") as f:
        json.dump({
            "model_module": args.model_module,
            "model_class": args.model_class,
            "config_path": args.config,
            "ckpt_path": args.checkpoint,
            "output_root": args.output_root,
        }, f, indent=2, ensure_ascii=False)
    OmegaConf.save(cfg, save_path / "config.yaml")

    run_windowed_inference(cfg, model, device, test_list, reps, save_path, args)
    latest_file = repo_path(args.output_root) / "latest_run_dir.txt"
    latest_file.write_text(str(save_path.resolve()) + "\n", encoding="utf-8")
    print(f"[INFO] Latest run dir: {save_path.resolve()}")

    if args.run_metrics:
        metric_out = run_metrics(save_path, args)
        print(f"[INFO] Metrics saved to: {metric_out}")


if __name__ == "__main__":
    main()
