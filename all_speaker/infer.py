#!/usr/bin/env python
"""Run KEMoGen AllSpeaker inference with train-only centroid KET conditions."""

import argparse
import csv
import json
import os
import random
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

from models import KEMoGen_old
from inference.kemogen_window_infer_eval import (
    blend_two_segments,
    compute_segment_starts,
    crop_to_frames,
    maybe_denorm_expression,
)
from utils.motion_io import beat_format_save


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="./all_speaker/config.yaml")
    parser.add_argument("--ckpt_path", required=True)
    parser.add_argument("--output_dir", default="./all_speaker/results")
    parser.add_argument("--representatives", default="./all_speaker/artifacts/train_only_ket/emotion_centroid_representatives.json")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--ddim_steps", type=int, default=400)
    parser.add_argument("--ddim_eta", type=float, default=0.3)
    parser.add_argument("--guidance_scale", type=float, default=1.0)
    parser.add_argument("--max_sequences", type=int, default=None)
    parser.add_argument(
        "--source_speaker_id",
        type=int,
        default=None,
        help="Optional raw BEAT speaker id used to filter test sequences.",
    )
    parser.add_argument(
        "--condition_speaker_id",
        type=int,
        default=None,
        help="Optional raw BEAT speaker id used as the model speaker condition.",
    )
    parser.add_argument("--overlap_frames", type=int, default=30)
    parser.add_argument("--gt_template_npz", default=None)
    parser.add_argument("--trans_mode", choices=["model", "static"], default="model")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def set_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_representatives(path, device):
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    result = {}
    for key, item in raw.items():
        emotion_id = int(item.get("emotion_id", key))
        if item.get("source_split") != "train":
            raise ValueError(f"Representative {emotion_id} is not train-only: {item}")
        global_embedding = torch.from_numpy(np.load(item["source_global_path"])).float().to(device)
        token_embedding = torch.from_numpy(np.load(item["source_token_path"])).float().to(device)
        if global_embedding.ndim == 1:
            global_embedding = global_embedding.unsqueeze(0)
        if token_embedding.ndim == 2:
            token_embedding = token_embedding.unsqueeze(0)
        result[emotion_id] = (item, global_embedding, token_embedding)
    if set(result) != set(range(8)):
        raise ValueError(f"Expected emotion ids 0-7, got {sorted(result)}")
    return result


def load_test_items(cfg, max_sequences, source_speaker_id=None):
    items = []
    for path in cfg.data.test_meta_paths:
        with open(path, "r", encoding="utf-8") as f:
            items.extend(json.load(f))
    seen = set()
    result = []
    for item in items:
        if item.get("mode") != "test" or item["video_id"] in seen:
            continue
        raw_speaker_id = int(str(item["video_id"]).split("_", 1)[0])
        if source_speaker_id is not None and raw_speaker_id != source_speaker_id:
            continue
        seen.add(item["video_id"])
        result.append(item)
        if max_sequences is not None and len(result) >= max_sequences:
            break
    return result


def load_template_betas(path):
    if path is None:
        return None, None
    template_path = Path(path).expanduser().resolve()
    if not template_path.is_file():
        raise FileNotFoundError(f"GT template not found: {template_path}")
    with np.load(template_path, allow_pickle=True) as data:
        if "betas" not in data:
            raise KeyError(f"Template has no betas: {template_path}")
        betas = np.asarray(data["betas"], dtype=np.float32).reshape(-1)
    if betas.shape != (300,) or not np.isfinite(betas).all():
        raise ValueError(f"Expected finite template betas [300], got {betas.shape}")
    return betas, template_path


def build_model(cfg, ckpt_path, device):
    model = KEMoGen_old.DiT(
        motion_dim=cfg.model.motion_dim,
        expression_dim=cfg.model.expression_dim,
        trans_dim=cfg.model.trans_dim,
        foot_dim=cfg.model.foot_dim,
        latent_size=cfg.model.latent_size,
        dit_num=cfg.model.dit_num,
        head=cfg.model.head,
        diffusion_steps=cfg.model.diffusion_steps,
        num_speakers=cfg.model.num_speakers,
        text_dim=cfg.model.text_dim,
        dropout=cfg.model.dropout,
        text_drop_prob=cfg.model.text_drop_prob,
        use_cfg=cfg.model.use_cfg,
        use_ket=cfg.ablation.use_ket,
        use_lea=cfg.ablation.use_lea,
        use_gem=cfg.ablation.use_gem,
        use_dual_audio_encoder=cfg.ablation.use_dual_audio_encoder,
    ).to(device)
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    state = checkpoint.get("model_state_dict", checkpoint)
    state = {key.replace("module.", "", 1): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def speaker_index(video_id, cfg):
    raw_id = int(video_id.split("_", 1)[0])
    speaker_ids = [int(x) for x in cfg.model.speaker_ids]
    if raw_id not in speaker_ids:
        raise KeyError(f"Speaker {raw_id} is not configured")
    return speaker_ids.index(raw_id)


@torch.no_grad()
def generate(cfg, model, items, representatives, output_dir, args, device, template_betas, template_path):
    output_dir.mkdir(parents=True, exist_ok=True)
    samples_per_frame = cfg.model.audio_sr / cfg.model.pose_fps
    window_frames = int(cfg.model.test_length)
    if args.overlap_frames < 0 or args.overlap_frames >= window_frames:
        raise ValueError(f"overlap_frames must be in [0, {window_frames - 1}]")
    stride_frames = window_frames - args.overlap_frames
    window_samples = int(round(window_frames * samples_per_frame))
    stride_samples = int(round(stride_frames * samples_per_frame))
    manifest = []
    total_frames = 0
    started = time.time()

    for item in tqdm(items, desc="AllSpeaker inference"):
        video_id = item["video_id"]
        emotion_id = int(str(item["emotion"]).split("_", 1)[0])
        rep, text_global, text_token = representatives[emotion_id]
        source_speaker_id = int(video_id.split("_", 1)[0])
        condition_speaker_id = (
            int(args.condition_speaker_id)
            if args.condition_speaker_id is not None
            else source_speaker_id
        )
        condition_index = [int(x) for x in cfg.model.speaker_ids].index(condition_speaker_id)
        speaker = torch.tensor([condition_index], dtype=torch.long, device=device)
        emotion = torch.tensor([emotion_id], dtype=torch.long, device=device)
        audio, _ = librosa.load(item["audio_path"], sr=cfg.model.audio_sr)
        audio = torch.from_numpy(audio).float().unsqueeze(0).to(device)
        target_frames = int(np.ceil(audio.shape[1] / samples_per_frame))
        starts = compute_segment_starts(audio.shape[1], window_samples, stride_samples)

        merged_motion = merged_expression = merged_trans = None
        for start in starts:
            chunk = audio[:, start:start + window_samples]
            if chunk.shape[1] < window_samples:
                chunk = torch.nn.functional.pad(chunk, (0, window_samples - chunk.shape[1]))
            all_motion, expression = model.inference(
                audio=chunk,
                speaker_id=speaker,
                num_frames=window_frames,
                text_global_embedding=text_global,
                text_token_embedding=text_token,
                emotion_id=emotion,
                guidance_scale=args.guidance_scale,
                ddim_steps=args.ddim_steps,
                ddim_eta=args.ddim_eta,
            )
            expression = maybe_denorm_expression(cfg, expression)
            motion = all_motion[:, :, :cfg.model.motion_dim]
            trans = all_motion[:, :, cfg.model.motion_dim:cfg.model.motion_dim + cfg.model.trans_dim]
            merged_motion, merged_expression, merged_trans = blend_two_segments(
                merged_motion,
                merged_expression,
                merged_trans,
                motion,
                expression,
                trans,
                args.overlap_frames,
            )

        motion, expression, trans = crop_to_frames(
            merged_motion,
            merged_expression,
            merged_trans,
            target_frames,
        )
        frames = motion.shape[1]
        output_path = output_dir / f"{video_id}_output.npz"
        save_betas = (
            np.repeat(template_betas[None, :], frames, axis=0)
            if template_betas is not None
            else None
        )
        beat_format_save(
            str(output_path),
            motion.cpu().numpy().reshape(frames, -1),
            betas=save_betas,
            expressions=expression.cpu().numpy().reshape(frames, -1),
            trans=(
                trans.cpu().numpy().reshape(frames, -1)
                if args.trans_mode == "model"
                else None
            ),
            upsample=30 // cfg.model.pose_fps,
        )
        manifest.append({
            "video_id": video_id,
            "raw_speaker_id": source_speaker_id,
            "condition_speaker_id": condition_speaker_id,
            "speaker_index": int(speaker.item()),
            "emotion_id": emotion_id,
            "source_train_id": rep["source_train_id"],
            "overlap_frames": args.overlap_frames,
            "trans_mode": args.trans_mode,
            "gt_template_npz": str(template_path) if template_path else None,
            "prediction": str(output_path.resolve()),
        })
        total_frames += frames

    with open(output_dir / "inference_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    with open(output_dir / "inference_manifest.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest[0].keys()))
        writer.writeheader()
        writer.writerows(manifest)
    print(f"Saved {len(manifest)} sequences and {total_frames} frames in {time.time() - started:.1f}s")


def main():
    global args
    args = parse_args()
    set_seed(args.seed)
    cfg = OmegaConf.load(args.config)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    representatives = load_representatives(args.representatives, device)
    configured_speakers = [int(x) for x in cfg.model.speaker_ids]
    if args.source_speaker_id is not None and int(args.source_speaker_id) not in configured_speakers:
        raise ValueError(f"Source speaker {args.source_speaker_id} is not configured")
    if args.condition_speaker_id is not None and int(args.condition_speaker_id) not in configured_speakers:
        raise ValueError(f"Condition speaker {args.condition_speaker_id} is not configured")
    items = load_test_items(cfg, args.max_sequences, args.source_speaker_id)
    if not items:
        raise RuntimeError(f"No test sequences found for source_speaker_id={args.source_speaker_id}")
    template_betas, template_path = load_template_betas(args.gt_template_npz)
    print(f"Selected {len(items)} test sequences for source_speaker_id={args.source_speaker_id or 'all'}")
    print(f"Condition speaker: {args.condition_speaker_id or 'same as source'}")
    print(f"Window overlap: {args.overlap_frames} frames")
    print(f"Body template: {template_path or 'default zero betas'}")
    model = build_model(cfg, args.ckpt_path, device)

    run_dir = Path(args.output_dir) / f"seed{args.seed}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    generate(
        cfg,
        model,
        items,
        representatives,
        run_dir,
        args,
        device,
        template_betas,
        template_path,
    )
    with open(run_dir / "run_args.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)
    latest = Path(args.output_dir) / "latest_run_dir.txt"
    latest.parent.mkdir(parents=True, exist_ok=True)
    latest.write_text(str(run_dir.resolve()) + "\n", encoding="utf-8")
    print(f"Latest run: {run_dir.resolve()}")


if __name__ == "__main__":
    main()
