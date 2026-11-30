# -*- coding: utf-8 -*-
"""Single-audio KEMoGen_old inference with Panto-style emotion KET.

Given one audio file and a target emotion, this script uses the same
Panto-centroid representative KET protocol as the test pipeline and saves one
BEAT/SMPL-X npz file.
"""

import argparse
import json
import os
import random
from pathlib import Path

import librosa
import numpy as np
import torch
from omegaconf import OmegaConf

from models import KEMoGen_old
from utils.motion_io import beat_format_save
from utils.panto_ket import (
    EMOTION_NAME,
    emotion_id_from_raw,
    get_panto_centroid_representatives,
    load_panto_condition,
    print_panto_representatives,
    write_panto_representatives,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio_path", type=str, required=True, help="Input wav/audio path.")
    parser.add_argument(
        "--emotion",
        type=str,
        required=True,
        help="Target emotion, e.g. neutral, happiness, anger, sadness, contempt, surprise, fear, disgust, or 0-7.",
    )
    parser.add_argument("--config", type=str, default="./configs/old_ablations/KEMoGen_old_full.yaml")
    parser.add_argument(
        "--ckpt_path",
        type=str,
        default="./outputs/KEMoGen_old_full_20260630-1654/checkpoints/last/pytorch_model.bin",
    )
    parser.add_argument("--output_dir", type=str, default="./outputs/infer")
    parser.add_argument("--output_name", type=str, default=None, help="Output npz filename. Defaults to audio stem + emotion.")
    parser.add_argument("--speaker_id", type=int, default=0)
    parser.add_argument("--ddim_steps", type=int, default=400)
    parser.add_argument("--ddim_eta", type=float, default=0.3)
    parser.add_argument("--guidance_scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=8013)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--train_split", type=str, default="train")
    parser.add_argument("--exclude_split_type", type=str, default="additional")
    parser.add_argument("--split_csv", type=str, default="./BEAT2/beat_english_v2.0.0/train_test_split.csv")
    parser.add_argument("--train_global_dir", type=str, default="./datasets/clip_embeddings_global_ket")
    parser.add_argument("--train_token_dir", type=str, default="./datasets/clip_embeddings_token_ket")
    parser.add_argument("--metadata", type=str, default="./datasets/clip_ket_visualization/clip_ket_metadata.csv")
    parser.add_argument("--representative_dir", type=str, default=None)
    return parser.parse_args()


def set_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def build_model(cfg, device):
    cfg.data.expression_norm = False
    model = KEMoGen_old.DiT(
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
    ).to(device)
    return model


def load_checkpoint(model, ckpt_path):
    checkpoint = torch.load(ckpt_path, map_location="cpu")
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


@torch.no_grad()
def infer_one_audio(cfg, model, device, args, rep):
    audio, _ = librosa.load(args.audio_path, sr=cfg.model.audio_sr)
    if audio.size == 0:
        raise ValueError(f"Audio is empty: {args.audio_path}")

    audio_tensor = torch.from_numpy(audio).float().unsqueeze(0).to(device)
    audio_samples_per_frame = cfg.model.audio_sr / cfg.model.pose_fps
    segment_samples = int(round(cfg.model.test_length * audio_samples_per_frame))

    text_global, text_token = load_panto_condition(rep, device)
    speaker_id = torch.full((1,), int(args.speaker_id), dtype=torch.long, device=device)
    speaker_id = torch.zeros_like(speaker_id)

    total_audio_length = audio_tensor.shape[1]
    num_segments = total_audio_length // segment_samples
    remainder = total_audio_length % segment_samples

    motions, expressions, trans_list = [], [], []
    for seg_idx in range(num_segments):
        start = seg_idx * segment_samples
        end = start + segment_samples
        audio_segment = audio_tensor[:, start:end]
        all_motion, expression = model.inference(
            audio=audio_segment,
            speaker_id=speaker_id,
            num_frames=cfg.model.test_length,
            text_global_embedding=text_global,
            text_token_embedding=text_token,
            emotion_id=torch.tensor([emotion_id_from_raw(args.emotion)], dtype=torch.long, device=device),
            guidance_scale=args.guidance_scale,
            ddim_steps=args.ddim_steps,
            ddim_eta=args.ddim_eta,
        )
        motions.append(all_motion[:, :, :cfg.model.motion_dim])
        trans_list.append(all_motion[:, :, cfg.model.motion_dim:cfg.model.motion_dim + cfg.model.trans_dim])
        expressions.append(expression)

    if remainder > 0 or not motions:
        start = num_segments * segment_samples
        audio_segment = audio_tensor[:, start:]
        original_len = audio_segment.shape[1]
        if original_len == 0:
            original_len = min(total_audio_length, segment_samples)
            audio_segment = audio_tensor[:, -original_len:]
        audio_segment = torch.nn.functional.pad(audio_segment, (0, max(0, segment_samples - original_len)))
        all_motion, expression = model.inference(
            audio=audio_segment,
            speaker_id=speaker_id,
            num_frames=cfg.model.test_length,
            text_global_embedding=text_global,
            text_token_embedding=text_token,
            emotion_id=torch.tensor([emotion_id_from_raw(args.emotion)], dtype=torch.long, device=device),
            guidance_scale=args.guidance_scale,
            ddim_steps=args.ddim_steps,
            ddim_eta=args.ddim_eta,
        )
        real_frames = max(1, min(cfg.model.test_length, int(round(original_len / audio_samples_per_frame))))
        motions.append(all_motion[:, :real_frames, :cfg.model.motion_dim])
        trans_list.append(all_motion[:, :real_frames, cfg.model.motion_dim:cfg.model.motion_dim + cfg.model.trans_dim])
        expressions.append(expression[:, :real_frames])

    motion_pred = torch.cat(motions, dim=1)
    expr_pred = torch.cat(expressions, dim=1)
    trans_pred = torch.cat(trans_list, dim=1)
    return motion_pred, expr_pred, trans_pred


def main():
    args = parse_args()
    set_seed(args.seed)
    cfg = OmegaConf.load(args.config)
    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")

    emotion_id = emotion_id_from_raw(args.emotion)
    emotion_name = EMOTION_NAME.get(emotion_id, str(emotion_id))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rep_dir = Path(args.representative_dir) if args.representative_dir else output_dir / "representatives"

    print("Loading Panto-style centroid KET representatives...")
    reps = get_panto_centroid_representatives(
        args.train_global_dir,
        args.train_token_dir,
        args.metadata,
        args.split_csv,
        "2",
        args.train_split,
        args.exclude_split_type,
    )
    write_panto_representatives(rep_dir, reps)
    print_panto_representatives(reps)
    rep = reps[emotion_id]

    print("Loading model checkpoint...")
    model = build_model(cfg, device)
    load_checkpoint(model, args.ckpt_path)

    print(f"Running inference: audio={args.audio_path}, target_emotion={emotion_name}")
    motion_pred, expr_pred, trans_pred = infer_one_audio(cfg, model, device, args, rep)
    frames = motion_pred.shape[1]

    output_name = args.output_name
    if output_name is None:
        output_name = f"{Path(args.audio_path).stem}_{emotion_name}.npz"
    if not output_name.endswith(".npz"):
        output_name += ".npz"
    out_path = output_dir / output_name

    beat_format_save(
        str(out_path),
        motion_pred.cpu().numpy().reshape(frames, -1),
        upsample=30 // cfg.model.pose_fps,
        expressions=expr_pred.cpu().numpy().reshape(frames, -1),
        trans=trans_pred.cpu().numpy().reshape(frames, -1),
    )

    manifest = {
        "audio_path": str(Path(args.audio_path).resolve()),
        "output_path": str(out_path.resolve()),
        "target_emotion_id": emotion_id,
        "target_emotion_name": emotion_name,
        "source_train_id": rep["source_train_id"],
        "source_global_path": rep["source_global_path"],
        "source_token_path": rep["source_token_path"],
        "source_text": rep["source_text"],
        "config": args.config,
        "ckpt_path": args.ckpt_path,
        "ddim_steps": args.ddim_steps,
        "ddim_eta": args.ddim_eta,
        "guidance_scale": args.guidance_scale,
        "frames": int(frames),
    }
    manifest_path = out_path.with_suffix(".json")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved npz: {out_path}")
    print(f"Saved manifest: {manifest_path}")


if __name__ == "__main__":
    main()
