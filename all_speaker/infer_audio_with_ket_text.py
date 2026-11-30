#!/usr/bin/env python
"""Infer one audio with an AllSpeaker checkpoint and user-provided KET text."""

import argparse
import inspect
import json
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import librosa
import numpy as np
import torch
from omegaconf import OmegaConf


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from all_speaker.infer import build_model
from inference.encode_ket_text_clip import encode_ket_text
from inference.kemogen_window_infer_eval import (
    blend_two_segments,
    compute_segment_starts,
    crop_to_frames,
    maybe_denorm_expression,
    repo_path,
    set_global_seed,
)
from utils.motion_io import beat_format_save


DEFAULT_CHECKPOINT = (
    "./all_speaker/outputs/config_20260922-0253/checkpoints/step_185000.bin"
)
DEFAULT_GT_TEMPLATE = "./BEAT2/beat_english_v2.0.0/smplxflame_30/2_scott_0_1_1.npz"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", required=True)
    text_source = parser.add_mutually_exclusive_group(required=True)
    text_source.add_argument("--ket_text")
    text_source.add_argument("--ket_text_file")
    parser.add_argument("--config", default="./all_speaker/config.yaml")
    parser.add_argument("--ckpt_path", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--clip_path", default="./ckpt/CLIP")
    parser.add_argument("--gt_template_npz", default=DEFAULT_GT_TEMPLATE)
    parser.add_argument("--output_root", default="./all_speaker/results/text_ket")
    parser.add_argument("--output_name", default=None)
    parser.add_argument(
        "--speaker",
        type=int,
        default=2,
        help="Raw BEAT speaker id. It is mapped to the AllSpeaker embedding index.",
    )
    parser.add_argument("--emotion_id", type=int, choices=range(8), default=0)
    parser.add_argument("--gpu", default="7")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--ddim_steps", type=int, default=400)
    parser.add_argument("--ddim_eta", type=float, default=0.3)
    parser.add_argument("--guidance_scale", type=float, default=1.0)
    parser.add_argument("--overlap_frames", type=int, default=30)
    parser.add_argument(
        "--trans_mode", choices=["static", "model"], default="static",
        help="static: template-shape standing offset; model: predicted translation.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_ket_text(args):
    if args.ket_text is not None:
        text, source = args.ket_text, "command_line"
    else:
        path = Path(args.ket_text_file).expanduser().resolve()
        text, source = path.read_text(encoding="utf-8"), str(path)
    text = text.strip()
    if not text:
        raise ValueError("KET text is empty")
    return text, source


def load_template_betas(path):
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"GT template not found: {path}")
    with np.load(path, allow_pickle=True) as data:
        if "betas" not in data:
            raise KeyError(f"Template has no betas: {path}")
        betas = np.asarray(data["betas"], dtype=np.float32).reshape(-1)
    if betas.shape != (300,) or not np.isfinite(betas).all():
        raise ValueError(f"Expected finite template betas [300], got {betas.shape}")
    return betas, path


def get_speaker_index(raw_speaker, cfg):
    speaker_ids = [int(value) for value in cfg.model.speaker_ids]
    if raw_speaker not in speaker_ids:
        raise ValueError(
            f"Speaker {raw_speaker} is not in the AllSpeaker training set: {speaker_ids}"
        )
    return speaker_ids.index(raw_speaker)


def validate_config(cfg):
    if not getattr(cfg.ablation, "use_ket", True):
        raise ValueError("Selected config has use_ket=False; custom KET text would be ignored")
    if getattr(cfg.ablation, "use_label_as_ket", False):
        raise ValueError("Selected config uses discrete emotion labels instead of CLIP KET")


def call_model(model, **kwargs):
    accepted = inspect.signature(model.inference).parameters
    result = model.inference(**{key: value for key, value in kwargs.items() if key in accepted})
    if not isinstance(result, tuple) or len(result) != 2:
        raise RuntimeError("AllSpeaker model must return (all_motion, expression)")
    return result


@torch.no_grad()
def generate(cfg, model, audio_path, text_global, text_token, speaker_index, args, device):
    fps = int(cfg.model.pose_fps)
    sample_rate = int(cfg.model.audio_sr)
    window_frames = int(cfg.model.test_length)
    stride_frames = window_frames - args.overlap_frames
    if stride_frames <= 0:
        raise ValueError("overlap_frames must be smaller than model.test_length")

    audio, _ = librosa.load(str(audio_path), sr=sample_rate, mono=True)
    if audio.size == 0 or not np.isfinite(audio).all():
        raise ValueError(f"Invalid audio: {audio_path}")
    samples_per_frame = sample_rate / fps
    target_frames = int(np.ceil(len(audio) / samples_per_frame))
    window_samples = int(round(window_frames * samples_per_frame))
    stride_samples = int(round(stride_frames * samples_per_frame))
    starts = compute_segment_starts(len(audio), window_samples, stride_samples)
    waveform = torch.from_numpy(audio).float().unsqueeze(0).to(device)
    speaker = torch.tensor([speaker_index], dtype=torch.long, device=device)
    emotion = torch.tensor([args.emotion_id], dtype=torch.long, device=device)

    merged_motion = merged_expression = merged_trans = None
    for number, start in enumerate(starts, 1):
        chunk = waveform[:, start:start + window_samples]
        if chunk.shape[1] < window_samples:
            chunk = torch.nn.functional.pad(chunk, (0, window_samples - chunk.shape[1]))
        print(f"[INFO] Window {number}/{len(starts)}")
        all_motion, expression = call_model(
            model,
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
        trans_start = int(cfg.model.motion_dim)
        trans_end = trans_start + int(cfg.model.trans_dim)
        motion = all_motion[:, :, :trans_start]
        trans = all_motion[:, :, trans_start:trans_end]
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
    return motion, expression, trans, len(starts), fps, sample_rate


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    set_global_seed(args.seed)

    audio_path = Path(args.audio).expanduser().resolve()
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio not found: {audio_path}")
    ckpt_path = repo_path(args.ckpt_path).resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"AllSpeaker checkpoint not found: {ckpt_path}")
    ket_text, ket_source = read_ket_text(args)
    template_betas, template_path = load_template_betas(args.gt_template_npz)
    cfg = OmegaConf.load(repo_path(args.config))
    validate_config(cfg)
    speaker_index = get_speaker_index(args.speaker, cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    output_name = args.output_name or audio_path.stem
    run_name = f"{output_name}_spk{args.speaker}_seed{args.seed}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = repo_path(args.output_root) / run_name
    if run_dir.exists():
        if not args.overwrite:
            raise FileExistsError(run_dir)
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)

    print(f"[INFO] Device: {device}")
    print(f"[INFO] AllSpeaker checkpoint: {ckpt_path}")
    print(f"[INFO] Speaker: raw={args.speaker}, embedding_index={speaker_index}")
    print(f"[INFO] Scott body template: {template_path}")
    print(f"[INFO] KET text: {ket_text}")

    global_np, token_np, token_count = encode_ket_text(
        ket_text,
        repo_path(args.clip_path),
        device,
        max_length=77,
    )
    np.save(run_dir / "ket_global.npy", global_np.astype(np.float32, copy=False))
    np.save(run_dir / "ket_token.npy", token_np.astype(np.float32, copy=False))
    text_global = torch.from_numpy(global_np).float().unsqueeze(0).to(device)
    text_token = torch.from_numpy(token_np).float().unsqueeze(0).to(device)

    model = build_model(cfg, str(ckpt_path), device)
    started = time.time()
    motion, expression, trans, num_windows, fps, sample_rate = generate(
        cfg,
        model,
        audio_path,
        text_global,
        text_token,
        speaker_index,
        args,
        device,
    )
    frames = motion.shape[1]
    output_npz = run_dir / f"{output_name}.npz"
    beat_format_save(
        str(output_npz),
        motion[0].cpu().numpy().reshape(frames, -1),
        betas=np.repeat(template_betas[None, :], frames, axis=0),
        expressions=expression[0].cpu().numpy().reshape(frames, -1),
        trans=(trans[0].cpu().numpy().reshape(frames, -1)
               if args.trans_mode == "model" else None),
        upsample=30 // fps,
    )
    with np.load(output_npz, allow_pickle=True) as saved:
        np.testing.assert_array_equal(saved["betas"], template_betas)
        if args.trans_mode == "static":
            np.testing.assert_allclose(
                saved["trans"], np.broadcast_to(saved["trans"][:1], saved["trans"].shape)
            )

    metadata = {
        "audio_path": str(audio_path),
        "ket_text": ket_text,
        "ket_text_source": ket_source,
        "ket_untruncated_token_count": token_count,
        "ket_was_truncated": token_count > 77,
        "config": str(repo_path(args.config).resolve()),
        "checkpoint": str(ckpt_path),
        "clip_path": str(repo_path(args.clip_path).resolve()),
        "gt_template_npz": str(template_path),
        "trans_mode": args.trans_mode,
        "trans_source": ("model_prediction" if args.trans_mode == "model"
                         else "beat_format_save_template_rest_foot_midpoint"),
        "speaker_raw_id": args.speaker,
        "speaker_embedding_index": speaker_index,
        "emotion_id": args.emotion_id,
        "seed": args.seed,
        "ddim_steps": args.ddim_steps,
        "ddim_eta": args.ddim_eta,
        "guidance_scale": args.guidance_scale,
        "overlap_frames": args.overlap_frames,
        "num_windows": num_windows,
        "audio_sample_rate": sample_rate,
        "model_fps": fps,
        "output_frames": frames * (30 // fps),
        "output_npz": str(output_npz.resolve()),
        "elapsed_seconds": time.time() - started,
    }
    (run_dir / "run.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    latest = repo_path(args.output_root) / "latest_run_dir.txt"
    latest.parent.mkdir(parents=True, exist_ok=True)
    latest.write_text(str(run_dir.resolve()) + "\n", encoding="utf-8")

    print(f"[DONE] NPZ: {output_npz.resolve()}")
    print(f"[DONE] Frames: {metadata['output_frames']}, windows: {num_windows}")
    print(f"[DONE] Body template: {template_path}")
    print(f"[DONE] Translation mode: {args.trans_mode}")
    if token_count > 77:
        print(f"[WARN] KET was truncated from {token_count} to 77 CLIP tokens")


if __name__ == "__main__":
    main()
