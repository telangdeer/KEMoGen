#!/usr/bin/env python
"""Generate a KEMoGen NPZ from one audio file and user-provided KET text."""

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

from inference.encode_ket_text_clip import encode_ket_text
from inference.kemogen_window_infer_eval import (
    blend_two_segments,
    build_model,
    compute_segment_starts,
    crop_to_frames,
    load_checkpoint,
    maybe_denorm_expression,
    repo_path,
    set_global_seed,
)
from utils.motion_io import beat_format_save


DEFAULT_CONFIG = "./configs/old_ablations/KEMoGen_old_full.yaml"
DEFAULT_CHECKPOINT = (
    "./outputs/KEMoGen_old_full_20260716-1808/checkpoints/"
    "val_generated_best/pytorch_model.bin"
)
DEFAULT_GT_TEMPLATE = "./BEAT2/beat_english_v2.0.0/smplxflame_30/2_scott_0_1_1.npz"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", required=True, help="Input audio file.")
    text_source = parser.add_mutually_exclusive_group(required=True)
    text_source.add_argument("--ket_text", help="KET description supplied directly.")
    text_source.add_argument("--ket_text_file", help="UTF-8 file containing one KET description.")
    parser.add_argument("--model_module", default="models.KEMoGen_old")
    parser.add_argument("--model_class", default="DiT")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--clip_path", default="./ckpt/CLIP")
    parser.add_argument(
        "--gt_template_npz",
        default=DEFAULT_GT_TEMPLATE,
        help="SMPL-X template NPZ whose 300-D betas define the generated body shape.",
    )
    parser.add_argument("--output_root", default="./outputs/infer/text_ket")
    parser.add_argument("--output_name", default=None)
    parser.add_argument("--gpu", default="7")
    parser.add_argument("--seed", type=int, default=8013)
    parser.add_argument("--speaker_id", type=int, default=0)
    parser.add_argument("--emotion_id", type=int, choices=range(8), default=0)
    parser.add_argument("--ddim_steps", type=int, default=400)
    parser.add_argument("--ddim_eta", type=float, default=0.3)
    parser.add_argument("--guidance_scale", type=float, default=1.0)
    parser.add_argument("--overlap_frames", type=int, default=30)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_ket_text(args):
    if args.ket_text is not None:
        text = args.ket_text
        source = "command_line"
    else:
        path = Path(args.ket_text_file).expanduser().resolve()
        text = path.read_text(encoding="utf-8")
        source = str(path)
    text = text.strip()
    if not text:
        raise ValueError("KET text is empty.")
    return text, source


def validate_ket_config(cfg):
    ablation = getattr(cfg, "ablation", {})
    if not getattr(ablation, "use_ket", True):
        raise ValueError("The selected config has use_ket=False, so KET text would be ignored.")
    if getattr(ablation, "use_label_as_ket", False):
        raise ValueError("The selected config uses discrete labels instead of CLIP KET features.")


def load_template_betas(template_path):
    template_path = Path(template_path).expanduser().resolve()
    if not template_path.is_file():
        raise FileNotFoundError(f"GT template NPZ not found: {template_path}")
    with np.load(template_path, allow_pickle=True) as data:
        if "betas" not in data:
            raise KeyError(f"Template has no betas field: {template_path}")
        betas = np.asarray(data["betas"], dtype=np.float32).reshape(-1)
    if betas.size != 300:
        raise ValueError(f"Expected 300 template betas, got {betas.shape}")
    if not np.isfinite(betas).all():
        raise ValueError(f"Template betas contain non-finite values: {template_path}")
    return betas, template_path


def call_model_inference(model, **kwargs):
    accepted = inspect.signature(model.inference).parameters
    call_args = {key: value for key, value in kwargs.items() if key in accepted}
    result = model.inference(**call_args)
    if isinstance(result, tuple):
        if len(result) != 2:
            raise RuntimeError(f"Expected two inference outputs, got {len(result)}")
        return result
    return result, None


@torch.no_grad()
def infer_audio(cfg, model, device, audio_path, text_global, text_token, args):
    fps = int(cfg.model.pose_fps)
    audio_sr = int(cfg.model.audio_sr)
    window_frames = int(cfg.model.test_length)
    overlap_frames = int(args.overlap_frames)
    stride_frames = window_frames - overlap_frames
    if stride_frames <= 0:
        raise ValueError("overlap_frames must be smaller than the model test_length")

    audio, _ = librosa.load(str(audio_path), sr=audio_sr, mono=True)
    if audio.size == 0 or not np.isfinite(audio).all():
        raise ValueError(f"Invalid audio: {audio_path}")
    audio_tensor = torch.from_numpy(audio).float().unsqueeze(0).to(device)
    samples_per_frame = audio_sr / fps
    target_frames = int(np.ceil(len(audio) / samples_per_frame))
    window_audio_len = int(round(window_frames * samples_per_frame))
    stride_audio_len = int(round(stride_frames * samples_per_frame))
    starts = compute_segment_starts(len(audio), window_audio_len, stride_audio_len)

    speaker_id = torch.tensor([args.speaker_id], dtype=torch.long, device=device)
    emotion_id = torch.tensor([args.emotion_id], dtype=torch.long, device=device)
    merged_motion = merged_expression = merged_trans = None

    for index, audio_start in enumerate(starts, 1):
        segment = audio_tensor[:, audio_start:audio_start + window_audio_len]
        if segment.shape[1] < window_audio_len:
            segment = torch.nn.functional.pad(segment, (0, window_audio_len - segment.shape[1]))
        print(f"[INFO] Window {index}/{len(starts)}")
        all_motion, expression = call_model_inference(
            model,
            audio=segment,
            speaker_id=speaker_id,
            num_frames=window_frames,
            text_global_embedding=text_global,
            text_token_embedding=text_token,
            emotion_id=emotion_id,
            guidance_scale=args.guidance_scale,
            ddim_steps=args.ddim_steps,
            ddim_eta=args.ddim_eta,
        )
        if expression is not None:
            expression = maybe_denorm_expression(cfg, expression)
        motion = all_motion[:, :, : int(cfg.model.motion_dim)]
        trans_start = int(cfg.model.motion_dim)
        trans_end = trans_start + int(cfg.model.trans_dim)
        trans = all_motion[:, :, trans_start:trans_end]
        merged_motion, merged_expression, merged_trans = blend_two_segments(
            merged_motion,
            merged_expression,
            merged_trans,
            motion,
            expression,
            trans,
            overlap_frames,
        )

    return (*crop_to_frames(
        merged_motion,
        merged_expression,
        merged_trans,
        target_frames,
    ), audio_sr, fps, len(starts))


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    set_global_seed(args.seed)

    audio_path = Path(args.audio).expanduser().resolve()
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio not found: {audio_path}")
    ket_text, ket_text_source = read_ket_text(args)
    template_betas, template_path = load_template_betas(args.gt_template_npz)
    cfg = OmegaConf.load(repo_path(args.config))
    validate_ket_config(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    output_name = args.output_name or audio_path.stem
    run_name = f"{output_name}_seed{args.seed}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = repo_path(args.output_root) / run_name
    if run_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output exists: {run_dir}")
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)

    print(f"[INFO] Device: {device}")
    print(f"[INFO] Audio: {audio_path}")
    print(f"[INFO] Model: {args.model_module}.{args.model_class}")
    print(f"[INFO] Config: {repo_path(args.config)}")
    print(f"[INFO] Checkpoint: {repo_path(args.checkpoint)}")
    print(f"[INFO] GT body template: {template_path}")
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

    model = build_model(cfg, device, args.model_module, args.model_class)
    load_checkpoint(model, args.checkpoint)
    started = time.time()
    motion, expression, trans, audio_sr, fps, num_windows = infer_audio(
        cfg,
        model,
        device,
        audio_path,
        text_global,
        text_token,
        args,
    )
    frames = motion.shape[1]
    output_npz = run_dir / f"{output_name}.npz"
    beat_format_save(
        str(output_npz),
        motion[0].detach().cpu().numpy().reshape(frames, -1),
        betas=np.repeat(template_betas[None, :], frames, axis=0),
        upsample=30 // fps,
        expressions=(
            expression[0].detach().cpu().numpy().reshape(frames, -1)
            if expression is not None else None
        ),
        trans=trans[0].detach().cpu().numpy().reshape(frames, -1) if trans is not None else None,
    )
    with np.load(output_npz, allow_pickle=True) as saved:
        np.testing.assert_array_equal(saved["betas"], template_betas)

    metadata = {
        "audio_path": str(audio_path),
        "ket_text": ket_text,
        "ket_text_source": ket_text_source,
        "ket_untruncated_token_count": token_count,
        "ket_was_truncated": token_count > 77,
        "model_module": args.model_module,
        "model_class": args.model_class,
        "config": str(repo_path(args.config).resolve()),
        "checkpoint": str(repo_path(args.checkpoint).resolve()),
        "clip_path": str(repo_path(args.clip_path).resolve()),
        "gt_template_npz": str(template_path),
        "body_betas_shape": list(template_betas.shape),
        "seed": args.seed,
        "speaker_id": args.speaker_id,
        "emotion_id": args.emotion_id,
        "ddim_steps": args.ddim_steps,
        "ddim_eta": args.ddim_eta,
        "guidance_scale": args.guidance_scale,
        "overlap_frames": args.overlap_frames,
        "num_windows": num_windows,
        "source_audio_sample_rate": audio_sr,
        "model_fps": fps,
        "output_frames": frames * (30 // fps),
        "output_npz": str(output_npz.resolve()),
        "elapsed_seconds": time.time() - started,
    }
    (run_dir / "run.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    latest = repo_path(args.output_root) / "latest_run_dir.txt"
    latest.parent.mkdir(parents=True, exist_ok=True)
    latest.write_text(str(run_dir.resolve()) + "\n", encoding="utf-8")

    print(f"[DONE] NPZ: {output_npz.resolve()}")
    print(f"[DONE] Body shape copied from: {template_path}")
    print(f"[DONE] Frames: {metadata['output_frames']}, windows: {num_windows}")
    print(f"[DONE] Run metadata: {(run_dir / 'run.json').resolve()}")
    if token_count > 77:
        print(f"[WARN] KET text was truncated from {token_count} to 77 CLIP tokens.")


if __name__ == "__main__":
    main()
