# -*- coding: utf-8 -*-
"""
Run KEMoGen_old full checkpoint inference with Panto-style speaker2 KET representatives.

Panto-style representative selection here means:
  1. group speaker2 train KET CLIP global embeddings by emotion;
  2. L2-normalize embeddings;
  3. compute one centroid per emotion;
  4. select the real train sample nearest to that centroid;
  5. use that emotion representative for every test video of the same emotion.

Default checkpoint:
  ./outputs/KEMoGen_old_full_20260630-1654/checkpoints/last.bin

Example:
  CUDA_VISIBLE_DEVICES=4 python test_old_full_panto_centroid_ket.py \
    --ddim_steps 400 --ddim_eta 0.3 --guidance_scale 1
"""

import argparse
import csv
import json
import os
import random
import shutil
import time
from datetime import datetime
from pathlib import Path

import librosa
import numpy as np
import torch
from omegaconf import OmegaConf
from tqdm import tqdm

from models import KEMoGen_old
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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="./configs/old_ablations/KEMoGen_old_full.yaml")
    parser.add_argument("--ckpt_path", type=str, default="./outputs/KEMoGen_old_full_20260630-1654/checkpoints/last/pytorch_model.bin")
    parser.add_argument("--output_dir", type=str, default="./outputs/KEMoGen_old_full_20260630-1654/panto_centroid_ket_test")
    parser.add_argument("--test_meta_json", action="append", default=None, help="Optional test meta json; defaults to cfg.data.test_meta_paths.")
    parser.add_argument("--split_name", type=str, default="test")
    parser.add_argument("--speaker", type=str, default="2", help="Speaker prefix used for representative selection and test filtering.")
    parser.add_argument("--train_split", type=str, default="train")
    parser.add_argument("--exclude_split_type", type=str, default="additional")
    parser.add_argument("--split_csv", type=str, default="./BEAT2/beat_english_v2.0.0/train_test_split.csv")
    parser.add_argument("--train_global_dir", type=str, default="./datasets/clip_embeddings_global_ket")
    parser.add_argument("--train_token_dir", type=str, default="./datasets/clip_embeddings_token_ket")
    parser.add_argument("--metadata", type=str, default="./datasets/clip_ket_visualization/clip_ket_metadata.csv")
    parser.add_argument("--representative_dir", type=str, default=None, help="Where to save selected representative csv/json. Defaults inside output_dir.")
    parser.add_argument("--ddim_steps", type=int, default=400)
    parser.add_argument("--ddim_eta", type=float, default=0.3)
    parser.add_argument("--guidance_scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=8013)
    parser.add_argument("--max_sequences", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def set_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def load_test_list(cfg, test_meta_json, split_name, speaker, max_sequences):
    paths = test_meta_json or list(cfg.data.test_meta_paths)
    data = []
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            data.extend(json.load(f))
    result = []
    seen = set()
    for item in data:
        if item.get("mode") != split_name:
            continue
        video_id = str(item.get("video_id", ""))
        if not video_id or video_id in seen or not speaker_matches(video_id, speaker):
            continue
        seen.add(video_id)
        result.append(item)
        if max_sequences is not None and len(result) >= max_sequences:
            break
    return result


def build_old_model(cfg, device):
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
def run_inference(cfg, model, device, test_list, reps, save_path, args):
    save_path = Path(save_path)
    save_path.mkdir(parents=True, exist_ok=True)
    manifest = []
    total_frames = 0
    start_time = time.time()
    audio_samples_per_frame = cfg.model.audio_sr / cfg.model.pose_fps
    audio_segment_length = int(round(cfg.model.test_length * audio_samples_per_frame))

    for test_file in tqdm(test_list, desc="Panto-centroid KET inference"):
        video_id = test_file["video_id"]
        emotion_id = emotion_id_from_raw(test_file["emotion"])
        rep = reps[emotion_id]
        text_global, text_token = load_panto_condition(rep, device)
        speaker_id = torch.zeros(1, dtype=torch.long, device=device)

        audio, _ = librosa.load(test_file["audio_path"], sr=cfg.model.audio_sr)
        audio_tensor = torch.from_numpy(audio).float().unsqueeze(0).to(device)
        total_audio_length = audio_tensor.shape[1]
        num_segments = total_audio_length // audio_segment_length
        remainder = total_audio_length % audio_segment_length

        motions, expressions, trans_list = [], [], []
        for seg_idx in range(num_segments):
            start = seg_idx * audio_segment_length
            end = start + audio_segment_length
            audio_segment = audio_tensor[:, start:end]
            all_motion, expression = model.inference(
                audio=audio_segment,
                speaker_id=speaker_id,
                num_frames=cfg.model.test_length,
                text_global_embedding=text_global,
                text_token_embedding=text_token,
                emotion_id=torch.tensor([emotion_id], dtype=torch.long, device=device),
                guidance_scale=args.guidance_scale,
                ddim_steps=args.ddim_steps,
                ddim_eta=args.ddim_eta,
            )
            motions.append(all_motion[:, :, :cfg.model.motion_dim])
            trans_list.append(all_motion[:, :, cfg.model.motion_dim:cfg.model.motion_dim + cfg.model.trans_dim])
            expressions.append(expression)

        if remainder > 0:
            start = num_segments * audio_segment_length
            audio_segment = audio_tensor[:, start:]
            original_len = audio_segment.shape[1]
            audio_segment = torch.nn.functional.pad(audio_segment, (0, audio_segment_length - original_len))
            all_motion, expression = model.inference(
                audio=audio_segment,
                speaker_id=speaker_id,
                num_frames=cfg.model.test_length,
                text_global_embedding=text_global,
                text_token_embedding=text_token,
                emotion_id=torch.tensor([emotion_id], dtype=torch.long, device=device),
                guidance_scale=args.guidance_scale,
                ddim_steps=args.ddim_steps,
                ddim_eta=args.ddim_eta,
            )
            real_frames = max(1, min(cfg.model.test_length, int(round(original_len / audio_samples_per_frame))))
            motions.append(all_motion[:, :real_frames, :cfg.model.motion_dim])
            trans_list.append(all_motion[:, :real_frames, cfg.model.motion_dim:cfg.model.motion_dim + cfg.model.trans_dim])
            expressions.append(expression[:, :real_frames])

        motion_pred = torch.cat(motions, dim=1) if motions else torch.zeros(1, 0, cfg.model.motion_dim, device=device)
        expr_pred = torch.cat(expressions, dim=1) if expressions else torch.zeros(1, 0, cfg.model.expression_dim, device=device)
        trans_pred = torch.cat(trans_list, dim=1) if trans_list else torch.zeros(1, 0, cfg.model.trans_dim, device=device)
        frames = motion_pred.shape[1]
        out_path = save_path / f"{video_id}_output.npz"
        beat_format_save(
            str(out_path),
            motion_pred.cpu().numpy().reshape(frames, -1),
            upsample=30 // cfg.model.pose_fps,
            expressions=expr_pred.cpu().numpy().reshape(frames, -1),
            trans=trans_pred.cpu().numpy().reshape(frames, -1),
        )
        manifest.append({
            "video_id": video_id,
            "emotion_id": emotion_id,
            "emotion_name": EMOTION_NAME.get(emotion_id, str(emotion_id)),
            "audio_path": test_file["audio_path"],
            "motion_path": str(out_path),
            "source_train_id": rep["source_train_id"],
            "source_text": rep["source_text"],
            "source_global_path": rep["source_global_path"],
            "source_token_path": rep["source_token_path"],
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
    print(f"Generated {total_frames / cfg.model.pose_fps:.2f}s motion in {time.time() - start_time:.2f}s")


def main():
    args = parse_args()
    set_seed(args.seed)
    cfg = OmegaConf.load(args.config)
    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")

    run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = Path(args.output_dir) / f"seed{args.seed}_{run_name}"
    if save_path.exists() and args.overwrite:
        shutil.rmtree(save_path)
    save_path.mkdir(parents=True, exist_ok=True)

    print("Loading Panto-style centroid KET representatives...")
    reps = get_panto_centroid_representatives(
        args.train_global_dir,
        args.train_token_dir,
        args.metadata,
        args.split_csv,
        args.speaker,
        args.train_split,
        args.exclude_split_type,
    )
    rep_dir = Path(args.representative_dir) if args.representative_dir else save_path / "representatives"
    write_panto_representatives(rep_dir, reps)
    print_panto_representatives(reps)

    print("Loading model checkpoint...")
    model = build_old_model(cfg, device)
    load_checkpoint(model, args.ckpt_path)

    test_list = load_test_list(cfg, args.test_meta_json, args.split_name, args.speaker, args.max_sequences)
    if not test_list:
        raise RuntimeError("No test sequences found. Check config/test_meta_json/split_name/speaker.")
    with open(save_path / "run_args.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)
    OmegaConf.save(cfg, save_path / "config.yaml")

    run_inference(cfg, model, device, test_list, reps, save_path, args)
    latest_file = Path(args.output_dir) / "latest_run_dir.txt"
    latest_file.parent.mkdir(parents=True, exist_ok=True)
    latest_file.write_text(str(save_path.resolve()) + "\n", encoding="utf-8")
    print(f"Latest run dir written to {latest_file}: {save_path.resolve()}")


if __name__ == "__main__":
    main()
