#!/usr/bin/env python
"""Encode user-provided KET text into KEMoGen-compatible CLIP features."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from transformers import CLIPTextModel, CLIPTokenizer


REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="KET text supplied directly on the command line.")
    source.add_argument("--text_file", help="UTF-8 text file containing one KET description.")
    parser.add_argument("--id", default="custom_ket", help="Output file prefix.")
    parser.add_argument("--clip_path", default=str(REPO_ROOT / "ckpt/CLIP"))
    parser.add_argument("--output_dir", default=str(REPO_ROOT / "outputs/infer/custom_ket"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max_length", type=int, default=77)
    return parser.parse_args()


def load_text(args):
    if args.text is not None:
        text = args.text
        source = "command_line"
    else:
        text_path = Path(args.text_file).expanduser().resolve()
        text = text_path.read_text(encoding="utf-8")
        source = str(text_path)
    text = text.strip()
    if not text:
        raise ValueError("KET text is empty.")
    return text, source


def encode_ket_text(text, clip_path, device, max_length=77):
    """Return raw CLIP pooled/token features using the training-time protocol."""
    if max_length != 77:
        raise ValueError("KEMoGen was trained with max_length=77; changing it is incompatible.")
    clip_path = Path(clip_path).expanduser().resolve()
    if not clip_path.exists():
        raise FileNotFoundError(f"CLIP checkpoint not found: {clip_path}")

    tokenizer = CLIPTokenizer.from_pretrained(str(clip_path), local_files_only=True)
    text_encoder = CLIPTextModel.from_pretrained(str(clip_path), local_files_only=True).to(device)
    text_encoder.eval()
    untruncated_ids = tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"]
    inputs = tokenizer(
        text,
        padding="max_length",
        max_length=max_length,
        truncation=True,
        return_tensors="pt",
    ).to(device)
    with torch.inference_mode():
        outputs = text_encoder(**inputs)
        token_embedding = outputs.last_hidden_state[0].float().cpu().numpy()
        global_embedding = outputs.pooler_output[0].float().cpu().numpy()
    return global_embedding, token_embedding, len(untruncated_ids)


def main():
    args = parse_args()
    text, text_source = load_text(args)
    clip_path = Path(args.clip_path).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    global_embedding, token_embedding, untruncated_token_count = encode_ket_text(
        text,
        clip_path,
        device,
        max_length=args.max_length,
    )
    was_truncated = untruncated_token_count > args.max_length

    if global_embedding.shape != (512,):
        raise RuntimeError(f"Expected global embedding [512], got {global_embedding.shape}")
    if token_embedding.shape != (77, 512):
        raise RuntimeError(f"Expected token embedding [77, 512], got {token_embedding.shape}")
    if not np.isfinite(global_embedding).all() or not np.isfinite(token_embedding).all():
        raise RuntimeError("CLIP produced non-finite features.")

    global_path = output_dir / f"{args.id}_global.npy"
    token_path = output_dir / f"{args.id}_token.npy"
    metadata_path = output_dir / f"{args.id}_metadata.json"
    np.save(global_path, global_embedding.astype(np.float32, copy=False))
    np.save(token_path, token_embedding.astype(np.float32, copy=False))

    metadata = {
        "id": args.id,
        "text": text,
        "text_source": text_source,
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "clip_path": str(clip_path),
        "max_length": args.max_length,
        "untruncated_token_count": untruncated_token_count,
        "was_truncated": was_truncated,
        "global_embedding": str(global_path),
        "global_shape": list(global_embedding.shape),
        "token_embedding": str(token_path),
        "token_shape": list(token_embedding.shape),
        "normalized": False,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"KET text: {text}")
    print(f"Device: {device}")
    print(f"Global embedding: {global_path} {global_embedding.shape}")
    print(f"Token embedding: {token_path} {token_embedding.shape}")
    print(f"Metadata: {metadata_path}")
    if was_truncated:
        print(
            f"[WARN] Text has {untruncated_token_count} CLIP tokens and was truncated to "
            f"{args.max_length}. Shorten the KET description to preserve all semantics."
        )


if __name__ == "__main__":
    main()
