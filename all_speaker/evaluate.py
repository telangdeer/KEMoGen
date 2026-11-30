#!/usr/bin/env python
"""Combine EMAGE metrics with SemTalk LVD for an AllSpeaker prediction folder."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_dir", required=True)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--meta_json", default="./all_speaker/data/beat2_s80_l250_all_speakers.json")
    parser.add_argument("--beat2_root", default="./BEAT2/beat_english_v2.0.0")
    parser.add_argument("--gpu", default="0")
    parser.add_argument(
        "--emotion_classifier_ckpt",
        default=None,
        help="AllSpeaker MotionEmotionClassifier checkpoint. Uses the evaluator default when omitted.",
    )
    return parser.parse_args()


def run(command, env):
    print("[RUN]", " ".join(map(str, command)))
    subprocess.run([str(x) for x in command], check=True, cwd=REPO_ROOT, env=env)


def main():
    args = parse_args()
    pred_dir = Path(args.pred_dir).resolve()
    output_dir = Path(args.output_dir).resolve() if args.output_dir else pred_dir / "evaluation"
    emage_dir = output_dir / "emage"
    semtalk_dir = output_dir / "semtalk_lvd"
    output_dir.mkdir(parents=True, exist_ok=True)
    gt_dir = Path(args.beat2_root) / "smplxflame_30"

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = args.gpu
    env["PYTHONPATH"] = f".:{env.get('PYTHONPATH', '')}"

    emage_command = [
        sys.executable,
        REPO_ROOT / "test_ket_inference_pipeline/evaluate_npz_folder.py",
        "--pred_dir", pred_dir,
        "--output_dir", emage_dir,
        "--meta_json", args.meta_json,
        "--beat2_root", args.beat2_root,
        "--gt_dir", gt_dir,
        "--gpu", "0",
    ]
    if args.emotion_classifier_ckpt:
        emage_command.extend(["--emotion_classifier_ckpt", args.emotion_classifier_ckpt])
    run(emage_command, env)

    run([
        sys.executable,
        REPO_ROOT / "test_ket_inference_pipeline/sem_metric.py",
        "--pred_dir", pred_dir,
        "--output_dir", semtalk_dir,
        "--gt_dir", gt_dir,
        "--beat2_root", args.beat2_root,
        "--gpu", "0",
        "--no_fgd",
        "--no_emotion_acc",
        "--no_bc",
        "--no_div",
    ], env)

    with open(emage_dir / "metrics.json", "r", encoding="utf-8") as f:
        emage = json.load(f)
    with open(semtalk_dir / "metrics.json", "r", encoding="utf-8") as f:
        semtalk = json.load(f)

    combined = {
        "fgd": emage["fgd"],
        "bc": emage["bc"],
        "div": emage["div"],
        "mse": emage["mse"],
        "lvd": semtalk["lvd"],
        "emotion_acc": emage["emotion_acc"],
        "num_predictions": emage["num_predictions"],
        "num_matched": emage["num_matched"],
        "num_failed_emage": emage["num_failed"],
        "num_failed_semtalk": semtalk["num_failed"],
        "metric_protocol": {
            "fgd": "EMAGE",
            "bc": "EMAGE sigma=0.3 order=7",
            "div": "EMAGE L1div",
            "mse": "EMAGE MSEFace",
            "lvd": "SemTalk/KEMoGen semantic lvel",
            "emotion_acc": "EMAGE MotionEmotionClassifier window-level",
        },
        "emotion_classifier_ckpt": args.emotion_classifier_ckpt or emage.get("emotion_classifier_ckpt"),
        "emage_metrics_json": str((emage_dir / "metrics.json").resolve()),
        "semtalk_metrics_json": str((semtalk_dir / "metrics.json").resolve()),
    }
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2, ensure_ascii=False)
    with open(output_dir / "result.txt", "w", encoding="utf-8") as f:
        f.write("====== KEMoGen AllSpeaker Mixed-Protocol Evaluation ======\n")
        for key in ["fgd", "bc", "div", "mse", "lvd", "emotion_acc"]:
            f.write(f"{key}: {combined[key]}\n")
        f.write("\nFGD/BC/DIV/MSE/EmoAcc: EMAGE protocol\n")
        f.write("LVD: SemTalk protocol\n")
        f.write(f"num_predictions: {combined['num_predictions']}\n")
        f.write(f"num_matched: {combined['num_matched']}\n")
        f.write(f"num_failed_emage: {combined['num_failed_emage']}\n")
        f.write(f"num_failed_semtalk: {combined['num_failed_semtalk']}\n")

    print(json.dumps(combined, indent=2, ensure_ascii=False))
    print(f"Saved combined metrics: {output_dir / 'result.txt'}")


if __name__ == "__main__":
    main()
