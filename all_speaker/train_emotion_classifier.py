#!/usr/bin/env python
"""Train and audit an AllSpeaker 8-way body-motion emotion classifier."""

import argparse
import csv
import json
import os
import random
import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from all_speaker.emotion_classifier_dataset import AllSpeakerEmotionDataset
from models.MotionEmotionClassifier import MotionEmotionClassifier


EMOTION_NAMES = [
    "neutral", "happiness", "anger", "sadness",
    "contempt", "surprise", "fear", "disgust",
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="./all_speaker/emotion_classifier_config.yaml")
    parser.add_argument("--checkpoint", default=None, help="Evaluate or resume this checkpoint.")
    parser.add_argument("--test_only", action="store_true")
    parser.add_argument("--run_name", default=None)
    parser.add_argument("overrides", nargs=argparse.REMAINDER)
    return parser.parse_args()


def seed_everything(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def confusion_metrics(confusion):
    confusion = confusion.astype(np.int64)
    total = int(confusion.sum())
    accuracy = float(np.trace(confusion) / total) if total else 0.0
    recalls, precisions, f1s = [], [], []
    for i in range(confusion.shape[0]):
        tp = int(confusion[i, i])
        actual = int(confusion[i, :].sum())
        predicted = int(confusion[:, i].sum())
        recall = tp / actual if actual else 0.0
        precision = tp / predicted if predicted else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        recalls.append(recall)
        precisions.append(precision)
        f1s.append(f1)
    return {
        "accuracy": accuracy,
        "balanced_accuracy": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
        "per_class_recall": dict(zip(EMOTION_NAMES, recalls)),
        "per_class_precision": dict(zip(EMOTION_NAMES, precisions)),
        "per_class_f1": dict(zip(EMOTION_NAMES, f1s)),
    }


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    confusion = np.zeros((8, 8), dtype=np.int64)
    loss_sum = 0.0
    sample_count = 0
    for batch in tqdm(loader, desc="Evaluate", leave=False):
        motion = batch["motion"].to(device, non_blocking=True)
        labels = batch["emotion"].to(device, non_blocking=True)
        logits = model(motion)
        loss = criterion(logits, labels)
        predictions = logits.argmax(dim=1)
        for target, prediction in zip(labels.cpu().numpy(), predictions.cpu().numpy()):
            confusion[int(target), int(prediction)] += 1
        loss_sum += float(loss.item()) * labels.numel()
        sample_count += labels.numel()
    metrics = confusion_metrics(confusion)
    metrics["loss"] = loss_sum / max(sample_count, 1)
    metrics["num_samples"] = sample_count
    return metrics, confusion


def save_evaluation(output_dir, split, metrics, confusion):
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = dict(metrics)
    payload["confusion_matrix"] = confusion.tolist()
    (output_dir / f"{split}_metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with open(output_dir / f"{split}_confusion_matrix.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["true/pred"] + EMOTION_NAMES)
        for name, row in zip(EMOTION_NAMES, confusion.tolist()):
            writer.writerow([name] + row)


def build_datasets(cfg):
    common = dict(
        meta_json=cfg.meta_json,
        beat2_root=cfg.beat2_root,
        val_ratio=cfg.val_ratio,
        split_seed=cfg.split_seed,
        window_size=cfg.window_size,
    )
    return {
        split: AllSpeakerEmotionDataset(split=split, **common)
        for split in ("train", "val", "test")
    }


def build_loaders(cfg, datasets):
    sampler = None
    shuffle = True
    if cfg.use_balanced_sampler:
        counts = np.asarray(datasets["train"].class_counts(), dtype=np.float64)
        sample_weights = [1.0 / counts[label] for label in datasets["train"].labels]
        generator = torch.Generator().manual_seed(int(cfg.seed))
        sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True, generator=generator)
        shuffle = False
    train_loader = DataLoader(
        datasets["train"], batch_size=cfg.batch_size, sampler=sampler, shuffle=shuffle,
        num_workers=cfg.num_workers, pin_memory=True, drop_last=True,
    )
    eval_loaders = {
        split: DataLoader(
            datasets[split], batch_size=cfg.batch_size, shuffle=False,
            num_workers=cfg.num_workers, pin_memory=True,
        )
        for split in ("val", "test")
    }
    return train_loader, eval_loaders


def checkpoint_payload(model, optimizer, scheduler, epoch, best_macro_f1, cfg):
    return {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer else None,
        "lr_scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "best_macro_f1": best_macro_f1,
        "config": OmegaConf.to_container(cfg, resolve=True),
        "emotion_names": EMOTION_NAMES,
    }


def main():
    args = parse_args()
    cfg = OmegaConf.load(args.config)
    if args.overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))
    seed_everything(int(cfg.seed))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for classifier training/evaluation.")
    device = torch.device("cuda")

    run_name = args.run_name or datetime.now().strftime("classifier_%Y%m%d-%H%M%S")
    run_dir = Path(cfg.output_dir) / run_name
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, run_dir / "config.yaml")

    datasets = build_datasets(cfg)
    audit = {
        "split_policy": "mode=train split by video_id and emotion; original mode=test held out",
        "original_mode_val_excluded_reason": "the supplied validation partition contains only neutral windows",
        "class_order": EMOTION_NAMES,
        "splits": {
            split: {"windows": len(dataset), "class_counts": dataset.class_counts()}
            for split, dataset in datasets.items()
        },
    }
    (run_dir / "data_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))

    train_loader, eval_loaders = build_loaders(cfg, datasets)
    model = MotionEmotionClassifier(
        input_dim=cfg.input_dim, latent_dim=cfg.latent_dim, num_classes=cfg.num_classes
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(int(cfg.epochs), 1))
    start_epoch, best_macro_f1 = 0, -1.0

    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location=device)
        state = checkpoint.get("model_state_dict", checkpoint)
        state = {key.removeprefix("module."): value for key, value in state.items()}
        model.load_state_dict(state, strict=True)
        if not args.test_only and checkpoint.get("optimizer_state_dict"):
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            if checkpoint.get("lr_scheduler_state_dict"):
                scheduler.load_state_dict(checkpoint["lr_scheduler_state_dict"])
            start_epoch = int(checkpoint.get("epoch", -1)) + 1
            best_macro_f1 = float(checkpoint.get("best_macro_f1", -1.0))

    if not args.test_only:
        history_path = run_dir / "history.csv"
        with open(history_path, "w", newline="", encoding="utf-8") as history_file:
            history = csv.DictWriter(history_file, fieldnames=[
                "epoch", "train_loss", "train_accuracy", "val_loss",
                "val_accuracy", "val_balanced_accuracy", "val_macro_f1", "learning_rate",
            ])
            history.writeheader()
            stale_epochs = 0
            for epoch in range(start_epoch, int(cfg.epochs)):
                model.train()
                confusion = np.zeros((8, 8), dtype=np.int64)
                loss_sum, sample_count = 0.0, 0
                progress = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{cfg.epochs}")
                for batch in progress:
                    motion = batch["motion"].to(device, non_blocking=True)
                    labels = batch["emotion"].to(device, non_blocking=True)
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(motion)
                    loss = criterion(logits, labels)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), float(cfg.max_grad_norm))
                    optimizer.step()
                    predictions = logits.argmax(dim=1)
                    for target, prediction in zip(labels.cpu().numpy(), predictions.cpu().numpy()):
                        confusion[int(target), int(prediction)] += 1
                    loss_sum += float(loss.item()) * labels.numel()
                    sample_count += labels.numel()
                    progress.set_postfix(loss=f"{loss.item():.4f}")

                train_metrics = confusion_metrics(confusion)
                train_loss = loss_sum / max(sample_count, 1)
                val_metrics, val_confusion = evaluate(model, eval_loaders["val"], criterion, device)
                current_lr = optimizer.param_groups[0]["lr"]
                history.writerow({
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "train_accuracy": train_metrics["accuracy"],
                    "val_loss": val_metrics["loss"],
                    "val_accuracy": val_metrics["accuracy"],
                    "val_balanced_accuracy": val_metrics["balanced_accuracy"],
                    "val_macro_f1": val_metrics["macro_f1"],
                    "learning_rate": current_lr,
                })
                history_file.flush()
                print(
                    f"epoch={epoch} train_acc={train_metrics['accuracy']:.4f} "
                    f"val_acc={val_metrics['accuracy']:.4f} "
                    f"val_bal_acc={val_metrics['balanced_accuracy']:.4f} "
                    f"val_macro_f1={val_metrics['macro_f1']:.4f}"
                )
                save_evaluation(run_dir, "val_latest", val_metrics, val_confusion)

                is_best = val_metrics["macro_f1"] > best_macro_f1
                if is_best:
                    best_macro_f1 = val_metrics["macro_f1"]
                    stale_epochs = 0
                else:
                    stale_epochs += 1
                payload = checkpoint_payload(model, optimizer, scheduler, epoch, best_macro_f1, cfg)
                torch.save(payload, checkpoint_dir / "latest_model.pth")
                if is_best:
                    torch.save(payload, checkpoint_dir / "best_model.pth")
                    save_evaluation(run_dir, "val_best", val_metrics, val_confusion)
                scheduler.step()
                if stale_epochs >= int(cfg.early_stop_patience):
                    print(f"Early stopping after {stale_epochs} epochs without macro-F1 improvement.")
                    break

        best_path = checkpoint_dir / "best_model.pth"
    else:
        if not args.checkpoint:
            raise ValueError("--test_only requires --checkpoint")
        best_path = Path(args.checkpoint)

    best = torch.load(best_path, map_location=device)
    state = best.get("model_state_dict", best)
    model.load_state_dict({key.removeprefix("module."): value for key, value in state.items()}, strict=True)
    test_metrics, test_confusion = evaluate(model, eval_loaders["test"], criterion, device)
    save_evaluation(run_dir, "test", test_metrics, test_confusion)
    (Path(cfg.output_dir) / "latest_run_dir.txt").write_text(str(run_dir.resolve()), encoding="utf-8")
    (Path(cfg.output_dir) / "latest_best_checkpoint.txt").write_text(
        str(best_path.resolve()), encoding="utf-8"
    )
    print(json.dumps(test_metrics, indent=2, ensure_ascii=False))
    print(f"Best checkpoint: {best_path.resolve()}")


if __name__ == "__main__":
    main()
