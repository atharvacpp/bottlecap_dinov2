#!/usr/bin/env python3
"""
Train and evaluate Dinomaly for bottle-cap visual inspection.

Usage:
  # Hyperparameter search + final training
  python train.py --data-root dataset --tune --n-trials 20

  # Train with fixed hyperparameters (skip Optuna) — 50 epochs
  python train.py --data-root dataset --skip-tune --epochs 50
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import optuna
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.data.dataset import BottleCapDataset, get_dataloaders, get_dinov2_transforms
from src.models.dinomaly import build_dinomaly_model, init_trainable_weights
from src.utils.device import configure_cuda_runtime, log_device_info, resolve_device
from src.utils.loss import CosineHardMiningLoss
from src.utils.metrics import build_evaluation_report, compute_image_scores
from src.utils.scheduler import WarmCosineScheduler

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("dinomaly")


def default_num_workers() -> int:
    """Windows multiprocessing + spawn can hang or re-import the main script; use 0 there."""
    return 0 if sys.platform == "win32" else 4


@dataclass
class TrainConfig:
    encoder_name: str = "dinov2_vits14"
    learning_rate: float = 2e-3
    weight_decay: float = 1e-4
    bottleneck_hidden_ratio: int = 4
    bottleneck_dropout: float = 0.2
    decoder_depth: int = 8
    target_layer_start: int = 2
    target_layer_count: int = 8
    use_context_recentering: bool = False
    epochs: int = 50
    batch_size: int = 16
    image_size: int = 224
    crop_size: int = 224
    warmup_iters: int = 10
    max_ratio: float = 0.01

    @property
    def target_layers(self) -> list[int]:
        return list(range(self.target_layer_start, self.target_layer_start + self.target_layer_count))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(config: TrainConfig, device: torch.device) -> nn.Module:
    model = build_dinomaly_model(
        encoder_name=config.encoder_name,
        target_layers=config.target_layers,
        bottleneck_hidden_ratio=config.bottleneck_hidden_ratio,
        bottleneck_dropout=config.bottleneck_dropout,
        decoder_depth=config.decoder_depth,
        use_context_recentering=config.use_context_recentering,
        device=device,
    )
    init_trainable_weights(model)
    model.bottleneck.to(device)
    model.decoder.to(device)
    return model


def train_model(
    config: TrainConfig,
    train_loader: DataLoader,
    device: torch.device,
    eval_loader: DataLoader | None = None,
    eval_every: int | None = None,
    trial: optuna.Trial | None = None,
    max_iterations: int | None = None,
) -> nn.Module:
    model = build_model(config, device)
    trainable = nn.ModuleList([model.bottleneck, model.decoder])
    optimizer = torch.optim.AdamW(
        trainable.parameters(),
        lr=config.learning_rate,
        betas=(0.9, 0.999),
        weight_decay=config.weight_decay,
        eps=1e-10,
    )

    steps_per_epoch = len(train_loader)
    if max_iterations is not None:
        total_iters = max_iterations
        num_epochs = (total_iters + steps_per_epoch - 1) // steps_per_epoch
    else:
        num_epochs = config.epochs
        total_iters = num_epochs * steps_per_epoch

    scheduler = WarmCosineScheduler(
        optimizer,
        base_value=config.learning_rate,
        final_value=config.learning_rate * 0.1,
        total_iters=total_iters,
        warmup_iters=min(config.warmup_iters, max(total_iters - 1, 1)),
    )
    loss_fn = CosineHardMiningLoss(p_final=0.9, p_schedule_steps=1000, factor=0.1)

    model.train()
    iteration = 0
    pbar = tqdm(total=total_iters, desc="Training")

    for epoch in range(num_epochs):
        for images, _, _ in train_loader:
            if iteration >= total_iters:
                break

            images = images.to(device, non_blocking=True)
            encoder_features, decoder_features = model(images)
            loss = loss_fn(encoder_features, decoder_features, global_step=iteration)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(trainable.parameters(), max_norm=0.1)
            optimizer.step()
            scheduler.step()

            iteration += 1
            pbar.update(1)
            pbar.set_postfix(epoch=epoch + 1, loss=f"{loss.item():.4f}")

            if eval_loader is not None and eval_every is not None and iteration % eval_every == 0:
                labels, scores, _ = compute_image_scores(
                    model, eval_loader, device, max_ratio=config.max_ratio
                )
                auroc = build_evaluation_report(labels, scores).image_auroc
                logger.info("Epoch %d | iter %d | val AUROC: %.4f", epoch + 1, iteration, auroc)
                model.train()

                if trial is not None:
                    trial.report(auroc, iteration)
                    if trial.should_prune():
                        logger.info(
                            "Trial %d pruned at iter %d (AUROC=%.4f)",
                            trial.number,
                            iteration,
                            auroc,
                        )
                        pbar.close()
                        raise optuna.TrialPruned()

        if iteration >= total_iters:
            break

    pbar.close()
    return model


def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    max_ratio: float,
) -> tuple:
    labels, scores, paths = compute_image_scores(model, dataloader, device, max_ratio=max_ratio)
    report = build_evaluation_report(labels, scores)
    return report, paths


def save_report(report, output_dir: Path, split_name: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / f"evaluation_{split_name}.txt"
    report_path.write_text(report.to_text(), encoding="utf-8")
    logger.info("\n%s", report.to_text())

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    from src.utils.metrics import compute_roc_points

    fpr, tpr, _ = compute_roc_points(report.y_true, report.y_score)
    axes[0].plot(fpr, tpr, label=f"AUROC = {report.image_auroc:.4f}")
    axes[0].plot([0, 1], [0, 1], "--", color="gray")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curve")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    cm = report.confusion_matrix
    im = axes[1].imshow(cm, cmap="Blues")
    axes[1].set_xticks([0, 1], labels=["Good", "Bad"])
    axes[1].set_yticks([0, 1], labels=["Good", "Bad"])
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")
    axes[1].set_title("Confusion Matrix")
    for i in range(2):
        for j in range(2):
            axes[1].text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    fig.colorbar(im, ax=axes[1], fraction=0.046)
    fig.tight_layout()
    fig.savefig(output_dir / f"evaluation_{split_name}.png", dpi=150)
    plt.close(fig)


def create_trial_config(trial: optuna.Trial, args: argparse.Namespace) -> TrainConfig:
    layer_start = trial.suggest_int("target_layer_start", 2, 4)
    layer_count = trial.suggest_categorical("target_layer_count", [6, 7, 8])
    max_layer = layer_start + layer_count - 1
    if max_layer > 11:
        layer_count = 11 - layer_start + 1

    return TrainConfig(
        encoder_name=args.encoder_name,
        learning_rate=trial.suggest_float("learning_rate", 5e-4, 5e-3, log=True),
        weight_decay=trial.suggest_float("weight_decay", 1e-5, 1e-3, log=True),
        bottleneck_hidden_ratio=trial.suggest_categorical("bottleneck_hidden_ratio", [2, 4, 8]),
        bottleneck_dropout=trial.suggest_float("bottleneck_dropout", 0.0, 0.4),
        decoder_depth=trial.suggest_categorical("decoder_depth", [4, 6, 8, 10]),
        target_layer_start=layer_start,
        target_layer_count=layer_count,
        use_context_recentering=trial.suggest_categorical("use_context_recentering", [False, True]),
        epochs=1,
        batch_size=args.batch_size,
        image_size=args.image_size,
        crop_size=args.crop_size,
        warmup_iters=min(10, args.trial_iters // 10),
        max_ratio=args.max_ratio,
    )


def run_optuna(args: argparse.Namespace, device: torch.device) -> TrainConfig:
    transform = get_dinov2_transforms(image_size=args.image_size, crop_size=args.crop_size)
    train_dataset = BottleCapDataset(args.data_root, split="train", transform=transform)
    val_dataset = BottleCapDataset(args.data_root, split=args.eval_split, transform=transform)

    def objective(trial: optuna.Trial) -> float:
        set_seed(args.seed + trial.number)
        config = create_trial_config(trial, args)

        train_loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=len(train_dataset) >= config.batch_size,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
        )

        logger.info("Trial %d | config: %s", trial.number, config)
        model = train_model(
            config,
            train_loader,
            device,
            val_loader,
            eval_every=max(1, args.trial_iters // 5),
            trial=trial,
            max_iterations=args.trial_iters,
        )
        labels, scores, _ = compute_image_scores(model, val_loader, device, max_ratio=config.max_ratio)
        auroc = build_evaluation_report(labels, scores).image_auroc
        logger.info("Trial %d | val AUROC: %.4f", trial.number, auroc)

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return auroc

    study = optuna.create_study(
        direction="maximize",
        study_name="dinomaly_bottle_caps",
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=3,   # Let first 3 trials run fully to establish baseline
            n_warmup_steps=10,    # Don't prune before iteration 10
        ),
    )
    study.optimize(objective, n_trials=args.n_trials, show_progress_bar=True)

    best = study.best_trial
    logger.info("Best trial #%d | AUROC=%.4f | params=%s", best.number, best.value, best.params)

    best_config = TrainConfig(
        encoder_name=args.encoder_name,
        learning_rate=best.params["learning_rate"],
        weight_decay=best.params["weight_decay"],
        bottleneck_hidden_ratio=best.params["bottleneck_hidden_ratio"],
        bottleneck_dropout=best.params["bottleneck_dropout"],
        decoder_depth=best.params["decoder_depth"],
        target_layer_start=best.params["target_layer_start"],
        target_layer_count=best.params["target_layer_count"],
        use_context_recentering=best.params["use_context_recentering"],
        epochs=args.epochs,
        batch_size=args.batch_size,
        image_size=args.image_size,
        crop_size=args.crop_size,
        warmup_iters=args.warmup_iters,
        max_ratio=args.max_ratio,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "best_hyperparameters.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_auroc": best.value,
                "best_params": best.params,
                "resolved_config": asdict(best_config),
            },
            f,
            indent=2,
        )
    return best_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Dinomaly for bottle-cap defect detection")
    parser.add_argument("--data-root", type=str, default="dataset", help="Root folder containing train/val/test splits")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Directory for checkpoints and reports")
    parser.add_argument("--eval-split", type=str, default="val", choices=["val", "test"], help="Split used for tuning/eval")
    parser.add_argument("--encoder-name", type=str, default="dinov2_vits14")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=default_num_workers())
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--crop-size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=50, help="Number of full passes over the training set")
    parser.add_argument("--trial-iters", type=int, default=50, help="Optimizer steps per Optuna trial")
    parser.add_argument("--warmup-iters", type=int, default=10)
    parser.add_argument("--max-ratio", type=float, default=0.01, help="Top pixel ratio for image-level score")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tune", action="store_true", help="Run Optuna hyperparameter search before final training")
    parser.add_argument("--skip-tune", action="store_true", help="Skip Optuna and use default hyperparameters")
    parser.add_argument("--n-trials", type=int, default=20, help="Number of Optuna trials")
    parser.add_argument("--device", type=str, default="cuda:0", help="CUDA device (e.g. cuda:0)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_cuda_runtime(benchmark=True)
    device = resolve_device(args.device, require_cuda=True)
    set_seed(args.seed)
    log_device_info(device)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.tune and not args.skip_tune:
        config = run_optuna(args, device)
    else:
        config = TrainConfig(
            encoder_name=args.encoder_name,
            epochs=args.epochs,
            batch_size=args.batch_size,
            image_size=args.image_size,
            crop_size=args.crop_size,
            warmup_iters=args.warmup_iters,
            max_ratio=args.max_ratio,
        )
        logger.info("Using default hyperparameters: %s", config)

    train_loader, eval_loader = get_dataloaders(
        data_root=args.data_root,
        batch_size=config.batch_size,
        num_workers=args.num_workers,
        image_size=config.image_size,
        crop_size=config.crop_size,
        eval_split=args.eval_split,
    )

    steps_per_epoch = len(train_loader)
    logger.info(
        "Training final model for %d epochs (%d steps/epoch, %d total steps)...",
        config.epochs,
        steps_per_epoch,
        config.epochs * steps_per_epoch,
    )
    model = train_model(config, train_loader, device)

    checkpoint_path = output_dir / "best_model.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": asdict(config),
        },
        checkpoint_path,
    )
    logger.info("Saved model checkpoint to %s", checkpoint_path)

    report, _ = evaluate_model(model, eval_loader, device, max_ratio=config.max_ratio)
    save_report(report, output_dir, args.eval_split)

    test_dir = Path(args.data_root) / "test"
    if test_dir.exists() and args.eval_split != "test":
        logger.info("Evaluating on held-out test split...")
        test_transform = get_dinov2_transforms(config.image_size, config.crop_size)
        test_dataset = BottleCapDataset(args.data_root, split="test", transform=test_transform)
        test_loader = DataLoader(
            test_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
        )
        test_report, _ = evaluate_model(model, test_loader, device, max_ratio=config.max_ratio)
        save_report(test_report, output_dir, "test")


if __name__ == "__main__":
    main()
