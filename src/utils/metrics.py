"""Evaluation metrics and anomaly scoring."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader
from tqdm import tqdm


def get_gaussian_kernel(kernel_size: int = 5, sigma: float = 4.0, channels: int = 1) -> torch.Tensor:
    x_coord = torch.arange(kernel_size)
    x_grid = x_coord.repeat(kernel_size).view(kernel_size, kernel_size)
    y_grid = x_grid.t()
    xy_grid = torch.stack([x_grid, y_grid], dim=-1).float()

    mean = (kernel_size - 1) / 2.0
    variance = sigma**2.0
    gaussian_kernel = (1.0 / (2.0 * math.pi * variance)) * torch.exp(
        -torch.sum((xy_grid - mean) ** 2.0, dim=-1) / (2 * variance)
    )
    gaussian_kernel = gaussian_kernel / torch.sum(gaussian_kernel)
    gaussian_kernel = gaussian_kernel.view(1, 1, kernel_size, kernel_size)
    gaussian_kernel = gaussian_kernel.repeat(channels, 1, 1, 1)
    return gaussian_kernel


def cal_anomaly_maps(
    encoder_features: list[torch.Tensor],
    decoder_features: list[torch.Tensor],
    out_size: int | tuple[int, int],
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    if not isinstance(out_size, tuple):
        out_size = (out_size, out_size)

    anomaly_maps = []
    for encoder_feat, decoder_feat in zip(encoder_features, decoder_features):
        anomaly_map = 1 - F.cosine_similarity(encoder_feat, decoder_feat)
        anomaly_map = anomaly_map.unsqueeze(1)
        anomaly_map = F.interpolate(anomaly_map, size=out_size, mode="bilinear", align_corners=True)
        anomaly_maps.append(anomaly_map)

    combined = torch.cat(anomaly_maps, dim=1).mean(dim=1, keepdim=True)
    return combined, anomaly_maps


@torch.no_grad()
def compute_image_scores(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    max_ratio: float = 0.01,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Return labels, anomaly scores (higher = more anomalous), and image paths."""
    model.eval()
    gaussian_kernel = get_gaussian_kernel(kernel_size=5, sigma=4.0).to(device)
    labels: list[int] = []
    scores: list[float] = []
    paths: list[str] = []

    for images, batch_labels, batch_paths in tqdm(dataloader, desc="Scoring", leave=False):
        images = images.to(device, non_blocking=True)
        encoder_features, decoder_features = model(images)
        anomaly_map, _ = cal_anomaly_maps(encoder_features, decoder_features, out_size=images.shape[-1])
        anomaly_map = F.interpolate(anomaly_map, size=256, mode="bilinear", align_corners=False)
        anomaly_map = F.conv2d(anomaly_map, gaussian_kernel, padding=2, groups=1)

        flat_maps = anomaly_map.flatten(1)
        if max_ratio <= 0:
            batch_scores = torch.max(flat_maps, dim=1)[0]
        else:
            top_k = max(1, int(flat_maps.shape[1] * max_ratio))
            batch_scores = torch.sort(flat_maps, dim=1, descending=True)[0][:, :top_k].mean(dim=1)

        labels.extend(batch_labels.numpy().tolist())
        scores.extend(batch_scores.cpu().numpy().tolist())
        paths.extend(batch_paths)

    return np.array(labels), np.array(scores), paths


def find_optimal_threshold(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Pick threshold that maximizes F1 on the validation set."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    f1_values = 2 * precision * recall / (precision + recall + 1e-7)
    f1_values = f1_values[:-1]
    valid = ~np.isnan(f1_values)
    if not np.any(valid):
        return float(np.median(y_score))
    return float(thresholds[valid][np.argmax(f1_values[valid])])


@dataclass
class EvaluationReport:
    image_auroc: float
    optimal_threshold: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    confusion_matrix: np.ndarray
    y_true: np.ndarray
    y_score: np.ndarray

    def to_text(self) -> str:
        tn, fp, fn, tp = self.confusion_matrix.ravel()
        lines = [
            "=" * 60,
            "Dinomaly Evaluation Report",
            "=" * 60,
            f"Image AUROC:         {self.image_auroc:.4f}",
            f"Optimal threshold:   {self.optimal_threshold:.6f}",
            f"Accuracy:            {self.accuracy:.4f}",
            f"Precision:           {self.precision:.4f}",
            f"Recall:              {self.recall:.4f}",
            f"F1 score:            {self.f1:.4f}",
            "",
            "Confusion Matrix (rows=true, cols=predicted):",
            "                 Predicted Good   Predicted Bad",
            f"  Actual Good         {tn:6d}           {fp:6d}",
            f"  Actual Bad          {fn:6d}           {tp:6d}",
            "=" * 60,
        ]
        return "\n".join(lines)


def build_evaluation_report(y_true: np.ndarray, y_score: np.ndarray, threshold: float | None = None) -> EvaluationReport:
    image_auroc = float(roc_auc_score(y_true, y_score))
    optimal_threshold = find_optimal_threshold(y_true, y_score) if threshold is None else threshold
    y_pred = (y_score >= optimal_threshold).astype(int)

    return EvaluationReport(
        image_auroc=image_auroc,
        optimal_threshold=optimal_threshold,
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        confusion_matrix=confusion_matrix(y_true, y_pred, labels=[0, 1]),
        y_true=y_true,
        y_score=y_score,
    )


def compute_roc_points(y_true: np.ndarray, y_score: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return fpr, tpr, float(auc(fpr, tpr))
