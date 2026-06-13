"""Training loss for Dinomaly."""

from __future__ import annotations

from functools import partial

import torch
import torch.nn as nn


class CosineHardMiningLoss(nn.Module):
    """Cosine similarity loss with gradient down-weighting on easy points."""

    def __init__(self, p_final: float = 0.9, p_schedule_steps: int = 1000, factor: float = 0.1) -> None:
        super().__init__()
        self.p_final = p_final
        self.p_schedule_steps = p_schedule_steps
        self.factor = factor
        self.p = 0.0

    @staticmethod
    def _modify_grad(x: torch.Tensor, indices_to_modify: torch.Tensor, gradient_multiply_factor: float) -> torch.Tensor:
        indices_to_modify = indices_to_modify.expand_as(x)
        result = x.clone()
        result[indices_to_modify] = result[indices_to_modify] * gradient_multiply_factor
        return result

    def _update_p_schedule(self, global_step: int) -> None:
        self.p = min(self.p_final * global_step / self.p_schedule_steps, self.p_final)

    def forward(
        self,
        encoder_features: list[torch.Tensor],
        decoder_features: list[torch.Tensor],
        global_step: int,
    ) -> torch.Tensor:
        self._update_p_schedule(global_step)
        cos_loss = nn.CosineSimilarity()
        loss = torch.tensor(0.0, device=encoder_features[0].device)

        for encoder_feat, decoder_feat in zip(encoder_features, decoder_features):
            encoder_detached = encoder_feat.detach()
            with torch.no_grad():
                point_dist = 1 - cos_loss(encoder_detached, decoder_feat).unsqueeze(1)
                k = max(1, int(point_dist.numel() * (1 - self.p)))
                thresh = torch.topk(point_dist.reshape(-1), k=k)[0][-1]

            loss = loss + torch.mean(
                1
                - cos_loss(
                    encoder_detached.reshape(encoder_detached.shape[0], -1),
                    decoder_feat.reshape(decoder_feat.shape[0], -1),
                )
            )

            hook = partial(
                self._modify_grad,
                indices_to_modify=point_dist < thresh,
                gradient_multiply_factor=self.factor,
            )
            decoder_feat.register_hook(hook)

        return loss / len(encoder_features)
