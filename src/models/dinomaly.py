"""Dinomaly (ViTill) model implementation."""

from __future__ import annotations

from functools import partial
from typing import Sequence

import torch
import torch.nn as nn

from .encoder import get_encoder_config, load_dinov2_encoder
from .vision_transformer import Block, BottleneckMlp, LinearAttention2


class DinomalyModel(nn.Module):
    """Encoder-bottleneck-decoder architecture with cosine-similarity scoring."""

    def __init__(
        self,
        encoder_name: str = "dinov2_vits14",
        target_layers: Sequence[int] | None = None,
        bottleneck_hidden_ratio: int = 4,
        bottleneck_dropout: float = 0.2,
        decoder_depth: int = 8,
        fuse_layer_encoder: list[list[int]] | None = None,
        fuse_layer_decoder: list[list[int]] | None = None,
        use_context_recentering: bool = False,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        config = get_encoder_config(encoder_name)
        embed_dim = int(config["embed_dim"])
        num_heads = int(config["num_heads"])

        self.encoder = load_dinov2_encoder(encoder_name, device=device)
        self.target_layers = list(target_layers or config["default_target_layers"])

        if fuse_layer_encoder is None:
            num_enc = len(self.target_layers)
            half_enc = num_enc // 2
            self.fuse_layer_encoder = [list(range(half_enc)), list(range(half_enc, num_enc))]
        else:
            self.fuse_layer_encoder = fuse_layer_encoder

        if fuse_layer_decoder is None:
            half_dec = decoder_depth // 2
            self.fuse_layer_decoder = [list(range(half_dec)), list(range(half_dec, decoder_depth))]
        else:
            self.fuse_layer_decoder = fuse_layer_decoder
        self.use_context_recentering = use_context_recentering

        if use_context_recentering and not hasattr(self.encoder, "num_register_tokens"):
            self.encoder.num_register_tokens = 0

        hidden_dim = embed_dim * bottleneck_hidden_ratio
        self.bottleneck = nn.ModuleList(
            [BottleneckMlp(embed_dim, hidden_dim, embed_dim, drop=bottleneck_dropout)]
        )

        decoder_blocks = []
        for _ in range(decoder_depth):
            decoder_blocks.append(
                Block(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=4.0,
                    qkv_bias=True,
                    norm_layer=partial(nn.LayerNorm, eps=1e-8),
                    attn=LinearAttention2,
                )
            )
        self.decoder = nn.ModuleList(decoder_blocks)

    @staticmethod
    def _fuse_feature(feat_list: list[torch.Tensor]) -> torch.Tensor:
        return torch.stack(feat_list, dim=1).mean(dim=1)

    def _patch_grid_side(self, image: torch.Tensor) -> int:
        patch_size = self.encoder.patch_size
        if isinstance(patch_size, (tuple, list)):
            patch_size = patch_size[0]
        return image.shape[-2] // patch_size

    def _extract_encoder_layer_outputs(
        self, image: torch.Tensor
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """
        Extract features from selected DINOv2 blocks via the torch.hub API.

        Returns a list of (patch_tokens, cls_token) tuples — one per target layer.
        patch_tokens: [B, N, D], cls_token: [B, D]
        Register tokens are handled internally by DINOv2 and excluded from patch_tokens.
        """
        if not hasattr(self.encoder, "get_intermediate_layers"):
            raise AttributeError(
                "The loaded encoder does not expose get_intermediate_layers(). "
                "Ensure you are using a facebookresearch/dinov2 torch.hub model."
            )

        with torch.no_grad():
            layer_outputs = self.encoder.get_intermediate_layers(
                image,
                n=self.target_layers,
                reshape=False,
                return_class_token=True,
                norm=False,
            )

        # torch.hub may return a plain tuple; normalize to a list of layer tuples.
        if isinstance(layer_outputs, tuple) and layer_outputs and isinstance(layer_outputs[0], tuple):
            return list(layer_outputs)
        return list(layer_outputs)

    @staticmethod
    def _combine_cls_and_patches(cls_token: torch.Tensor, patch_tokens: torch.Tensor) -> torch.Tensor:
        """Rebuild a token sequence [CLS, patches] for the bottleneck/decoder."""
        return torch.cat([cls_token.unsqueeze(1), patch_tokens], dim=1)

    def forward(self, x: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        side = self._patch_grid_side(x)
        layer_outputs = self._extract_encoder_layer_outputs(x)

        # Full per-layer sequences: [CLS + patch tokens], shape [B, 1 + N, D]
        encoder_features: list[torch.Tensor] = [
            self._combine_cls_and_patches(cls_token, patch_tokens)
            for patch_tokens, cls_token in layer_outputs
        ]

        if self.use_context_recentering:
            working_features = [
                patch_tokens - cls_token.unsqueeze(1) for patch_tokens, cls_token in layer_outputs
            ]
        else:
            working_features = encoder_features

        x = self._fuse_feature(working_features)
        for block in self.bottleneck:
            x = block(x)

        decoder_features: list[torch.Tensor] = []
        for block in self.decoder:
            x = block(x, attn_mask=None)
            decoder_features.append(x)
        decoder_features = decoder_features[::-1]

        # Hub API returns patch tokens without CLS/register prefixes — strip only CLS here.
        cls_token_offset = 1

        if self.use_context_recentering:
            encoder_out_raw = working_features
            decoder_out_raw = decoder_features
        else:
            encoder_out_raw = [feat[:, cls_token_offset:, :] for feat in encoder_features]
            decoder_out_raw = [feat[:, cls_token_offset:, :] for feat in decoder_features]

        batch_size = x.shape[0]

        encoder_out = [
            self._fuse_feature([encoder_out_raw[idx] for idx in group])
            for group in self.fuse_layer_encoder
        ]
        decoder_out = [
            self._fuse_feature([decoder_out_raw[idx] for idx in group])
            for group in self.fuse_layer_decoder
        ]

        encoder_out = [
            feat.permute(0, 2, 1).reshape(batch_size, -1, side, side).contiguous() for feat in encoder_out
        ]
        decoder_out = [
            feat.permute(0, 2, 1).reshape(batch_size, -1, side, side).contiguous() for feat in decoder_out
        ]
        return encoder_out, decoder_out


def build_dinomaly_model(
    encoder_name: str = "dinov2_vits14",
    target_layers: Sequence[int] | None = None,
    bottleneck_hidden_ratio: int = 4,
    bottleneck_dropout: float = 0.2,
    decoder_depth: int = 8,
    use_context_recentering: bool = False,
    device: torch.device | None = None,
) -> DinomalyModel:
    return DinomalyModel(
        encoder_name=encoder_name,
        target_layers=target_layers,
        bottleneck_hidden_ratio=bottleneck_hidden_ratio,
        bottleneck_dropout=bottleneck_dropout,
        decoder_depth=decoder_depth,
        use_context_recentering=use_context_recentering,
        device=device,
    )


def init_trainable_weights(model: DinomalyModel) -> None:
    """Initialize bottleneck and decoder weights (official Dinomaly recipe)."""
    trainable = nn.ModuleList([model.bottleneck, model.decoder])
    for module in trainable.modules():
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.01, a=-0.03, b=0.03)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.bias, 0)
            nn.init.constant_(module.weight, 1.0)
