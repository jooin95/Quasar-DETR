'''
Dome-DETR: Dome-DETR: DETR with Density-Oriented Feature-Query Manipulation for Efficient Tiny Object Detection
Copyright (c) 2025 The Dome-DETR Authors. All Rights Reserved.
'''

import torch
import torch.nn.functional as F
from skimage.measure import label, regionprops
from tools.visualize_src_flatten import visualize_src_flatten
import numpy as np
from .utils import get_activation
import torch.nn as nn   
import os
import copy

SAVE_INTERMEDIATE_VISUALIZE_RESULT = os.environ.get('SAVE_INTERMEDIATE_VISUALIZE_RESULT', 'False') == 'True'
print(f"SAVE_INTERMEDIATE_VISUALIZE_RESULT: {SAVE_INTERMEDIATE_VISUALIZE_RESULT}")


class TransformerEncoderLayer(nn.Module):
    def __init__(
        self,
        d_model,
        nhead,
        dim_feedforward=2048,
        dropout=0.1,
        activation="relu",
        normalize_before=False,
    ):
        super().__init__()
        self.normalize_before = normalize_before

        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout, batch_first=True)

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = get_activation(activation)

    @staticmethod
    def with_pos_embed(tensor, pos_embed):
        return tensor if pos_embed is None else tensor + pos_embed

    def forward(self, src, src_mask=None, pos_embed=None) -> torch.Tensor:
        residual = src
        if self.normalize_before:
            src = self.norm1(src)
        q = k = self.with_pos_embed(src, pos_embed)
        src, _ = self.self_attn(q, k, value=src, attn_mask=src_mask)

        src = residual + self.dropout1(src)
        if not self.normalize_before:
            src = self.norm1(src)

        residual = src
        if self.normalize_before:
            src = self.norm2(src)
        src = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = residual + self.dropout2(src)
        if not self.normalize_before:
            src = self.norm2(src)
        return src


class TransformerEncoder(nn.Module):
    def __init__(self, encoder_layer, num_layers, norm=None):
        super(TransformerEncoder, self).__init__()
        self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(num_layers)])
        self.num_layers = num_layers
        self.norm = norm

    def forward(self, src, src_mask=None, pos_embed=None) -> torch.Tensor:
        output = src
        for layer in self.layers:
            output = layer(output, src_mask=src_mask, pos_embed=pos_embed)

        if self.norm is not None:
            output = self.norm(output)

        return output
    

# transformer
class AxisPermutedEncoderLayer(nn.Module):
    def __init__(
        self,
        d_model,
        nhead,
        dim_feedforward=1024,
        dropout=0.1,
        activation="relu",
        normalize_before=False,
    ):
        super().__init__()
        self.normalize_before = normalize_before

        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout, batch_first=True)

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = get_activation(activation)

    def forward(self, q, k, v, src_mask=None) -> torch.Tensor:
        src = residual = v
        if self.normalize_before:
            src = self.norm1(src)

        src, _ = self.self_attn(q, k, value=src, attn_mask=src_mask)

        src = residual + self.dropout1(src)
        if not self.normalize_before:
            src = self.norm1(src)

        residual = src
        if self.normalize_before:
            src = self.norm2(src)
        src = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = residual + self.dropout2(src)
        if not self.normalize_before:
            src = self.norm2(src)
        return src
    

class AxisPermutedEncoder(nn.Module):
    def __init__(self, encoder_layer, num_layers, norm=None):
        super(AxisPermutedEncoder, self).__init__()
        self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(num_layers)])
        self.num_layers = num_layers
        self.norm = norm

    @staticmethod
    def with_pos_embed(tensor, pos_embed):
        return tensor if pos_embed is None else tensor + pos_embed

    def forward(self, src, src_mask=None, pos_embed=None, glob_pos_embeds=None) -> torch.Tensor:
        output = src
        B, C, _, _ = glob_pos_embeds.shape
        glob_pos_embeds = glob_pos_embeds.reshape(B, C, -1).permute(0, 2, 1)
        pos_embed = pos_embed.reshape(C, -1).permute(1, 0).unsqueeze(0)
        for layer in self.layers:
            q = k = self.with_pos_embed(output, glob_pos_embeds + pos_embed)
            output = layer(q, k, output, src_mask=src_mask)

            output = output.permute(1, 0, 2).contiguous()
            q = k = self.with_pos_embed(output, (glob_pos_embeds + pos_embed).permute(1, 0, 2).contiguous())
            output = layer(q, k, output, src_mask=src_mask)
            output = output.permute(1, 0, 2).contiguous()

        if self.norm is not None:
            output = self.norm(output)

        return output


# =============================================================================
# FWSA: Foreground Window Sparse Attention
# Adds direct cross-window communication between selected foreground windows.
#
# Problem with APE (AxisPermutedEncoder):
#   - Window A token(i,j) can attend to Window B token(i,j) via axis permutation.
#   - But Window A token(i,j) and Window B token(p,q) where (i,j)!=(p,q)
#     have NO direct communication path.
#   - Spatially distant foreground windows (e.g. two pedestrian clusters far apart)
#     cannot exchange global context.
#
# FWSA solution:
#   - After APE, compress each of the K selected windows to a summary token.
#   - Run one global self-attention pass across all K summary tokens.
#   - Gate how much global context to inject back into each window's tokens.
#   - Complexity: O(K^2) where K << H*W (sparse by DeFE selection).
# =============================================================================

class ForegroundWindowSparseAttention(nn.Module):
    """
    Cross-window global attention over DeFE-selected foreground windows.

    Args:
        d_model : feature dimension (== WindowProcessor embed_dim)
        nhead   : number of attention heads
        dropout : dropout rate
    """

    def __init__(self, d_model, nhead=8, dropout=0.0):
        super().__init__()

        # Project each window's mean-pooled token before cross-attention
        self.window_compress = nn.Linear(d_model, d_model)

        # Global self-attention across K window summary tokens
        self.cross_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )

        # Adaptive gate: how much global context to inject per window
        self.gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid()
        )

        self.norm = nn.LayerNorm(d_model)

    def forward(self, window_features):
        """
        Args:
            window_features : [K, hw, C]
                K  = number of selected foreground windows (variable)
                hw = window_size * window_size
                C  = d_model
        Returns:
            enhanced : [K, hw, C]
        """
        K, hw, C = window_features.shape

        # Single window: no cross-window attention possible
        if K == 1:
            return window_features

        # 1. Compress: mean pool over spatial tokens -> [K, C]
        window_tokens = self.window_compress(
            window_features.mean(dim=1)
        )  # [K, C]

        # 2. Global self-attention across all K windows
        q = window_tokens.unsqueeze(0)           # [1, K, C]
        global_ctx, _ = self.cross_attn(q, q, q) # [1, K, C]
        global_ctx = global_ctx.squeeze(0)        # [K, C]

        # 3. Compute gate per window
        gate = self.gate(
            torch.cat([window_tokens, global_ctx], dim=-1)
        )  # [K, C]

        # 4. Broadcast gated context back to all hw tokens in each window
        enhanced = window_features + gate.unsqueeze(1) * global_ctx.unsqueeze(1)
        # [K, hw, C]

        return self.norm(enhanced)


class WindowProcessor(nn.Module):
    def __init__(self, embed_dim=256, num_heads=8, dim_feedforward=1024,
                 num_layers=1, dropout=0.0, activation="relu",
                 use_fwsa=False):  # FWSA_PATCH
        """
        Args:
            embed_dim     : feature dimension
            use_fwsa      : enable Foreground Window Sparse Attention
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.num_layers = num_layers

        # Relative positional encoder
        self.rel_pos_encoder = nn.Sequential(
            nn.Linear(2, 64),
            nn.ReLU(),
            nn.Linear(64, embed_dim)
        )

        encoder_layer = AxisPermutedEncoderLayer(
            self.embed_dim,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
        )

        self.window_encoder = AxisPermutedEncoder(encoder_layer, self.num_layers)

        # FWSA_PATCH_BEGIN
        self.use_fwsa = use_fwsa
        if use_fwsa:
            self.fwsa = ForegroundWindowSparseAttention(
                embed_dim, nhead=num_heads, dropout=dropout
            )
        # FWSA_PATCH_END

    def forward(self, backbone_memory, defe_feature_filtered, window_size, glob_pos_embed):
        B, C, H, W = backbone_memory.shape

        assert H % window_size == 0 and W % window_size == 0, \
            "H and W must be divisible by window_size"

        num_win_h = H // window_size
        num_win_w = W // window_size

        rel_pos_embed = self._get_rel_embedding(
            (window_size, window_size)
        ).to(backbone_memory.device)

        reconstructed = backbone_memory.clone()
        windows, defe_mask = self._prepare_windows(
            backbone_memory, defe_feature_filtered, window_size
        )

        if SAVE_INTERMEDIATE_VISUALIZE_RESULT:
            window_mask_vis = defe_mask.float().unsqueeze(-1)
            visualize_src_flatten(
                window_mask_vis, [(num_win_h, num_win_w)], "defe_window_mask", False
            )

        for b in range(B):
            valid_windows = torch.nonzero(defe_mask[b])
            if len(valid_windows) == 0:
                with open("no_valid_windows.log", "a") as f:
                    f.write(f"batch {b} has no valid windows\n")
                    f.write(f"defe_feature_filtered_nonzero: {torch.nonzero(defe_feature_filtered[b])}\n")
                    f.write(f"defe_feature_filtered: {defe_feature_filtered[b].size()}\n")
                    f.write(f"defe_mask: {defe_mask[b].size()}\n")
            assert len(valid_windows) > 0, "No valid windows found"

            window_features, glob_pos_embeds = self._process_windows(
                windows[b], valid_windows, H, W, window_size, glob_pos_embed
            )

            encoded_features = self._encode_features(
                window_features, rel_pos_embed, glob_pos_embeds
            )

            self._reconstruct_features(
                reconstructed, b, encoded_features,
                valid_windows, window_size, window_size
            )

        return reconstructed, defe_mask

    def _prepare_windows(self, features, mask, window_size):
        B, C, H_feat, W_feat = features.shape
        H_mask, W_mask = mask.shape[-2:]

        num_win_h = H_feat // window_size
        num_win_w = W_feat // window_size

        kernel_h = H_mask // H_feat * window_size
        kernel_w = W_mask // W_feat * window_size
        stride_h = kernel_h
        stride_w = kernel_w

        windows = features.view(
            B, C, num_win_h, window_size, num_win_w, window_size
        ).permute(0, 2, 4, 1, 3, 5)

        mask_float = mask.float()
        pooled_mask = F.max_pool2d(
            mask_float,
            kernel_size=(kernel_h, kernel_w),
            stride=(stride_h, stride_w)
        )
        defe_mask = (pooled_mask.squeeze(1) > 0)

        return windows, defe_mask

    def _process_windows(self, windows, valid_indices, H, W, window_size, glob_pos_embed):
        batch_features = []
        batch_glob_pos_embed = []

        for i, j in valid_indices:
            win_feat = windows[i, j]
            batch_features.append(win_feat.unsqueeze(0))
            batch_glob_pos_embed.append(
                self._get_abs_embedding(glob_pos_embed, i, j, window_size, window_size)
            )

        return torch.cat(batch_features, dim=0), torch.stack(batch_glob_pos_embed)

    def _encode_features(self, features, rel_pos_embed, glob_pos_embeds):
        # [K, C, h, w] -> [K, hw, C]
        B, C, h, w = features.shape
        features = features.view(B, C, -1).permute(0, 2, 1)

        # APE: intra-window + axis-permuted cross-window attention
        features = self.window_encoder(
            features, pos_embed=rel_pos_embed, glob_pos_embeds=glob_pos_embeds
        )

        # FWSA_PATCH_BEGIN: global sparse attention across foreground windows
        if self.use_fwsa:
            features = self.fwsa(features)  # [K, hw, C]
        # FWSA_PATCH_END

        # [K, hw, C] -> [K, C, h, w]
        return features.permute(0, 2, 1).view(B, C, h, w)

    def _reconstruct_features(self, reconstructed, batch_idx, feats, indices, win_h, win_w):
        for idx, (i, j) in enumerate(indices):
            h_start = i * win_h
            h_end = h_start + win_h
            w_start = j * win_w
            w_end = w_start + win_w
            reconstructed[batch_idx, :, h_start:h_end, w_start:w_end] += feats[idx]

    def _get_abs_embedding(self, global_emb, i, j, win_h, win_w):
        x0 = j * win_w
        y0 = i * win_h
        return global_emb[:, y0:y0+win_h, x0:x0+win_w]

    def _get_rel_embedding(self, window_size):
        h, w = window_size
        coords = self._get_relative_coords(h, w)
        return self.rel_pos_encoder(
            coords.to(self.rel_pos_encoder[0].weight.device)
        ).permute(2, 0, 1)

    @staticmethod
    def _get_relative_coords(h, w):
        grid_y, grid_x = torch.meshgrid(torch.arange(h), torch.arange(w))
        return torch.stack([grid_x/(w-1), grid_y/(h-1)], dim=-1)
