"""
Dome-DETR: DETR with Density-Oriented Feature-Query Manipulation for Efficient Tiny Object Detection
Copyright (c) 2025 The Dome-DETR Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from D-FINE (https://github.com/Peterande/D-FINE)
Copyright (c) 2024 The D-FINE Authors. All Rights Reserved.

v2: query-guided dense refinement. After the decoder, sample the dense stem feature at
each query box center and apply an iterative box residual (small boxes only, via soft
size damping). Score/label stay from the query. Gradients flow through the sampled
feature into the encoder/dense stem -- the mechanism post-hoc fusion could not exercise.
"""

import torch
import torch.nn as nn

from ...core import register

__all__ = [
    "DOME",
]


@register()
class DOME(nn.Module):
    __inject__ = [
        "backbone",
        "encoder",
        "decoder",
        "dense_head",
        "dense_refine",
    ]

    def __init__(
        self,
        backbone: nn.Module,
        encoder: nn.Module,
        decoder: nn.Module,
        dense_head: nn.Module = None,
        dense_refine: nn.Module = None,
    ):
        super().__init__()
        self.backbone = backbone
        self.decoder = decoder
        self.encoder = encoder
        # Small-object dense branch (reads encoder stride-4 feats[0]).
        self.dense_head = dense_head
        # v2: query-guided refine module (samples dense stem at query reference point).
        self.dense_refine = dense_refine

    def forward(self, x, targets=None):
        img_inputs = x.clone()
        x = self.backbone(x)
        x = self.encoder(x, img_inputs, targets)
        # Dense small-object branch on encoder stride-4 feature (feats[0]).
        # Must run BEFORE decoder: the decoder drops the "feats" key from its output.
        dense_out = None
        if self.dense_head is not None:
            dense_out = self.dense_head(x["feats"][0].detach())  # detach: stem trains, but no grad into encoder (protect query branch, v1 lesson)
        x = self.decoder(x, targets)
        if dense_out is not None:
            x["dense"] = dense_out
            # v2 query-guided refine: sharpen small query boxes using dense stem feature.
            if self.dense_refine is not None:
                dfeat = dense_out["feat"]  # [B,C,H,W] stride-4 stem
                x["pred_boxes"] = self.dense_refine(x["pred_boxes"], dfeat)
                # refine the supervised aux/dn/pre boxes too, so the residual head and the
                # dense stem receive gradient on every matched box (not only the final layer).
                if self.training:
                    # Refine ONLY the matched decoder boxes (final + aux layers).
                    # NOT dn_outputs (denoising queries restore noised GT -- refining their
                    # centers reads dense feature at noised positions and corrupts denoising)
                    # NOR pre_outputs (query selection -- refining shifts the selection target).
                    if "aux_outputs" in x:
                        for aux in x["aux_outputs"]:
                            aux["pred_boxes"] = self.dense_refine(aux["pred_boxes"], dfeat)
        return x

    def deploy(
        self,
    ):
        self.eval()
        for m in self.modules():
            if hasattr(m, "convert_to_deploy"):
                m.convert_to_deploy()
        return self
