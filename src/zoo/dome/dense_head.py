"""
dense_head.py -- Small-object dense detection branch for Dome-DETR.

WHY (measured): DETR query DILUTES sub-pixel position. The encoder stride-4 cell
knows center (offset probe 0.90px vs baseline 1.55px) and size (size probe 1.73px
vs 3.12px), but the decoder query vector loses it (1.48px ~= baseline). Detect small
objects DENSELY from encoder stride-4, bypassing the query/attention dilution.

All English comments (multi-GPU torchrun is UTF-8 sensitive).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from ...core import register


@register()
class DenseSmallHead(nn.Module):
    def __init__(self, in_channels=256, num_classes=9, feat_stride=4,
                 small_thr=16.0, hidden=256):
        super().__init__()
        self.num_classes = num_classes
        self.feat_stride = feat_stride
        self.small_thr = small_thr
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, hidden, 3, padding=1),
            nn.GroupNorm(32, hidden),
            nn.ReLU(inplace=True),
        )
        self.hm_head = nn.Conv2d(hidden, num_classes, 1)
        self.off_head = nn.Conv2d(hidden, 2, 1)
        self.size_head = nn.Sequential(
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 2, 1),
        )
        nn.init.constant_(self.hm_head.bias, -math.log((1 - 0.01) / 0.01))

    def forward(self, feat):
        x = self.stem(feat)
        # Expose stem feature ("feat") so the v2 query-guided refine module can sample
        # the sub-pixel-bearing representation at each query's reference point.
        return {"hm": self.hm_head(x), "offset": self.off_head(x),
                "size": self.size_head(x), "feat": x,
                "stride": self.feat_stride, "small_thr": self.small_thr}


def _to_norm_cxcywh(boxes):
    """Normalize box format to normalized cxcywh [0,1].
    Handles: (a) normalized vs absolute, (b) cxcywh vs xyxy.
    Returns cx,cy,w,h (each [N], normalized 0~1) -- caller multiplies by size.
    NOTE: requires orig/input size passed separately for absolute boxes.
    This returns RAW interpretation; absolute->normalized done by caller with size.
    """
    # detect cxcywh vs xyxy: in xyxy, col2>col0 and col3>col1 for all.
    # in cxcywh, col2,col3 (w,h) are independent (often < col0,col1).
    is_xyxy = bool((boxes[:, 2] >= boxes[:, 0]).all() and (boxes[:, 3] >= boxes[:, 1]).all()
                   and (boxes[:, 2] > boxes[:, 0]).float().mean() > 0.9)
    return is_xyxy


@register()
class DenseSmallCriterion(nn.Module):
    def __init__(self, num_classes=9, feat_stride=4, small_thr=16.0,
                 input_size=800, hm_weight=1.0, off_weight=1.0, size_weight=1.0,
                 gauss_radius=1):
        super().__init__()
        self.num_classes = num_classes
        self.stride = feat_stride
        self.small_thr = small_thr
        self.input_size = input_size
        self.hm_weight = hm_weight
        self.off_weight = off_weight
        self.size_weight = size_weight
        self.gauss_radius = gauss_radius

    @torch.no_grad()
    def build_targets(self, dense_out, targets):
        hm = dense_out["hm"]
        B, C, H, W = hm.shape
        device = hm.device
        s = self.stride
        IN = self.input_size
        hm_t = torch.zeros((B, C, H, W), device=device)
        off_t = torch.zeros((B, 2, H, W), device=device)
        size_t = torch.zeros((B, 2, H, W), device=device)
        pos_mask = torch.zeros((B, H, W), dtype=torch.bool, device=device)
        assigned_sz = torch.full((B, H, W), 1e9, device=device)

        for b in range(B):
            tb = targets[b]
            if tb["boxes"].numel() == 0:
                continue
            boxes = tb["boxes"].to(device).float()  # may be norm-cxcywh (train) or abs-xyxy (eval)
            labels = tb["labels"].to(device).long()
            osz = tb["orig_size"].to(device).float()
            Hh, Ww = osz[0], osz[1]

            # --- UNIFY box format to center+size in 800-INPUT pixels ---
            # Detect normalized (max <= 1.5) vs absolute (max > 1.5).
            is_norm = bool(boxes.max() <= 1.5)
            # Detect xyxy vs cxcywh: xyxy has col2>col0 & col3>col1 for (almost) all rows.
            xyxy_like = bool(((boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])).float().mean() > 0.9)
            if xyxy_like:
                # xyxy -> center/size
                x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
                cx = (x1 + x2) / 2; cy = (y1 + y2) / 2
                ww = (x2 - x1).clamp(min=1e-6); hh = (y2 - y1).clamp(min=1e-6)
            else:
                # cxcywh
                cx, cy, ww, hh = boxes[:, 0], boxes[:, 1], boxes[:, 2].clamp(min=1e-6), boxes[:, 3].clamp(min=1e-6)
            if is_norm:
                # normalized [0,1] -> 800-input px
                cx = cx * IN; cy = cy * IN; ww = ww * IN; hh = hh * IN
            else:
                # absolute in orig space -> 800-input px
                sx = IN / Ww; sy = IN / Hh
                cx = cx * sx; cy = cy * sy; ww = ww * sx; hh = hh * sy

            ssz = torch.sqrt((ww * hh).clamp(min=1e-9))
            small = ssz < self.small_thr
            for i in torch.nonzero(small).flatten().tolist():
                fx = (cx[i] / s).item(); fy = (cy[i] / s).item()
                cxi = int(fx); cyi = int(fy)
                if cxi < 0 or cyi < 0 or cxi >= W or cyi >= H:
                    continue
                obj_sz = ssz[i].item()
                cls = int(labels[i])
                if cls >= C:
                    continue
                # collision: smaller object wins this cell
                if obj_sz < assigned_sz[b, cyi, cxi].item():
                    assigned_sz[b, cyi, cxi] = obj_sz
                    pos_mask[b, cyi, cxi] = True
                    hm_t[b, cls, cyi, cxi] = 1.0
                    off_t[b, 0, cyi, cxi] = fx - (cxi + 0.5)
                    off_t[b, 1, cyi, cxi] = fy - (cyi + 0.5)
                    size_t[b, 0, cyi, cxi] = math.log(max(ww[i].item(), 1e-3))
                    size_t[b, 1, cyi, cxi] = math.log(max(hh[i].item(), 1e-3))
                # minimal gaussian bump around center (radius r)
                r = self.gauss_radius
                for dy in range(-r, r + 1):
                    for dx in range(-r, r + 1):
                        ny, nx = cyi + dy, cxi + dx
                        if 0 <= ny < H and 0 <= nx < W:
                            d2 = dx * dx + dy * dy
                            val = math.exp(-d2 / (2 * (max(r, 1) / 3.0) ** 2 + 1e-6))
                            if val > hm_t[b, cls, ny, nx].item():
                                hm_t[b, cls, ny, nx] = val
        return hm_t, off_t, size_t, pos_mask

    def forward(self, dense_out, targets):
        hm = dense_out["hm"]; off = dense_out["offset"]; size = dense_out["size"]
        hm_t, off_t, size_t, pos_mask = self.build_targets(dense_out, targets)

        hm_p = hm.sigmoid().clamp(1e-4, 1 - 1e-4)
        pos = (hm_t == 1.0).float()
        neg = (hm_t < 1.0).float()
        neg_w = torch.pow(1 - hm_t, 4)
        pos_loss = torch.log(hm_p) * torch.pow(1 - hm_p, 2) * pos
        neg_loss = torch.log(1 - hm_p) * torch.pow(hm_p, 2) * neg_w * neg
        n_pos = pos.sum().clamp(min=1)
        hm_loss = -(pos_loss.sum() + neg_loss.sum()) / n_pos

        pm = pos_mask.unsqueeze(1)
        npos = pos_mask.sum().clamp(min=1)
        off_loss = (F.l1_loss(off, off_t, reduction="none") * pm).sum() / npos
        size_loss = (F.l1_loss(size, size_t, reduction="none") * pm).sum() / npos

        return {
            "loss_dense_hm": hm_loss * self.hm_weight,
            "loss_dense_off": off_loss * self.off_weight,
            "loss_dense_size": size_loss * self.size_weight,
        }


@register()
class QueryGuidedDenseRefine(nn.Module):
    """
    v2 -- query-guided dense box refinement, ITERATIVE.

    WHY (measured): the dense head's box regression is good at the GT cell (center 0.86px,
    beats query 0.734 vs 0.723), but standalone localization (heatmap) is worse than the
    query, and post-hoc fusion fails because the query cell != GT cell at the stride-4
    boundary. The query localizes well (0.72, right cell 67%). So let the query provide
    position and the dense feature refine the box -- LEARNED and ITERATIVE so a wrong
    initial center (the 33% the query misses) is progressively pulled toward GT.

    HOW: starting from each query box, repeat n_iter times: bilinear-sample the dense stem
    at the CURRENT box center, predict a bounded box residual, update the box. Because the
    sample location moves with the box, an initial mis-localization is corrected over
    iterations (what a single post-hoc read could not do). No hard size mask -- the network
    learns residual ~ 0 for large boxes (query already good there); a soft size weight only
    damps very large boxes. Score/label stay from the query (no score-scale mismatch).
    Gradients flow through sampled features into the encoder, shaping the representation
    toward boxes the refiner can sharpen.

    All English comments (multi-GPU torchrun is UTF-8 sensitive).
    """

    def __init__(self, feat_dim=256, hidden=128, n_iter=3, max_shift=0.01,
                 max_scale=0.2, input_size=800, soft_size_thr=18.0):
        super().__init__()
        self.n_iter = n_iter
        self.max_shift = max_shift   # per-iter center cap, normalized (0.02*800=16px); x n_iter cumulative
        self.max_scale = max_scale   # per-iter log-scale cap
        self.input_size = input_size
        self.soft_size_thr = soft_size_thr  # soft damping for boxes much larger than small range
        self.mlp = nn.Sequential(
            nn.Linear(feat_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 4),
        )
        # near-identity start: zero-init last layer -> initial residual ~ 0 (begins at baseline)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, boxes_cxcywh, dense_feat):
        """
        boxes_cxcywh: [B, Q, 4] normalized cxcywh in [0,1]
        dense_feat:   [B, C, H, W] stride-4 stem feature
        returns refined boxes [B, Q, 4].
        """
        boxes = boxes_cxcywh
        for _ in range(self.n_iter):
            cx = boxes[..., 0]; cy = boxes[..., 1]
            w = boxes[..., 2]; h = boxes[..., 3]
            grid = torch.stack([cx * 2 - 1, cy * 2 - 1], dim=-1).unsqueeze(2)  # [B,Q,1,2]
            sampled = F.grid_sample(dense_feat, grid, mode="bilinear",
                                    align_corners=False).squeeze(-1).permute(0, 2, 1)  # [B,Q,C]
            res = self.mlp(sampled)  # [B,Q,4]
            dcx = torch.tanh(res[..., 0]) * self.max_shift
            dcy = torch.tanh(res[..., 1]) * self.max_shift
            dlw = torch.tanh(res[..., 2]) * self.max_scale
            dlh = torch.tanh(res[..., 3]) * self.max_scale
            # soft size damping: boxes >> small range get progressively less residual.
            # No hard mask (avoids boundary discontinuity + reliance on query's size estimate).
            size_px = torch.sqrt((w * h).clamp(min=1e-9)) * self.input_size
            damp = torch.sigmoid((self.soft_size_thr - size_px) / 8.0)  # ~1 for small, ->0 for large
            cx = cx + dcx * damp
            cy = cy + dcy * damp
            w = w * torch.exp(dlw * damp)
            h = h * torch.exp(dlh * damp)
            boxes = torch.stack([cx, cy, w, h], dim=-1).clamp(min=0.0, max=1.0)
        return boxes
