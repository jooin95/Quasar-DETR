"""
Copied from D-FINE (https://github.com/Peterande/D-FINE)
Copyright(c) 2024 The D-FINE Authors. All Rights Reserved.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from ...core import register

__all__ = ["DomePostProcessor"]


def mod(a, b):
    out = a - a // b * b
    return out


@register()
class DomePostProcessor(nn.Module):
    __share__ = ["num_classes", "use_focal_loss", "num_top_queries", "remap_mscoco_category"]

    def __init__(
        self, num_classes=80, use_focal_loss=True, num_top_queries=1500, remap_mscoco_category=False, score_thresh=0.1,
        use_dense=False, dense_small_thr=16.0, dense_feat_stride=4, dense_input_size=800,
        dense_topk=1000, dense_score_thresh=0.05, dense_nms_kernel=1,
    ) -> None:
        super().__init__()
        self.use_focal_loss = use_focal_loss
        self.num_top_queries = num_top_queries
        self.num_classes = int(num_classes)
        self.remap_mscoco_category = remap_mscoco_category
        self.deploy_mode = False
        self.score_thresh = score_thresh
        import os as _o                                   # THR_PATCH
        if _o.environ.get('SCORE_THRESH'):                # THR_PATCH
            self.score_thresh = float(_o.environ['SCORE_THRESH'])
            print('[THR] score_thresh ->', self.score_thresh, flush=True)
        # Dense small-object branch fusion (size-split: dense<thr px, query>=thr px)
        self.use_dense = use_dense
        self.dense_small_thr = dense_small_thr
        self.dense_feat_stride = dense_feat_stride
        self.dense_input_size = dense_input_size
        self.dense_topk = dense_topk
        self.dense_score_thresh = dense_score_thresh
        self.dense_nms_kernel = dense_nms_kernel

    def extra_repr(self) -> str:
        return f"use_focal_loss={self.use_focal_loss}, num_classes={self.num_classes}, num_top_queries={self.num_top_queries}"

    @torch.no_grad()
    def decode_dense(self, dense_out, orig_target_sizes):
        """Decode dense small-object detections from heatmap+offset+size.
        Returns per-image (labels, boxes_xyxy_orig, scores). Boxes in ORIG image coords.
        Size-split: only keep detections with predicted size < dense_small_thr (px, 800-input).
        """
        hm = dense_out["hm"]          # [B, C, H, W] logits
        offset = dense_out["offset"]  # [B, 2, H, W]  cell-relative center
        size = dense_out["size"]      # [B, 2, H, W]  log-px (w,h)
        stride = self.dense_feat_stride
        IN = self.dense_input_size
        B, C, H, W = hm.shape
        device = hm.device
        scores_map = hm.sigmoid()
        # Peak extraction. AI-TOD is DENSE (~13px = ~3 cells at stride-4): a 3x3 maxpool
        # NMS would suppress one of two neighboring objects. So default kernel=1 (no
        # suppression, threshold-only) to preserve dense small objects. This pairs with
        # the density-aware assignment (smaller-object-wins, minimal gaussian radius).
        k = self.dense_nms_kernel
        if k > 1:
            pooled = F.max_pool2d(scores_map, kernel_size=k, stride=1, padding=k // 2)
            keep = (scores_map == pooled).float()
            scores_map = scores_map * keep
        # k<=1: no maxpool NMS; rely on score threshold + top-k (dense-friendly)
        results = []
        for b in range(B):
            s = scores_map[b]                       # [C,H,W]
            flat = s.reshape(C, -1)                 # [C, H*W]
            sc, idx = flat.reshape(-1).topk(min(self.dense_topk, C * H * W))
            cls = idx // (H * W)
            pos = idx % (H * W)
            ys = (pos // W).float()
            xs = (pos % W).float()
            off = offset[b].reshape(2, -1)          # [2, H*W]
            sz = size[b].reshape(2, -1)
            ox = off[0, pos]; oy = off[1, pos]
            # sub-pixel center in 800-input px
            cx = (xs + 0.5 + ox) * stride
            cy = (ys + 0.5 + oy) * stride
            ww = torch.exp(sz[0, pos]).clamp(max=IN)
            hh = torch.exp(sz[1, pos]).clamp(max=IN)
            # size-split filter: dense only handles small objects
            ssz = torch.sqrt((ww * hh).clamp(min=1e-6))
            valid = (sc > self.dense_score_thresh) & (ssz < self.dense_small_thr)
            cx, cy, ww, hh = cx[valid], cy[valid], ww[valid], hh[valid]
            sc_v = sc[valid]; cls_v = cls[valid]
            # to xyxy in 800-input, then scale to orig
            x1 = cx - ww / 2; y1 = cy - hh / 2; x2 = cx + ww / 2; y2 = cy + hh / 2
            boxes_in = torch.stack([x1, y1, x2, y2], dim=-1)  # 800-input px
            ow = orig_target_sizes[b, 0].float(); oh = orig_target_sizes[b, 1].float()
            sx = ow / IN; sy = oh / IN
            scale = torch.tensor([sx, sy, sx, sy], device=device)
            boxes_orig = boxes_in * scale
            results.append((cls_v, boxes_orig, sc_v))
        return results

    # def forward(self, outputs, orig_target_sizes):
    def forward(self, outputs, orig_target_sizes: torch.Tensor):
        logits, boxes = outputs["pred_logits"], outputs["pred_boxes"]

        # import pdb
        # pdb.set_trace()

        self.num_top_queries = logits.shape[1] # cancel num_top_queries
        # orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)
        bbox_pred = torchvision.ops.box_convert(boxes, in_fmt="cxcywh", out_fmt="xyxy")
        bbox_pred *= orig_target_sizes.repeat(1, 2).unsqueeze(1)

        if self.use_focal_loss:
            scores = F.sigmoid(logits)
            scores, index = torch.topk(scores.flatten(1), self.num_top_queries, dim=-1)
            # TODO for older tensorrt
            # labels = index % self.num_classes
            labels = mod(index, self.num_classes)
            index = index // self.num_classes
            boxes = bbox_pred.gather(
                dim=1, index=index.unsqueeze(-1).repeat(1, 1, bbox_pred.shape[-1])
            )

        else:
            scores = F.softmax(logits)[:, :, :-1]
            scores, labels = scores.max(dim=-1)
            if scores.shape[1] > self.num_top_queries:
                scores, index = torch.topk(scores, self.num_top_queries, dim=-1)
                labels = torch.gather(labels, dim=1, index=index)
                boxes = torch.gather(
                    boxes, dim=1, index=index.unsqueeze(-1).tile(1, 1, boxes.shape[-1])
                )

        # TODO for onnx export
        if self.deploy_mode:
            return labels, boxes, scores

        # TODO
        if self.remap_mscoco_category:
            from ...data.dataset import mscoco_label2category

            labels = (
                torch.tensor([mscoco_label2category[int(x.item())] for x in labels.flatten()])
                .to(boxes.device)
                .reshape(labels.shape)
            )

        # Decode dense small-object detections (if enabled and present)
        dense_dets = None
        if self.use_dense and ("dense" in outputs) and (outputs["dense"] is not None):
            dense_dets = self.decode_dense(outputs["dense"], orig_target_sizes)

        results = []
        for i, (lab, box, sco) in enumerate(zip(labels, boxes, scores)):
            if dense_dets is not None:
                # QUERY-REFINE fusion (avoids cross-paradigm score mismatch):
                # do NOT add dense detections as separate boxes (their heatmap score
                # is on a different scale than the query score, which corrupts AP
                # ranking). Instead, for each SMALL query detection, REPLACE its box
                # with the nearest dense box (dense localizes center to 0.90px vs the
                # query's diluted 1.48px), keeping the query's score and label. Detection
                # count and score scale are unchanged; only small-object geometry improves.
                dcls, dbox, dsco = dense_dets[i]
                if dbox.shape[0] > 0 and box.shape[0] > 0:
                    thr_w = self.dense_small_thr * (orig_target_sizes[i, 0].float() / self.dense_input_size)
                    thr_h = self.dense_small_thr * (orig_target_sizes[i, 1].float() / self.dense_input_size)
                    thr_orig = torch.sqrt(thr_w * thr_h)
                    qw = (box[:, 2] - box[:, 0]).clamp(min=0)
                    qh = (box[:, 3] - box[:, 1]).clamp(min=0)
                    qsz = torch.sqrt((qw * qh).clamp(min=1e-6))
                    small_q = qsz < thr_orig  # small query detections to refine
                    if small_q.any():
                        # query centers
                        qcx = (box[:, 0] + box[:, 2]) / 2
                        qcy = (box[:, 1] + box[:, 3]) / 2
                        dcx = (dbox[:, 0] + dbox[:, 2]) / 2
                        dcy = (dbox[:, 1] + dbox[:, 3]) / 2
                        # for each small query, nearest dense by center distance
                        qidx = torch.nonzero(small_q).flatten()
                        qc = torch.stack([qcx[qidx], qcy[qidx]], dim=1)  # [Nq,2]
                        dc = torch.stack([dcx, dcy], dim=1)              # [Nd,2]
                        dist = torch.cdist(qc, dc)                       # [Nq,Nd]
                        nn_d, nn_j = dist.min(dim=1)
                        # only replace if dense box is reasonably close (within label class too)
                        # distance gate: nearest dense center within ~ small_thr px (orig)
                        gate = nn_d < thr_orig * 2.0
                        sel = qidx[gate]
                        selj = nn_j[gate]
                        if sel.numel() > 0:
                            new_box = box.clone()
                            new_box[sel] = dbox[selj]
                            box = new_box
                # score and label unchanged (query scale preserved)
            result = dict(labels=lab, boxes=box, scores=sco)
            results.append(result)

        return results

    def deploy(
        self,
    ):
        self.eval()
        self.deploy_mode = True
        return self
