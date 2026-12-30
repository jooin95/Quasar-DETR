"""
iterative_nms.py -- parallel iterative suppression, drop-in for dynamic_nms_fast.

WHY. dynamic_nms_fast's _per_class_dynamic_nms_vectorized precomputes the full
IoU matrix and STILL runs `for i in range(num)` because keep_flags[i] depends on
which boxes survived before i -- a sequential dependency. That loop, summed over
candidates and classes, is dynamic_nms.py:63 in the sync trace: ~931 host round
trips per forward (measured), the dominant cost in a model whose dispatch/wall is
1.000 (CPU/sync bound).

WHAT. The greedy rule is a fixed point:
    suppressed_j = EXISTS i<j ( alive_i AND iou[i,j] >= thr_i )
Greedy solves it by scanning in score order. This solves the SAME fixed point by
synchronous parallel updates. Because suppression only flows high-score -> low-
score (a DAG), alternating updates bracket the true solution:
  - odd rounds  (R=1,3,...)  are a SUBSET of greedy (over-suppress)
  - even rounds (R=2,4,...)  are a SUPERSET of greedy (over-keep)
and both converge monotonically. Measured: even R in {2,4,6,8} matched greedy at
overlap 1.0000 on 80/80 (image x round) with zero exceptions; convergence took
median 5.5, max 11 rounds. So a fixed EVEN R >= 12 covers every image on the
SUPERSET side -- it never kills a box greedy would have kept, which is the safe
direction for tiny-object recall.

R IS A CONSTANT, not data-dependent: no host round trip, no per-candidate loop,
fixed tensor shape. Each round is one (N,N) boolean reduction.

CAVEAT this file does NOT settle: operator equivalence != model equivalence. Even
at an exact set match, dMs and dAP must be measured end to end. And a superset
keeps MORE boxes than greedy, so |kept|/|greedy| > 1 -- that surplus is extra
decoder queries downstream and must be measured, not assumed small.
"""
import torch
from src.zoo.dome.box_ops import box_iou


def _per_class_iter_suppress(boxes, scores, iou_thresholds, rounds):
    """Parallel iterative suppression for one class. Returns kept indices into the
    passed-in (unsorted) arrays, matching _per_class_dynamic_nms_vectorized's
    contract (it returned original-order indices via `order[keep]`)."""
    n = boxes.shape[0]
    if n == 0:
        return torch.empty(0, dtype=torch.long, device=boxes.device)
    if n == 1:
        return torch.zeros(1, dtype=torch.long, device=boxes.device)

    order = scores.argsort(descending=True)
    b = boxes[order]
    thr = iou_thresholds[order]                    # threshold belongs to the SUPPRESSOR
    iou, _ = box_iou(b, b)                          # (n,n), symmetric

    # strictly-lower-triangular in score order: can_suppress[i,j]=True iff i<j and
    # iou[i,j] >= thr_i.  i is the higher-scoring potential suppressor of j.
    idx = torch.arange(n, device=boxes.device)
    upper = idx.view(1, -1) > idx.view(-1, 1)       # j>i  -> position (i,j)
    can_suppress = (iou >= thr.view(-1, 1)) & upper # (i,j): i suppresses j if i alive

    alive = torch.ones(n, dtype=torch.bool, device=boxes.device)
    for _ in range(rounds):
        # j is suppressed if ANY alive i (i<j) can suppress it
        suppressed = (can_suppress & alive.view(-1, 1)).any(dim=0)
        alive = ~suppressed

    # alive is indexed in score-descending order (that's how `order` sorted it),
    # so nonzero already yields survivors high-score-first. Map back to original
    # indices; the ORDER matters because downstream does
    # keep_idx[keep_idx >= min_num] and the decoder may depend on query order.
    keep_sorted = torch.nonzero(alive, as_tuple=True)[0]   # positions in sorted order
    return order[keep_sorted]                              # original idx, score-desc order


def iterative_nms(boxes, scores, classes, iou_thresholds, rounds=12):
    """Drop-in for dynamic_nms_fast(boxes, scores, classes, iou_thresholds).
    Returns kept indices into the original arrays. Class loop retained for
    correctness parity; the class-offset trick that removes it is a separate,
    later optimization once equivalence is confirmed."""
    unique_classes = classes.unique()
    keep_mask = torch.zeros_like(classes, dtype=torch.bool)
    for cls in unique_classes:
        cls_mask = (classes == cls)
        boxes_cls = boxes[cls_mask]
        scores_cls = scores[cls_mask]
        thresholds_cls = iou_thresholds[cls_mask]
        keep_cls = _per_class_iter_suppress(boxes_cls, scores_cls, thresholds_cls, rounds)
        cls_indices = torch.nonzero(cls_mask, as_tuple=True)[0]
        keep_mask[cls_indices[keep_cls]] = True
    return torch.nonzero(keep_mask, as_tuple=True)[0]
