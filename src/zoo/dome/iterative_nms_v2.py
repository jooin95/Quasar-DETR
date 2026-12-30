"""
iterative_nms_v2.py -- B1: same output as iterative_nms, without the class loop.

WHY THIS EXISTS

After A1 + C the sync trace reads 175 per forward, and 163 of them are inside
iterative_nms itself:

    108 = 12 rounds x 9 classes    `alive[0] = True`   (already deleted)
     55 = 9 classes x ~6 ops       the class loop: classes.unique(),
                                   boxes[cls_mask], scores[cls_mask],
                                   thresholds[cls_mask], nonzero(cls_mask),
                                   keep_mask[...] = True

At batch 1 that is ~2 ms and barely matters. At batch 24 it is 55 x 24 = 1,320,
because the whole thing sits inside dome_decoder's `for b in range(B)`. Every
per-item sync multiplies by the batch. That is why A1+C gives 2.35x at batch 1
but only 1.62x at batch 24, and why batch scaling is still stuck at 2.79x
against a 3x pre-registration.

WHAT CHANGES: NOTHING IN THE OUTPUT

The class loop exists to stop a box of class p from suppressing a box of class q.
A boolean outer product does the same thing in one shot:

    same[i,j] = (classes[i] == classes[j])
    can_suppress = (iou >= thr_i) & upper & same

Sorting globally instead of per class does not change the result either: within
a class, the relative order of a global score sort is identical to a per-class
sort, so the upper-triangular structure restricted to one class is the same
matrix the loop built. Cross-class entries are masked to False, so classes never
interact during the iteration.

This is NOT the coordinate-offset trick (Zheng et al.'s Cluster-NMS README
describes that one). Nothing is added to the box coordinates, so box_iou is
called on the values it was written for and there is nothing new to verify.

RETURN CONTRACT. dynamic_nms_fast returns `torch.nonzero(keep_mask)[0]`, i.e.
indices in ASCENDING ORIGINAL ORDER, and dome_decoder.py:931 depends on that
(`keep_idx[keep_idx >= min_num]`). This preserves it exactly.

SYNC COUNT: one per call (the final nonzero), down from ~55.

Self-test at the bottom compares against the per-class implementation on random
data before anything is run on the model.
"""
import os, sys
sys.path.insert(0, os.getcwd())

import torch

from src.zoo.dome.box_ops import box_iou


def iterative_nms_v2(boxes, scores, classes, iou_thresholds, rounds=12):
    """Drop-in for dynamic_nms_fast. Identical output to iterative_nms, no class loop.

    rounds must be EVEN: even iterates are a superset of the greedy fixed point,
    odd iterates a subset, so stopping on an even round can never drop a box
    greedy would have kept. Convergence needed at most 11 rounds over the 20
    images measured, hence 12.
    """
    assert rounds % 2 == 0, "even rounds only: odd iterates under-keep"
    n = boxes.shape[0]
    dev = boxes.device
    if n == 0:
        return torch.empty(0, dtype=torch.long, device=dev)
    if n == 1:
        return torch.zeros(1, dtype=torch.long, device=dev)

    order = scores.argsort(descending=True)      # index tensor -> no sync
    b = boxes[order]
    thr = iou_thresholds[order]                  # threshold belongs to the SUPPRESSOR
    cls = classes[order]

    iou, _ = box_iou(b, b)
    idx = torch.arange(n, device=dev)
    upper = idx.view(1, -1) > idx.view(-1, 1)            # (i,j) with j > i
    same = cls.view(-1, 1) == cls.view(1, -1)            # replaces the class loop
    can_suppress = (iou >= thr.view(-1, 1)) & upper & same

    alive = torch.ones(n, dtype=torch.bool, device=dev)
    for _ in range(rounds):
        alive = ~(can_suppress & alive.view(-1, 1)).any(dim=0)

    # back to original order, ascending, matching dynamic_nms_fast's contract
    keep = torch.zeros(n, dtype=torch.bool, device=dev)
    keep[order] = alive
    return torch.nonzero(keep, as_tuple=True)[0]


if __name__ == '__main__':
    import sys
    sys.path.insert(0, '.')
    from src.zoo.dome.iterative_nms import iterative_nms

    torch.manual_seed(0)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"--- v2 vs per-class iterative_nms, random data, {dev} ---")
    bad = 0
    for trial in range(40):
        n = torch.randint(50, 400, (1,)).item()
        cx, cy = torch.rand(n, device=dev), torch.rand(n, device=dev)
        wh = torch.rand(n, device=dev) * 0.15 + 0.02
        bx = torch.stack([cx - wh / 2, cy - wh / 2, cx + wh / 2, cy + wh / 2], -1)
        sc = torch.randn(n, device=dev)
        cl = torch.randint(0, 9, (n,), device=dev)
        th = 0.4 + 0.5 * torch.rand(n, device=dev)
        a = iterative_nms(bx, sc, cl, th, rounds=12)
        c = iterative_nms_v2(bx, sc, cl, th, rounds=12)
        if a.shape != c.shape or not torch.equal(a, c):
            bad += 1
            print(f"  trial {trial}: n={n} ref={a.numel()} v2={c.numel()}"
                  f" setdiff={len(set(a.tolist()) ^ set(c.tolist()))}")
    print(f"  mismatches {bad}/40")

    if dev == 'cuda':
        import warnings
        from collections import Counter
        n = 1300
        cx, cy = torch.rand(n, device=dev), torch.rand(n, device=dev)
        wh = torch.rand(n, device=dev) * 0.15 + 0.02
        bx = torch.stack([cx - wh / 2, cy - wh / 2, cx + wh / 2, cy + wh / 2], -1)
        sc, cl = torch.randn(n, device=dev), torch.randint(0, 9, (n,), device=dev)
        th = 0.4 + 0.5 * torch.rand(n, device=dev)
        torch.cuda.synchronize()
        for name, fn in (('per-class', iterative_nms), ('v2', iterative_nms_v2)):
            hits = Counter()
            torch.cuda.set_sync_debug_mode('warn')
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                fn(bx, sc, cl, th, rounds=12)
                torch.cuda.synchronize()
                for r in w:
                    if 'synchroniz' in str(r.message).lower():
                        hits[(r.filename, r.lineno)] += 1
            torch.cuda.set_sync_debug_mode('default')
            print(f"  {name:10} syncs {sum(hits.values())}")
            for (f, ln), v in hits.most_common(4):
                print(f"     {v:>4}  {f.split('/')[-1]}:{ln}")
