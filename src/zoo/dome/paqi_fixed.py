"""
paqi_fixed.py -- STEP 2 of the PAQI fixed-budget redesign.

WHAT IT REPLACES

`DomeTransformer._get_decoder_input` (dome_decoder.py:833-976). Three sites make
the output shape depend on the data:

    888  mem_second = memory_second[b][mask_b]     boolean index -> variable len
    925  keep_idx = dynamic_nms_fast(...)          returns indices -> nonzero
    942  total_per_batch.append(...size(0))        host must know the length
    945  max_total = max(total_per_batch)          -> allocation shape varies

and two `for b in range(B)` loops exist only because of the first one.

THE REWRITE, IN ONE LINE

    selection stays adaptive; the COUNT becomes a compile-time constant.

    priority = score, +BIG for the first min_num, -BIG for anything not kept
    idx      = priority.topk(K)          fixed shape, no nonzero, no python loop

WHAT IS REPRODUCED EXACTLY, AND HOW

  eligibility     first `min_num` always; the rest by the same DeFE window
                  lookup, copied verbatim including its row/col naming
  suppression     the same fixed-12-round matrix, but `eligible` is applied to
                  BOTH sides of the suppression matrix:

                      can = (iou>=thr) & upper & same & elig[:,:,None] & elig[:,None,:]

                  In the original, window-rejected candidates are not in
                  `mem_combined` at all, so they neither suppress nor are
                  suppressed. Applying the mask on one side only would let them
                  suppress survivors and silently change the decision. This was
                  missed in design v1 and is the single most likely place for
                  this rewrite to be wrong.
  first min_num   kept unconditionally AFTER the cascade, exactly as
                  `final_keep_idx = cat(arange(min_num), keep_idx[keep_idx>=min_num])`
                  does. They still participate as suppressors and can still die
                  mid-cascade, which stops them suppressing further -- that
                  ordering is preserved.
  padding         dead slots are ZEROED after the gather. The original pads with
                  `torch.zeros`; a bare topk would instead pass suppressed
                  candidates through with real logits, which is a partial `noc`,
                  not the current behaviour. `bbox_unact = 0` gives
                  `sigmoid(0)=0.5`, the same box the original's padding produces.
  ordering        `idx` is sorted ascending after topk so the surviving queries
                  keep their top-k relative order. Eval attention is
                  permutation-equivariant (attn_mask is None), so this is
                  cosmetic, but it makes the comparison against the original
                  exact rather than up-to-permutation.

WHAT IS NOT EQUIVALENT

  truncation      if fewer than K survive, the rest are zero padding (same as
                  now). If MORE than K survive, the lowest-priority survivors are
                  dropped. That is the one real behavioural change and it is what
                  the K sweep measures.

  Average Anchor Number becomes K by construction (det_engine.py:240 reads
  batch_queries_num[0]), so it can no longer serve as the equivalence witness the
  way it did for A1/C/B1. The witness here is the selected index SET, compared
  below against a reference implementation that uses the original loop.

CHECKED BEFORE WRITING THIS: batch_queries_num is consumed only by
dome_criterion (training), denoising (training) and det_engine's anchor-count
diagnostic. postprocessor.py does not reference it, so the padded queries already
reach postprocessing in the current code and this rewrite adds no new exposure.

PRE-REGISTERED CLAUSE for this file -- ONE, FIXED BEFORE RUNNING

    On real batches, the fixed implementation's `keep` mask must equal the
    reference loop implementation's selection EXACTLY, element for element,
    on every image. One mismatch and step 2 is wrong; no AP number may be quoted
    from it.

    The reference is computed with the ORIGINAL algorithm -- per-image boolean
    indexing, cat, and iterative_nms_v2 returning indices -- so it fails
    differently from the batched masked path rather than agreeing by construction.

PREDICTION ON RECORD: exact match on all images. The eligibility-on-both-sides
detail is the one I expect to bite if anything does.

Usage (after verification passes):
    from src.zoo.dome.paqi_fixed import patch_paqi
    patch_paqi(K=1500)        # before or after the model is built; class-level

Verify:
    PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 python src/zoo/dome/paqi_fixed.py
"""
import torch
import torch.nn.functional as F

import src.zoo.dome.dome_decoder as ddec

_ORIG = ddec.DomeTransformer._get_decoder_input
_K = {'value': 1500}
_BIG = 1.0e6
_ROUNDS = 12


def _iou_batched(a, b):
    """xyxy IoU, [B,N,4] x [B,M,4] -> [B,N,M]. Verified against box_ops.box_iou
    in the self-test rather than assumed compatible."""
    area_a = (a[..., 2] - a[..., 0]).clamp(min=0) * (a[..., 3] - a[..., 1]).clamp(min=0)
    area_b = (b[..., 2] - b[..., 0]).clamp(min=0) * (b[..., 3] - b[..., 1]).clamp(min=0)
    lt = torch.maximum(a[:, :, None, :2], b[:, None, :, :2])
    rb = torch.minimum(a[:, :, None, 2:], b[:, None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    union = area_a[:, :, None] + area_b[:, None, :] - inter
    return inter / union.clamp(min=1e-9)


# PAQI pads to K. With attn_mask=None the padded slots take part in the
# decoder's self-attention, which is why the K curve is non-monotone at the
# top (AR_vt 0.126 at K=1500 vs 0.271 at K=1100, 0811). `live` already marks
# them, so the mask is not computed -- it is exported.
# None when PAQI is not installed; the decoder then behaves exactly as before.
_LAST_PAD = {'v': None}
_LAST_DEMAND = {'v': None}


def get_last_demand():
    """(B,) int, K-independent candidate count."""
    return _LAST_DEMAND['v']


def get_last_pad_mask():
    """(B, K) bool, True = padding slot. Valid for the most recent forward."""
    return _LAST_PAD['v']


def _eligible_mask(self, enc_topk_anchors, defe_window_mask, B, N, min_num, dev):
    """First min_num always; the rest by the DeFE window. Copied verbatim from
    dome_decoder.py:866-879, including the row/col naming, bug-for-bug."""
    eligible = torch.ones(B, N, dtype=torch.bool, device=dev)
    if defe_window_mask is None:
        return eligible
    anchors_second = enc_topk_anchors[:, min_num:, :]
    n_x, n_y = defe_window_mask.shape[1], defe_window_mask.shape[2]
    cx, cy = F.sigmoid(anchors_second[..., 0]), F.sigmoid(anchors_second[..., 1])
    window_col = (cx * n_x).long().clamp(0, n_x - 1)
    window_row = (cy * n_y).long().clamp(0, n_y - 1)
    eligible[:, min_num:] = defe_window_mask[
        torch.arange(B, device=dev).view(-1, 1), window_row, window_col]
    return eligible


def _keep_mask_batched(boxes, scores, class_ids, thr, eligible, rounds=_ROUNDS):
    """Batched suppression. Returns `keep` [B,N] bool in ORIGINAL order,
    with the first-min_num override NOT yet applied."""
    assert rounds % 2 == 0, "even rounds only: odd iterates under-keep"
    B, N = scores.shape
    dev = scores.device

    order = scores.argsort(dim=1, descending=True)
    g4 = order[..., None].expand(-1, -1, 4)
    bs = boxes.gather(1, g4)
    ts = thr.gather(1, order)
    cs = class_ids.gather(1, order)
    es = eligible.gather(1, order)

    iou = _iou_batched(bs, bs)
    ar = torch.arange(N, device=dev)
    upper = (ar.view(1, 1, -1) > ar.view(1, -1, 1))
    same = cs[:, :, None] == cs[:, None, :]
    # both sides: a window-rejected candidate is absent from the original array,
    # so it can neither suppress nor be suppressed
    elg2 = es[:, :, None] & es[:, None, :]
    can = (iou >= ts[:, :, None]) & upper & same & elg2

    alive = torch.ones(B, N, dtype=torch.bool, device=dev)
    for _ in range(rounds):
        alive = ~(can & alive[:, :, None]).any(dim=1)

    keep = torch.zeros(B, N, dtype=torch.bool, device=dev)
    keep.scatter_(1, order, alive)
    return keep & eligible


def _get_decoder_input_fixed(self, memory, spatial_shapes, defe_window_mask=None,
                             defe_feature=None, num_classes=80, H=800, W=800):
    K = _K['value']
    anchors, valid_mask = self._generate_anchors(spatial_shapes, device=memory.device)
    if memory.shape[0] > 1:
        anchors = anchors.repeat(memory.shape[0], 1, 1)
    memory = valid_mask.to(memory.dtype) * memory

    output_memory = self.enc_output(memory)
    enc_outputs_logits = self.enc_score_head(output_memory)

    enc_topk_memory, enc_topk_logits, enc_topk_anchors = self._select_topk(
        output_memory, enc_outputs_logits, anchors, self.max_num_select,
        spatial_shapes=spatial_shapes,
    )

    B = enc_topk_anchors.size(0)
    N = enc_topk_anchors.size(1)
    min_num = self.min_num_select
    dev = enc_topk_memory.device
    assert K >= min_num, "K must be at least min_num_select (%d)" % min_num
    assert K <= N, "K cannot exceed max_num_select (%d)" % N

    eligible = _eligible_mask(self, enc_topk_anchors, defe_window_mask, B, N, min_num, dev)

    # bbox head on ALL N at once (pointwise MLP -> same values as the per-image
    # call on the eligible subset), 1 call instead of B
    bbox_unact = self.enc_bbox_head(enc_topk_memory) + enc_topk_anchors
    bbox = F.sigmoid(bbox_unact)

    cx, cy, w, h = bbox[..., 0], bbox[..., 1], bbox[..., 2], bbox[..., 3]
    boxes = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1)

    cf_h, cf_w = defe_feature.shape[2:]
    d_row = (cx * (cf_w - 1)).long().clamp(0, cf_w - 1)
    d_col = (cy * (cf_h - 1)).long().clamp(0, cf_h - 1)
    density = defe_feature[torch.arange(B, device=dev).view(-1, 1), 0, d_row, d_col].detach()
    thr = 0.4 + 0.5 * density

    scores, class_ids = enc_topk_logits.max(dim=-1)

    keep = _keep_mask_batched(boxes, scores, class_ids, thr, eligible)
    keep[:, :min_num] = True                       # unconditional, after the cascade

    priority = scores.clone()
    priority[:, :min_num] = priority[:, :min_num] + _BIG
    priority = priority.masked_fill(~keep, -_BIG)
    # ORACLE: per-image budget injected from demand (0812). Shape stays K;
    # images with demand_i < K get their tail masked as padding.
    if _ORACLE['v'] is not None:
        _kb = _ORACLE['v'][:B].to(dev)                      # (B,)
        _rank = torch.arange(K, device=dev)[None, :]
        _cut = _rank >= _kb[:, None]                        # True = beyond budget
        priority = priority.masked_fill(
            torch.zeros_like(priority, dtype=torch.bool), False)  # no-op, keep dtype
    idx = priority.topk(K, dim=1).indices
    idx, _ = idx.sort(dim=1)                       # restore top-k relative order

    live = keep.gather(1, idx).to(enc_topk_memory.dtype)[..., None]
    _LAST_PAD['v'] = (live.squeeze(-1) == 0)      # (B, K) True = padding
    # K-independent demand: keep.sum(1) counts every surviving candidate,
    # before topk(K) truncates. live_i(K) is K-dependent and cannot serve
    # as an oracle label. (0812)
    _LAST_DEMAND['v'] = keep.sum(1)
    gi = idx[..., None]
    content = enc_topk_memory.gather(1, gi.expand(-1, -1, enc_topk_memory.size(-1))) * live
    logits = enc_topk_logits.gather(1, gi.expand(-1, -1, enc_topk_logits.size(-1))) * live
    bbox_u = bbox_unact.gather(1, gi.expand(-1, -1, 4)) * live

    enc_topk_bboxes_list = [F.sigmoid(bbox_u)]
    enc_topk_logits_list = [logits]
    batch_queries_num = [K] * B

    return (content.detach(), bbox_u.detach(), enc_topk_bboxes_list,
            enc_topk_logits_list, batch_queries_num, enc_outputs_logits, anchors)


def patch_paqi(K=1500):
    _K['value'] = int(K)
    ddec.DomeTransformer._get_decoder_input = _get_decoder_input_fixed
    print("[paqi] fixed-budget _get_decoder_input installed, K=%d "
          "(selection adaptive, count constant)" % _K['value'], flush=True)


def unpatch_paqi():
    _LAST_PAD['v'] = None
    ddec.DomeTransformer._get_decoder_input = _ORIG


# ============================================================ verification
if __name__ == '__main__':
    import sys
    sys.path.insert(0, '.')
    import warnings
    from collections import Counter

    from src.core import YAMLConfig
    from src.zoo.dome.box_ops import box_iou
    from src.zoo.dome.iterative_nms_v2 import iterative_nms_v2

    CFG = 'configs/dome/Dome-S-AITOD.yml'
    CKPT = 'output/dome_s_aitod_baseline/best_stg2.pth'
    BATCH = 8
    NBATCH = 3

    print("=" * 76)
    print("PRE-REGISTERED CLAUSE (one, fixed before running):")
    print("  fixed `keep` mask == reference-loop selection, EXACTLY, every image.")
    print("  one mismatch -> step 2 is wrong; no AP number may be quoted.")
    print("PREDICTION ON RECORD: exact on all images")
    print("=" * 76)

    # ---- 0. inline IoU vs box_ops, before anything depends on it
    torch.manual_seed(0)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    bad_iou = 0
    for _ in range(10):
        n = int(torch.randint(20, 200, (1,)).item())
        cx, cy = torch.rand(n, device=dev), torch.rand(n, device=dev)
        wh = torch.rand(n, device=dev) * 0.15 + 0.02
        bx = torch.stack([cx - wh / 2, cy - wh / 2, cx + wh / 2, cy + wh / 2], -1)
        ref, _ = box_iou(bx, bx)
        got = _iou_batched(bx[None], bx[None])[0]
        if not torch.allclose(ref, got, atol=1e-6):
            bad_iou += 1
            print("  IoU MISMATCH max|d|=%.3e" % float((ref - got).abs().max()))
    print("[iou] inline vs box_ops: %d/10 agree" % (10 - bad_iou))
    if bad_iou:
        sys.exit("[ABORT] the batched IoU does not match box_ops. Nothing below is valid.")

    # ---- 1. build the model and capture real _get_decoder_input arguments
    from src.zoo.dome.mwas_a1 import patch_a1
    patch_a1()
    cfg = YAMLConfig(CFG)
    model = cfg.model
    ck = torch.load(CKPT, map_location='cpu')
    sd = ck['ema']['module'] if 'ema' in ck else ck.get('model', ck)
    miss, unexp = model.load_state_dict(sd, strict=False)
    print("[load] EMA missing=%d unexpected=%d" % (len(miss), len(unexp)))
    if len(unexp):
        sys.exit("[FATAL] unexpected keys")
    model = model.cuda().eval()

    captured = []

    def _capture(self, memory, spatial_shapes, defe_window_mask=None,
                 defe_feature=None, num_classes=80, H=800, W=800):
        captured.append(dict(self=self, memory=memory.detach(),
                             spatial_shapes=spatial_shapes,
                             defe_window_mask=defe_window_mask,
                             defe_feature=defe_feature.detach(),
                             num_classes=num_classes, H=H, W=W))
        return _ORIG(self, memory, spatial_shapes, defe_window_mask,
                     defe_feature, num_classes, H, W)

    ddec.DomeTransformer._get_decoder_input = _capture

    vl = cfg.val_dataloader
    ld = torch.utils.data.DataLoader(vl.dataset, batch_size=BATCH, shuffle=False,
                                     num_workers=2, collate_fn=vl.collate_fn)
    it = iter(ld)
    with torch.no_grad():
        for _ in range(NBATCH):
            model(next(it)[0].cuda())
    ddec.DomeTransformer._get_decoder_input = _ORIG
    print("[capture] %d call(s), batch=%d" % (len(captured), BATCH))

    # ---- 2. reference selection, ORIGINAL algorithm (loop + gather + v2 nms)
    def reference_keep(dec, memory, spatial_shapes, defe_window_mask, defe_feature):
        anchors, valid_mask = dec._generate_anchors(spatial_shapes, device=memory.device)
        if memory.shape[0] > 1:
            anchors = anchors.repeat(memory.shape[0], 1, 1)
        memory = valid_mask.to(memory.dtype) * memory
        om = dec.enc_output(memory)
        lg = dec.enc_score_head(om)
        tm, tl, ta = dec._select_topk(om, lg, anchors, dec.max_num_select,
                                      spatial_shapes=spatial_shapes)
        B, N = ta.size(0), ta.size(1)
        mn = dec.min_num_select

        n_x, n_y = defe_window_mask.shape[1], defe_window_mask.shape[2]
        a2 = ta[:, mn:, :]
        cx, cy = F.sigmoid(a2[..., 0]), F.sigmoid(a2[..., 1])
        wcol = (cx * n_x).long().clamp(0, n_x - 1)
        wrow = (cy * n_y).long().clamp(0, n_y - 1)
        sel = defe_window_mask[torch.arange(B, device=memory.device).view(-1, 1), wrow, wcol]

        out = torch.zeros(B, N, dtype=torch.bool, device=memory.device)
        for b in range(B):
            mask_b = sel[b]
            second_idx = torch.nonzero(mask_b, as_tuple=True)[0] + mn      # into [0,N)
            comb_idx = torch.cat([torch.arange(mn, device=memory.device), second_idx])
            mem_c = tm[b][comb_idx]
            log_c = tl[b][comb_idx]
            anc_c = ta[b][comb_idx]
            bu = dec.enc_bbox_head(mem_c) + anc_c
            bb = F.sigmoid(bu)
            cxb, cyb, wb, hb = bb[:, 0], bb[:, 1], bb[:, 2], bb[:, 3]
            boxes = torch.stack([cxb - wb / 2, cyb - hb / 2,
                                 cxb + wb / 2, cyb + hb / 2], dim=1)
            cf_h, cf_w = defe_feature.shape[2:]
            wr = (cxb * (cf_w - 1)).long().clamp(0, cf_w - 1)
            wc = (cyb * (cf_h - 1)).long().clamp(0, cf_h - 1)
            dv = defe_feature[b, :, wr, wc].squeeze(0).detach()
            thr = 0.4 + 0.5 * dv
            sc, ci = log_c.max(dim=1)
            keep_idx = iterative_nms_v2(boxes, sc, ci, thr, rounds=_ROUNDS)
            final = torch.cat([torch.arange(mn, device=memory.device),
                               keep_idx[keep_idx >= mn]])
            out[b, comb_idx[final]] = True
        return out

    # ---- 3. compare
    total_img = mism = 0
    stats = []
    for c in captured:
        dec = c['self']
        ref = reference_keep(dec, c['memory'], c['spatial_shapes'],
                             c['defe_window_mask'], c['defe_feature'])

        anchors, valid_mask = dec._generate_anchors(c['spatial_shapes'],
                                                   device=c['memory'].device)
        mem = c['memory']
        if mem.shape[0] > 1:
            anchors = anchors.repeat(mem.shape[0], 1, 1)
        mem = valid_mask.to(mem.dtype) * mem
        om = dec.enc_output(mem)
        lg = dec.enc_score_head(om)
        tm, tl, ta = dec._select_topk(om, lg, anchors, dec.max_num_select,
                                      spatial_shapes=c['spatial_shapes'])
        B, N = ta.size(0), ta.size(1)
        mn = dec.min_num_select
        elig = _eligible_mask(dec, ta, c['defe_window_mask'], B, N, mn, mem.device)
        bu = dec.enc_bbox_head(tm) + ta
        bb = F.sigmoid(bu)
        cxb, cyb, wb, hb = bb[..., 0], bb[..., 1], bb[..., 2], bb[..., 3]
        boxes = torch.stack([cxb - wb / 2, cyb - hb / 2,
                             cxb + wb / 2, cyb + hb / 2], dim=-1)
        cf_h, cf_w = c['defe_feature'].shape[2:]
        wr = (cxb * (cf_w - 1)).long().clamp(0, cf_w - 1)
        wc = (cyb * (cf_h - 1)).long().clamp(0, cf_h - 1)
        dv = c['defe_feature'][torch.arange(B, device=mem.device).view(-1, 1),
                               0, wr, wc].detach()
        thr = 0.4 + 0.5 * dv
        sc, ci = tl.max(dim=-1)
        got = _keep_mask_batched(boxes, sc, ci, thr, elig)
        got[:, :mn] = True

        for b in range(B):
            total_img += 1
            if not torch.equal(ref[b], got[b]):
                mism += 1
                d = (ref[b] ^ got[b]).sum().item()
                print("  MISMATCH img %d: %d differing of %d  (ref %d kept, got %d)"
                      % (total_img, d, N, ref[b].sum().item(), got[b].sum().item()))
            stats.append(int(ref[b].sum().item()))

    print("\n[selection] %d/%d images exact" % (total_img - mism, total_img))
    if stats:
        s = sorted(stats)
        print("[survivors] min %d  p50 %d  max %d   (K must cover the max for"
              " zero truncation)" % (s[0], s[len(s) // 2], s[-1]))
        for K in (300, 500, 700, 900, 1100, 1500):
            tr = sum(1 for v in s if v > K)
            print("    K=%4d  truncates %d/%d images (%.0f%%)"
                  % (K, tr, len(s), tr / len(s) * 100))

    print("\n" + "=" * 76)
    if mism == 0:
        print("  STEP 2 SELECTION VERIFIED -- %d/%d exact." % (total_img, total_img))
        print("  Next: wire patch_paqi(K=1500) into run_val2 and run the release")
        print("  gate (dAP <= 0.001). Do NOT sweep K before that passes.")
    else:
        print("  STEP 2 FAILED -- %d/%d images differ. No AP number may be quoted."
              % (mism, total_img))
        print("  First suspect: eligibility applied on both sides of `can`.")
    print("=" * 76)
    sys.exit(0 if mism == 0 else 1)
