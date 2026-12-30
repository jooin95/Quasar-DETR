"""
dar_module.py  --  Density-Allocated Resolution, minimal test build

Adds a genuine stride-2 value level for the decoder's deformable attention.
Selection is deliberately ABSENT in this build: selection reduces the cost of
the module, and there is no point optimizing the cost of something whose value
is unmeasured. The coverage sweep (density needs p~0.35-0.50 vs oracle p=0.15,
block=8) becomes the blueprint for that optimization ONLY IF this test passes.

--------------------------------------------------------------------------
WHY THIS IS NOT SHR AGAIN
--------------------------------------------------------------------------
SHR (this project, ~May) had the same intent and died of three implementation
defects, not because the resolution hypothesis was refuted:

  defect 1  adaptive_avg_pool2d squashed the high-res result back to stride-8,
            so the net resolution gain was ZERO -- SHR never actually tested
            whether resolution helps.
     here:  the level is produced at stride 2 and CONSUMED at stride 2. It is
            appended to the decoder's spatial_shapes as (H/2, W/2). Nothing
            pools it. If any integration step reduces it, the test is void.

  defect 2  an alignment loss forced the new features to match the low-res
            ones, erasing the information they had just gained.
     here:  no alignment loss of any kind. The only gradient into this module
            comes from the detection loss.

  defect 3  selection by absolute density value -- a poor selector, now
            quantified (needs 2-2.7x the oracle's budget for equal coverage).
     here:  no selection at all in this build, so the defect cannot apply.

--------------------------------------------------------------------------
THE ARM THAT MATTERS
--------------------------------------------------------------------------
Bilinear upsampling of the stride-4 encoder output lands on a stride-2 grid but
carries NO new spatial information. If the fused level is dominated by that
path, the gate can grow while nothing about resolution was tested -- a soft
rerun of defect 1. Hence `mode`:

  'full'     tap + upsampled semantics        <- arm C, the real thing
  'upsample' upsampled semantics only         <- arm B, control: extra level,
                                                  zero new information
  'off'      module bypassed entirely         <- arm A, control: fine-tune only
                                                  (or just force gate to 0)

C > B is what supports the resolution hypothesis. C ~= B means the gain came
from having another level, not from stride-2 detail.
Run A and C first; run B only if C wins.

--------------------------------------------------------------------------
COST
--------------------------------------------------------------------------
At 800x800 (stride-2 grid 400x400 = 160k positions), channels kept at 64
throughout with depthwise 3x3, projecting to 256 only at the very end:

    1x1  32->64   @160k     0.66 GFLOPs
    dw3x3   64    @160k     0.18
    1x1 256->64   @40k      1.31   (semantics path, computed at stride 4)
    dw3x3   64    @160k     0.18
    1x1  64->256  @160k     5.24   <-- this IS the value projection
                            -----
                            ~7.6 GFLOPs  (+4.9% on Dome-S's 154)

A 3x3 dense conv at 256ch on this grid would alone be 189 GFLOPs, which is why
everything here is depthwise and 64-wide until the last step.

CRITICAL -- the value_proj trap: MSDeformAttn runs value_proj over the whole
flattened memory INSIDE EVERY DECODER LAYER. Feeding 160k raw tokens through it
costs ~21 GFLOPs per layer (~63 for 3 layers, +41% on the model). This module
therefore emits the level ALREADY IN VALUE SPACE, and the integration must
append it AFTER value_proj rather than before. See integration note 3.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DARFineLevel(nn.Module):
    """Builds one stride-2 value-space feature level.

    Args:
        tap_channels:  channels of the backbone stride-2 tap. For HGNetV2-B0 the
                       tap is taken after `torch.cat([x1, x2], 1)` inside
                       StemBlock.forward, which is 2 * mid_chs = 32.
        enc_channels:  hidden_dim of the encoder output used for semantics (256).
        mid_channels:  internal width. Keep small; this runs at 4x the area of
                       the stride-4 grid.
        out_channels:  must equal the decoder's d_model (256).
        mode:          'full' | 'upsample' | 'off'   (see module docstring)
        out_norm:      LayerNorm on the output so its scale is comparable to the
                       encoder memory it sits beside. See the note at to_value.
                       Verify against memory at integration time regardless:
                           print(fine.std().item(), memory.std().item())
                       These should be the same order of magnitude.
    """

    def __init__(self, tap_channels=32, enc_channels=256, mid_channels=64,
                 out_channels=256, mode='full', out_norm=True):
        super().__init__()
        assert mode in ('full', 'upsample', 'off')
        self.mode = mode
        self.out_channels = out_channels

        # detail path: the ONLY source of genuinely new spatial information
        self.tap_proj = nn.Sequential(
            nn.Conv2d(tap_channels, mid_channels, 1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels, 3, padding=1,
                      groups=mid_channels, bias=False),   # depthwise
            nn.BatchNorm2d(mid_channels),
        )

        # semantics path: reduce at stride 4 (cheap), then upsample
        self.sem_proj = nn.Sequential(
            nn.Conv2d(enc_channels, mid_channels, 1, bias=False),
            nn.BatchNorm2d(mid_channels),
        )

        self.fuse = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels, 3, padding=1,
                      groups=mid_channels, bias=False),   # depthwise
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
        )

        # final 1x1 doubles as the deformable-attention value projection
        self.to_value = nn.Conv2d(mid_channels, out_channels, 1)
        nn.init.xavier_uniform_(self.to_value.weight)
        nn.init.zeros_(self.to_value.bias)

        # Value magnitude decides how loud this level is. Softmax attention
        # weights come from the query, not from the value, so a level whose
        # values are an order of magnitude smaller than memory's contributes
        # proportionally less no matter how wide the gate opens. That is exactly
        # how LQE failed: corr(quality, IoU) was 0.374, but additive fusion into
        # a larger-variance logit left corr(final) equal to corr(base). A level
        # can die from being quiet rather than from being useless, and the two
        # look identical in the results.
        self.out_norm = nn.LayerNorm(out_channels) if out_norm else None

    def forward(self, tap, enc_s4):
        """tap: [B, tap_c, H/2, W/2]   enc_s4: [B, enc_c, H/4, W/4]
        returns [B, out_c, H/2, W/2] in VALUE space (skip value_proj)."""
        if self.mode == 'off':
            return None
        Hs, Ws = tap.shape[-2:]
        sem = F.interpolate(self.sem_proj(enc_s4), size=(Hs, Ws),
                            mode='bilinear', align_corners=False)
        x = sem if self.mode == 'upsample' else sem + self.tap_proj(tap)
        v = self.to_value(self.fuse(x))
        if self.out_norm is not None:
            v = self.out_norm(v.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return v


class DARQueryGate(nn.Module):
    """Per-query gate on the fine level, as an additive bias on that level's
    attention logits before softmax.

    Per-query rather than a single scalar on purpose. A scalar averages over
    queries, so "helps tiny, hurts medium" collapses to ~0 and reads as dead.
    With a per-query gate the run still yields information if it fails: log
    `last_gate` against predicted box size and you learn WHICH scale wanted the
    fine level. That is what the previous 17 dead axes never produced.

    init_bias is large-negative so the fine level receives a negligible share
    of the attention mass at step 0; the model starts numerically at baseline
    and the level can only be adopted if it earns it.

    WHY -6 AND NOT -8, AND WHY THIS NEEDS ITS OWN LEARNING RATE:
    the gate has to travel from init to ~0 before the fine level participates
    at all, and that travel comes out of the fine-tuning budget. Adam moves each
    parameter about lr per step, so on the bias alone -8 at lr 2e-4 is 40k steps
    -- roughly the entire 30-epoch budget at ~1.4k steps/epoch. The weight path
    is much faster (256 dims each moving ~lr, so the logit spreads ~lr*sqrt(256)
    per step, opening for some queries within a few thousand steps), but relying
    on that is leaving the experiment's validity to chance. -6 plus a dedicated
    param group at lr 1e-2 opens in ~600 steps on the bias alone.

    -4 would be faster still but puts ~0.5% of the attention mass on the fine
    level at init, which risks failing the <1e-3 integration check against the
    baseline. -6 leaves ~6e-4 and passes.

    Give the gate its own optimizer group:
        - params: '.*dar_gate.*'
          lr: 0.01
    """

    def __init__(self, d_model=256, init_bias=-6.0):
        super().__init__()
        self.fc = nn.Linear(d_model, 1)
        nn.init.zeros_(self.fc.weight)
        nn.init.constant_(self.fc.bias, init_bias)
        self.last_gate = None          # [B, Len_q] -- log this per size band

    def forward(self, query):
        """query: [B, Len_q, d_model] -> bias [B, Len_q, 1]"""
        b = self.fc(query)
        self.last_gate = b.detach().squeeze(-1)
        return b


def apply_fine_level_bias(attn_logits, bias, fine_level_idx, n_points):
    """Add the per-query gate to the fine level's slice of the attention logits.

    attn_logits: [B, Len_q, n_heads, n_levels * n_points]  (pre-softmax)
    bias:        [B, Len_q, 1]
    Call this immediately BEFORE the softmax over (n_levels * n_points).
    """
    B, Lq, nH, LP = attn_logits.shape
    a = attn_logits.view(B, Lq, nH, -1, n_points)
    # additive mask rather than an in-place write into a view: writing into a
    # view of a grad-carrying tensor trips autograd, and bias must broadcast as
    # [B, Lq, 1, 1] over [B, Lq, n_heads, n_points]
    add = torch.zeros_like(a)
    add[:, :, :, fine_level_idx, :] = bias[:, :, :, None]
    return (a + add).view(B, Lq, nH, LP)


# ---------------------------------------------------------------------------
# INTEGRATION -- four edits. Verify each; a mistake in 1 or 3 voids the test.
# ---------------------------------------------------------------------------
#
# 1) EXPOSE THE STRIDE-2 TAP  (src/nn/backbone/hgnetv2.py, StemBlock.forward)
#    The tap is the tensor right after the concat, before stem3 halves it:
#
#        x = torch.cat([x1, x2], dim=1)      # <-- [B, 2*mid_chs, H/2, W/2]
#        self.tap = x                        # add this line
#        x = self.stem3(x)
#
#    Then surface it from the backbone's forward (e.g. `self.stem.tap`) and
#    include it in what the backbone returns. For B0, 2*mid_chs = 32.
#    Storing it on the module is simplest but is not DDP-safe to rely on across
#    ranks -- returning it explicitly is cleaner if the plumbing allows.
#
# 2) BUILD THE LEVEL  (src/zoo/dome/hybrid_encoder.py, forward)
#    After the encoder finishes and proj_feats/memory are final:
#
#        fine = self.dar(tap, proj_feats[0])     # proj_feats[0] is stride-4
#        out['dar_fine'] = fine                  # [B, 256, H/2, W/2]
#
#    Do NOT run it through MWAS, DeFE, pooling, or any fusion that reduces its
#    spatial size. It must reach the decoder at (H/2, W/2). This is SHR
#    defect 1 and it is the single easiest way to void this experiment.
#
# 3) APPEND AS A PRE-PROJECTED VALUE LEVEL  (dome_decoder.py, MSDeformAttn)
#    The level is already in value space. Concatenate it to `value` AFTER
#    value_proj, and prepend its shape to spatial_shapes so the fine level is
#    index 0 (or append and set fine_level_idx accordingly -- just be consistent
#    with apply_fine_level_bias):
#
#        value = self.value_proj(input_flatten)          # existing
#        value = torch.cat([fine_flat, value], 1)        # fine_flat: [B, HsWs, C]
#        spatial_shapes = [(Hs, Ws)] + spatial_shapes
#
#    Running the fine level through value_proj instead costs ~21 GFLOPs PER
#    DECODER LAYER. Also update level_start_index and n_levels, and extend the
#    sampling_offsets / attention_weights output dims by one level (initialize
#    the new slice the same way the existing ones are, so geometry is sane).
#
# 4) GATE  (dome_decoder.py, decoder layer)
#        bias = self.dar_gate(tgt)
#        attn_logits = apply_fine_level_bias(attn_logits, bias, 0, n_points)
#        ... existing softmax ...
#
# ---------------------------------------------------------------------------
# BEFORE STARTING
# ---------------------------------------------------------------------------
#   * confirm use_shr is False in the active config -- both modules live in
#     hybrid_encoder.py and running them together makes attribution impossible
#   * print torch.cuda.max_memory_allocated() after the first training
#     iteration. The fine level adds ~82MB/image of value tensor plus backward
#     activations; it should fit at 1 image/GPU on 24GB, but an OOM three days
#     into a run is the most expensive way to find out it does not
#   * log dar_gate.last_gate bucketed by predicted box size every epoch. This
#     is the primary readout, and the thing that makes a null result still
#     informative
#
# ---------------------------------------------------------------------------
# VERDICT CRITERIA (fix these before looking at any number)
# ---------------------------------------------------------------------------
#   necessary : the gate grows meaningfully above its init for tiny/small
#               queries. If it stays at init, the level carries nothing the
#               model wants -- stop that day.
#   sufficient: arm C beats arm A (gate forced to init) on AR@0.75 under an
#               identical fine-tune schedule. Compare against arm A, never
#               against the 148-epoch baseline -- a 20-30ep fine-tune cannot be
#               held to a number produced by five times the training.
#   attribution: only if C beats A, run arm B. C must also beat B, or the gain
#               came from an extra level rather than from stride-2 detail.
#
#   the branch that is easy to leave out -- GATE GROWS BUT AR@0.75 DOES NOT:
#       Log on two axes, gate bucketed by predicted box size AND AR bucketed by
#       band x IoU threshold. The two readings separate two different outcomes
#       that a single number would merge:
#         gate grows only on medium queries
#             resolution is not what tiny needs. Conclusion is the same as a
#             dead gate, but the reason is different and worth reporting.
#         gate grows on tiny queries, AR@0.75 flat
#             the model uses the information for something other than box
#             refinement (classification, or feeding the regression a signal it
#             cannot convert). Next step would be to attach the fine level to
#             the regression branch specifically rather than to the shared
#             cross-attention -- a different module, not a dead direction.


if __name__ == '__main__':
    # This file is a library -- importing it is the normal use. Running it
    # directly executes this self-test so the pieces can be verified in place
    # before any integration work starts.
    print("=== DARFineLevel ===")
    m = DARFineLevel(tap_channels=32, enc_channels=256,
                     mid_channels=64, out_channels=256, mode='full',
                     out_norm=True)
    tap = torch.randn(2, 32, 400, 400)      # stride-2, HGNetV2-B0 stem tap
    enc = torch.randn(2, 256, 200, 200)     # stride-4 encoder output
    for mode in ('full', 'upsample', 'off'):
        m.mode = mode
        out = m(tap, enc)
        print(f"  {mode:9s} -> {tuple(out.shape) if out is not None else None}")
    n_par = sum(p.numel() for p in m.parameters())
    print(f"  params    -> {n_par:,}")
    assert n_par < 100_000, "unexpectedly large; check channel widths"

    print("\n=== DARQueryGate ===")
    nL, nP, nH, B, Lq = 5, 4, 8, 2, 300     # 5 levels = 4 existing + 1 fine
    g = DARQueryGate(d_model=256, init_bias=-6.0)
    q = torch.randn(B, Lq, 256)
    bias = g(q)
    print(f"  bias shape -> {tuple(bias.shape)}  "
          f"init value {float(bias[0,0,0].detach()):.2f}")

    m.mode = 'full'
    fake_memory = torch.randn(2, 40000, 256)          # stands in for encoder memory
    fine = m(tap, enc)
    print(f"  value std  fine {fine.std().item():.3f}  vs memory-like "
          f"{fake_memory.std().item():.3f}  (same order = audible)")

    logits = torch.randn(B, Lq, nH, nL * nP, requires_grad=True)
    gated = apply_fine_level_bias(logits, bias, fine_level_idx=0, n_points=nP)
    delta = (gated - logits).detach()
    print(f"  fine-level delta {float(delta[0,0,0,0]):+.2f} | "
          f"other levels {float(delta[0,0,0,nP]):+.2f}  (must be 0.00)")
    assert abs(float(delta[0, 0, 0, nP])) < 1e-6, "bias leaked into other levels"

    w = gated.softmax(-1).view(B, Lq, nH, nL, nP)
    mass_closed = float(w[:, :, :, 0, :].sum(-1).mean().detach())
    print(f"  fine attn mass @init      {mass_closed:.6f}  (must be ~0: "
          f"model starts at baseline)")
    assert mass_closed < 1e-3, "gate is not closed at init"

    gated.sum().backward()
    print(f"  backward OK, grad finite  {bool(torch.isfinite(g.fc.bias.grad).all())}")

    g_open = DARQueryGate(d_model=256, init_bias=0.0)
    w_open = apply_fine_level_bias(logits.detach(), g_open(q),
                                   0, nP).softmax(-1).view(B, Lq, nH, nL, nP)
    mass_open = float(w_open[:, :, :, 0, :].sum(-1).mean().detach())
    print(f"  fine attn mass @gate open {mass_open:.4f}  "
          f"(uniform share of {nL} levels = {1/nL:.3f})")

    print("\nAll checks passed. The gate spans closed -> fully participating,")
    print("so training can adopt the fine level only if it earns it.")
    print("Remember: give dar_gate its own param group at lr 1e-2, or it spends")
    print("the fine-tuning budget just travelling from its init.")
