"""
dar_setup.py -- one call to wire DAR, one call to prove it was wired correctly.

Replaces the three by-hand edits the patcher could not do safely, and adds the
check that catches the two ordering mistakes which otherwise surface only after a
full run has been wasted.

    from dar_setup import wire_dar, verify_dar_setup

    model = cfg.model
    load_checkpoint(model)              # 4-level weights
    wire_dar(model)                     # expand + plumbing + arm freezing
    optimizer = build_optimizer(model)  # AFTER wire_dar
    verify_dar_setup(model, optimizer)  # aborts on a bad setup

TWO ORDERING CONSTRAINTS, both silent when violated:

  wire_dar AFTER loading the checkpoint
      expand_attention_levels widens sampling_offsets and attention_weights from
      4 levels to 5. A 4-level checkpoint will not load into an already-widened
      module, so doing this first fails at load time -- loudly, at least.

  wire_dar BEFORE the solver wraps the model in DDP
      DDP fixes its reduction set at construction from the requires_grad flags as
      they stand at that moment. Freeze afterwards and the flag changes, but the
      reduction set does not -- the run still aborts on the unused parameter.
      wire_dar raises if handed a wrapped model.

  wire_dar BEFORE building the optimizer
      The gate's parameters are created frozen so that arms without a fine level
      do not hand DDP a trainable parameter that never receives a gradient. Arm C
      unfreezes them, and most optimizer builders skip requires_grad=False at
      construction. Unfreeze after the optimizer exists and the gate simply never
      trains -- the run completes, the gate reads -6 at the end, and the verdict
      says "the fine level carries nothing" when in fact it was never given a
      chance. verify_dar_setup exists specifically to catch this.
"""
import torch


def _find_encoder(model):
    for attr in ('encoder',):
        if hasattr(model, attr):
            return getattr(model, attr)
    for _n, m in model.named_modules():
        if hasattr(m, 'use_dar'):
            return m
    raise RuntimeError("encoder not found (no module carries use_dar)")


def _find_inner_decoder(model):
    for _n, m in model.named_modules():
        if hasattr(type(m), 'value_op'):
            return m
    raise RuntimeError("TransformerDecoder not found (nothing defines value_op)")


def wire_dar(model, verbose=True, force=False):
    """Detects the arm from the config, expands the attention, connects the two
    tensors the patcher could not connect, and sets requires_grad per arm.

    Arm is read from the encoder rather than passed in, so there is no second
    place for it to disagree with the config.
    """
    if type(model).__name__ in ('DistributedDataParallel', 'DataParallel'):
        raise RuntimeError(
            "wire_dar was called on an already-wrapped model. DDP decides which "
            "parameters to reduce at construction time, reading requires_grad as "
            "it stands then, so freezing afterwards has no effect and the run "
            "aborts on the first backward. Call wire_dar on the bare model, "
            "before the solver wraps it.")

    enc = _find_encoder(model)
    use_dar = getattr(enc, 'use_dar', False)
    mode = getattr(getattr(enc, 'dar', None), 'mode', None)
    arm = 'A' if not use_dar else ('C' if mode == 'full' else 'B')
    if verbose:
        print(f"[dar] arm {arm}  (use_dar={use_dar}, mode={mode})")

    if arm == 'A':
        # No fine level, so no expansion: a 5-level attention fed a 4-level value
        # tuple is a shape error. Everything DAR-owned is frozen -- these modules
        # are never called here, and a trainable parameter that receives no
        # gradient makes DDP abort.
        n = 0
        for _nm, m in model.named_modules():
            if type(m).__name__ == 'DARQueryGate':
                for p in m.parameters():
                    p.requires_grad = False
                n += 1
        # With use_dar False in the config, B2 never builds enc.dar and this is a
        # no-op. It matters when someone constructs with use_dar True and flips
        # the flag afterwards: 36,736 orphaned trainable parameters, and DDP dies
        # on the first step with a message that points nowhere near the cause.
        n_dar = 0
        if hasattr(enc, 'dar'):
            for p in enc.dar.parameters():
                p.requires_grad = False
                n_dar += 1
        if verbose:
            print(f"[dar] arm A: no expansion, {n} gate(s) frozen"
                  + (f", enc.dar frozen ({n_dar} tensors)" if n_dar else ""))
        return arm

    from dar_integrate import expand_attention_levels

    inner = _find_inner_decoder(model)
    n_exp = 0
    for layer in inner.layers:
        if not hasattr(layer.cross_attn, 'dar_slice'):
            expand_attention_levels(layer.cross_attn, n_new_points=4, verbose=False)
            n_exp += 1
        for p in layer.dar_gate.parameters():
            p.requires_grad = True

    if arm == 'B':
        # 'upsample' never calls tap_proj. Freeze it or DDP aborts, and excluding
        # that path is the entire point of this arm.
        for p in enc.dar.tap_proj.parameters():
            p.requires_grad = False

    # --- plumbing, WITHOUT forward wrappers.
    #
    # Wrappers were the original approach and they cannot work here. Assigning
    # enc.forward = f puts a plain function in the instance __dict__, and
    # copy.deepcopy treats functions as atomic: ModelEMA's copy inherits the very
    # same closure, which still points at the ORIGINAL encoder. evaluate() calls
    # .eval() only on the EMA copy, so the original stays in train mode, the
    # `if not self.training` conversion is skipped entirely, pixel xyxy boxes are
    # read as cxcywh, and DeFE asks for a 1.2M-square Gaussian kernel -- the 5.9 TB
    # allocation. Re-wrapping the EMA only chained a second wrapper onto the first.
    #
    # A module reference has none of that trouble: deepcopy memoises, so the copy's
    # reference resolves to the copy's own backbone. object.__setattr__ bypasses
    # nn.Module registration, which would otherwise list the backbone twice in
    # named_parameters and break both the optimizer regex and DDP.
    object.__setattr__(enc, "_backbone_ref", model.backbone)


    if verbose:
        print(f"[dar] arm {arm}: expanded {n_exp} layer(s), plumbing wired")
    return arm


@torch.no_grad()
def verify_dar_setup(model, optimizer=None, strict=True):
    # unlike wire_dar, this one runs after DDP has wrapped the model, so it has to
    # look through the wrapper
    """Checks what a bad setup looks like from the outside: nothing.

    Returns True when everything lines up. With strict=True a failure raises, so
    a misordered setup stops here instead of thirty epochs later.
    """
    model = getattr(model, 'module', model)
    enc = _find_encoder(model)
    use_dar = getattr(enc, 'use_dar', False)
    inner = _find_inner_decoder(model)
    problems = []

    expanded = [hasattr(l.cross_attn, 'dar_slice') for l in inner.layers]
    if use_dar and not all(expanded):
        problems.append(f"attention not expanded on all layers: {expanded}")
    if not use_dar and any(expanded):
        problems.append("arm A must NOT expand -- 5 levels of attention will be "
                        "handed a 4-level value tuple")

    gates = [m for _n, m in model.named_modules()
             if type(m).__name__ == 'DARQueryGate']
    trainable = sum(p.requires_grad for g in gates for p in g.parameters())
    if use_dar and trainable == 0:
        problems.append("gate parameters are all frozen while a fine level exists "
                        "-- the gate can never open and the arm is arm A in disguise")
    if not use_dar and trainable > 0:
        problems.append("gate is trainable but never called -- DDP will abort on "
                        "the unused parameter")

    if optimizer is not None and use_dar:
        in_opt = {id(p) for g in optimizer.param_groups for p in g['params']}
        missing = [n for n, p in model.named_parameters()
                   if 'dar_gate' in n and p.requires_grad and id(p) not in in_opt]
        if missing:
            problems.append(
                f"{len(missing)} gate parameter(s) are trainable but absent from "
                f"the optimizer -- wire_dar ran AFTER the optimizer was built, so "
                f"they will never update. e.g. {missing[0]}")
        lrs = [g.get('lr') for g in optimizer.param_groups
               for p in g['params'] if id(p) in
               {id(q) for n, q in model.named_parameters() if 'dar_gate' in n}]
        if lrs and max(lrs) < 1e-3:
            problems.append(
                f"gate learning rate is {max(lrs):.1e}. It has to travel from -6 "
                f"to ~0 before the fine level participates; at this rate that "
                f"consumes the whole budget. Give '.*dar_gate.*' its own group at "
                f"1e-2.")

    if problems:
        msg = "[dar] SETUP PROBLEMS\n  - " + "\n  - ".join(problems)
        if strict:
            raise RuntimeError(msg)
        print(msg)
        return False

    print(f"[dar] setup OK  (arm {'A' if not use_dar else ('C' if enc.dar.mode == 'full' else 'B')}"
          f", {sum(expanded)}/{len(expanded)} layers expanded, "
          f"{trainable} trainable gate params)")
    return True


def log_gate_by_size(model, pred_boxes, orig_wh, bands=((0, 8), (8, 16), (16, 32), (32, 1e9))):
    """Gate value bucketed by predicted box size -- the readout that makes a null
    result informative rather than merely negative.

    A single scalar gate averages over queries, so "helps tiny, hurts medium"
    collapses to roughly zero and reads as dead. Bucketed, a failed run still says
    WHICH scale wanted the fine level, which is the thing seventeen dead axes never
    produced. Call once per epoch with the eval-layer output.
    """
    inner = _find_inner_decoder(model)
    g = getattr(inner.layers[-1], 'dar_gate', None)
    if g is None or g.last_gate is None:
        return {}
    gate = g.last_gate.flatten().float()
    ow, oh = orig_wh
    sz = (pred_boxes[..., 2] * ow * pred_boxes[..., 3] * oh).clamp(min=1e-9).sqrt().flatten()
    out = {}
    for lo, hi in bands:
        m = (sz >= lo) & (sz < hi)
        if m.sum() > 0:
            out[f"gate_{lo}_{hi if hi < 1e8 else 'inf'}"] = float(gate[m].mean())
    return out

