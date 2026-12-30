"""
mwas_a1.py -- A1: express MWAS window selection as a MASK instead of a GATHER.

WHAT IT REPLACES. WindowProcessor.forward currently does, per batch item:

    valid_windows = torch.nonzero(defe_mask[b])       # GPU tensor
    for i, j in valid_windows:                        # <-- python loop over it
        win_feat = windows[i, j]                      # i,j are GPU scalars -> .item()
        ...
    for idx, (i, j) in enumerate(indices):            # <-- and again
        reconstructed[b, :, i*ws:..., j*ws:...] += feats[idx]

Measured cost: 14 host round trips per selected window. img0 keeps 77 windows and
the sync trace shows 154 = 77x2 (:369), 308 = 77x4 (:406), 616 = 77x8 (:401),
total 1,078 -- attribution closed by arithmetic, not inference.

WHAT A1 DOES. Keep all N = num_win_h * num_win_w windows at fixed shape and block
the non-selected ones in the ACROSS-WINDOW attention with key_padding_mask, then
apply the selection multiplicatively at reconstruction.

  - no torch.nonzero, no python loop over GPU indices, no .item()  -> sync 0
  - shape is constant regardless of keep-ratio                     -> graph-capturable
  - output is IDENTICAL to baseline for the selected windows

WHY THAT IS EQUIVALENT. AxisPermutedEncoder runs the SAME layer twice per pass:
call 1 attends over L (tokens inside a window, independent per window), call 2
attends over N (across windows). Only the second mixes windows, so it is the only
place selection matters. Masking the non-selected keys there makes every selected
query attend to exactly the set it saw in the baseline. Non-selected windows still
compute (and produce garbage) but are discarded by the multiplicative mask, and
they cannot leak into selected outputs because they are masked out of the softmax.
LayerNorm and the residual are per-token, so they do not mix windows either.

Verified numerically on the exact layer structure: max |diff| 7.2e-07 over 8
trials (fp32 rounding). Equivalence is claimed in EVAL only -- in training the
dropout pattern differs because more tokens flow.

NOT INCLUDED (deliberately, they are separate steps with their own dAP gates):
  A2  drop the mask entirely so every window gets enhanced. NOT equivalent:
      baseline leaves ~48% of the feature map un-enhanced
      (reconstructed = backbone.clone(); only selected windows get +=).
  A3  undo the axis factorisation for full attention. The budget consumer.

Usage:
    from src.zoo.dome.mwas_a1 import patch_a1, unpatch_a1
    patch_a1()      # swaps WindowProcessor.forward; weights untouched
    ...
    unpatch_a1()
"""
import os
import torch

from src.zoo.dome.get_roi_features import WindowProcessor

_ORIG_FORWARD = WindowProcessor.forward


def _layer_call(layer, q, k, v, key_padding_mask=None):
    """AxisPermutedEncoderLayer.forward, plus key_padding_mask.

    Copied rather than patched so the original class is untouched; the parameter
    tensors are the same objects, so EMA weights load unchanged.
    """
    src = residual = v
    if layer.normalize_before:
        src = layer.norm1(src)

    src, _ = layer.self_attn(q, k, value=src, key_padding_mask=key_padding_mask)

    src = residual + layer.dropout1(src)
    if not layer.normalize_before:
        src = layer.norm1(src)

    residual = src
    if layer.normalize_before:
        src = layer.norm2(src)
    src = layer.linear2(layer.dropout(layer.activation(layer.linear1(src))))
    src = residual + layer.dropout2(src)
    if not layer.normalize_before:
        src = layer.norm2(src)
    return src


def forward_a1(self, backbone_memory, defe_feature_filtered, window_size, glob_pos_embed):
    B, C, H, W = backbone_memory.shape
    ws = window_size
    assert H % ws == 0 and W % ws == 0, "H and W must be divisible by window_size"
    nh, nw = H // ws, W // ws
    N, L = nh * nw, ws * ws

    # --- windows and the selection mask (unchanged; both are pure GPU ops)
    windows, defe_mask = self._prepare_windows(backbone_memory, defe_feature_filtered, ws)

    # 축 34: keep=0 끝점.  delta = x * keep = 0 이므로 return 은 backbone_memory 와
    # 비트 동일하다.  창 인코더를 아예 건너뛰어 지연까지 함께 잰다.
    if os.environ.get("DOME_MWAS_OFF", "0") == "1":
        if not hasattr(self, "_mwas_off_n"):
            self._mwas_off_n = 0
        if self._mwas_off_n < 2:
            print(f"[patch][MWAS_OFF] 창 증강 전체 우회 (delta=0, N={N})", flush=True)
            self._mwas_off_n += 1
        return backbone_memory, defe_mask
    # windows   [B, nh, nw, C, ws, ws]
    # defe_mask [B, nh, nw]  bool

    # --- relative position embedding, [C, ws, ws] -> [1, L, C]
    rel = self._get_rel_embedding((ws, ws)).to(backbone_memory.device)
    rel = rel.reshape(C, -1).permute(1, 0).unsqueeze(0)                       # [1, L, C]

    # --- absolute (global) position embedding, windowed the same way as features.
    # baseline built this per selected window via slicing; identical tiling here.
    gpe = glob_pos_embed.reshape(C, nh, ws, nw, ws).permute(1, 3, 0, 2, 4)    # [nh,nw,C,ws,ws]
    gpe = gpe.reshape(N, C, L).permute(0, 2, 1).unsqueeze(0)                  # [1, N, L, C]
    gpe = gpe.expand(B, N, L, C).reshape(B * N, L, C)

    pos = gpe + rel                                                           # [B*N, L, C]

    # --- features to [B*N, L, C], flattening (ws_h, ws_w) row-major as baseline did
    x = windows.reshape(B * N, C, L).permute(0, 2, 1).contiguous()            # [B*N, L, C]

    keep = defe_mask.reshape(B, N)                                            # [B, N] bool
    kpm = (~keep).unsqueeze(1).expand(B, L, N).reshape(B * L, N)              # True = ignore

    enc = self.window_encoder
    for layer in enc.layers:
        # ---- axis 1: within-window (over L). No mask; windows are independent here.
        q = k = x + pos
        x = _layer_call(layer, q, k, x)                                       # [B*N, L, C]

        # ---- axis 2: across-window (over N), per (batch, token) slot.
        # [B*N, L, C] -> [B, N, L, C] -> [B, L, N, C] -> [B*L, N, C]
        x = x.view(B, N, L, C).permute(0, 2, 1, 3).reshape(B * L, N, C)
        pN = pos.view(B, N, L, C).permute(0, 2, 1, 3).reshape(B * L, N, C)
        q = k = x + pN
        x = _layer_call(layer, q, k, x, key_padding_mask=kpm)                 # masked
        x = x.view(B, L, N, C).permute(0, 2, 1, 3).reshape(B * N, L, C)

    if enc.norm is not None:
        x = enc.norm(x)

    # --- reconstruct: baseline did `reconstructed = backbone.clone()` then `+=`
    # on selected windows only, so final = backbone + enhancement(selected).
    delta = x.permute(0, 2, 1).reshape(B, nh, nw, C, ws, ws)
    delta = delta * keep.reshape(B, nh, nw, 1, 1, 1).to(delta.dtype)
    delta = delta.permute(0, 3, 1, 4, 2, 5).reshape(B, C, H, W)

    return backbone_memory + delta, defe_mask


def patch_a1():
    WindowProcessor.forward = forward_a1


def unpatch_a1():
    WindowProcessor.forward = _ORIG_FORWARD
