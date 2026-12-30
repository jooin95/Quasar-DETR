"""
Dome-DETR: Dome-DETR: DETR with Density-Oriented Feature-Query Manipulation for Efficient Tiny Object Detection
Copyright (c) 2025 The Dome-DETR Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from D-FINE (https://github.com/Peterande/D-FINE)
Copyright (c) 2024 The D-FINE Authors. All Rights Reserved.
"""

import copy
import functools
import math
from collections import OrderedDict
from typing import List
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init

from ...core import register
from .denoising import get_contrastive_denoising_training_group
from .dome_utils import distance2bbox, weighting_function
from src.zoo.dome.dynamic_nms import dynamic_nms, dynamic_nms_fast

# DENSAX_TOGGLE_BEGIN — 밀도 읽기 축/γ 토글 (P0_P1_PREREG v2.5, Q1/Q2)
# 기본값 전부 legacy = 기존 동작과 비트 동일 (G0a identity 로 검증 가능).
import os as _densax_os
DENSAX_NMS = _densax_os.environ.get("DOME_DENSAX_NMS", "legacy")
DENSAX_SEL = _densax_os.environ.get("DOME_DENSAX_SEL", "legacy")
_densax_sg = _densax_os.environ.get("DOME_SELGAMMA", "")
SELGAMMA = float(_densax_sg) if _densax_sg != "" else None
assert DENSAX_NMS in ("legacy", "fixed"), f"DOME_DENSAX_NMS={DENSAX_NMS}"
assert DENSAX_SEL in ("legacy", "fixed"), f"DOME_DENSAX_SEL={DENSAX_SEL}"
if DENSAX_NMS != "legacy":
    print("[patch][DENSAX] NMS density read = FIXED  (col<-cx*W, row<-cy*H)")
if DENSAX_SEL != "legacy":
    print("[patch][DENSAX] SEL density read = FIXED  (col<-cx*W, row<-cy*H)")
if SELGAMMA is not None:
    print(f"[patch][DENSAX] selection gamma OVERRIDE = {SELGAMMA:+.4f}")
# DENSAX_TOGGLE_END

# DQR_V3_BEGIN — 정적 선별 경로 토글 (SCENARIO_0815 S2)
DQR_MODE = _densax_os.environ.get("DOME_DQR", "off")
DQR_K = int(_densax_os.environ.get("DOME_DQR_K", "1046"))
assert DQR_MODE in ("off", "on"), f"DOME_DQR={DQR_MODE}"
if DQR_MODE == "on":
    print(f"[patch][DQR] mode=on  K={DQR_K}  "
          f"(topk + zero-init gamma-decay; NMS/mask-gather bypass)")
# DQR_V3_END
from .utils import (
    bias_init_with_prob,
    deformable_attention_core_func_v2,
    get_activation,
    inverse_sigmoid,
)
from tools.visualize_image_annotation import visualize_detection
import os


# --- CG-Init (0820): 최종 박스 손실이 참조점까지 흐르게 할지 토글 ---------------
_CGINIT_LOGGED = [False]
def _CGINIT_ON():
    import os as _os
    on = _os.environ.get('CG_INIT', '0') == '1'
    if not _CGINIT_LOGGED[0]:
        _CGINIT_LOGGED[0] = True
        print(f"[CG-INIT] ref_points_initial detach {'REMOVED (arm)' if on else 'kept (control)'}",
              flush=True)
    return on


_CGGATE_LOGGED = [False]
def _CGGATE_ON():
    import os as _o
    on = _o.environ.get('CGGATE', '0') == '1'
    if not _CGGATE_LOGGED[0]:
        _CGGATE_LOGGED[0] = True
        _m = _o.environ.get('CG_MAXSIZE', '0.02')
        print("[CG-GATE] size-gated ref-point grad " + ("ON (arm), max=" + _m if on else "OFF"),
              flush=True)
    return on


def _CG_MAXSIZE():
    import os as _o
    return float(_o.environ.get('CG_MAXSIZE', '0.02'))
# ------------------------------------------------------------------------------


SAVE_INTERMEDIATE_VISUALIZE_RESULT = os.environ.get('SAVE_INTERMEDIATE_VISUALIZE_RESULT', 'False') == 'True'
print(f"SAVE_INTERMEDIATE_VISUALIZE_RESULT: {SAVE_INTERMEDIATE_VISUALIZE_RESULT}")

__all__ = ["DomeTransformer"]


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers, act="relu"):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim])
        )
        self.act = get_activation(act)

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = self.act(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


class MSDeformableAttention(nn.Module):
    def __init__(
        self,
        embed_dim=256,
        num_heads=8,
        num_levels=4,
        num_points=4,
        method="default",
        offset_scale=0.5,
    ):
        """Multi-Scale Deformable Attention"""
        super(MSDeformableAttention, self).__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_levels = num_levels
        self.offset_scale = offset_scale

        if isinstance(num_points, list):
            assert len(num_points) == num_levels, ""
            num_points_list = num_points
        else:
            num_points_list = [num_points for _ in range(num_levels)]

        self.num_points_list = num_points_list

        num_points_scale = [1 / n for n in num_points_list for _ in range(n)]
        self.register_buffer(
            "num_points_scale", torch.tensor(num_points_scale, dtype=torch.float32)
        )

        self.total_points = num_heads * sum(num_points_list)
        self.method = method

        self.head_dim = embed_dim // num_heads
        assert (
            self.head_dim * num_heads == self.embed_dim
        ), "embed_dim must be divisible by num_heads"

        self.sampling_offsets = nn.Linear(embed_dim, self.total_points * 2)
        self.attention_weights = nn.Linear(embed_dim, self.total_points)

        self.ms_deformable_attn_core = functools.partial(
            deformable_attention_core_func_v2, method=self.method
        )

        self._reset_parameters()

        if method == "discrete":
            for p in self.sampling_offsets.parameters():
                p.requires_grad = False

    def _reset_parameters(self):
        # sampling_offsets
        init.constant_(self.sampling_offsets.weight, 0)
        thetas = torch.arange(self.num_heads, dtype=torch.float32) * (
            2.0 * math.pi / self.num_heads
        )
        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid_init = grid_init / grid_init.abs().max(-1, keepdim=True).values
        grid_init = grid_init.reshape(self.num_heads, 1, 2).tile([1, sum(self.num_points_list), 1])
        scaling = torch.concat([torch.arange(1, n + 1) for n in self.num_points_list]).reshape(
            1, -1, 1
        )
        grid_init *= scaling
        self.sampling_offsets.bias.data[...] = grid_init.flatten()

        # attention_weights
        init.constant_(self.attention_weights.weight, 0)
        init.constant_(self.attention_weights.bias, 0)

    def forward(
        self,
        query: torch.Tensor,
        reference_points: torch.Tensor,
        value: torch.Tensor,
        value_spatial_shapes: List[int],
        gate_bias=None,  # DAR
    ):
        """
        Args:
            query (Tensor): [bs, query_length, C]
            reference_points (Tensor): [bs, query_length, n_levels, 2], range in [0, 1], top-left (0,0),
                bottom-right (1, 1), including padding area
            value (Tensor): [bs, value_length, C]
            value_spatial_shapes (List): [n_levels, 2], [(H_0, W_0), (H_1, W_1), ..., (H_{L-1}, W_{L-1})]

        Returns:
            output (Tensor): [bs, Length_{query}, C]
        """
        bs, Len_q = query.shape[:2]

        sampling_offsets: torch.Tensor = self.sampling_offsets(query)
        sampling_offsets = sampling_offsets.reshape(
            bs, Len_q, self.num_heads, sum(self.num_points_list), 2
        )

        attention_weights = self.attention_weights(query).reshape(
            bs, Len_q, self.num_heads, sum(self.num_points_list)
        )
        # DAR: attention_weights is softmaxed FLAT over sum(num_points_list), i.e.
        # across every level and point at once, so the gate targets a contiguous
        # slice. Additive mask (not an in-place write into a view) keeps autograd
        # happy. dar_slice is set by expand_attention_levels().
        if gate_bias is not None and hasattr(self, "dar_slice"):  # DAR
            _s, _e = self.dar_slice  # DAR
            _add = torch.zeros_like(attention_weights)  # DAR
            _add[:, :, :, _s:_e] = gate_bias[:, :, :, None]  # DAR
            attention_weights = attention_weights + _add  # DAR
        # ★ LVL (0901): 물체 크기별로 ★ 어느 레벨을 읽을지.  "lo:hi:m0,m1,m2,m3" (px)
        #   0 인 레벨은 -inf → softmax 가 ★ 나머지에 재배분한다.  미설정 무동작
        _lv = os.environ.get('LVL')
        if _lv:
            _npl = self.num_points_list
            _sz = (reference_points[..., 2] * reference_points[..., 3]
                   ).clamp_min(1e-12).sqrt() * 800.0            # [B,Q] (L=1 가정)
            if _sz.dim() == 3: _sz = _sz[..., 0]
            _m = torch.ones(attention_weights.shape[0], attention_weights.shape[1],
                            sum(_npl), device=attention_weights.device)
            for _r in _lv.split(','):
                _p = _r.split(':')
                if len(_p) != 3: continue
                _lo, _hi = float(_p[0]), float(_p[1])
                _mask = (_sz >= _lo) & (_sz < _hi)
                _off = 0
                for _li, _n in enumerate(_npl):
                    if _p[2].split('|')[_li] == '0':
                        _m[:, :, _off:_off+_n] = torch.where(
                            _mask.unsqueeze(-1), torch.zeros(1, device=_m.device),
                            _m[:, :, _off:_off+_n])
                    _off += _n
            _lvnn = os.environ.get('LVL_NONORM', '0') == '1'   # LVNORM
            if _lvnn:                                          # LVNORM: softmax 먼저 → 사후 0 (재정규화 없음)
                attention_weights = F.softmax(attention_weights, dim=-1) * _m.unsqueeze(2)
                self._lv_done = True                           # LVNORM
            else:
                attention_weights = attention_weights + (_m - 1).unsqueeze(2) * 1e4
                self._lv_done = False                          # LVNORM
            if not getattr(self, '_lv_said', False):
                print(f'[LVL] {_lv}  npl={_npl}  NONORM={_lvnn}', flush=True); self._lv_said = True
        if not getattr(self, '_lv_done', False):               # LVNORM: 이미 했으면 건너뛴다
            attention_weights = F.softmax(attention_weights, dim=-1)
        self._lv_done = False                                  # LVNORM: 다음 호출 대비 리셋
        _am = os.environ.get('AMASS')                          # AMASS: "lo:hi:g,lo:hi:g" (px)
        if _am:
            _sz2 = (reference_points[..., 2] * reference_points[..., 3]
                    ).clamp_min(1e-12).sqrt() * 800.0          # AMASS
            if _sz2.dim() == 3: _sz2 = _sz2[..., 0]            # AMASS
            _g = torch.ones_like(_sz2)                         # AMASS
            for _r2 in _am.split(','):                         # AMASS
                _q = _r2.split(':')                            # AMASS
                if len(_q) != 3: continue                      # AMASS
                _g = torch.where((_sz2 >= float(_q[0])) & (_sz2 < float(_q[1])),
                                 torch.full_like(_g, float(_q[2])), _g)   # AMASS
            attention_weights = attention_weights * _g[:, :, None, None]  # AMASS
            if not getattr(self, '_am_said', False):           # AMASS
                print(f'[AMASS] {_am}', flush=True); self._am_said = True

        if reference_points.shape[-1] == 2:
            # See: https://github.com/lyuwenyu/RT-DETR/issues/505
            raise NotImplementedError("X-Y reference points of this version is not implemented, use cuda version instead.")
        elif reference_points.shape[-1] == 4:
            # reference_points [8, 480, None, 1,  4]
            # sampling_offsets [8, 480, 8,    12, 2]
            num_points_scale = self.num_points_scale.to(dtype=query.dtype).unsqueeze(-1)
            _osc = self.offset_scale
            # ★ OSC (0901): 샘플 오프셋 배율.  "g" 단일 / "lo:hi:g,..." 밴드별(px).  미설정 무동작
            _oe = os.environ.get('OSC')
            if _oe:
                if ':' in _oe:
                    _sz = (reference_points[..., 2] * reference_points[..., 3]
                           ).clamp_min(1e-12).sqrt() * 800.0          # [B,Q,L]
                    _osc = torch.full_like(_sz, self.offset_scale)
                    for _r in _oe.split(','):
                        _lo, _hi, _g = [float(x) for x in _r.split(':')]
                        _osc = torch.where((_sz >= _lo) & (_sz < _hi),
                                           torch.full_like(_sz, self.offset_scale * _g), _osc)
                    _osc = _osc.unsqueeze(2).unsqueeze(-1)             # [B,Q,1,L,1]
                else:
                    _osc = self.offset_scale * float(_oe)
                if not getattr(self, '_osc_said', False):
                    print(f'[OSC] {_oe}  (base offset_scale={self.offset_scale})', flush=True)
                    self._osc_said = True
            offset = (
                sampling_offsets
                * num_points_scale
                * reference_points[:, :, None, :, 2:]
                * _osc
            )
            sampling_locations = reference_points[:, :, None, :, :2] + offset
        else:
            raise ValueError(
                "Last dim of reference_points must be 2 or 4, but get {} instead.".format(
                    reference_points.shape[-1]
                )
            )

        output = self.ms_deformable_attn_core(
            value, value_spatial_shapes, sampling_locations, attention_weights, self.num_points_list
        )

        return output


class TransformerDecoderLayer(nn.Module):
    def __init__(
        self,
        d_model=256,
        n_head=8,
        dim_feedforward=1024,
        dropout=0.0,
        activation="relu",
        n_levels=4,
        n_points=4,
        cross_attn_method="default",
        layer_scale=None,
    ):
        super(TransformerDecoderLayer, self).__init__()
        if layer_scale is not None:
            dim_feedforward = round(layer_scale * dim_feedforward)
            d_model = round(layer_scale * d_model)

        # self attention
        self.self_attn = nn.MultiheadAttention(d_model, n_head, dropout=dropout, batch_first=True)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        # cross attention
        self.cross_attn = MSDeformableAttention(
            d_model, n_head, n_levels, n_points, method=cross_attn_method
        )
        self.dropout2 = nn.Dropout(dropout)

        # gate
        self.gateway = Gate(d_model)

        # ffn
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.activation = get_activation(activation)
        self.dropout3 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.dropout4 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)

        self._reset_parameters()
        # DAR: per-query gate on the fine level. Named dar_gate to stay distinct
        # from self.gateway (D-FINE's unrelated Gate module).
        # Built unconditionally, but every parameter is frozen up front. In arms
        # where the fine level is absent the gate is never called, and a trainable
        # parameter that receives no gradient makes DDP abort. Freezing excludes it
        # from reduction. setup_dar_arm() below re-enables it for arm C.
        from dar_module import DARQueryGate  # DAR
        self.dar_gate = DARQueryGate(d_model, init_bias=-6.0)  # DAR
        for _p in self.dar_gate.parameters():  # DAR
            _p.requires_grad = False  # DAR

    def _reset_parameters(self):
        init.xavier_uniform_(self.linear1.weight)
        init.xavier_uniform_(self.linear2.weight)

    def with_pos_embed(self, tensor, pos):
        return tensor if pos is None else tensor + pos

    def forward_ffn(self, tgt):
        return self.linear2(self.dropout3(self.activation(self.linear1(tgt))))

    def forward(
        self, target, reference_points, value, spatial_shapes, attn_mask=None,
        query_pos_embed=None, dar_level_idx=None,  # DAR
        key_padding_mask=None,  # PAQI padding, (B, K) bool, True = ignore
    ):
        # self attention
        q = k = self.with_pos_embed(target, query_pos_embed)

        target2, _ = self.self_attn(q, k, value=target, attn_mask=attn_mask,
                                    key_padding_mask=key_padding_mask)
        target = target + self.dropout1(target2)
        target = self.norm1(target)


        # cross attention
        gate_bias = self.dar_gate(target) if dar_level_idx is not None else None  # DAR
        target2 = self.cross_attn(
            self.with_pos_embed(target, query_pos_embed), reference_points, value,
            spatial_shapes, gate_bias  # DAR
        )

        target = self.gateway(target, self.dropout2(target2))

        # ffn
        target2 = self.forward_ffn(target)
        target = target + self.dropout4(target2)
        target = self.norm3(target.clamp(min=-65504, max=65504))

        return target


class Gate(nn.Module):
    def __init__(self, d_model):
        super(Gate, self).__init__()
        self.gate = nn.Linear(2 * d_model, 2 * d_model)
        bias = bias_init_with_prob(0.5)
        init.constant_(self.gate.bias, bias)
        init.constant_(self.gate.weight, 0)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x1, x2):
        gate_input = torch.cat([x1, x2], dim=-1)
        gates = torch.sigmoid(self.gate(gate_input))
        gate1, gate2 = gates.chunk(2, dim=-1)
        return self.norm(gate1 * x1 + gate2 * x2)


class Integral(nn.Module):
    """
    A static layer that calculates integral results from a distribution.

    This layer computes the target location using the formula: `sum{Pr(n) * W(n)}`,
    where Pr(n) is the softmax probability vector representing the discrete
    distribution, and W(n) is the non-uniform Weighting Function.

    Args:
        reg_max (int): Max number of the discrete bins. Default is 32.
                       It can be adjusted based on the dataset or task requirements.
    """

    def __init__(self, reg_max=32):
        super(Integral, self).__init__()
        self.reg_max = reg_max

    def forward(self, x, project):
        shape = x.shape
        x = F.softmax(x.reshape(-1, self.reg_max + 1), dim=1)
        x = F.linear(x, project.to(x.device)).reshape(-1, 4)
        return x.reshape(list(shape[:-1]) + [-1])


class LQE(nn.Module):
    def __init__(self, k, hidden_dim, num_layers, reg_max):
        super(LQE, self).__init__()
        self.k = k
        self.reg_max = reg_max
        self.reg_conf = MLP(4 * (k + 1), hidden_dim, 1, num_layers)
        # LQEV_PATCH — 값 공간 통계용 잔차 헤드 (축 71).  마지막층 0-init 이므로
        # 초기 출력이 원본과 동일하고, 체크포인트는 strict=False 로 그대로 로드된다
        import os as _os_lq0
        self.val_conf = None
        if _os_lq0.environ.get("LQEV", "0") == "1":
            if _os_lq0.environ.get("LQEV_LIN", "0") == "1":
                self.val_conf = nn.Linear(4 * 3, 1)      # LQEV_LIN — 선형화 (arm D)
            else:
                self.val_conf = MLP(4 * 3, hidden_dim, 1, num_layers)
            _vl = self.val_conf.layers[-1] if hasattr(self.val_conf, "layers") else self.val_conf
            init.constant_(_vl.bias, 0)
            init.constant_(_vl.weight, 0)
            # LQEV_PROBE — 주입 검증용.  환경변수를 끄면 원상복귀 (코드 되돌릴 필요 없음)
            if _os_lq0.environ.get("LQEV_PROBE", "0") == "1":
                init.constant_(_vl.weight, 1.0)
        init.constant_(self.reg_conf.layers[-1].bias, 0)
        init.constant_(self.reg_conf.layers[-1].weight, 0)

    def forward(self, scores, pred_corners, project=None):
        B, L, _ = pred_corners.size()
        prob = F.softmax(pred_corners.reshape(B, L, 4, self.reg_max + 1), dim=-1)
        prob_topk, _ = prob.topk(self.k, dim=-1)
        stat = torch.cat([prob_topk, prob_topk.mean(dim=-1, keepdim=True)], dim=-1)
        quality_score = self.reg_conf(stat.reshape(B, L, -1))
        # REGW_PATCH — reg_conf 축소/제거 (기본 1.0 = 비트 동일)
        import os as _os_rw
        _regw = float(_os_rw.environ.get("REGW", "1"))
        if _regw != 1.0:
            quality_score = quality_score * _regw
        # LQEV_PATCH — LQEV=1 이고 project 가 주어졌을 때만 값 공간 잔차를 더한다
        import os as _os_lq
        if project is not None and self.val_conf is not None:
            _v = project.detach().to(prob.dtype).reshape(1, 1, 1, -1)
            _mu = (prob * _v).sum(-1, keepdim=True)
            _sd = ((prob * (_v - _mu) ** 2).sum(-1)).clamp(min=1e-12).sqrt()
            _tail = (prob * (_v.abs() >= 2.0).to(prob.dtype)).sum(-1)
            _vstat = torch.stack([_sd, _tail, _mu.squeeze(-1).abs()], dim=-1)
            _beta = float(_os_lq.environ.get("LQEV_BETA", "1"))
            if not hasattr(self, "_beta_shown"):
                self._beta_shown = True
                _qq = self.val_conf(_vstat.reshape(B, L, -1))
                print(f"[BETA] beta={_beta}  val_conf_sd={_qq.std().item():.6f}"
                      f"  x_beta={(_beta*_qq).std().item():.6f}"
                      f"  reg_sd={quality_score.std().item():.6f}", flush=True)

            _vout = _beta * self.val_conf(_vstat.reshape(B, L, -1))
            # LQEV_GATE — val_conf 를 reg_conf 상위 N% 에만 적용 (0 = 전면, 현행)
            _gp = float(_os_lq.environ.get("LQEV_GATE", "0"))
            if _gp > 0.0:
                _k = max(1, int(quality_score.shape[1] * _gp / 100.0))
                _thr = quality_score.topk(_k, dim=1).values[:, -1:, :]
                _vout = _vout * (quality_score >= _thr).to(_vout.dtype)
            if not hasattr(self, "_gate_shown"):
                self._gate_shown = True
                _on = float((_vout != 0).float().mean().item()) if _gp > 0 else 1.0
                print(f"[GATE] gp={_gp} 통과비율={_on*100:.2f}% "
                      f"vout_sd={_vout.std().item():.6f} q_sd={quality_score.std().item():.6f}",
                      flush=True)
            quality_score = quality_score + _vout
        return scores + quality_score


class TransformerDecoder(nn.Module):
    """
    Transformer Decoder implementing Fine-grained Distribution Refinement (FDR).

    This decoder refines object detection predictions through iterative updates across multiple layers,
    utilizing attention mechanisms, location quality estimators, and distribution refinement techniques
    to improve bounding box accuracy and robustness.
    """

    def __init__(
        self,
        hidden_dim,
        decoder_layer,
        decoder_layer_wide,
        num_layers,
        num_head,
        reg_max,
        reg_scale,
        up,
        eval_idx=-1,
        layer_scale=2,
    ):
        super(TransformerDecoder, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.layer_scale = layer_scale
        self.num_head = num_head
        self.eval_idx = eval_idx if eval_idx >= 0 else num_layers + eval_idx
        self.up, self.reg_scale, self.reg_max = up, reg_scale, reg_max
        self.layers = nn.ModuleList(
            [copy.deepcopy(decoder_layer) for _ in range(self.eval_idx + 1)]
            + [copy.deepcopy(decoder_layer_wide) for _ in range(num_layers - self.eval_idx - 1)]
        )
        self.lqe_layers = nn.ModuleList(
            [copy.deepcopy(LQE(4, 64, 2, reg_max)) for _ in range(num_layers)]
        )

    def value_op(self, memory, value_proj, value_scale, memory_mask, memory_spatial_shapes):
        """
        Preprocess values for MSDeformableAttention.
        """
        value = value_proj(memory) if value_proj is not None else memory
        value = F.interpolate(memory, size=value_scale) if value_scale is not None else value
        if memory_mask is not None:
            value = value * memory_mask.to(value.dtype).unsqueeze(-1)
        value = value.reshape(value.shape[0], value.shape[1], self.num_head, -1)
        split_shape = [h * w for h, w in memory_spatial_shapes]
        return value.permute(0, 2, 3, 1).split(split_shape, dim=-1)

    def convert_to_deploy(self):
        self.project = weighting_function(self.reg_max, self.up, self.reg_scale, deploy=True)
        self.layers = self.layers[: self.eval_idx + 1]
        self.lqe_layers = nn.ModuleList(
            [nn.Identity()] * (self.eval_idx) + [self.lqe_layers[self.eval_idx]]
        )

    def forward(
        self,
        target,
        ref_points_unact,
        memory,
        spatial_shapes,
        bbox_head,
        score_head,
        query_pos_head,
        pre_bbox_head,
        integral,
        up,
        reg_scale,
        attn_mask=None,
        memory_mask=None,
        cls_context=None,  # SAFE_SIG
        dn_meta=None,
        img_input=None,
        dar_fine=None,  # DAR: [B, C, H/2, W/2], already in value space
        key_padding_mask=None,  # PAQI padding
    ):
        output = target
        output_detach = pred_corners_undetach = 0
        value = self.value_op(memory, None, None, memory_mask, spatial_shapes)

        # DAR: value_op returns a per-level TUPLE of [B, num_head, head_dim, H*W],
        # so adding a level is appending one element. The fine level is already in
        # value space (DARFineLevel's last 1x1 IS the projection) and value_proj is
        # None here anyway. Appended LAST so the attention-weight surgery stays a
        # simple prefix copy; ordering only has to agree with spatial_shapes.
        # DAR: DomeTransformer sets this attribute just before calling us. Passing
        # it as an attribute rather than a kwarg avoids editing a multi-line call
        # site, and unlike a closure it survives deepcopy pointing at the right
        # module.
        if dar_fine is None:  # DAR
            dar_fine = getattr(self, "dar_fine", None)  # DAR
        dar_level_idx = None  # DAR
        if dar_fine is not None:  # DAR
            assert self.layer_scale <= 1, (  # DAR
                "DAR: layer_scale > 1 rebuilds `value` mid-loop WITHOUT the fine "  # DAR
                "level, which would silently turn arm C into arm A."  # DAR
            )  # DAR
            from dar_integrate import fine_value_tuple  # DAR
            dar_level_idx = len(value)  # DAR
            # .to(value[0].dtype): under autocast LayerNorm executes in fp32 while
            # the other value levels are fp16, and the attention core needs them to
            # agree. Casting to whatever the existing levels are is dtype-agnostic.
            value = tuple(value) + (  # DAR
                fine_value_tuple(dar_fine.to(value[0].dtype), self.num_head),)  # DAR
            spatial_shapes = list(spatial_shapes) + [tuple(dar_fine.shape[-2:])]  # DAR

        dec_out_bboxes = []
        dec_out_logits = []
        dec_out_logits_det = []  # DETACH_RANK
        dec_out_pred_corners = []
        dec_out_refs = []
        if not hasattr(self, "project"):
            project = weighting_function(self.reg_max, up, reg_scale)
        else:
            project = self.project

        ref_points_detach = F.sigmoid(ref_points_unact)
        # ★ ENCSZ (0831): 인코더 제안 박스의 w,h 를 스케일.  미설정이면 무동작
        _es = os.environ.get('ENCSZ')
        if _es:
            _f = float(_es)
            ref_points_detach = torch.cat(
                [ref_points_detach[..., :2],
                 (ref_points_detach[..., 2:] * _f).clamp(1e-6, 1.0)], -1)
            if not getattr(self, '_es_said', False):
                print(f'[ENCSZ] f={_f}', flush=True); self._es_said = True

        if SAVE_INTERMEDIATE_VISUALIZE_RESULT:
            _, _, H, W = img_input.shape
            ref_bboxes = ref_points_detach * torch.tensor([W, H, W, H], device=ref_points_detach.device)
            ref_bbox = ref_bboxes[0]
            visualize_detection(img_input, {"boxes": ref_bbox}, savename="ref_bbox_point", scale_factor=1.0, return_image=False, point_mode=True, type="xywh")
            visualize_detection(img_input, {"boxes": ref_bbox}, savename="ref_bbox", scale_factor=1.0, return_image=False, point_mode=False, show_label=False, type="xywh")

        for i, layer in enumerate(self.layers):
            ref_points_input = ref_points_detach.unsqueeze(2)
            query_pos_embed = query_pos_head(ref_points_detach).clamp(min=-10, max=10)

            # TODO Adjust scale if needed for detachable wider layers
            if i >= self.eval_idx + 1 and self.layer_scale > 1:
                query_pos_embed = F.interpolate(query_pos_embed, scale_factor=self.layer_scale)
                value = self.value_op(
                    memory, None, query_pos_embed.shape[-1], memory_mask, spatial_shapes
                )
                output = F.interpolate(output, size=query_pos_embed.shape[-1])
                output_detach = output.detach()

            output = layer(
                output, ref_points_input, value, spatial_shapes, attn_mask,
                query_pos_embed, dar_level_idx,  # DAR
                key_padding_mask=key_padding_mask,
            )

            if i == 0:
                # Initial bounding box predictions with inverse sigmoid refinement
                pre_bboxes = F.sigmoid(pre_bbox_head(output) + inverse_sigmoid(ref_points_detach))
                # ★ PREGATE (0831, C156): pre_head 스텝을 크기 조건으로 스케일.
                #   추론 전용 오라클.  ★ 미설정이면 완전 무동작 (항등)
                _pg = os.environ.get('PREGATE')
                if _pg:
                    _lc, _ls = [float(x) for x in _pg.split(',')[:2]]
                    _pgb = os.environ.get('PREGATE_BANDS')          # "lo:hi:lc:ls,..." (px)
                    _e = ref_points_detach                          # 인코더 제안 (관측 가능)
                    _c = _e[..., :2] + _lc * (pre_bboxes[..., :2] - _e[..., :2])
                    _s = _e[..., 2:] + _ls * (pre_bboxes[..., 2:] - _e[..., 2:])
                    if _pgb:
                        _sz = (_e[..., 2] * _e[..., 3]).clamp_min(1e-12).sqrt() * 800.0
                        for _r in _pgb.split(','):
                            _lo, _hi, _a, _bb = [float(x) for x in _r.split(':')]
                            _m = ((_sz >= _lo) & (_sz < _hi)).unsqueeze(-1)
                            _c = torch.where(_m, _e[..., :2] + _a * (pre_bboxes[..., :2] - _e[..., :2]), _c)
                            _s = torch.where(_m, _e[..., 2:] + _bb * (pre_bboxes[..., 2:] - _e[..., 2:]), _s)
                    pre_bboxes = torch.cat([_c, _s.clamp_min(1e-6)], -1)
                    if not getattr(self, '_pg_said', False):
                        print(f'[PREGATE] lc={_lc} ls={_ls} bands={_pgb}', flush=True)
                        self._pg_said = True
                pre_scores = score_head[0](output)
                # CGGATE_PATCH — 크기 게이트 참조점 그래디언트 (축 46b)
                # CGGATE=1: 크기 < CG_MAXSIZE 인 쿼리만 grad 개방 (straight-through)
                # CGINIT=1: 전면 개방 (기존 arm) / 무설정: 원본 detach
                if _CGGATE_ON():
                    _g = (pre_bboxes[..., 2:].mean(-1, keepdim=True) < _CG_MAXSIZE()).to(pre_bboxes.dtype)
                    ref_points_initial = _g * pre_bboxes + (1.0 - _g) * pre_bboxes.detach()
                else:
                    ref_points_initial = (pre_bboxes if _CGINIT_ON()
                                          else pre_bboxes.detach())
            # Refine bounding box corners using FDR, integrating previous layer's corrections
            pred_corners = bbox_head[i](output + output_detach) + pred_corners_undetach
            # GRADPROBE — 층 내부 pred_corners 를 그래프째 보관 (env 없으면 무동작)
            import os as _os_gp
            if _os_gp.environ.get("GRADPROBE", "0") == "1":
                if not hasattr(self, "_gp_raw"): self._gp_raw = []
                if i == 0: self._gp_raw = []
                self._gp_raw.append(pred_corners)
                if not hasattr(self, "_gp_box"): self._gp_box = []
                if i == 0: self._gp_box = []
                if i == 0: self._gp_ref0 = ref_points_initial
            _dist = integral(pred_corners, project)
            # ★ LAYGATE (0831): 층 정제량 스케일.  "l0,l1,l2" 또는 단일값.  λ=0 → pre_bboxes
            _lg = os.environ.get('LAYGATE')
            if _lg:
                _v = [float(x) for x in _lg.split(',')]
                _lam = _v[i] if len(_v) > i else _v[-1]
                _dist = _dist * _lam
                if not getattr(self, '_lg_said', 0) > i:
                    print(f'[LAYGATE] layer{i} lam={_lam}', flush=True)
                    self._lg_said = i + 1
            inter_ref_bbox = distance2bbox(
                ref_points_initial, _dist, reg_scale
            )
            if _os_gp.environ.get("GRADPROBE", "0") == "1":
                self._gp_box.append(inter_ref_bbox)
                if i == self.eval_idx: self._gp_emb = output.detach()

            # ★ SCX (0831): 점수만 다른 층 것으로 교차.  박스는 그대로.  미설정 무동작
            _scx = int(os.environ.get('SCX', '-1'))
            if _scx >= 0:
                if not hasattr(self, '_scx_buf'): self._scx_buf = {}
                self._scx_buf[i] = score_head[i](output)
                if not getattr(self, '_scx_said', False):
                    print(f'[SCX] score from layer {_scx}', flush=True); self._scx_said = True
            _ls_env = int(os.environ.get('LAYSTOP', '-1'))
            _eidx = _ls_env if _ls_env >= 0 else self.eval_idx
            if _ls_env >= 0 and not getattr(self, '_ls_said', False):
                print(f'[LAYSTOP] eval at layer {_eidx}', flush=True); self._ls_said = True
            if self.training or i == _eidx:
                # SAFE_GATHER: dense 3x3 stride-4 local cls-context at query center
                if cls_context is not None and i == _eidx:
                    import torch as _t
                    import torch.nn.functional as _Fg
                    _ctr = ref_points_detach[..., :2]
                    _Hc = cls_context.shape[-2]
                    _Wc = cls_context.shape[-1]
                    _cell = _t.tensor([1.0/_Wc, 1.0/_Hc], device=_ctr.device, dtype=_ctr.dtype)
                    _g = _t.tensor([-1., 0., 1.], device=_ctr.device, dtype=_ctr.dtype)
                    _off = _t.stack(_t.meshgrid(_g, _g, indexing='ij'), -1).reshape(9, 2) * _cell
                    _pts = _ctr[:, :, None, :] + _off[None, None, :, :]
                    _grid = (2.0*_pts - 1.0).clamp(-1., 1.)
                    _loc = _Fg.grid_sample(cls_context, _grid, mode='bilinear', align_corners=False)
                    _enrich = _loc.mean(-1).permute(0, 2, 1)
                    scores = score_head[i](_t.cat([output, _enrich], -1))
                else:
                    scores = score_head[i](output)
                    if _scx >= 0 and _scx in self._scx_buf:
                        scores = self._scx_buf[_scx]        # ★ SCX 교차
                # Lqe does not affect the performance here.
                scores = self.lqe_layers[i](scores, pred_corners, project)  # LQEV_PATCH(eval path)
                dec_out_logits.append(scores)
                # DETACH_RANK: score from detached feature (head readout only)
                # SAFE_DETACH
                if cls_context is not None and i == _eidx:
                    scores_det = score_head[i](_t.cat([output.detach(), _enrich.detach()], -1))
                else:
                    scores_det = score_head[i](output.detach())
                scores_det = self.lqe_layers[i](scores_det, pred_corners.detach(), project)  # LQEV_PATCH
                dec_out_logits_det.append(scores_det)
                dec_out_bboxes.append(inter_ref_bbox)
                dec_out_pred_corners.append(pred_corners)
                dec_out_refs.append(ref_points_initial)

                if not self.training:
                    break

            pred_corners_undetach = pred_corners
            ref_points_detach = inter_ref_bbox.detach()
            output_detach = output.detach()

        if SAVE_INTERMEDIATE_VISUALIZE_RESULT:
            _, _, H, W = img_input.shape
            if dec_out_bboxes:
                dec_out_bboxes_final = torch.stack(dec_out_bboxes).clone().detach() * torch.tensor([W, H, W, H], device=dec_out_bboxes[0].device)
                dec_out_classes = dec_out_logits[-1].argmax(-1).detach()
                dec_out_scores = dec_out_logits[-1].softmax(-1).detach()
                class_scores = []
                for i in range(dec_out_classes[0].shape[0]):
                    class_scores.append(dec_out_scores[0][i][int(dec_out_classes[0][i])])
                class_scores = torch.tensor(class_scores)

                visualize_detection(img_input, {"boxes": dec_out_bboxes_final[0][0]}, savename="dec_out_bboxes_point", scale_factor=1.0, return_image=False, point_mode=True, type="xywh")
                visualize_detection(img_input, {"boxes": dec_out_bboxes_final[0][0], "labels": dec_out_classes[0], "scores": class_scores}, savename="dec_out_bboxes", show_label=False,
                                    scale_factor=1.0, return_image=False, point_mode=False, type="xywh")

        return (
            torch.stack(dec_out_bboxes),
            torch.stack(dec_out_logits),
            torch.stack(dec_out_pred_corners),
            torch.stack(dec_out_refs),
            pre_bboxes,
            pre_scores,
            torch.stack(dec_out_logits_det),  # DETACH_RANK
        )


@register()
class DomeTransformer(nn.Module):
    __share__ = ["num_classes", "eval_spatial_size"]

    def __init__(
        self,
        num_classes=80,
        hidden_dim=256,
        feat_channels=[512, 1024, 2048],
        feat_strides=[8, 16, 32, 64, 128],
        num_levels=5,
        num_points=4,
        nhead=8,
        num_layers=6,
        dim_feedforward=1024,
        dropout=0.0,
        activation="relu",
        num_denoising=100,
        label_noise_ratio=0.5,
        box_noise_scale=1.0,
        eval_spatial_size=None,
        eval_idx=-1,
        eps=1e-2,
        aux_loss=True,
        cross_attn_method="default",
        query_select_method="default",
        level_budgets=None,
        reg_max=32,
        reg_scale=4.0,
        layer_scale=1,
        min_num_select=300,
        max_num_select=1500,
        use_safe=False,  # SAFE_PARAM
    ):
        super().__init__()
        assert len(feat_channels) <= num_levels
        assert len(feat_strides) == len(feat_channels)

        for _ in range(num_levels - len(feat_strides)):
            feat_strides.append(feat_strides[-1] * 2)

        self.hidden_dim = hidden_dim
        scaled_dim = round(layer_scale * hidden_dim)
        self.nhead = nhead
        self.feat_strides = feat_strides
        self.num_levels = num_levels
        self.num_classes = num_classes
        self.eps = eps
        self.num_layers = num_layers
        self.eval_spatial_size = eval_spatial_size
        self.aux_loss = aux_loss
        self.reg_max = reg_max
        self.min_num_select = min_num_select
        self.max_num_select = max_num_select

        assert query_select_method in ("default", "one2many", "agnostic"), ""
        assert cross_attn_method in ("default", "discrete"), ""
        self.cross_attn_method = cross_attn_method
        self.query_select_method = query_select_method
        self.level_budgets = level_budgets

        # backbone feature projection
        self._build_input_proj_layer(feat_channels)

        # Transformer module
        self.up = nn.Parameter(torch.tensor([0.5]), requires_grad=False)
        self.reg_scale = nn.Parameter(torch.tensor([reg_scale]), requires_grad=False)
        # DAQR_L1: learnable density-prior weight for selection, zero-init
        self.daqr_gamma = nn.Parameter(torch.zeros(1), requires_grad=True)
        # DQR_V3: 감쇠 γ (zero-init = 항등).  γ 궤적 자체가 S3 의 측정 결과다
        self.dqr_decay_gamma = nn.Parameter(torch.zeros(1))
        decoder_layer = TransformerDecoderLayer(
            hidden_dim,
            nhead,
            dim_feedforward,
            dropout,
            activation,
            num_levels,
            num_points,
            cross_attn_method=cross_attn_method,
        )
        decoder_layer_wide = TransformerDecoderLayer(
            hidden_dim,
            nhead,
            dim_feedforward,
            dropout,
            activation,
            num_levels,
            num_points,
            cross_attn_method=cross_attn_method,
            layer_scale=layer_scale,
        )
        self.decoder = TransformerDecoder(
            hidden_dim,
            decoder_layer,
            decoder_layer_wide,
            num_layers,
            nhead,
            reg_max,
            self.reg_scale,
            self.up,
            eval_idx,
            layer_scale,
        )
        # denoising
        self.num_denoising = num_denoising
        self.label_noise_ratio = label_noise_ratio
        self.box_noise_scale = box_noise_scale
        if num_denoising > 0:
            self.denoising_class_embed = nn.Embedding(
                num_classes + 1, hidden_dim, padding_idx=num_classes
            )
            init.normal_(self.denoising_class_embed.weight[:-1])

        self.query_pos_head = MLP(4, 2 * hidden_dim, hidden_dim, 2)

        self.enc_output = nn.Sequential(
            OrderedDict(
                [
                    ("proj", nn.Linear(hidden_dim, hidden_dim)),
                    (
                        "norm",
                        nn.LayerNorm(
                            hidden_dim,
                        ),
                    ),
                ]
            )
        )

        if query_select_method == "agnostic":
            self.enc_score_head = nn.Linear(hidden_dim, 1)
        else:
            self.enc_score_head = nn.Linear(hidden_dim, num_classes)

        self.enc_bbox_head = MLP(hidden_dim, hidden_dim, 4, 3)

        # decoder head
        self.eval_idx = eval_idx if eval_idx >= 0 else num_layers + eval_idx
        self.dec_score_head = nn.ModuleList(
            [nn.Linear(hidden_dim, num_classes) for _ in range(self.eval_idx + 1)]
            + [nn.Linear(scaled_dim, num_classes) for _ in range(num_layers - self.eval_idx - 1)]
        )
        self.pre_bbox_head = MLP(hidden_dim, hidden_dim, 4, 3)
        self.dec_bbox_head = nn.ModuleList(
            [
                MLP(hidden_dim, hidden_dim, 4 * (self.reg_max + 1), 3)
                for _ in range(self.eval_idx + 1)
            ]
            + [
                MLP(scaled_dim, scaled_dim, 4 * (self.reg_max + 1), 3)
                for _ in range(num_layers - self.eval_idx - 1)
            ]
        )
        self.integral = Integral(self.reg_max)
        
        self._reset_parameters(feat_channels)

        
        # SAFE_HEAD: widen eval_idx cls head to hidden+64 AFTER reset (zero-init survives)
        
        self.use_safe = use_safe
        
        if self.use_safe:
        
            import torch as _t
        
            import torch.nn as _nn
        
            _ei = self.eval_idx
        
            _old = self.dec_score_head[_ei]
        
            _ok = isinstance(_old, _nn.Linear) and (_old.in_features == hidden_dim)
        
            if not _ok:
        
                raise RuntimeError('SAFE expects eval_idx score head = Linear(hidden_dim, C)')
        
            _new = _nn.Linear(hidden_dim + 64, _old.out_features)
        
            with _t.no_grad():
        
                _new.weight.zero_()
        
                _new.weight[:, :hidden_dim].copy_(_old.weight)
        
                _new.weight[:, hidden_dim:].zero_()
        
                if _old.bias is not None:
        
                    _new.bias.copy_(_old.bias)
        
            self.dec_score_head[_ei] = _new
    def convert_to_deploy(self):
        self.dec_score_head = nn.ModuleList(
            [nn.Identity()] * (self.eval_idx) + [self.dec_score_head[self.eval_idx]]
        )
        self.dec_bbox_head = nn.ModuleList(
            [
                self.dec_bbox_head[i] if i <= self.eval_idx else nn.Identity()
                for i in range(len(self.dec_bbox_head))
            ]
        )

    def _reset_parameters(self, feat_channels):
        bias = bias_init_with_prob(0.01)
        init.constant_(self.enc_score_head.bias, bias)
        init.constant_(self.enc_bbox_head.layers[-1].weight, 0)
        init.constant_(self.enc_bbox_head.layers[-1].bias, 0)

        init.constant_(self.pre_bbox_head.layers[-1].weight, 0)
        init.constant_(self.pre_bbox_head.layers[-1].bias, 0)

        for cls_, reg_ in zip(self.dec_score_head, self.dec_bbox_head):
            init.constant_(cls_.bias, bias)
            if hasattr(reg_, "layers"):
                init.constant_(reg_.layers[-1].weight, 0)
                init.constant_(reg_.layers[-1].bias, 0)

        init.xavier_uniform_(self.enc_output[0].weight)
        init.xavier_uniform_(self.query_pos_head.layers[0].weight)
        init.xavier_uniform_(self.query_pos_head.layers[1].weight)
        for m, in_channels in zip(self.input_proj, feat_channels):
            if in_channels != self.hidden_dim:
                init.xavier_uniform_(m[0].weight)

    def _build_input_proj_layer(self, feat_channels):
        self.input_proj = nn.ModuleList()
        for in_channels in feat_channels:
            if in_channels == self.hidden_dim:
                self.input_proj.append(nn.Identity())
            else:
                self.input_proj.append(
                    nn.Sequential(
                        OrderedDict(
                            [
                                ("conv", nn.Conv2d(in_channels, self.hidden_dim, 1, bias=False)),
                                (
                                    "norm",
                                    nn.BatchNorm2d(
                                        self.hidden_dim,
                                    ),
                                ),
                            ]
                        )
                    )
                )

        in_channels = feat_channels[-1]

        for _ in range(self.num_levels - len(feat_channels)):
            if in_channels == self.hidden_dim:
                self.input_proj.append(nn.Identity())
            else:
                self.input_proj.append(
                    nn.Sequential(
                        OrderedDict(
                            [
                                (
                                    "conv",
                                    nn.Conv2d(
                                        in_channels, self.hidden_dim, 3, 2, padding=1, bias=False
                                    ),
                                ),
                                ("norm", nn.BatchNorm2d(self.hidden_dim)),
                            ]
                        )
                    )
                )
                in_channels = self.hidden_dim

    def _get_encoder_input(self, feats: List[torch.Tensor]):
        # get projection features
        proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]
        if self.num_levels > len(proj_feats):
            len_srcs = len(proj_feats)
            for i in range(len_srcs, self.num_levels):
                if i == len_srcs:
                    proj_feats.append(self.input_proj[i](feats[-1]))
                else:
                    proj_feats.append(self.input_proj[i](proj_feats[-1]))

        # get encoder inputs
        feat_flatten = []
        spatial_shapes = []
        for i, feat in enumerate(proj_feats):
            _, _, h, w = feat.shape
            # [b, c, h, w] -> [b, h*w, c]
            feat_flatten.append(feat.flatten(2).permute(0, 2, 1))
            # [num_levels, 2]
            spatial_shapes.append([h, w])

        # [b, l, c]
        feat_flatten = torch.concat(feat_flatten, 1)
        return proj_feats, feat_flatten, spatial_shapes
    
    
    def _generate_anchors(
        self, spatial_shapes=None, grid_size=0.05, dtype=torch.float32, device="cpu"
    ):
        if spatial_shapes is None:
            spatial_shapes = []
            eval_h, eval_w = self.eval_spatial_size
            for s in self.feat_strides:
                spatial_shapes.append([int(eval_h / s), int(eval_w / s)])

        anchors = []
        for lvl, (h, w) in enumerate(spatial_shapes):
            grid_y, grid_x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
            grid_xy = torch.stack([grid_x, grid_y], dim=-1)
            grid_xy = (grid_xy.unsqueeze(0) + 0.5) / torch.tensor([w, h], dtype=dtype)
            wh = torch.ones_like(grid_xy) * grid_size * (2.0**lvl)
            lvl_anchors = torch.concat([grid_xy, wh], dim=-1).reshape(-1, h * w, 4)
            anchors.append(lvl_anchors)

        anchors = torch.concat(anchors, dim=1).to(device)
        valid_mask = ((anchors > self.eps) * (anchors < 1 - self.eps)).all(-1, keepdim=True)
        anchors = torch.log(anchors / (1 - anchors))
        anchors = torch.where(valid_mask, anchors, torch.inf)

        return anchors, valid_mask


    def _get_decoder_input(
        self, memory: torch.Tensor, spatial_shapes, defe_window_mask=None, defe_feature=None, num_classes=80, H=800, W=800
    ):
        if DQR_MODE == "on":  # DQR_V3 dispatch — off 면 아래 원 경로 무변경
            return self._get_decoder_input_dqr(
                memory, spatial_shapes, defe_window_mask, defe_feature,
                num_classes, H, W)
        # prepare input for decoder
        anchors, valid_mask = self._generate_anchors(spatial_shapes, device=memory.device)

        if memory.shape[0] > 1:
            anchors = anchors.repeat(memory.shape[0], 1, 1)
        memory = valid_mask.to(memory.dtype) * memory

        output_memory: torch.Tensor = self.enc_output(memory)
        enc_outputs_logits: torch.Tensor = self.enc_score_head(output_memory)
        # DAQR_L1_BEGIN: add density prior to selection score (zero-init gamma).
        # defe_feature == density_map_pooled [B,1,cf_h,cf_w]. anchors are logit-space
        # -> sigmoid gives cx,cy in [0,1]. Read density at each anchor (same pattern
        # as line ~917) and add gamma*density to the selection logits.
        if defe_feature is not None:
            _anc = anchors if anchors.dim() == 3 else anchors.unsqueeze(0)
            _cx = torch.sigmoid(_anc[..., 0])   # [B, N]
            _cy = torch.sigmoid(_anc[..., 1])
            _cfh, _cfw = defe_feature.shape[2:]
            if DENSAX_SEL == "fixed":  # DENSAX: row<-y, col<-x (정상 축)
                _wc = (_cx * (_cfw - 1)).long().clamp(0, _cfw - 1)
                _wr = (_cy * (_cfh - 1)).long().clamp(0, _cfh - 1)
            else:                       # legacy: 전치 (기존 동작 보존)
                _wr = (_cx * (_cfw - 1)).long().clamp(0, _cfw - 1)
                _wc = (_cy * (_cfh - 1)).long().clamp(0, _cfh - 1)
            _Bsz = enc_outputs_logits.shape[0]
            _dens = torch.zeros(enc_outputs_logits.shape[:2], device=enc_outputs_logits.device, dtype=enc_outputs_logits.dtype)
            for _b in range(_Bsz):
                _dens[_b] = defe_feature[_b, 0, _wr[_b], _wc[_b]].to(enc_outputs_logits.dtype)
            _g = self.daqr_gamma if SELGAMMA is None else SELGAMMA  # DENSAX
            enc_outputs_logits = enc_outputs_logits + _g * _dens.unsqueeze(-1)
        # DAQR_L1_END

        enc_topk_bboxes_list, enc_topk_logits_list = [], []

        # Select top-k features, logits, and anchors
        enc_topk_memory, enc_topk_logits, enc_topk_anchors = self._select_topk(
            output_memory, enc_outputs_logits, anchors, self.max_num_select,
            spatial_shapes=spatial_shapes,
        )

        B = enc_topk_anchors.size(0)
        min_num, max_num = self.min_num_select, self.max_num_select

        # Split into first min_num and remaining anchors
        memory_first = enc_topk_memory[:, :min_num, :]
        logits_first = enc_topk_logits[:, :min_num]
        anchors_first = enc_topk_anchors[:, :min_num, :]

        memory_second = enc_topk_memory[:, min_num:max_num, :]
        logits_second = enc_topk_logits[:, min_num:max_num]
        anchors_second = enc_topk_anchors[:, min_num:max_num, :]

        # Calculate window indices for remaining anchors
        if defe_window_mask is not None:
            n_x, n_y = defe_window_mask.shape[1], defe_window_mask.shape[2]
            cx, cy = F.sigmoid(anchors_second[..., 0]), F.sigmoid(anchors_second[..., 1])
            window_col = (cx * n_x).long().clamp(0, n_x - 1)
            window_row = (cy * n_y).long().clamp(0, n_y - 1)
        
            selected_mask = defe_window_mask[
                torch.arange(B, device=enc_topk_anchors.device).view(-1, 1),
                window_row,
                window_col,
            ]
        else:
            selected_mask = torch.ones_like(anchors_second[..., 0], dtype=torch.bool)

        # Process each batch and combine valid anchors
        combined_memory, combined_logits, combined_anchors, combined_bbox_unact = [], [], [], []
        total_per_batch = []

        # Do class-based NMS anchor selection
        for b in range(B):
            mask_b = selected_mask[b]
            mem_second = memory_second[b][mask_b]
            log_second = logits_second[b][mask_b]
            anc_second = anchors_second[b][mask_b]

            mem_combined = torch.cat([memory_first[b], mem_second], dim=0)
            log_combined = torch.cat([logits_first[b], log_second], dim=0)
            anc_combined = torch.cat([anchors_first[b], anc_second], dim=0)

            bbox_combined_unact = self.enc_bbox_head(mem_combined) + anc_combined
            bbox_combined = F.sigmoid(bbox_combined_unact)

            # 执行基于类别的NMS
            if log_combined.size(0) > 0:
                # 转换anchor到边界框格式[x1, y1, x2, y2]
                cx = bbox_combined[:, 0]
                cy = bbox_combined[:, 1]
                w = bbox_combined[:, 2]
                h = bbox_combined[:, 3]
                x1 = cx - w / 2
                y1 = cy - h / 2
                x2 = cx + w / 2
                y2 = cy + h / 2
                boxes = torch.stack([x1, y1, x2, y2], dim=1)


                # 在合并候选框后计算中心坐标
                cf_h, cf_w = defe_feature.shape[2:]
                if DENSAX_NMS == "fixed":  # DENSAX: row<-y, col<-x (정상 축)
                    window_col = (cx * (cf_w - 1)).long().clamp(0, cf_w - 1)
                    window_row = (cy * (cf_h - 1)).long().clamp(0, cf_h - 1)
                else:                       # legacy: 전치 (기존 동작 보존)
                    window_row = (cx * (cf_w - 1)).long().clamp(0, cf_w - 1)
                    window_col = (cy * (cf_h - 1)).long().clamp(0, cf_h - 1)
                density_values = defe_feature[b, :, window_row, window_col].squeeze(0).detach()  # 形状 (num_queries,)

                iou_thresholds = 0.4 + 0.5 * density_values

                # 获取每个anchor的类别分数和类别ID
                scores, class_ids = log_combined.max(dim=1)

                # 应用NMS
                keep_idx = dynamic_nms_fast(
                    boxes, scores, class_ids, iou_thresholds
                )
                
                # 前min_num个anchor不进行NMS
                final_keep_idx = torch.arange(min_num).to(keep_idx.device)
                final_keep_idx = torch.cat([final_keep_idx, keep_idx[keep_idx >= min_num]])

                mem_combined = mem_combined[final_keep_idx]
                log_combined = log_combined[final_keep_idx]
                anc_combined = anc_combined[final_keep_idx]
                bbox_combined_unact = bbox_combined_unact[final_keep_idx]

            combined_memory.append(mem_combined)
            combined_logits.append(log_combined)
            combined_anchors.append(anc_combined)
            combined_bbox_unact.append(bbox_combined_unact)
            total_per_batch.append(mem_combined.size(0))
        
        # Pad to max number of anchors across batches
        max_total = max(total_per_batch)
        padded_memory = torch.zeros((B, max_total, memory_first.size(-1)), 
                                device=enc_topk_memory.device)
        padded_logits = torch.zeros((B, max_total, num_classes), device=enc_topk_logits.device)
        # padded_anchors = torch.zeros((B, max_total, 4), device=enc_topk_anchors.device) # Not strictly needed if unact is used
        padded_bbox_unact = torch.zeros((B, max_total, 4), device=enc_topk_anchors.device)
        batch_queries_num = []

        for b in range(B):
            current_len = total_per_batch[b]
            padded_memory[b, :current_len] = combined_memory[b]
            padded_logits[b, :current_len] = combined_logits[b]
            # padded_anchors[b, :current_len] = combined_anchors[b]
            padded_bbox_unact[b, :current_len] = combined_bbox_unact[b]
            batch_queries_num.append(current_len)

        # 我们直接使用已经 Pad 好的 padded_bbox_unact 和 padded_logits 即可。
        enc_topk_bbox_unact = padded_bbox_unact

        # Prepare training outputs
        # 直接对整个 Padded 张量做 Sigmoid，保持 [B, Max_Num, 4] 形状
        enc_topk_bboxes = F.sigmoid(enc_topk_bbox_unact)
        
        # 将结果包装为列表（保持与原始返回格式一致，通常用于 Aux Loss 计算）
        # 注意：这里不需要循环切片，下游 Loss 计算会根据 batch_queries_num 知道哪些是有效的
        enc_topk_bboxes_list = [enc_topk_bboxes]
        enc_topk_logits_list = [padded_logits]

        content = padded_memory.detach()
        enc_topk_bbox_unact = enc_topk_bbox_unact.detach()

        return content, enc_topk_bbox_unact, enc_topk_bboxes_list, enc_topk_logits_list, batch_queries_num, enc_outputs_logits, anchors
    

    def _get_decoder_input_dqr(
        self, memory: torch.Tensor, spatial_shapes, defe_window_mask=None, defe_feature=None, num_classes=80, H=800, W=800
    ):
        # prepare input for decoder
        anchors, valid_mask = self._generate_anchors(spatial_shapes, device=memory.device)

        if memory.shape[0] > 1:
            anchors = anchors.repeat(memory.shape[0], 1, 1)
        memory = valid_mask.to(memory.dtype) * memory

        output_memory: torch.Tensor = self.enc_output(memory)
        enc_outputs_logits: torch.Tensor = self.enc_score_head(output_memory)
        # DAQR_L1_BEGIN: add density prior to selection score (zero-init gamma).
        # defe_feature == density_map_pooled [B,1,cf_h,cf_w]. anchors are logit-space
        # -> sigmoid gives cx,cy in [0,1]. Read density at each anchor (same pattern
        # as line ~917) and add gamma*density to the selection logits.
        if defe_feature is not None:
            _anc = anchors if anchors.dim() == 3 else anchors.unsqueeze(0)
            _cx = torch.sigmoid(_anc[..., 0])   # [B, N]
            _cy = torch.sigmoid(_anc[..., 1])
            _cfh, _cfw = defe_feature.shape[2:]
            if DENSAX_SEL == "fixed":  # DENSAX: row<-y, col<-x (정상 축)
                _wc = (_cx * (_cfw - 1)).long().clamp(0, _cfw - 1)
                _wr = (_cy * (_cfh - 1)).long().clamp(0, _cfh - 1)
            else:                       # legacy: 전치 (기존 동작 보존)
                _wr = (_cx * (_cfw - 1)).long().clamp(0, _cfw - 1)
                _wc = (_cy * (_cfh - 1)).long().clamp(0, _cfh - 1)
            _Bsz = enc_outputs_logits.shape[0]
            _dens = torch.zeros(enc_outputs_logits.shape[:2], device=enc_outputs_logits.device, dtype=enc_outputs_logits.dtype)
            for _b in range(_Bsz):
                _dens[_b] = defe_feature[_b, 0, _wr[_b], _wc[_b]].to(enc_outputs_logits.dtype)
            _g = self.daqr_gamma if SELGAMMA is None else SELGAMMA  # DENSAX
            enc_outputs_logits = enc_outputs_logits + _g * _dens.unsqueeze(-1)
        # DAQR_L1_END

        enc_topk_bboxes_list, enc_topk_logits_list = [], []

        # Select top-k features, logits, and anchors
        enc_topk_memory, enc_topk_logits, enc_topk_anchors = self._select_topk(
            output_memory, enc_outputs_logits, anchors, self.max_num_select,
            spatial_shapes=spatial_shapes,
        )

        B = enc_topk_anchors.size(0)
        min_num, max_num = self.min_num_select, self.max_num_select

        # ==== DQR_V3: 정적 선별 (NMS·mask-gather·per-image 루프 소멸) ==========
        #  후보 = _select_topk 상위 P.  창 마스크 미소비 (축 #23 / D1 TOPK 정의).
        #  d_i = max_{p_j > p_i} IoU_ij  (no_grad, 데이터 취급 — NMS 관례).
        #  감쇠는 로짓 가산 log(1−γ·d): γ=0 완전 항등, γ 기울기는 enc aux loss 경유.
        pool_mem, pool_log, pool_anc = enc_topk_memory, enc_topk_logits, enc_topk_anchors
        pool_bbox_unact = self.enc_bbox_head(pool_mem) + pool_anc
        _bb = F.sigmoid(pool_bbox_unact)
        _x1 = _bb[..., 0] - _bb[..., 2] / 2
        _y1 = _bb[..., 1] - _bb[..., 3] / 2
        _x2 = _bb[..., 0] + _bb[..., 2] / 2
        _y2 = _bb[..., 1] + _bb[..., 3] / 2
        with torch.no_grad():
            _p = torch.sigmoid(pool_log.max(-1).values)                 # (B,P) 랭킹 확률
            _area = (_x2 - _x1).clamp_min(0) * (_y2 - _y1).clamp_min(0)
            _inter = ((torch.minimum(_x2.unsqueeze(2), _x2.unsqueeze(1))
                       - torch.maximum(_x1.unsqueeze(2), _x1.unsqueeze(1))).clamp_min(0)
                      * (torch.minimum(_y2.unsqueeze(2), _y2.unsqueeze(1))
                         - torch.maximum(_y1.unsqueeze(2), _y1.unsqueeze(1))).clamp_min(0))
            _iou = _inter / (_area.unsqueeze(2) + _area.unsqueeze(1) - _inter + 1e-9)
            _higher = (_p.unsqueeze(1) > _p.unsqueeze(2))               # [b,i,j]: p_j > p_i
            _d = (_iou * _higher).amax(dim=2)                           # (B,P)
        _shift = torch.log1p(-(self.dqr_decay_gamma * _d).clamp(max=0.999))
        pool_log_dec = pool_log + _shift.unsqueeze(-1)
        _K = min(DQR_K, pool_log_dec.shape[1])
        _sel = pool_log_dec.max(-1).values.topk(_K, dim=1).indices      # (B,K) 정적
        padded_memory = pool_mem.gather(
            1, _sel.unsqueeze(-1).expand(-1, -1, pool_mem.shape[-1]))
        padded_logits = pool_log_dec.gather(
            1, _sel.unsqueeze(-1).expand(-1, -1, pool_log_dec.shape[-1]))
        padded_bbox_unact = pool_bbox_unact.gather(
            1, _sel.unsqueeze(-1).expand(-1, -1, 4))
        batch_queries_num = [_K] * B
        if _densax_os.environ.get("GRADPROBE", "0") == "1":
            self._gp_anc = pool_anc.gather(1, _sel.unsqueeze(-1).expand(-1, -1, 4)).detach()
            self._gp_encb = padded_bbox_unact.detach()
            # ★ ENCFEAT (0831): 인코더 제안의 ★ 입력 특징.  프로브 오라클용
            self._gp_encf = padded_memory.detach()
        # ==== DQR_V3 END ========================================================

        # 我们直接使用已经 Pad 好的 padded_bbox_unact 和 padded_logits 即可。
        enc_topk_bbox_unact = padded_bbox_unact

        # Prepare training outputs
        # 直接对整个 Padded 张量做 Sigmoid，保持 [B, Max_Num, 4] 形状
        enc_topk_bboxes = F.sigmoid(enc_topk_bbox_unact)
        
        # 将结果包装为列表（保持与原始返回格式一致，通常用于 Aux Loss 计算）
        # 注意：这里不需要循环切片，下游 Loss 计算会根据 batch_queries_num 知道哪些是有效的
        enc_topk_bboxes_list = [enc_topk_bboxes]
        enc_topk_logits_list = [padded_logits]

        content = padded_memory.detach()
        enc_topk_bbox_unact = enc_topk_bbox_unact.detach()

        return content, enc_topk_bbox_unact, enc_topk_bboxes_list, enc_topk_logits_list, batch_queries_num, enc_outputs_logits, anchors
    


    def _select_topk(
        self,
        memory: torch.Tensor,
        outputs_logits: torch.Tensor,
        outputs_anchors_unact: torch.Tensor,
        topk: int,
        spatial_shapes=None,
    ):
        use_lsq = (spatial_shapes is not None) and (getattr(self, "level_budgets", None) is not None)
        if not use_lsq:
            if self.query_select_method == "default":
                _, topk_ind = torch.topk(outputs_logits.max(-1).values, topk, dim=-1)
            elif self.query_select_method == "one2many":
                _, topk_ind = torch.topk(outputs_logits.flatten(1), topk, dim=-1)
                topk_ind = topk_ind // self.num_classes
            elif self.query_select_method == "agnostic":
                _, topk_ind = torch.topk(outputs_logits.squeeze(-1), topk, dim=-1)
        else:
            # LSQ: per-level top-k so small (P2) objects do not compete with large (P5)
            if self.query_select_method == "agnostic":
                scores = outputs_logits.squeeze(-1)
            else:
                scores = outputs_logits.max(-1).values
            level_sizes = [int(h * w) for (h, w) in spatial_shapes]
            budgets = list(self.level_budgets)
            assert len(budgets) == len(level_sizes), "level_budgets must match levels"
            inds = []
            start_idx = 0
            for sz, bud in zip(level_sizes, budgets):
                lvl_scores = scores[:, start_idx:start_idx + sz]
                k = min(int(bud), sz)
                _, lvl_ind = torch.topk(lvl_scores, k, dim=-1)
                inds.append(lvl_ind + start_idx)
                start_idx += sz
            topk_ind = torch.cat(inds, dim=1)
        topk_ind: torch.Tensor
        topk_anchors = outputs_anchors_unact.gather(
            dim=1, index=topk_ind.unsqueeze(-1).repeat(1, 1, outputs_anchors_unact.shape[-1])
        )
        topk_logits = outputs_logits.gather(
            dim=1, index=topk_ind.unsqueeze(-1).repeat(1, 1, outputs_logits.shape[-1])
        )
        topk_memory = memory.gather(
            dim=1, index=topk_ind.unsqueeze(-1).repeat(1, 1, memory.shape[-1])
        )
        return topk_memory, topk_logits, topk_anchors

    def forward(self, encoder_out, targets=None):
        feats = encoder_out["feats"]
        img_inputs = encoder_out["img_inputs"]

        encoder_out["defe"]["min_num_select"] = self.min_num_select
        encoder_out["defe"]["max_num_select"] = self.max_num_select

        # input projection and embedding
        proj_feats, memory, spatial_shapes = self._get_encoder_input(feats)

        if "defe" in encoder_out:
            defe_window_mask = encoder_out["defe"]["defe_window_mask"]
            defe_feature = encoder_out["defe"]["density_map_pooled"]
        else:
            defe_window_mask = None
            defe_feature = None

        init_ref_contents, init_ref_points_unact, enc_topk_bboxes_list, enc_topk_logits_list, batch_queries_num, enc_dense_logits, enc_dense_anchors = (
            self._get_decoder_input(memory, spatial_shapes, defe_window_mask=defe_window_mask, defe_feature=defe_feature, num_classes=self.num_classes, H=img_inputs[0].shape[1], W=img_inputs[0].shape[2])
        )

        num_queries = max(batch_queries_num)

        # prepare for denoising training
        if self.training and self.num_denoising > 0:
            denoising_logits, denoising_bbox_unact, attn_mask, dn_meta = (
                get_contrastive_denoising_training_group(
                    targets,
                    self.num_classes,
                    num_queries,
                    self.denoising_class_embed,
                    num_denoising=self.num_denoising,
                    label_noise_ratio=self.label_noise_ratio,
                    box_noise_scale=1.0,
                    batch_queries_num=batch_queries_num,
                    num_heads=self.nhead
                )
            )
        else:
            denoising_logits, denoising_bbox_unact, attn_mask, dn_meta = None, None, None, None

        if denoising_bbox_unact is not None:
            init_ref_points_unact = torch.concat([denoising_bbox_unact, init_ref_points_unact], dim=1)
            init_ref_contents = torch.concat([denoising_logits, init_ref_contents], dim=1)

        # decoder
        _dar_fine = encoder_out.get("dar_fine", None) if isinstance(encoder_out, dict) else None  # DAR
        self.decoder.dar_fine = _dar_fine  # DAR: attribute, not kwarg
        out_bboxes, out_logits, out_corners, out_refs, pre_bboxes, pre_logits, out_logits_det = self.decoder(  # DETACH_RANK
            init_ref_contents,
            init_ref_points_unact,
            memory,
            spatial_shapes,
            self.dec_bbox_head,
            self.dec_score_head,
            self.query_pos_head,
            self.pre_bbox_head,
            self.integral,
            self.up,
            self.reg_scale,
            attn_mask=attn_mask,
            # eval path only: in training, denoising queries are prepended
            # and the (B, K) mask no longer matches the sequence length.
            key_padding_mask=(None if self.training else _paqi_pad_mask()),
            dn_meta=dn_meta,
            img_input=encoder_out["img_inputs"],
            cls_context=encoder_out.get('defe', {}).get('cls_context', None)  # SAFE_CALL
        )

        if self.training and dn_meta is not None:
            dn_pre_logits, pre_logits = torch.split(pre_logits, dn_meta["dn_num_split"], dim=1)
            dn_pre_bboxes, pre_bboxes = torch.split(pre_bboxes, dn_meta["dn_num_split"], dim=1)
            dn_out_bboxes, out_bboxes = torch.split(out_bboxes, dn_meta["dn_num_split"], dim=2)
            dn_out_logits, out_logits = torch.split(out_logits, dn_meta["dn_num_split"], dim=2)
            _, out_logits_det = torch.split(out_logits_det, dn_meta["dn_num_split"], dim=2)  # DETACH_RANK

            dn_out_corners, out_corners = torch.split(out_corners, dn_meta["dn_num_split"], dim=2)
            dn_out_refs, out_refs = torch.split(out_refs, dn_meta["dn_num_split"], dim=2)

        if self.training:
            out = {
                "pred_logits": out_logits[-1],
                "pred_boxes": out_bboxes[-1],
                "pred_corners": out_corners[-1],
                "ref_points": out_refs[-1],
                "up": self.up,
                "reg_scale": self.reg_scale,
                "pred_logits_detached": out_logits_det[-1],  # DETACH_RANK
            }
        else:
            out = {"pred_logits": out_logits[-1], "pred_boxes": out_bboxes[-1]}
            # CORNSTASH_PATCH — 진단용.  환경변수 없으면 원본과 비트 동일
            import os as _os_cs
            if _os_cs.environ.get("CORNSTASH", "0") == "1":
                out["pred_corners"] = out_corners[-1]
                out["ref_points"] = out_refs[-1]          # CORNSTASH2
                out["reg_scale"] = self.reg_scale        # CORNSTASH2
                _dec = getattr(self, "decoder", None)
                if _dec is not None and hasattr(_dec, "project"):
                    out["project"] = _dec.project
                else:
                    from .dome_utils import weighting_function as _wf
                    _src = _dec if _dec is not None else self
                    out["project"] = _wf(_src.reg_max, _src.up, _src.reg_scale, deploy=True)

        if self.training and self.aux_loss:
            out["aux_outputs"] = self._set_aux_loss2(
                out_logits[:-1],
                out_bboxes[:-1],
                out_corners[:-1],
                out_refs[:-1],
                out_corners[-1],
                out_logits[-1],
            )
            out["enc_aux_outputs"] = self._set_aux_loss(enc_topk_logits_list, enc_topk_bboxes_list)
            out["pre_outputs"] = {"pred_logits": pre_logits, "pred_boxes": pre_bboxes}
            out["enc_meta"] = {"class_agnostic": self.query_select_method == "agnostic"}
            out["enc_dense_logits"] = enc_dense_logits
            out["enc_dense_anchors"] = enc_dense_anchors.detach()
            out["enc_dense_spatial_shapes"] = spatial_shapes

            if dn_meta is not None:
                out["dn_outputs"] = self._set_aux_loss2(
                    dn_out_logits,
                    dn_out_bboxes,
                    dn_out_corners,
                    dn_out_refs,
                    dn_out_corners[-1],
                    dn_out_logits[-1],
                )
                out["dn_pre_outputs"] = {"pred_logits": dn_pre_logits, "pred_boxes": dn_pre_bboxes}
                out["dn_meta"] = dn_meta

        for key in encoder_out:
            if key != "feats":
                out[key] = encoder_out[key]

        out["batch_queries_num"] = batch_queries_num
        return out

    @torch.jit.unused
    def _set_aux_loss(self, outputs_class, outputs_coord):
        # this is a workaround to make torchscript happy, as torchscript
        # doesn't support dictionary with non-homogeneous values, such
        # as a dict having both a Tensor and a list.
        return [{"pred_logits": a, "pred_boxes": b} for a, b in zip(outputs_class, outputs_coord)]

    @torch.jit.unused
    def _set_aux_loss2(
        self,
        outputs_class,
        outputs_coord,
        outputs_corners,
        outputs_ref,
        teacher_corners=None,
        teacher_logits=None,
    ):
        # this is a workaround to make torchscript happy, as torchscript
        # doesn't support dictionary with non-homogeneous values, such
        # as a dict having both a Tensor and a list.
        return [
            {
                "pred_logits": a,
                "pred_boxes": b,
                "pred_corners": c,
                "ref_points": d,
                "teacher_corners": teacher_corners,
                "teacher_logits": teacher_logits,
            }
            for a, b, c, d in zip(outputs_class, outputs_coord, outputs_corners, outputs_ref)
        ]


def _paqi_pad_mask():
    """PAQI's `live` as a key_padding_mask, or None when PAQI is not installed.
    Import is local: paqi_fixed patches this module, so a top-level import
    would be circular."""
    try:
        from .paqi_fixed import get_last_pad_mask
    except Exception:
        return None
    m = get_last_pad_mask()
    import os
    if os.environ.get('PAD_DEBUG') and not hasattr(_paqi_pad_mask, '_p'):
        _paqi_pad_mask._p = True
        print('[padmask]', None if m is None else
              (tuple(m.shape), int(m.sum()), int(m.numel())), flush=True)
    return m
