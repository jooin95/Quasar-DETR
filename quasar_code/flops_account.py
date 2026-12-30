#!/usr/bin/env python3
"""
연산 회계 [0] 전반부 — 모듈별 MACs.   EFFICIENCY_REVIEW §5-0

왜 hook 인가
  det_solver.py:38 — calflops 가 wire_dar 래퍼와 충돌해 stats() 가 try/except 로 막혀 있다.
  ⇒ forward hook 으로 Conv/Linear/MHA 를 직접 센다.

★ 정직성 규약
  hook 은 Conv2d/ConvTranspose2d/Linear/MultiheadAttention 만 센다.
  grid_sample(deformable), elementwise, norm, softmax 는 ★ 안 세진다.
  ⇒ 합계를 §3 앵커 80.99 GMACs 와 대조하고 ★ 미계수 비율을 같이 찍는다.
  ⚠️ ARCHIVE:434 — "16.753 은 GFLOPs" 가 철회됐다(GMACs 가 맞다).  단위는 ★ MACs 로 통일.

★ 병행 안전
  추론 1회 · batch 1 · no_grad · num_workers=0.  latency 는 ★ 안 잰다
  (학습이 도는 중이면 wallclock 이 오염된다 — 그건 A' 끝난 뒤).

사용
  CUDA_VISIBLE_DEVICES=6 python flops_account.py \
      --cfg configs/dome/Dome-S-AITOD-o2mctrl_s0.yml \
      --ckpt output/dome_s_aitod_o2mctrl_s0/checkpoint0107.pth --images 8
"""

import argparse
import os
import sys
from collections import defaultdict

os.environ.setdefault("DOME_DQR", "on")
os.environ.setdefault("DOME_DQR_K", "1046")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

sys.path.insert(0, os.getcwd())
from src.core import YAMLConfig  # noqa: E402

ANCHOR_GMACS = 80.99  # ARCHIVE §3.  ★ 출처가 §3 안에 없다 — 확인 항목
MACS = defaultdict(float)
CALLS = defaultdict(int)
SHAPE = {}
SPLIT = defaultdict(float)      # ★ 진단 전용 — 총합에 ★ 들어가지 않는다 (C380)
TOOL_VERSION = "flops_account v3 (0913) — MHA 분해는 SPLIT, 총합 이중계수 없음"


def prod(t):
    out = 1
    for x in t:
        out *= x
    return out


def mk_hook(name):
    def hook(mod, inp, out):
        m = 0.0
        if isinstance(mod, (nn.Conv2d, nn.ConvTranspose2d)):
            o = out[0] if isinstance(out, (tuple, list)) else out
            k = prod(mod.kernel_size)
            m = k * (mod.in_channels / mod.groups) * mod.out_channels * prod(o.shape[2:])
        elif isinstance(mod, nn.Linear):
            o = out[0] if isinstance(out, (tuple, list)) else out
            m = mod.in_features * mod.out_features * (o.numel() / o.shape[-1])
        elif isinstance(mod, nn.MultiheadAttention):
            # in_proj/out_proj 는 Parameter 라 Linear hook 에 안 잡힌다 — 직접 센다
            q = inp[0]
            L = q.shape[0] if not mod.batch_first else q.shape[1]
            B = q.shape[1] if not mod.batch_first else q.shape[0]
            d = mod.embed_dim
            m = B * (4 * L * d * d + 2 * L * L * d)
        if m:
            MACS[name] += float(m)
            CALLS[name] += 1
            o = out[0] if isinstance(out, (tuple, list)) else out
            if torch.is_tensor(o):
                SHAPE[name] = tuple(o.shape[2:]) if o.dim() == 4 else tuple(o.shape[:-1])
    return hook


def bucket(name):
    """모듈 경로를 회계 항목으로 접는다.  세부 이름은 그대로 남긴다."""
    p = name.split(".")
    if "backbone" in p:
        i = p.index("backbone")
        return "backbone/" + (p[i + 1] if len(p) > i + 1 else "?")
    low = name.lower()
    if "mwas" in low:
        return "MWAS (절감 장치)"
    if "defe" in low or "density" in low:
        return "DeFE (선택기)"
    if "encoder" in p:
        i = p.index("encoder")
        tail = ".".join(p[i + 1:i + 3])
        return "encoder/" + (tail or "?")
    if "decoder" in p:
        i = p.index("decoder")
        return "decoder/" + (p[i + 1] if len(p) > i + 1 else "?")
    return p[0] if p else "?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--ckpt", default=None, help="없으면 초기화 가중치 (MACs 는 동일)")
    ap.add_argument("--images", type=int, default=8)
    ap.add_argument("--deploy", action="store_true",
                    help="RepVGG 융합 후 계수 — ★ calflops/논문과 같은 통화")
    ap.add_argument("--size", type=int, default=0,
                    help="입력을 RxR 로 강제 리사이즈. 0 이면 로더 그대로. "
                         "⚠️ MWAS 는 (R/8) %% ws == 0 을 요구한다 (R %% 80 == 0)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    from src.zoo.dome.mwas_a1 import patch_a1
    patch_a1()
    print(f"[도구] {TOOL_VERSION}")
    print(f"[실행경로] DOME_DQR={os.environ['DOME_DQR']} K={os.environ['DOME_DQR_K']} "
          f"· patch_a1() 적용 · MWAS_OFF={os.environ.get('DOME_MWAS_OFF','0')}")

    cfg = YAMLConfig(a.cfg)
    model = cfg.model.to(a.device).eval()
    dec = model.decoder
    ei = dec.eval_idx if dec.eval_idx >= 0 else len(dec.dec_score_head) + dec.eval_idx
    inf = getattr(dec.dec_score_head[ei], "in_features", None)
    assert inf == 256, f"dec_score_head[{ei}].in_features={inf} — config 가 다르다"
    print(f"[모델] params {sum(p.numel() for p in model.parameters())/1e6:.2f}M · "
          f"dec_score_head[{ei}] in={inf}")

    if a.ckpt:
        c = torch.load(a.ckpt, map_location="cpu")
        src = c["ema"]["module"] if isinstance(c.get("ema"), dict) and "module" in c["ema"] else c["model"]
        sd = {(k[7:] if k.startswith("module.") else k): v for k, v in src.items()}
        miss, unex = model.load_state_dict(sd, strict=False)
        print(f"[ckpt] {a.ckpt}  last_epoch={c.get('last_epoch')}  "
              f"miss {len(miss)} / unex {len(unex)}")

    if a.deploy:
        _d = model.deploy()
        if _d is not None:
            model = _d
        model.eval()
        print("[통화] ★ deploy 그래프 (RepVGG 융합).  calflops·논문과 동일")
    else:
        print("[통화] ★ 학습 그래프 (융합 전).  ★ 논문 인용 금지")

    handles = [m.register_forward_hook(mk_hook(n))
               for n, m in model.named_modules()
               if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear,
                                 nn.MultiheadAttention))]
    print(f"[hook] {len(handles)}개 모듈")

    try:
        cfg.yaml_cfg["val_dataloader"]["num_workers"] = 0          # C302
        cfg.yaml_cfg["val_dataloader"]["total_batch_size"] = 1
    except Exception as e:
        print(f"  -- 로더 설정 실패({e})")
    dl = cfg.val_dataloader

    n = 0
    with torch.no_grad():
        for imgs, _ in dl:                      # ★ targets 안 넘긴다 (C309)
            imgs = imgs.to(a.device)
            if a.size:
                imgs = torch.nn.functional.interpolate(
                    imgs, size=(a.size, a.size), mode="bilinear", align_corners=False)
            model(imgs)
            n += 1
            if n == 1:
                print(f"[입력] {tuple(imgs.shape)}  ← 이 해상도 기준의 회계다")
            if n >= a.images:
                break
    for h in handles:
        h.remove()

    agg = defaultdict(float)
    for k, v in MACS.items():
        agg[bucket(k)] += v / n
    total = sum(agg.values())

    print(f"\n{'항목':<28}{'GMACs':>10}{'%':>8}")
    print("-" * 46)
    for k, v in sorted(agg.items(), key=lambda x: -x[1]):
        print(f"{k:<28}{v/1e9:>10.2f}{100*v/total:>8.1f}")
    print("-" * 46)
    print(f"{'계수된 합':<28}{total/1e9:>10.2f}{100.0:>8.1f}")

    print(f"\n[모듈 원본 — 상위 18]")
    print(f"  {'module':<44}{'GMACs':>9}{'calls':>7}  out")
    for k, v in sorted(MACS.items(), key=lambda x: -x[1])[:18]:
        print(f"  {k:<44}{v/n/1e9:>9.2f}{CALLS[k]//n:>7}  {SHAPE.get(k)}")

    by_res = defaultdict(float)
    for k, v in MACS.items():
        by_res[SHAPE.get(k)] += v / n
    print(f"\n[출력 해상도별]  ★ stride-4 = 200x200")
    for k, v in sorted(by_res.items(), key=lambda x: -x[1]):
        print(f"  {str(k):<20}{v/1e9:>9.2f}{100*v/total:>8.1f}%")

    if SPLIT:
        print(f"\n[MHA 분해 — ★ 진단 전용, 위 총합에 ★ 미포함]")
        for k, v in sorted(SPLIT.items(), key=lambda x: -x[1]):
            print(f"  {k:<56}{v/n/1e9:>9.3f}")

    print(f"\n[대조] §3 앵커 {ANCHOR_GMACS} GMACs")
    gap = ANCHOR_GMACS - total / 1e9
    print(f"  계수 {total/1e9:.2f} · 차 {gap:+.2f} "
          f"({100*gap/ANCHOR_GMACS:+.1f}% = grid_sample·elementwise·norm 등 ★ 미계수)")
    if abs(gap) > 0.35 * ANCHOR_GMACS:
        print("  ⚠️ 차가 35% 넘는다 — 앵커의 해상도·단위·구성이 다를 수 있다. ★ 표를 쓰기 전에 확인")
    print("\n  ⚠️ 단위는 MACs (ARCHIVE:434 — GFLOPs 오기 철회 전력).")
    print("  ⚠️ latency 는 안 쟀다.  학습 병행 중에는 wallclock 이 오염된다.")
    print("  ⚠️ 이 표는 ★ 비용의 절반이다.  ΔAP(절제) 를 붙여야 AP/GFLOP 이 나온다.")


if __name__ == "__main__":
    main()
