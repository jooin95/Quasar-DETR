# defe_off.py — 추론에서 DeFE 출력을 상수(density 0.5 · reg 0)로 바꿔 하류 의존성을 묻는다.  연산 절감 아님 — AP 의존성 프로브
import torch
def patch_defe_off():
    from src.zoo.dome.defe import LiteDeFE
    if getattr(LiteDeFE, '_off', False): return
    _of = LiteDeFE.forward
    def forward(self, x):
        r = _of(self, x)
        r = list(r) if isinstance(r, (tuple, list)) else [r]
        out = [(torch.full_like(t, 0.5) if i == 0 else torch.zeros_like(t)) if torch.is_tensor(t) else t for i, t in enumerate(r)]
        return tuple(out) if len(out) > 1 else out[0]
    LiteDeFE.forward = forward; LiteDeFE._off = True
    print("[patch][DeFE-off] LiteDeFE 출력 상수화 (density 0.5 · reg 0)", flush=True)
