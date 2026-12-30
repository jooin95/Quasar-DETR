# s4rg_patch.py — s4R-G: 장면 조건부 s4 잔차 모듈.  src/ 무수정, 런처에서 patch_s4rg() 호출
#   장면 신호  lateral_convs[0] 출력 (= AIFI 를 거친 s32 장면 메모리의 lateral) 을 전역 평균 → g (B,256).  하향 루프에서 fpn_blocks[-1] 보다 먼저 호출됨
#   블록      x(s4, 256) → 1x1 256→64 BN SiLU → 3x3 64→64 BN SiLU ×2 → h ;  [γ,β] = MLP(g) (256→128→128, 끝층 0-init) ;
#             h·(1+γ)+β → 1x1 64→256 (0-init) → x 에 더함.  파라미터 156,544
#   0-init 두 겹 → 시작 출력 비트 동일.  BN 'normN'·편향 'bias' → wd=0 그룹.  장면 참조는 object.__setattr__ (state_dict 미등록, deepcopy 안전 — DAR 방식)
import torch, torch.nn as nn
from collections import OrderedDict

class S4RG(nn.Module):
    def __init__(self, c=256, mid=64, n3=2, hid=128):
        super().__init__()
        L = [('conv0', nn.Conv2d(c, mid, 1, bias=False)), ('norm0', nn.BatchNorm2d(mid)), ('act0', nn.SiLU())]
        for i in range(1, n3 + 1):
            L += [(f'conv{i}', nn.Conv2d(mid, mid, 3, padding=1, bias=False)), (f'norm{i}', nn.BatchNorm2d(mid)), (f'act{i}', nn.SiLU())]
        self.body = nn.Sequential(OrderedDict(L))
        self.film = nn.Sequential(OrderedDict([('fc0', nn.Linear(c, hid)), ('act', nn.SiLU()), ('fc1', nn.Linear(hid, 2 * mid))]))
        nn.init.zeros_(self.film.fc1.weight); nn.init.zeros_(self.film.fc1.bias)
        self.out = nn.Conv2d(mid, c, 1, bias=True)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        self.mid = mid
    def forward(self, x, g):
        h = self.body(x)
        gb = self.film(g.to(h.dtype))
        gam, bet = gb[:, :self.mid, None, None], gb[:, self.mid:, None, None]
        return self.out(h * (1 + gam) + bet)

def _scene_hook(m, inp, out):
    m.__dict__['_s4rg_target'].__dict__['_g'] = out.mean(dim=(2, 3))

def _s4rg_hook(m, inp, out):
    g = m.s4rg.__dict__.pop('_g', None)
    assert g is not None, "[S4RG] 장면 벡터가 없다 — lateral_convs[0] 이 fpn_blocks[-1] 보다 먼저 돌지 않았다"
    return out + m.s4rg(out, g)

def patch_s4rg(mid=64, n3=2, hid=128):
    from src.zoo.dome.hybrid_encoder import HybridEncoder
    if getattr(HybridEncoder, '_s4rg_patched', False):
        return
    _orig = HybridEncoder.__init__
    def __init__(self, *a, **k):
        _orig(self, *a, **k)
        assert getattr(self, 'use_hybrid', False) and len(self.fpn_blocks) > 0 and len(self.lateral_convs) > 0
        blk, lat = self.fpn_blocks[-1], self.lateral_convs[0]
        blk.add_module('s4rg', S4RG(self.hidden_dim, mid, n3, hid))
        object.__setattr__(lat, '_s4rg_target', blk.s4rg)
        lat.register_forward_hook(_scene_hook)
        blk.register_forward_hook(_s4rg_hook)
        n = sum(p.numel() for p in blk.s4rg.parameters())
        print(f"[patch][S4RG] fpn_blocks[-1] += scene-FiLM zero-init residual (mid={mid}, 3x3×{n3}, film {hid})  params {n:,}", flush=True)
    HybridEncoder.__init__ = __init__
    HybridEncoder._s4rg_patched = True
