# conv_official.py — 공식 발표 ckpt (weights/aitod-s-best.pth) 를 이 코드가 strict 로 읽는 형식으로 변환 → weights/aitod-s-best_conv.pth
#   빠진 키 = DQR γ 2개 (daqr_gamma · dqr_decay_gamma = 0 → 항등) · DAR 게이트 (미호출) 만 허용 → 새 모델 초기값으로 채움.  남는 키 · 모양 불일치면 중지
#   env CFG (기본 공식 설정 · 없으면 o2mctrl_s0 — 구조 동일)
import os, sys, torch
for k, v in (('SEED', '0'), ('LOCAL_RANK', '0')):
    os.environ.setdefault(k, v)
sys.path.insert(0, os.getcwd())
CFG = os.environ.get('CFG', 'configs/dome/Dome-S-AITOD.yml')
SRC, DST = 'weights/aitod-s-best.pth', 'weights/aitod-s-best_conv.pth'
from src.core import YAMLConfig
m = YAMLConfig(CFG).model
raw = torch.load(SRC, map_location='cpu', weights_only=False)
form = 'ema' if isinstance(raw, dict) and 'ema' in raw else ('model' if isinstance(raw, dict) and 'model' in raw else 'state_dict')
sd = raw['ema']['module'] if form == 'ema' else (raw['model'] if form == 'model' else raw)
if all(k.startswith('module.') for k in sd):
    sd = {k[7:]: v for k, v in sd.items()}
r = m.load_state_dict(sd, strict=False)          # 모양 불일치면 여기서 예외
_ok = ('daqr_gamma', 'dqr_decay_gamma', 'dar_gate')
bad = [k for k in r.missing_keys if not any(s in k for s in _ok)]
print(f"[conv] 원본 {SRC} 형식 {form} · 키 {len(sd)} · 빠진 키 {len(r.missing_keys)} {sorted(r.missing_keys)[:8]} · 남는 키 {len(r.unexpected_keys)} {list(r.unexpected_keys)[:8]}", flush=True)
assert not bad and not r.unexpected_keys, f"구조 불일치 (허용 밖 빠진 키 {bad[:5]} · 남는 키 {list(r.unexpected_keys)[:5]}) — 변환 중지"
out = m.state_dict()
torch.save({'model': out, 'ema': {'module': out, 'updates': 0}, 'last_epoch': -1}, DST)
print(f"[conv] 저장 {DST} · 키 {len(out)} · 파라미터 {sum(p.numel() for p in m.parameters()):,}", flush=True)
