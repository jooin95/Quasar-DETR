# gen_macs.py (1031 · ① 일반성) — 연산 (GMACs · 800² · 이미지 1장 · torch FlopCounterMode ÷ 2) — 켬 = A1 (창 전부 · 정적 · 87.09 와 같은 실현) / 제거 = DeFE 블록 생략 + MWAS 우회
#   env  TAG · MODE (on|rm) · CFG · GEN_DIR   (가중치 무관 — 무작위 초기화로 셈)
import os, sys, json
MODE = os.environ['MODE']
os.environ['DOME_DQR'] = 'on'
os.environ['DOME_DQR_K'] = os.environ.get('DOME_DQR_K', '1046')
if MODE == 'rm':
    os.environ['DOME_MWAS_OFF'] = '1'
else:
    os.environ.pop('DOME_MWAS_OFF', None)
for k, v in (('SEED', '0'), ('LOCAL_RANK', '0')):
    os.environ.setdefault(k, v)
sys.path.insert(0, os.getcwd())
import torch
from torch.utils.flop_counter import FlopCounterMode
TAG, CFG = os.environ['TAG'], os.environ['CFG']
OUT = os.environ.get('GEN_DIR', 'output/gen'); os.makedirs(OUT, exist_ok=True)
if MODE == 'rm':
    from defe_skip import patch_defe_skip
    patch_defe_skip(True)
else:
    from src.zoo.dome.mwas_a1 import patch_a1
    patch_a1()
from src.core import YAMLConfig
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
cfg = YAMLConfig(CFG)
m = cfg.model.to(dev).eval()
npar = sum(p.numel() for p in m.parameters())
torch.manual_seed(0)
x = torch.rand(1, 3, 800, 800, device=dev)
with torch.no_grad():
    m(x)                                     # 한 번 데우기 (지연 초기화 등)
    with FlopCounterMode(display=False) as fc:
        m(x)
g = fc.get_total_flops() / 2 / 1e9
json.dump({'tag': TAG, 'mode': MODE, 'cfg': CFG, 'gmacs': g, 'params': npar}, open(f'{OUT}/macs_{TAG}.json', 'w'), indent=1)
print(f"[gen_macs] {TAG} {g:.2f} GMACs · 파라미터 {npar:,} (800² · 1장 · FlopCounterMode ÷ 2)", flush=True)
