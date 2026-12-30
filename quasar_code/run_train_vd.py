r"""
run_train_vd.py -- 최종 런 (VisDrone2019-DET train → val) · 120/40 논문 일정 · from-scratch · ARM=ctrl|quasar · SEED=0|1
  ctrl   = 원본 Dome-S@800 B0 + DQR + A1                      (configs/dome/Dome-S-VisDrone-ctrl_s{SEED}.yml)
  quasar = + s4R-G (학습은 밀도 기계 켠 채 · 평가 때 제거)        (configs/dome/Dome-S-VisDrone-quasar_s{SEED}.yml)
           O2MG=1 이면 분리 쿼리 묶음 일대다 (학습 전용 · +0 파라미터) 도 — chain_final 이 2시드 칸 (o2mg_cell2) 으로만 켠다
  패치 a1 (+s4rg) 는 RESUME 줄 앞 → eval_vd 가 PATCH 없이 같은 모델 (밀도 켬) · 제거 평가는 PATCH=combo_defe_patch:patch_all_defe (quasar) / defe_off:patch_defe_off (ctrl) + DOME_MWAS_OFF=1
  SMOKE=1 이면 configs/dome/smoke_vd_{ARM}.yml (배치 2 · 1 에폭 · 24장 · Mosaic·MixUp 포함) — 설치 검증용
"""
import os, re, sys, runpy
sys.path.insert(0, '.')
if os.environ.get('DOME_DQR', 'off') != 'on':
    sys.exit("[FATAL] DOME_DQR=on is required")
K = os.environ.get('DOME_DQR_K', '1046')
ARM = os.environ.get('ARM', ''); assert ARM in ('ctrl', 'quasar'), "[FATAL] ARM=ctrl|quasar"
SEED = os.environ.get('SEED', '0'); assert SEED in ('0', '1')
SMOKE = os.environ.get('SMOKE', '0') == '1'
CFG = f'configs/dome/smoke_vd_{ARM}.yml' if SMOKE else f'configs/dome/Dome-S-VisDrone-{ARM}_s{SEED}.yml'
assert os.path.exists(CFG), f"[FATAL] {CFG} missing"
_c = open(CFG).read()
for _need in ('find_unused_parameters', 'dqr_decay_gamma', "name: 'B0'", f'visdrone_{ARM}_s{SEED}' if not SMOKE else 'smoke_vd',
              '    stop_epoch: 120', '        epoch: 120', 'min_num_select: 250', 'max_num_select: 500', 'VisdroneCocoEvaluator'):
    assert _need in _c, f"[FATAL] {CFG} is missing '{_need}'"
for _need in (() if SMOKE else ('VisDrone2019-DET-train', 'VisDrone2019-DET_train_coco', 'VisDrone2019-DET-val', 'VisDrone2019-DET_val_coco')):
    assert _need in _c, f"[FATAL] {CFG} is missing '{_need}'"
assert SMOKE or 'total_batch_size: 12' in _c, f"[FATAL] {CFG}: total_batch_size 12 아님"
assert 'use_safe' not in _c, "[FATAL] SAFE 없음"
from src.zoo.dome.mwas_a1 import patch_a1
patch_a1()
if ARM == 'quasar':
    from s4rg_patch import patch_s4rg
    patch_s4rg()
print("[A1] mask rewrite active", flush=True)
RESUME = os.environ.get('RESUME')
# [prec 1027] 학습 autocast: PREC_SWITCH_EP 에폭부터 bf16 (0 = 처음부터) — 평가 스크립트는 위 줄 앞까지만 실행하므로 영향 없음
_PSE = os.environ.get('PREC_SWITCH_EP')
assert SMOKE or (_PSE is not None and _PSE.strip().isdigit()), f"[FATAL] PREC_SWITCH_EP='{_PSE}' — 1027 정밀도 절차 (chain_final 이 줌)"
if _PSE is not None and _PSE.strip().isdigit():
    from prec_patch import patch_prec
    patch_prec(int(_PSE), tag='vd_' + ARM + '_s' + SEED)
assert os.environ.get('DOME_NO_REWIND') is None, "[FATAL] 되감기 켬 (기존 런과 같게)"
assert os.environ.get('DOME_P2P_START') is None, "[FATAL] 풀 런"
assert os.environ.get('DOME_MWAS_OFF', '0') != '1', "[FATAL] 학습은 밀도 기계 켠 채"
_x = os.environ.get('EXTRA_ARGS', ''); assert '-t ' not in _x + ' ', "[FATAL] 풀 런 — -t 없음"
O2MG = os.environ.get('O2MG', '0') == '1'
assert not (O2MG and ARM == 'ctrl'), "[FATAL] O2MG 는 quasar 에만"
if O2MG:
    from o2mg_patch import patch_o2mg
    patch_o2mg()
_out = re.search(r'^output_dir:\s*(\S+)', _c, re.M).group(1)
if not RESUME:
    assert not os.path.exists(os.path.join(_out, 'log.txt')), f"[FATAL] {_out}/log.txt 가 이미 있다 (C200) — 이어 가려면 RESUME"
print(f"[mode] VD-{ARM.upper()} = Dome-S@800 B0 + DQR + A1{' + s4R-G' if ARM == 'quasar' else ''}{' + O2MG' if O2MG else ''}  VisDrone train→val  120/40  K=min(1046,500)=500  rewind ON  seed={SEED}  DQR_K={K}  cfg={CFG}  resume={RESUME}{'  SMOKE' if SMOKE else ''}", flush=True)
if RESUME:
    sys.argv = ['train.py', '-c', CFG, '-r', RESUME, '--use-amp', f'--seed={SEED}'] + _x.split()
else:
    sys.argv = ['train.py', '-c', CFG, '--use-amp', f'--seed={SEED}'] + _x.split()
runpy.run_path('train.py', run_name='__main__')
