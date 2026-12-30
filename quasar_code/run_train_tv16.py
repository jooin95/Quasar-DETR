# run_train_tv16.py (1208 · gen_tv16.py 가 run_train_tv.py 에서 만듦) — trainval bf16 짝 (처음부터 bf16) · 설정 tv16 · 나머지는 run_train_tv.py 그대로
r"""
run_train_tv.py -- 최종 런 (AI-TOD-v2 trainval → test · 공식 규약) · 120/40 논문 일정 · from-scratch · ARM=ctrl|quasar · SEED=0|1
  ctrl   = 원본 Dome-S@800 B0 + DQR + A1                      (configs/dome/Dome-S-AITOD-tv_ctrl_s{SEED}.yml)
  quasar = + s4R-G (학습은 밀도 기계 켠 채 · 평가 때 제거)        (configs/dome/Dome-S-AITOD-tv_quasar_s{SEED}.yml)
           O2MG=1 이면 분리 쿼리 묶음 일대다 (학습 전용 · +0 파라미터) 도 — chain_final 이 2시드 칸 (o2mg_cell2) 으로만 켠다
  패치 a1 (+s4rg) 는 RESUME 줄 앞 → eval_bs · eval_test 가 PATCH 없이 같은 모델 (밀도 켬) · 제거 평가는 PATCH=combo_defe_patch:patch_all_defe (quasar) / defe_off:patch_defe_off (ctrl) + DOME_MWAS_OFF=1
  SMOKE=1 이면 configs/dome/smoke_tv_{ARM}.yml (배치 2 · 1 에폭 · 24장) — 설치 검증용
"""
import os, re, sys, runpy
sys.path.insert(0, '.')
if os.environ.get('DOME_DQR', 'off') != 'on':
    sys.exit("[FATAL] DOME_DQR=on is required")
K = os.environ.get('DOME_DQR_K', '1046')
ARM = os.environ.get('ARM', ''); assert ARM in ('ctrl', 'quasar'), "[FATAL] ARM=ctrl|quasar"
SEED = os.environ.get('SEED', '0'); assert SEED in ('0', '1')
SMOKE = os.environ.get('SMOKE', '0') == '1'
CFG = f'configs/dome/smoke_tv_{ARM}.yml' if SMOKE else f'configs/dome/Dome-S-AITOD-tv16_{ARM}_s{SEED}.yml'
assert os.path.exists(CFG), f"[FATAL] {CFG} missing"
_c = open(CFG).read()
for _need in ('find_unused_parameters', 'dqr_decay_gamma', "name: 'B0'", f'tv16_{ARM}_s{SEED}' if not SMOKE else 'smoke_tv',
              '    stop_epoch: 120', '        epoch: 120', 'min_num_select: 300', 'max_num_select: 1500'):
    assert _need in _c, f"[FATAL] {CFG} is missing '{_need}'"
for _need in (() if SMOKE else ('AI-TOD-v2/images/trainval', 'aitodv2_trainval_merged.json')):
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
    patch_prec(int(_PSE), tag='tv16_' + ARM + '_s' + SEED)
assert SMOKE or (_PSE or '').strip() == '0', "[FATAL] tv16 = 처음부터 bf16 (PREC_SWITCH_EP=0)"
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
print(f"[mode] TV16-{ARM.upper()} = Dome-S@800 B0 + DQR + A1{' + s4R-G' if ARM == 'quasar' else ''}{' + O2MG' if O2MG else ''}  trainval→test  120/40  rewind ON  seed={SEED}  DQR_K={K}  cfg={CFG}  resume={RESUME}{'  SMOKE' if SMOKE else ''}", flush=True)
if RESUME:
    sys.argv = ['train.py', '-c', CFG, '-r', RESUME, '--use-amp', f'--seed={SEED}'] + _x.split()
else:
    sys.argv = ['train.py', '-c', CFG, '--use-amp', f'--seed={SEED}'] + _x.split()
runpy.run_path('train.py', run_name='__main__')
