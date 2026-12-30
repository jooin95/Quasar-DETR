# timing.py — 추론 지연 · 처리량 · 최대 메모리 (설정 하나 = 프로세스 하나 · DOME_DQR 은 import 때 읽히므로)
#   env  CFG · CK · TAG · DOME_DQR on|off · DOME_DQR_K · PATCH "mod:fn,mod:fn" (비우면 없음) · DOME_MWAS_OFF 0|1
#        DEFE  on    = 밀도 기계 그대로
#              const = defe_off.patch_defe_off (DeFE 계산은 하되 출력 상수 — AP '제거' 측정 경로) · DOME_MWAS_OFF=1 필수
#              skip  = defe_skip (DeFE·MWAS 블록을 그래프에서 뺌 — 지연 '제거' 측정 경로 · 출력은 const 와 동일, timing_check.py)
#        BSL "1,4,8" · N_WARM 50 · N_TIME 200 (배치 단위) · STRICT 1|0 (0 = 공식 ckpt: DQR γ · DAR 게이트 키 빠짐 허용) · AMP 0|1 (0 = fp32)
#   잼   model(x) + postprocessor · 앞뒤 torch.cuda.synchronize · perf_counter · 배치당 ms 의 중앙값 · p90 · 워밍업 뒤 최대 할당 메모리
#   출력 [timing] TAG BS b  ms/img  img/s  ms/batch 중앙값 p90  mem MiB  쿼리 평균  배치 N (이미지 n)   — val 앞에서부터 같은 이미지 · GPU 1장
import os, sys, time, statistics
for k, v in (('SEED', '0'), ('LOCAL_RANK', '0')):
    os.environ.setdefault(k, v)
sys.path.insert(0, os.getcwd())
import torch
CFG, CK, TAG = os.environ['CFG'], os.environ['CK'], os.environ.get('TAG', 'x')
BSL = [int(b) for b in os.environ.get('BSL', '1,4,8').split(',') if b.strip()]
N_WARM, N_TIME = int(os.environ.get('N_WARM', '50')), int(os.environ.get('N_TIME', '200'))
STRICT, AMP, DEFE = os.environ.get('STRICT', '1') == '1', os.environ.get('AMP', '0') == '1', os.environ.get('DEFE', 'on')
assert DEFE in ('on', 'const', 'skip'), DEFE
for p in [x for x in os.environ.get('PATCH', '').split(',') if x.strip()]:
    _m, _f = p.split(':')
    getattr(__import__(_m, fromlist=[_f]), _f)()
if DEFE == 'const':
    assert os.environ.get('DOME_MWAS_OFF') == '1', 'DEFE=const 는 DOME_MWAS_OFF=1 과 함께'
    from defe_off import patch_defe_off
    patch_defe_off()
elif DEFE == 'skip':
    from defe_skip import patch_defe_skip
    patch_defe_skip(True)
from src.core import YAMLConfig
dev = torch.device('cuda')
cfg = YAMLConfig(CFG)
m = cfg.model.to(dev).eval()
sd = torch.load(CK, map_location='cpu', weights_only=False)
sd = sd['ema']['module'] if isinstance(sd, dict) and 'ema' in sd else (sd['model'] if isinstance(sd, dict) and 'model' in sd else sd)
if all(k.startswith('module.') for k in sd):
    sd = {k[7:]: v for k, v in sd.items()}
r = m.load_state_dict(sd, strict=STRICT)
if not STRICT:
    _ok = ('daqr_gamma', 'dqr_decay_gamma', 'dar_gate')
    bad = [k for k in r.missing_keys if not any(s in k for s in _ok)]
    assert not bad and not r.unexpected_keys, f"비엄격 로드 실패 — 빠진 키 {bad[:5]} · 남는 키 {list(r.unexpected_keys)[:5]}"
    print(f"[timing] {TAG} 비엄격 로드: 빠진 키 {len(r.missing_keys)} (DQR γ · DAR 게이트 뿐 → 0 초기 = 항등 · 미호출) · 남는 키 0", flush=True)
post = cfg.postprocessor
cfg.yaml_cfg['val_dataloader']['total_batch_size'] = BSL[0]
dl0 = cfg.val_dataloader
assert not getattr(dl0, 'shuffle', False), 'val 은 shuffle=False 여야 (행마다 같은 이미지)'
ds, cf, nw = dl0.dataset, dl0.collate_fn, dl0.num_workers


def loader(bs):
    if bs == BSL[0]:
        return dl0
    return torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=False, num_workers=nw, collate_fn=cf, drop_last=False)


print(f"[timing] {TAG} CFG {CFG} · CK {CK} · DQR {os.environ.get('DOME_DQR', 'off')} K {os.environ.get('DOME_DQR_K', '-')} · DEFE {DEFE} · MWAS_OFF {os.environ.get('DOME_MWAS_OFF', '0')} · PATCH [{os.environ.get('PATCH', '')}] · AMP {int(AMP)} · torch {torch.__version__} · cudnn.benchmark {torch.backends.cudnn.benchmark} · tf32 matmul {torch.backends.cuda.matmul.allow_tf32} cudnn {torch.backends.cudnn.allow_tf32} · GPU {torch.cuda.get_device_name(0)}", flush=True)
for BS in BSL:
    dl = loader(BS)
    times, n, qn, it = [], 0, [], iter(dl)
    torch.cuda.synchronize()
    with torch.no_grad(), torch.autocast(device_type='cuda', enabled=AMP):
        for i in range(N_WARM + N_TIME * 8 // BS):   # BS 마다 같은 1,600장 (BS 8 × 200 배치 기준)
            try:
                x, tg = next(it)
            except StopIteration:
                break
            x = x.to(dev, non_blocking=True)
            sizes = torch.stack([t['orig_size'] for t in tg]).to(dev)
            if i == N_WARM:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = m(x)
            res = post(out, sizes)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            if i >= N_WARM:
                times.append(dt * 1000.0)
                n += int(x.shape[0])
                bq = out.get('batch_queries_num') if isinstance(out, dict) else None
                if bq:
                    qn.extend(int(q) for q in bq)
    assert times, f"BS {BS}: 측정 배치 0 (val 이 {N_WARM} 배치보다 짧음?)"
    med = statistics.median(times)
    p90 = sorted(times)[int(0.9 * (len(times) - 1))]
    mem = torch.cuda.max_memory_allocated() / 2 ** 20
    q = (sum(qn) / len(qn)) if qn else float('nan')
    print(f"[timing] {TAG} BS {BS}  ms/img {med / BS:.2f}  img/s {1000.0 * BS / med:.1f}  ms/batch 중앙값 {med:.2f} p90 {p90:.2f}  mem {mem:,.0f} MiB  쿼리 평균 {q:.1f}  배치 {len(times)} (이미지 {n})", flush=True)
print(f"[timing] {TAG} end", flush=True)
