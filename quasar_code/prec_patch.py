# prec_patch.py (1027 · (가) 절차) — 학습 autocast 정밀도: 에폭 SWITCH 부터 bf16 (그 전 fp16 = 원래 --use-amp) + 디코더 1층 상자 로짓 감시
#   바꾸는 곳은 det_engine 안의 torch.autocast 하나 (det_engine 이름공간의 torch 를 대리 객체로 바꿈) · train_one_epoch (det_engine · det_solver 의 이름) 를 감싸 에폭을 앎
#   그대로 두는 것: criterion 안 명시 fp16 autocast (DeFE 두 손실 · 원래도 fp16) · 평가 (autocast 없음 = fp32) · GradScaler
#     (bf16 에서도 inf/NaN 기울기가 나면 그 걸음을 건너뜀 = NaN 거름 · bf16 은 지수 범위가 fp32 와 같아 배율이 작아도 기울기가 0 으로 안 사라짐)
#   감시: decoder.dec_bbox_head.0.layers.2 출력 최대 |값| (학습 forward 만 · rank 0) → 200반복마다 '[mon]' 줄 · 에폭 끝 '[mon] … 끝' · logs/mon_<TAG>.jsonl
import os, json, time, types, statistics
import torch

S = {'switch': None, 'tag': 'run', 'epoch': -1, 'mx': None, 'n': 0, 'wins': [], 'dtype': None, 'hooked': False, 'patched': False}
WIN = 200
NAME = 'decoder.dec_bbox_head.0.layers.2'


def _rank0():
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            return dist.get_rank() == 0
    except Exception:
        pass
    return os.environ.get('RANK', os.environ.get('LOCAL_RANK', '0')) == '0'


def bf16_now():
    return S['switch'] is not None and S['epoch'] >= S['switch']


class _TorchProxy(types.ModuleType):
    """det_engine 전용 torch: autocast 만 바꾸고 나머지는 진짜 torch 로 넘김"""
    def __getattr__(self, k):
        return getattr(torch, k)


def _autocast(*a, **k):
    dev = k.get('device_type', a[0] if a else None)
    if 'dtype' not in k and k.get('enabled', True) and str(dev) == 'cuda' and bf16_now():
        k['dtype'] = torch.bfloat16
    return torch.autocast(*a, **k)


def _mon(mod, inp, out):
    if not mod.training or not torch.is_tensor(out):
        return
    v = out.detach().abs().amax().float()
    S['mx'] = v if S['mx'] is None else torch.maximum(S['mx'], v)
    S['dtype'] = str(out.dtype).replace('torch.', '')
    S['n'] += 1
    if S['n'] % WIN == 0:
        w = float(S['mx']); S['wins'].append(w); S['mx'] = None
        if _rank0():
            print(f"[mon] 에폭 {S['epoch']} 반복 {S['n']} · L0 최대 (최근 {WIN}반복) {w:.4g} · 출력 dtype {S['dtype']}", flush=True)


def _hook(model):
    if S['hooked'] or model is None:
        return
    m = model.module if hasattr(model, 'module') else model
    for n, mod in m.named_modules():
        if n == NAME:
            mod.register_forward_hook(_mon)
            S['hooked'] = True
            break
    if not S['hooked'] and _rank0():
        print(f"[mon] {NAME} 못 찾음 — 감시 없음", flush=True)


def _summary():
    ws = list(S['wins']) + ([float(S['mx'])] if S['mx'] is not None else [])
    if not _rank0():
        return
    if not ws:
        print(f"[mon] 에폭 {S['epoch']} 끝 · 감시 값 없음", flush=True)
        return
    rec = {'epoch': S['epoch'], 'l0_max': max(ws), 'l0_win_median': statistics.median(ws), 'iters': S['n'], 'dtype': S['dtype'],
           'bf16': bf16_now(), 'switch': S['switch'], 'time': time.strftime('%Y-%m-%d %H:%M:%S')}
    print(f"[mon] 에폭 {S['epoch']} 끝 · L0 최대 {rec['l0_max']:.4g} · 200반복 창 최대의 중앙값 {rec['l0_win_median']:.4g} · 반복 {S['n']} · 출력 dtype {S['dtype']}", flush=True)
    try:
        os.makedirs('logs', exist_ok=True)
        with open(f"logs/mon_{S['tag']}.jsonl", 'a') as f:
            f.write(json.dumps(rec) + '\n')
    except Exception as ex:
        print(f"[mon] jsonl 못 씀 ({ex})", flush=True)


def _wrap(orig):
    def train_one_epoch(*a, **k):
        ep = k.get('epoch', a[5] if len(a) > 5 else None)
        S['epoch'] = int(ep) if ep is not None else -1
        _hook(k.get('model', a[0] if a else None))
        S.update(mx=None, n=0, wins=[], dtype=None)
        if _rank0():
            print(f"[prec] 에폭 {S['epoch']} 학습 autocast {'bf16' if bf16_now() else 'fp16'} (전환 에폭 {S['switch']})", flush=True)
        try:
            return orig(*a, **k)
        finally:
            _summary()
    train_one_epoch._prec_wrapped = True
    return train_one_epoch


def patch_prec(switch, tag='run'):
    S['switch'] = int(switch)
    S['tag'] = tag
    if S['patched']:
        return
    import src.solver.det_engine as de
    import src.solver.det_solver as ds
    px = _TorchProxy('torch_prec_proxy')
    px.autocast = _autocast
    de.torch = px
    w = _wrap(de.train_one_epoch)
    de.train_one_epoch = w
    if hasattr(ds, 'train_one_epoch'):
        ds.train_one_epoch = w
    S['patched'] = True
    if _rank0():
        print(f"[prec] 패치 · 에폭 {S['switch']} 부터 학습 autocast bf16 (그 전 fp16) · 감시 {NAME} · 기록 logs/mon_{tag}.jsonl", flush=True)
