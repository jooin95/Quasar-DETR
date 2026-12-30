# eval_official.py — 공식 Dome-DETR 체크포인트 (HF RicePasteM/Dome-DETR · 가중치만) 를 우리 1장 평가로 val · test (eval_bs 틀 · 원본 설정 · DQR 끔 · 패치 없음)
import os, sys, copy, io, contextlib, torch
os.environ.setdefault('LOCAL_RANK', '0'); sys.path.insert(0, os.getcwd())
assert os.environ.get('DOME_DQR', 'off') != 'on', "공식 모델은 DQR 없음 — DOME_DQR=off"
BS = int(os.environ.get('BS', '1')); CK = os.environ['CK']
CFG = os.environ.get('CFG', 'configs/dome/Dome-S-AITOD.yml'); TAG = os.environ.get('TAG', 'official_s')
from src.core import YAMLConfig
dev = torch.device('cuda')
cfg = YAMLConfig(CFG); m = cfg.model.to(dev).eval()
sd = torch.load(CK, map_location='cpu', weights_only=False)
print('[official] 맨 위 키', list(sd.keys())[:6] if isinstance(sd, dict) else type(sd), flush=True)
if isinstance(sd, dict):
    for k in ('ema', 'model', 'state_dict'):
        if k in sd:
            sd = sd[k]['module'] if (k == 'ema' and isinstance(sd[k], dict) and 'module' in sd[k]) else sd[k]
            print('[official] 쓰는 키', k, flush=True); break
miss, unexp = m.load_state_dict(sd, strict=False)
print(f'[official] 텐서 {len(sd)} · 빠진 키 {len(miss)} {miss[:5]} · 남는 키 {len(unexp)} {unexp[:5]}', flush=True)
assert not unexp and all(any(s in k for s in ('daqr_gamma', 'dqr_decay_gamma', 'dar_gate')) for k in miss), '키 불일치 — 위 목록 확인'  # 0-init 또는 미사용 (DAR · DQR 꺼짐)
for split in os.environ.get('SPLITS', 'val,test').split(','):
    c = YAMLConfig(CFG); c.yaml_cfg['val_dataloader']['total_batch_size'] = BS
    if split == 'test':
        vd = c.yaml_cfg['val_dataloader']['dataset']
        vd['img_folder'] = os.environ.get('IMG', 'dataset/AI-TOD-v2/images/test')
        vd['ann_file'] = os.environ.get('ANN', './dataset/AI-TOD-v2/annotations/aitodv2_test.json')
    post, dl = c.postprocessor, c.val_dataloader; res = {}
    with torch.no_grad():
        for x, tg in dl:
            sizes = torch.stack([t['orig_size'] for t in tg]).to(dev)
            for t, o in zip(tg, post(m(x.to(dev)), sizes)): res[int(t['image_id'])] = {k: v.cpu() for k, v in o.items()}
    dets = c.evaluator.prepare(res, 'bbox'); gt = dl.dataset.coco; ref = c.evaluator.coco_eval['bbox']; EV = type(ref)
    E = EV(gt, gt.loadRes(dets), 'bbox'); E.params = copy.deepcopy(ref.params)
    with contextlib.redirect_stdout(io.StringIO()): E.evaluate(); E.accumulate(); E.summarize()
    b = E.stats
    print(f"[eval_official] {TAG} {split} 이미지 {len(res)}  AP {b[0]:.4f} AP50 {b[2]:.4f} AP75 {b[3]:.4f} vt {b[4]:.4f} tiny {b[5]:.4f} small {b[6]:.4f} med {b[7]:.4f}", flush=True)
