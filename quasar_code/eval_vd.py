# eval_vd.py — VisDrone val 평가 (eval_test.py 틀 · EMA · strict · BS env · 1 GPU) — 평가기 = 설정의 VisdroneCocoEvaluator (병합 안 거침)
#   env BS · LN (런처 · RESUME 줄 앞까지 실행 → ARM/SEED 는 그 런처가 읽음) · CK ('none' = 초기 모델 · 파이프라인 검사용) · TAG · IMG · ANN · PATCH
#   VisDrone stats 순서 [AP, AP50, AP75, APs, APm, APl, AR@1, AR@10, AR@100, AR@500, ARs, ARm] (evaluator.stats = all_stats[:12])
import os, sys, copy, io, contextlib, torch
for k, v in (('SEED', '0'), ('LOCAL_RANK', '0')):
    os.environ.setdefault(k, v)
sys.path.insert(0, os.getcwd())
BS = int(os.environ['BS']); LN = os.environ['LN']; CK = os.environ['CK']; TAG = os.environ.get('TAG', 'x')
IMG = os.environ.get('IMG', './dataset/VisDrone/VisDrone2019-DET-val/images')
ANN = os.environ.get('ANN', './dataset/VisDrone/annotations/VisDrone2019-DET_val_coco.json')
_src = open(LN).read(); mk = "RESUME = os.environ.get('RESUME')"
assert _src.count(mk) == 1, f"{LN}: RESUME 줄 {_src.count(mk)}개"
_g = {'__name__': 'probe_pre', '__file__': LN}
exec(compile(_src.split(mk)[0], LN, 'exec'), _g)
if os.environ.get('PATCH'):
    _pm, _pf = os.environ['PATCH'].split(':'); getattr(__import__(_pm), _pf)()
from src.core import YAMLConfig
dev = torch.device('cuda'); cfg = YAMLConfig(_g['CFG'])
assert cfg.yaml_cfg['evaluator']['type'] == 'VisdroneCocoEvaluator', cfg.yaml_cfg['evaluator']
vd = cfg.yaml_cfg['val_dataloader']; vd['total_batch_size'] = BS
vd['dataset']['img_folder'] = IMG; vd['dataset']['ann_file'] = ANN
print(f"[eval_vd] {TAG} CFG {_g['CFG']} · CK {CK} · IMG {IMG} · ANN {ANN} · BS {BS}", flush=True)
m, post = cfg.model.to(dev).eval(), cfg.postprocessor
if CK != 'none':
    m.load_state_dict(torch.load(CK, map_location='cpu', weights_only=False)['ema']['module'], strict=True)
ds = cfg.val_dataloader.dataset; res = {}
with torch.no_grad():
    for x, tg in cfg.val_dataloader:
        sizes = torch.stack([t['orig_size'] for t in tg]).to(dev)
        for t, o in zip(tg, post(m(x.to(dev)), sizes)): res[int(t['image_id'])] = {k: v.cpu() for k, v in o.items()}
dets = cfg.evaluator.prepare(res, 'bbox'); gt = ds.coco; ref = cfg.evaluator.coco_eval['bbox']; EV = type(ref)
# VisdroneCOCOeval_faster(coco_gt, iou_type, print_function, separate_eval) — cocoDt 는 생성자 인자가 아니라 속성 (학습 평가기 update() 와 같은 순서)
E = EV(gt, iou_type='bbox', print_function=print, separate_eval=True)
E.cocoDt = gt.loadRes(dets) if dets else type(gt)()
E.params.imgIds = sorted(gt.getImgIds())
assert len(E.params.imgIds) == len(gt.getImgIds()) == len(res), (len(E.params.imgIds), len(gt.getImgIds()), len(res))
with contextlib.redirect_stdout(io.StringIO()): E.evaluate(); E.accumulate(); E.summarize()
b = E.stats          # all_stats[:12] = [AP, AP50, AP75, APs, APm, APl, AR@1, AR@10, AR@100, AR@500, ARs, ARm]
print(f"[eval_vd] {TAG} 이미지 {len(res)}  AP {b[0]:.4f} AP50 {b[1]:.4f} AP75 {b[2]:.4f} APs {b[3]:.4f} APm {b[4]:.4f} APl {b[5]:.4f} AR500 {b[9]:.4f}", flush=True)
