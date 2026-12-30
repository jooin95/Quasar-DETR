# eval_test.py — eval_bs.py 와 같은 1장 평가 (EMA · strict · BS env) 에서 데이터만 IMG/ANN 으로 바꿈
#   기본 = AI-TOD-v2 test 전체 14,018장 (dataset/AI-TOD-v2/images/test · aitodv2_test.json)
import os, sys, copy, io, contextlib, torch
for k, v in (('SEED', '0'), ('LOCAL_RANK', '0')):
    os.environ.setdefault(k, v)
sys.path.insert(0, os.getcwd())
BS = int(os.environ['BS']); LN = os.environ['LN']; CK = os.environ['CK']; TAG = os.environ.get('TAG', 'x')
IMG = os.environ.get('IMG', 'dataset/AI-TOD-v2/images/test')
ANN = os.environ.get('ANN', './dataset/AI-TOD-v2/annotations/aitodv2_test.json')
_src = open(LN).read(); mk = "RESUME = os.environ.get('RESUME')"
assert _src.count(mk) == 1, f"{LN}: RESUME 줄 {_src.count(mk)}개"
_g = {'__name__': 'probe_pre', '__file__': LN}
exec(compile(_src.split(mk)[0], LN, 'exec'), _g)
if os.environ.get('PATCH'):
    _pm, _pf = os.environ['PATCH'].split(':'); getattr(__import__(_pm), _pf)()
from src.core import YAMLConfig
dev = torch.device('cuda'); cfg = YAMLConfig(_g['CFG'])
vd = cfg.yaml_cfg['val_dataloader']; vd['total_batch_size'] = BS
vd['dataset']['img_folder'] = IMG; vd['dataset']['ann_file'] = ANN
print(f"[eval_test] {TAG} CFG {_g['CFG']} · CK {CK} · IMG {IMG} · ANN {ANN} · BS {BS}", flush=True)
m, post = cfg.model.to(dev).eval(), cfg.postprocessor
m.load_state_dict(torch.load(CK, map_location='cpu', weights_only=False)['ema']['module'], strict=True)
ds = cfg.val_dataloader.dataset; res = {}
with torch.no_grad():
    for x, tg in cfg.val_dataloader:
        sizes = torch.stack([t['orig_size'] for t in tg]).to(dev)
        for t, o in zip(tg, post(m(x.to(dev)), sizes)): res[int(t['image_id'])] = {k: v.cpu() for k, v in o.items()}
dets = cfg.evaluator.prepare(res, 'bbox'); gt = ds.coco; ref = cfg.evaluator.coco_eval['bbox']; EV = type(ref)
E = EV(gt, gt.loadRes(dets), 'bbox'); E.params = copy.deepcopy(ref.params)
assert len(E.params.imgIds) == len(gt.getImgIds()) == len(res), (len(E.params.imgIds), len(gt.getImgIds()), len(res))
with contextlib.redirect_stdout(io.StringIO()): E.evaluate(); E.accumulate(); E.summarize()
b = E.stats
print(f"[eval_test] {TAG} 이미지 {len(res)}  AP {b[0]:.4f} AP50 {b[2]:.4f} AP75 {b[3]:.4f} vt {b[4]:.4f} tiny {b[5]:.4f} small {b[6]:.4f} med {b[7]:.4f}", flush=True)
