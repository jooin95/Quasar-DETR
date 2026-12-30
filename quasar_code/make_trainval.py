# make_trainval.py — AI-TOD-v2 trainval 학습용 링크 폴더 + 주석 (공식 규약: trainval 학습 → test 평가)
#   dataset/AI-TOD-v2/images/trainval/  = train · val 이미지 심볼릭 링크 (14,018 = 11,214 + 2,804 기대)
#   dataset/AI-TOD-v2/annotations/aitodv2_trainval_merged.json = train + val 주석 병합 (id 충돌 시 val 쪽 image_id · annotation id 를 밀어 씀 · categories 동일해야)
#   공식 aitodv2_trainval.json 이 있으면 개수만 대조해 찍는다 (쓰는 건 우리 병합본 — 파일 존재를 전부 확인한 쪽)
import json, os, sys
TR_IMG, VA_IMG = './dataset/AI-TOD-v2/images/train', './dataset/AI-TOD-v2/images/val'
TR, VA = './dataset/AI-TOD-v2/annotations/aitodv2_train.json', './dataset/AI-TOD-v2/annotations/aitodv2_val.json'
OFF = './dataset/AI-TOD-v2/annotations/aitodv2_trainval.json'
OUT_IMG, OUT_ANN = 'dataset/AI-TOD-v2/images/trainval', 'dataset/AI-TOD-v2/annotations/aitodv2_trainval_merged.json'
tr, va = json.load(open(TR)), json.load(open(VA))
assert [(c['id'], c['name']) for c in tr['categories']] == [(c['id'], c['name']) for c in va['categories']], 'categories 다름'
tri, vai = {im['id'] for im in tr['images']}, {im['id'] for im in va['images']}
tra, vaa = {a['id'] for a in tr['annotations']}, {a['id'] for a in va['annotations']}
names_tr, names_va = {im['file_name'] for im in tr['images']}, {im['file_name'] for im in va['images']}
assert len(names_tr) == len(tr['images']) and len(names_va) == len(va['images']), '파일 이름 중복 (분할 안)'
assert not (names_tr & names_va), f"train · val 파일 이름 겹침 {len(names_tr & names_va)}개 — 링크 폴더 못 만듦"
img_off = (max(tri) + 1) if (tri & vai) else 0
ann_off = (max(tra) + 1) if (tra & vaa) else 0
va_images = [dict(im, id=im['id'] + img_off) for im in va['images']]
va_anns = [dict(a, id=a['id'] + ann_off, image_id=a['image_id'] + img_off) for a in va['annotations']]
merged = dict(tr)
merged['images'] = tr['images'] + va_images
merged['annotations'] = tr['annotations'] + va_anns
assert len({im['id'] for im in merged['images']}) == len(merged['images']), 'image id 중복 (밀어 쓴 뒤에도)'
assert len({a['id'] for a in merged['annotations']}) == len(merged['annotations']), 'annotation id 중복'
os.makedirs(OUT_IMG, exist_ok=True)
made = kept = 0
for folder, ims in ((TR_IMG, tr['images']), (VA_IMG, va_images)):
    for im in ims:
        src, dst = os.path.join(folder, im['file_name']), os.path.join(OUT_IMG, im['file_name'])
        assert os.path.exists(src), f"이미지 없음 {src}"
        if os.path.lexists(dst):
            kept += 1
        else:
            os.symlink(os.path.abspath(src), dst); made += 1
json.dump(merged, open(OUT_ANN, 'w'))
n_link = sum(1 for _ in os.scandir(OUT_IMG))
print(f"[trainval] train {len(tr['images'])}장/{len(tr['annotations'])}박스 + val {len(va['images'])}장/{len(va['annotations'])}박스 → {len(merged['images'])}장/{len(merged['annotations'])}박스 · "
      f"id 밀기 image +{img_off} ann +{ann_off} · 링크 새로 {made} 기존 {kept} · 폴더 안 {n_link} · 주석 {OUT_ANN}", flush=True)
assert n_link == len(merged['images']), f"링크 수 {n_link} ≠ 이미지 수 {len(merged['images'])} (폴더에 딴 파일?)"
if os.path.exists(OFF):
    o = json.load(open(OFF))
    print(f"[trainval] 공식 trainval 주석 {OFF}: {len(o['images'])}장/{len(o['annotations'])}박스 (대조용 · 우리 병합본과 {'같음' if (len(o['images']), len(o['annotations'])) == (len(merged['images']), len(merged['annotations'])) else '다름 ⚠️'})", flush=True)
else:
    print(f"[trainval] 공식 trainval 주석 없음 ({OFF}) — 병합본만 씀", flush=True)
print("[trainval] ✓", flush=True)
