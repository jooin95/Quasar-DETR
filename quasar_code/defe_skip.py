# defe_skip.py — 밀도 기계 (DeFE · 적응 임계 · MWAS) 블록을 추론 그래프에서 아예 뺀다 (지연 측정용 '제거').
#   defe_off.py (DeFE 는 계산하고 출력만 상수 0.5 / 0 — AP '제거' 측정 경로) 와 출력이 같다:
#   DQR 경로에서 상수 밀도는 선별 로짓에 γ·0.5 를 모든 후보에 똑같이 더할 뿐이라 순위 · 선별 · 디코더 입력이 같고,
#   MWAS 는 DOME_MWAS_OFF=1 이면 어차피 delta=0.  (timing_check.py 가 두 경로 출력을 비트 대조한다)
#   방법: HybridEncoder.forward 동안 use_defe=False → `if self.use_defe:` 블록 전체 생략 → out['defe'] 자리는 None 으로 채움
#        (디코더는 encoder_out['defe'] 에 min/max_num_select 를 쓰고 defe_window_mask · density_map_pooled 를 읽는다 → DQR 은 둘 다 안 씀)
SKIP = {'on': False}


def patch_defe_skip(on=True):
    from src.zoo.dome.hybrid_encoder import HybridEncoder
    SKIP['on'] = bool(on)
    if getattr(HybridEncoder, '_defe_skip_patched', False):
        return
    _of = HybridEncoder.forward

    def forward(self, feats, img_inputs, targets=None):
        if not SKIP['on']:
            return _of(self, feats, img_inputs, targets)
        _u = self.use_defe
        self.use_defe = False
        try:
            out = _of(self, feats, img_inputs, targets)
        finally:
            self.use_defe = _u
        d = out.setdefault('defe', {})
        d.setdefault('defe_window_mask', None)
        d.setdefault('density_map_pooled', None)
        if not getattr(self, '_defe_skip_said', False):
            self._defe_skip_said = True
            print("[patch][DEFE_SKIP] DeFE·MWAS 블록 생략 (use_defe=False 로 forward · defe 자리 None)", flush=True)
        return out

    HybridEncoder.forward = forward
    HybridEncoder._defe_skip_patched = True
