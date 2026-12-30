# combo_defe_patch.py — ① 조합 + 밀도 기계 추론 제거.  eval_bs 의 PATCH 는 함수 하나만 받으므로 둘을 묶는다
#   combo_evalpatch.patch_all (A1 + s4R-G) → defe_off.patch_defe_off (DeFE 출력 상수, 1006 과 같은 도구).  MWAS 는 env DOME_MWAS_OFF=1
def patch_all_defe():
    from combo_evalpatch import patch_all
    from defe_off import patch_defe_off
    patch_all()
    patch_defe_off()
    print("[combo_defe_patch] combo 패치 + DeFE 상수 패치 호출", flush=True)
