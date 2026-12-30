# combo 판정용: eval_bs 는 런처를 RESUME 줄 앞까지만 실행하므로, combo 런처의 patch_a1·patch_s4rg (RESUME 뒤) 를 여기서 함께 건다
def patch_all():
    from src.zoo.dome.mwas_a1 import patch_a1
    from s4rg_patch import patch_s4rg
    patch_a1(); patch_s4rg()
    print("[combo_evalpatch] patch_a1 + patch_s4rg", flush=True)
