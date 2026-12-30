"""构建真实谱损伤网格 + 能量口径一致性检验 + 插值精度验证."""
import json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cspattr.damage_real import RealDamageModel, K_TH_CAL
from cspattr.sun import solar_position, hottel_dni

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cfg = lambda n: json.load(open(f"{ROOT}/config/{n}.json", encoding="utf-8"))

site = cfg("site_dunhuang")
recv_cfg = cfg("receiver_default")
fac = cfg("factors_default")

# 1) 场址 Hottel 年积分 -> 缩放系数
times = np.datetime64("2023-01-01T00:30") + np.arange(8760) * np.timedelta64(1, "h")
zen, az, el = solar_position(times, site["lat"], site["lon"])
dni_h = hottel_dni(zen, site.get("elev_m", 1000))
hottel_int = float(np.nansum(dni_h))

probe = RealDamageModel(recv_cfg, fac, f"{ROOT}/data", 1.0, k_th=K_TH_CAL)
raw_int = probe.annual_dni_integral()
scale = hottel_int / raw_int
print(f"Hottel 年积分 {hottel_int:.0f} Wh/m2, SURFRAD 36日外推 {raw_int:.0f}, "
      f"缩放系数 {scale:.3f}")

m = RealDamageModel(recv_cfg, fac, f"{ROOT}/data", scale, k_th=K_TH_CAL)

# 2) 能量口径一致性: opt_single (E_dump=0) 与 WST全开最优 (E_dump 大)
print("\n截断时长一致性 (真实谱 vs Hottel 能量侧 E_dump):")
checks = [("opt_single (Hottel截断0h)", 357097.7, 0.5565),
          ("WST全开 seed3 (E_dump 35.8)", 517749.2, 0.4758),
          ("WST全开 seed1 (E_dump 24.6)", 488628.1, 0.4879),
          ("baseline seed0 (E_dump 0)", 297035.4, 0.6412)]
for name, A, e in checks:
    h = m.cap_hours_year(A, e)
    D = m.damage_year(A, e)
    print(f"  {name}: 真实谱截断 {h:6.0f} h/年, D_year={D:.3e}, L={1/D:.1f} yr")

# 3) 网格构建
A_vals = np.linspace(250e3, 600e3, 8)
E_vals = np.linspace(0.44, 0.68, 8)
t0 = time.time()
m.build_grid(A_vals, E_vals)
m.save_grid(f"{ROOT}/results/damage_grid.json")
print(f"\n网格 8x8 构建完成 ({time.time()-t0:.0f}s), 存 results/damage_grid.json")

# 4) 插值精度: 随机内部点 exact vs interp
rng = np.random.default_rng(7)
errs = []
for _ in range(6):
    A = rng.uniform(280e3, 570e3); e = rng.uniform(0.46, 0.66)
    ex = m.damage_year(A, e); ip = m.damage_interp(A, e)
    errs.append(abs(ex - ip) / max(ex, 1e-30))
    print(f"  A={A/1e3:.0f}k eta={e:.3f}: exact={ex:.3e} interp={ip:.3e} "
          f"rel_err={errs[-1]:.2%}")
print(f"最大相对误差 {max(errs):.2%}")
