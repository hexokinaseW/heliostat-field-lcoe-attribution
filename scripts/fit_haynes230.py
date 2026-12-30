"""一次性标定脚本: Haynes 230 疲劳/蠕变系数最小二乘拟合.

数据源 (Haynes International 官方 brochure, H-3000 系列; hightempmetals 转载同表):
- LCF (R=-1, 0.33 Hz, 总应变幅 Δε_t% -> 失效循环数 Nf), 649°C 组;
- 持久强度 (应力 -> 断裂时间 t_R, 板材), 649/704/760°C 三温度 × 10/100/1000/10^4 h.

模型 (与 cspattr.fatigue.DamageModel 一致):
  疲劳: log10 N = A - B*log10(Δε%)
  蠕变: log10 t_R[h] = a0 - a1*log10(σ_MPa) + a2*1000/T_K

区间数据取中值; runout 点剔除. 设计裕度 (N/4, 应变×2) 不在此拟合内,
按 UC3M/Laporte-Azcué 2022 口径在使用侧施加.
"""
import numpy as np

# ---------------------------------------------------------------- LCF 649°C
lcf_649 = [  # (Δε_t %, Nf)  Haynes 230, 649°C, R=-1, 0.33 Hz
    (1.25, 1257),
    (1.00, 2254),
    (0.80, 4248),
    (0.60, 11058),
    (0.50, 85563),
    # (0.45, 2e5)  runout, 剔除
]
# 辅助温度组, 仅用于检验拟合外推合理性
lcf_760 = [(0.80, 2218), (0.50, 8490)]
lcf_538 = [(1.00, 4413), (0.80, 8734), (0.60, 40604)]

x = np.array([np.log10(d) for d, _ in lcf_649])
y = np.array([np.log10(n) for _, n in lcf_649])
A_mat = np.column_stack([np.ones_like(x), -x])
(A, B), *_ = np.linalg.lstsq(A_mat, y, rcond=None)
pred = A - B * x
rmse_f = float(np.sqrt(np.mean((pred - y) ** 2)))
print(f"[疲劳 649°C] log10 N = {A:.4f} - {B:.4f}*log10(dε%%)   RMSE={rmse_f:.4f} dex")
for d, n in lcf_649:
    print(f"  dε={d:5.2f}%  N实测={n:7.0f}  N拟合={10**(A - B*np.log10(d)):9.0f}")

# ---------------------------------------------------------------- 持久强度
# (T_°C, σ_MPa 中值, t_R h)  Haynes 230 板材
rupt = [
    (649, (460 + 517) / 2, 10), (649, (330 + 386) / 2, 100),
    (649, (250 + 295) / 2, 1000), (649, (185 + 200) / 2, 1e4),
    (704, (325 + 407) / 2, 10), (704, (235 + 290) / 2, 100),
    (704, (170 + 207) / 2, 1000), (704, (130 + 145) / 2, 1e4),
    (760, (220 + 255) / 2, 10), (760, (170 + 186) / 2, 100),
    (760, (125 + 140) / 2, 1000), (760, (91 + 98) / 2, 1e4),
]
T_K = np.array([t + 273.15 for t, _, _ in rupt])
sig = np.array([s for _, s, _ in rupt])
tr = np.array([h for _, _, h in rupt])
X = np.column_stack([np.ones_like(sig), -np.log10(sig), 1000.0 / T_K])
(a0, a1, a2), *_ = np.linalg.lstsq(X, np.log10(tr), rcond=None)
pred = X @ np.array([a0, a1, a2])
rmse_c = float(np.sqrt(np.mean((pred - np.log10(tr)) ** 2)))
print(f"\n[蠕变] log10 t_R = {a0:.4f} - {a1:.4f}*log10(σ) + {a2:.4f}*1000/T_K   RMSE={rmse_c:.4f} dex")
for (t, s, h), p in zip(rupt, pred):
    print(f"  T={t}°C σ={s:6.1f}MPa  t实测={h:8.0f}h  t拟合={10**p:9.0f}h")

# ---------------------------------------------------------------- 锚点校验
print("\n[锚点] 650°C, 50 MPa 持久寿命:",
      f"{10**(a0 - a1*np.log10(50) + a2*1000/(650+273.15)):.2e} h")
print("[锚点] 649°C, Δε=0.1% 疲劳寿命:",
      f"{10**(A - B*np.log10(0.1)):.2e} cycles")
print("[锚点] 649°C, Δε=0.5% 设计裕度后 (应变×2→1.0%, N/4):",
      f"{10**(A - B*np.log10(1.0))/4:.2e} cycles")
