"""诊断: 疲劳因子为何精确为零 —— 复现 _design_day_damage 并分解每一步量级."""
import json
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cspattr.receiver import ReceiverModel
from cspattr.stress import StressModel
from cspattr.fatigue import rainflow_count, DamageModel

cfg_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config")
recv_cfg = json.load(open(os.path.join(cfg_dir, "receiver_default.json"), encoding="utf-8"))
fac = json.load(open(os.path.join(cfg_dir, "factors_default.json"), encoding="utf-8"))

recv = ReceiverModel(recv_cfg)
st = StressModel(fac["stress"])
dmg = DamageModel(fac["fatigue_curve"])

# ---- 完全复刻 plant._design_day_damage 的载荷谱 ----
P_design = recv_cfg.get("P_design_th", 300e6)
A_recv = 2 * np.pi * recv_cfg["r_rec"] * recv_cfg["h_rec"]
t_min = np.arange(0, 24 * 60)
shape = np.clip(np.sin((t_min / 60.0 - 6.0) / 12.0 * np.pi), 0, 1)
q = shape * recv_cfg.get("flux_design", 600e3) * 1.4
q *= P_design * 0.9 / max(q.max() * A_recv, 1.0)
rng = np.random.default_rng(0)
cloudy = rng.random(len(t_min)) < 0.02
q[cloudy] *= 0.4

T_wall = np.empty(len(t_min)); sigma_el = np.empty(len(t_min)); qf = np.empty(len(t_min))
for i in range(len(t_min)):
    step_i = recv.thermal_step(q[i] * A_recv, 0, 60.0)
    T_wall[i] = step_i["T_wall"]
    qf[i] = step_i["q_flux"]
    dT = st.dT_theta(step_i["q_flux"], step_i["h_conv"], step_i["T_salt_out"])
    sigma_el[i] = st.elastic_stress(dT, step_i["T_wall"])

gate = recv_cfg.get("stress_reset_MPa", 30.0)
cycles = rainflow_count(sigma_el, gate=gate)

print("=== 设计日载荷谱 ===")
print(f"峰值通量 q''max = {qf.max()/1e3:.0f} kW/m2, 云事件 {cloudy.sum()} 次/日 (深度x0.4)")
print(f"应力: min {sigma_el.min():.1f} / max {sigma_el.max():.1f} / 日均 {sigma_el.mean():.1f} MPa")
print(f"壁温: min {T_wall.min():.0f} / max {T_wall.max():.0f} °C (夜间是否降温: {'否' if T_wall.min()>400 else '是'})")
print(f"rainflow 循环数 = {len(cycles)}, 最大循环幅 = {cycles[:,0].max() if len(cycles) else 0:.1f} MPa")

print("\n=== 逐循环: 应力幅 -> Neuber 非弹性应变 -> 允许循环数 ===")
D_f = 0.0
for r_, m_, n_ in sorted(cycles, key=lambda c: -c[0])[:8]:
    deps = st.neuber_strain(r_, 565.0)
    N = dmg.N_fatigue(deps)
    D_f += n_ / N
    print(f"  range {r_:6.1f} MPa x{n_:.1f} -> deps_in {deps:.2e} -> N = {N:.2e}")
for r_, m_, n_ in cycles:
    deps = st.neuber_strain(r_, 565.0)
    D_f = D_f  # 上面已算前8; 全量在下
D_f = sum(n / dmg.N_fatigue(st.neuber_strain(r, 565.0)) for r, m, n in cycles)

sig_mean = np.full_like(T_wall, sigma_el.mean())
D_c = dmg.creep_damage(sig_mean, T_wall, np.full(len(t_min), 1 / 60.0))
print(f"\n单日 D_f = {D_f:.3e},  D_c = {D_c:.3e}")
print(f"D_year = {(D_f + D_c) * 365:.3e}  ->  寿命 L = {1/((D_f+D_c)*365):.2e} 年")
print(f"UC3M 文献口径: 寿命 27.8-45 年, 即 D_year = {1/45:.2e} ~ {1/27.8:.2e}")

# ---- 反事实: 若载荷谱含每日 1 次完整启停 + 频繁深云遮, 量级如何 ----
print("\n=== 反事实谱: 每日启停 1.4 次 (UC3M 口径) ===")
# 启停循环: 应力从 sigma_p(8 MPa) 摆到正午峰值, 取全幅
ds_start = sigma_el.max() - 8.0
deps_start = st.neuber_strain(ds_start, 565.0)
N_start = dmg.N_fatigue(deps_start)
D_f_start = 1.4 / N_start * 365
print(f"启停循环幅 {ds_start:.0f} MPa -> deps_in {deps_start:.2e} -> N = {N_start:.2e}")
print(f"仅启停项 D_year = {D_f_start:.2e} (L = {1/D_f_start:.0f} 年)" if D_f_start > 0 else "仅启停项仍为零")

# 若 K_th=2 (应力集中) 且含轴向梯度使应力幅 x3
for mult in (2, 3, 5):
    deps_m = st.neuber_strain(ds_start * mult, 565.0)
    N_m = dmg.N_fatigue(deps_m)
    D_m = 1.4 / N_m * 365
    print(f"  应力幅 x{mult} ({ds_start*mult:.0f} MPa) -> deps {deps_m:.2e}, N {N_m:.2e}, D_year {D_m:.2e}, L {1/D_m:.1f} 年")
