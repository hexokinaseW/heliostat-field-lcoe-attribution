"""真实数据驱动的接收器蠕变-疲劳损伤重算 (替代平滑设计日代理).

数据: SURFRAD Desert Rock 2023, 每月 3 个代表日 (1/11/21 日) 分钟级实测 DNI.
格式 (pvlib 口径): year jday month day hour minute dt zen + 20 组 (value, qc),
  direct_n 为第 3 组 (索引 2). 时间戳 UTC.

口径与 plant._design_day_damage 的差异:
  1. 载荷谱 = 实测 DNI x A_field x eta_opt, 经散焦截断 (min(P_inc, P_cap));
  2. 夜间/无光照接收器排空: T_wall=25 C, sigma=0 -> 每日启停循环自然出现;
  3. 蠕变逐分钟按 sigma(t), T_wall(t) 累积 (代理用日均应力常数);
  4. K_th 扫描, 按 UC3M 实测谱寿命口径 (27.8-45 年, 蠕变占比 73.8-82%,
     启停 1.4 次/日) 标定.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cspattr.receiver import ReceiverModel
from cspattr.stress import StressModel
from cspattr.fatigue import rainflow_count, DamageModel
from cspattr.lifecycle import replacement_cost_npv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
CFG = os.path.join(ROOT, "config")

# 每月代表日 (2023 年日序) 与当月天数
SAMPLE = {1: [1, 11, 21], 2: [32, 42, 52], 3: [60, 70, 80], 4: [91, 101, 111],
          5: [121, 131, 141], 6: [152, 162, 172], 7: [182, 192, 202],
          8: [213, 223, 233], 9: [244, 254, 264], 10: [274, 284, 294],
          11: [305, 315, 325], 12: [335, 345, 355]}
DAYS_IN_MONTH = {1: 31, 2: 28, 3: 31, 4: 30, 5: 31, 6: 30,
                 7: 31, 8: 31, 9: 30, 10: 31, 11: 30, 12: 31}


def read_surfrad_day(path):
    """正确解析 SURFRAD 单日文件 -> (DNI_Wm2 分钟序列, 分钟数). QC!=0 置 NaN."""
    dni = []
    with open(path, "r", errors="ignore") as f:
        for line in f:
            p = line.split()
            if len(p) < 14 or not (p[0].isdigit() and len(p[0]) == 4):
                continue
            try:
                val, qc = float(p[12]), int(p[13])   # direct_n 对
            except ValueError:
                continue
            dni.append(val if qc == 0 and val > -100 else np.nan)
    return np.array(dni, dtype=float)


def simulate_day(dni, recv, st, A_field, eta_opt, P_cap):
    """分钟级推进 -> sigma_el, T_wall, dt_h, 以及截断统计."""
    n = len(dni)
    sig = np.zeros(n)
    Tw = np.full(n, 25.0)
    P_inc = np.nan_to_num(dni, nan=0.0) * A_field * eta_opt
    P_recv = np.minimum(P_inc, P_cap)
    on = P_recv > 1e3
    dump = np.maximum(P_inc - P_cap, 0.0) * on
    for i in range(n):
        if not on[i]:
            continue
        step = recv.thermal_step(P_recv[i], P_inc[i], 60.0)
        dT = st.dT_theta(step["q_flux"], step["h_conv"], step["T_salt_out"])
        sig[i] = st.elastic_stress(dT, step["T_wall"])
        Tw[i] = step["T_wall"]
    return sig, Tw, np.full(n, 1 / 60.0), dump, on


def main():
    recv_cfg = json.load(open(os.path.join(CFG, "receiver_default.json"),
                              encoding="utf-8"))
    fac = json.load(open(os.path.join(CFG, "factors_default.json"),
                         encoding="utf-8"))
    recv = ReceiverModel(recv_cfg)
    P_cap = recv.power_cap()
    print(f"P_cap = {P_cap/1e6:.1f} MW_th")

    # 参考设计: 单条件全因子最优 (opt_single_result.json)
    A_field, eta_opt = 357097.734, 0.5565392722202054

    # 预读全部代表日
    days = {}
    for m, jds in SAMPLE.items():
        for jd in jds:
            fp = os.path.join(DATA, f"dra23{jd:03d}.dat")
            dni = read_surfrad_day(fp)
            days[(m, jd)] = dni
    alld = np.concatenate([np.nan_to_num(v, nan=0.0) for v in days.values()])
    print(f"36 日总分钟 {len(alld)}, DNI max {alld.max():.0f} W/m2, "
          f"DNI>500 时长 {np.sum(alld > 500)/60:.1f} h")

    dmg = DamageModel(fac["fatigue_curve"])
    gate = recv_cfg.get("stress_reset_MPa", 30.0)

    print("\nK_th |  D_year    | 寿命L(年) | 蠕变占比 | 启停/日 | 更换次数 | ΔLCOE")
    print("-" * 78)
    results = {}
    for K in (1.0, 1.5, 2.0, 2.5, 3.0):
        st = StressModel({**fac["stress"], "K_th": K})
        D_year = 0.0
        D_f_year = 0.0
        n_start = 0
        n_days = 0
        for m, jds in SAMPLE.items():
            sigs, Tws, dts = [], [], []
            for jd in jds:
                dni = days[(m, jd)]
                sig, Tw, dt, dump, on = simulate_day(dni, recv, st,
                                                     A_field, eta_opt, P_cap)
                sigs.append(sig); Tws.append(Tw); dts.append(dt)
                # 启停计数: 关->开 跃迁
                n_start += int(np.sum(on[1:] & ~on[:-1]))
                n_days += 1
            sig = np.concatenate(sigs)
            Tw = np.concatenate(Tws)
            dt = np.concatenate(dts)
            cycles = rainflow_count(sig, gate=gate)
            D_f = dmg.fatigue_damage(
                cycles, lambda ds, mm: st.neuber_strain(ds, 565.0))
            D_c = dmg.creep_damage(sig, Tw, dt)
            w = DAYS_IN_MONTH[m] / len(jds)      # 该月代表日的年权重
            D_f_year += w * D_f
            D_year += w * (D_f + D_c)
        L = 1.0 / max(D_year, 1e-30)
        n_rep, npv = replacement_cost_npv(D_year, receiver_cost=18e6)
        # ΔLCOE: NPV / (E_net_kWh x 年金系数)
        E_net_kWh = 201532637.455
        ann = (1 - 1.07 ** -30) / 0.07
        d_lcoe = npv / (E_net_kWh * ann)
        creep_share = 1 - D_f_year / max(D_year, 1e-30)
        results[K] = dict(D_year=D_year, L=L, creep_share=creep_share,
                          startups=n_start / n_days, n_rep=n_rep,
                          npv=npv, d_lcoe=d_lcoe)
        print(f"{K:4.1f} | {D_year:.2e} | {L:9.1f} | {creep_share:7.1%} | "
              f"{n_start/n_days:7.2f} | {n_rep:8d} | {d_lcoe:.5f}")

    # 设计耦合检验: 标定 K_th 下不同镜场规模/光效的 D_year
    print("\n=== 设计耦合检验 (K_th 取蠕变占比落入 UC3M 区间者) ===")
    variants = [("Gemasolar参照", 282474.864, 0.5754594615440854),
                ("DE最优", 357097.734, 0.5565392722202054),
                ("WST开正式最优(4003镜)", 4003 * 121.3, 0.498)]
    for K in (2.0, 2.5, 3.0):
        st = StressModel({**fac["stress"], "K_th": K})
        line = f"K_th={K}: "
        for name, A, eta in variants:
            D_year = 0.0
            for m, jds in SAMPLE.items():
                Dm = 0.0
                for jd in jds:
                    dni = days[(m, jd)]
                    sig, Tw, dt, dump, on = simulate_day(dni, recv, st,
                                                         A, eta, P_cap)
                    cycles = rainflow_count(sig, gate=gate)
                    Dm += dmg.fatigue_damage(
                        cycles, lambda ds, mm: st.neuber_strain(ds, 565.0))
                    Dm += dmg.creep_damage(sig, Tw, dt)
                D_year += DAYS_IN_MONTH[m] / len(jds) * Dm
            line += f"{name} D={D_year:.2e} L={1/max(D_year,1e-30):.0f}yr | "
        print(line)

    out = {str(k): v for k, v in results.items()}
    with open(os.path.join(ROOT, "results", "fatigue_real_surfrad.json"),
              "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("\n结果已存 results/fatigue_real_surfrad.json")


if __name__ == "__main__":
    main()
