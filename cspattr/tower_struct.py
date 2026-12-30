# -*- coding: utf-8 -*-
"""
Q3: 吸收塔土木初步设计模型
钢筋混凝土(RC)圆筒 vs 钢筒, 在给定塔高 H 与设计风速 v0 下,
优化底径 D_b 使造价最低, 约束: 强度 / 基频(涡激) / 顶部位移 / 涡激振幅与加速度.
单位: SI; 造价: 元 RMB (另给美元对照). 初步设计量级, 公式见注释.
"""
import numpy as np
import pandas as pd

# ---------- 场地与荷载参数 ----------
RHO_AIR = 0.86          # 海拔3000m空气密度 kg/m3
ALPHA = 0.12            # 风剖面指数(A类沙漠地貌)
GUST_DYN = 1.6          # 风振/阵风综合系数(柔性高耸结构)
CD_CYL = 0.7            # 圆筒阻力系数
CD_REC = 0.9
A_REC = 56.0            # 集热器迎风面积 8x7 m2
M_REC = 80e3            # 集热器+管道+盐 kg
ST = 0.2                # Strouhal 数(圆柱)
V_OP = 15.0             # 工作风速上限(10min均值, 超此收镜) m/s
ZETA = 0.016            # RC结构阻尼比
DELTA_S = 2 * np.pi * ZETA   # 对数衰减率 ≈ 0.10

E_CONC = 34.5e9         # C50 弹性模量 Pa
SIG_ALLOW_C = 14.0e6    # 压应力许用 Pa (≈0.43 f_ck, 含分项系数余量)
RHO_CONC = 2500.0       # kg/m3
F_Y = 360e6             # 钢筋设计强度 Pa
E_STEEL = 206e9
SIG_ALLOW_S = 165e6
RHO_STEEL = 7850.0

# 造价(中国西北口径)
C_CONC = 1050.0         # 元/m3 浇筑(含泵送)
C_FORM = 320.0          # 元/m2 爬模
C_REBAR = 5500.0        # 元/t
C_STEEL_T = 13500.0     # 元/t 钢筒制作安装
C_FOUND_0 = 1.5e6       # 基础固定 元
C_FOUND_K = 45.0        # 元/(kN·m) 基础(随基底弯矩)
C_EQUIP = 4.0e6 + 1.5e6 # 电梯/楼梯/平台 + 顶部集热器支撑钢构 元
USDCNY = 7.1


def wind_q(z, v0):
    """高度z处速度压 Pa (z>=10m 外推)"""
    v = v0 * (max(z, 10.0) / 10.0) ** ALPHA
    return 0.5 * RHO_AIR * v * v


def section_AW(D, t):
    A = np.pi * (D ** 2 - (D - 2 * t) ** 2) / 4
    W = np.pi * (D ** 4 - (D - 2 * t) ** 4) / (32 * D)
    I = np.pi * (D ** 4 - (D - 2 * t) ** 4) / 64
    return A, W, I


def design_tower(H, v0=30.0, material='RC', taper=0.55):
    """返回最优(最低造价)设计 dict; 无可行解返回 None"""
    NZ = 60
    z = np.linspace(0, H, NZ)
    dz = z[1] - z[0]
    q_pk = np.array([wind_q(zi, v0) for zi in z]) * GUST_DYN
    q_op = np.array([wind_q(zi, V_OP) for zi in z])
    F_rec = wind_q(H, v0) * GUST_DYN * CD_REC * A_REC
    F_rec_op = wind_q(H, V_OP) * CD_REC * A_REC
    E = E_CONC if material == 'RC' else E_STEEL
    rho_m = RHO_CONC if material == 'RC' else RHO_STEEL
    sig_allow = SIG_ALLOW_C if material == 'RC' else SIG_ALLOW_S
    t_min = 0.20 if material == 'RC' else 0.014
    dt = 0.02 if material == 'RC' else 0.002
    crack = 0.5 if material == 'RC' else 1.0

    best = None
    for D_b in np.arange(8.0, 30.01, 0.5):
        # 施工最小壁厚: 烟囱工程惯例 t >= D/45 (抗裂/温差/施工公差)
        t_min_eff = max(t_min, D_b / 45.0) if material == 'RC' else t_min
        D_t = max(6.0, taper * D_b)
        D = D_b - (D_b - D_t) * z / H
        # ---- 风荷载与内力(自顶向下积分) ----
        w = q_pk * CD_CYL * D
        w_op = q_op * CD_CYL * D
        V = np.zeros(NZ); M = np.zeros(NZ)
        V_op = np.zeros(NZ); M_op = np.zeros(NZ)
        for i in range(NZ - 2, -1, -1):
            V[i] = V[i + 1] + 0.5 * (w[i] + w[i + 1]) * dz
            M[i] = M[i + 1] + V[i + 1] * dz + (w[i] / 2 + w[i + 1] / 6) * dz * dz
            V_op[i] = V_op[i + 1] + 0.5 * (w_op[i] + w_op[i + 1]) * dz
            M_op[i] = M_op[i + 1] + V_op[i + 1] * dz
        M += F_rec * (H - z); V += F_rec
        M_op += F_rec_op * (H - z)

        # ---- 三段壁厚: 段底控制, 弯曲应力(+轴力预留) ----
        zones = [(0, int(0.4 * NZ)), (int(0.4 * NZ), int(0.75 * NZ)), (int(0.75 * NZ), NZ)]
        t = np.zeros(NZ)
        feasible = True
        for (i0, i1) in zones:
            ic = i0
            t_try = t_min_eff
            found = None
            while t_try <= D[ic] / 2:
                A, W, _ = section_AW(D[ic], t_try)
                sig = M[ic] / W
                if material == 'RC':
                    ok = sig < sig_allow * 0.85      # 给轴压留15%余量
                else:
                    ok = sig < sig_allow
                if ok:
                    found = t_try
                    break
                t_try += dt
            if found is None:
                feasible = False
                break
            t[i0:i1] = found
        if not feasible:
            continue
        # 钢筒局部稳定: t >= D/240
        if material == 'steel':
            t = np.maximum(t, D / 240.0)

        A_c, W_sec, I_sec = section_AW(D, t)
        m_line = A_c * rho_m
        mass_shell = np.trapezoid(m_line, z)
        N_g = M_REC * 9.81 + np.flip(np.cumsum(np.flip(m_line) * 9.81 * dz))
        sig_c = M / W_sec + N_g / A_c
        sig_t = M / W_sec - N_g / A_c
        if sig_c.max() > sig_allow:
            continue
        if material == 'RC':
            mu = np.where(sig_t > 0, sig_t / F_Y, 0.0)
            mu = np.maximum(mu, 0.012)
            if (mu > 0.04).any():
                continue
            mass_rebar = np.trapezoid(mu * A_c, z) * RHO_STEEL * 1.2
        else:
            mass_rebar = 0.0

        # ---- 基频/涡激 ----
        m_avg = mass_shell / H
        f1 = (3.5156 / (2 * np.pi)) * np.sqrt(E * I_sec[0] * 0.55 / (m_avg * H ** 4))
        D_ref = D[int(5 / 6 * (NZ - 1))]
        v_cr = f1 * D_ref / ST
        m_e = m_line[int(5 / 6 * (NZ - 1))]
        Sc = 2 * DELTA_S * m_e / (RHO_AIR * D_ref ** 2)

        # ---- 工作风下顶部位移 ----
        kap = M_op / (E * I_sec * crack)
        th = np.cumsum(kap) * dz
        delta_top = np.cumsum(th) * dz
        delta_top = delta_top[-1]

        if v_cr < V_OP * 1.2:
            A_viv = min(0.8, 1.0 / (ST ** 2 * Sc)) * D_ref
        else:
            A_viv = 0.0
        a_viv = (2 * np.pi * f1) ** 2 * A_viv

        # ---- 约束 ----
        if f1 < 0.15 or delta_top > H / 600 or a_viv > 0.25:
            continue
        if v_cr < V_OP and Sc < 10:
            continue

        # ---- 造价 ----
        h_prem = 1 + 0.3 * max(0.0, (H - 100) / 200.0)
        if material == 'RC':
            V_conc = np.trapezoid(A_c, z)
            surf = np.trapezoid(np.pi * D, z)
            c1 = V_conc * C_CONC * h_prem + surf * C_FORM + mass_rebar / 1000.0 * C_REBAR
        else:
            V_conc = 0.0
            c1 = mass_shell / 1000.0 * C_STEEL_T * h_prem
        c2 = C_FOUND_0 + C_FOUND_K * M[0] / 1000.0
        cost = c1 + c2 + C_EQUIP
        rec = dict(H=H, v0=v0, material=material, D_b=D_b, D_t=D_t,
                   t1=t[0], t2=t[int(0.5 * NZ)], t3=t[int(0.9 * NZ)],
                   V_conc=V_conc, mass_shell=mass_shell, mass_rebar=mass_rebar,
                   f1=f1, v_cr=v_cr, Sc=Sc, delta_top=delta_top, a_viv=a_viv,
                   sig_max=sig_c.max() / 1e6, M_base_MNm=M[0] / 1e6,
                   c_struct=c1, c_found=c2, cost=cost, cost_usd=cost / USDCNY)
        if best is None or cost < best['cost']:
            best = rec
    return best


if __name__ == '__main__':
    import os
    BASE = r'D:\KimiData\kimi\Workspaces\定日镜场\tower_height_study'
    rows = []
    for H in [60, 80, 100, 125, 150, 170, 190, 210, 230]:
        for mat in ['RC', 'steel']:
            r = design_tower(float(H), 30.0, mat)
            if r:
                rows.append(r)
                print('H=%4d %5s D_b=%4.1f D_t=%4.1f t=%.2f/%.2f/%.2f f1=%.3f v_cr=%4.1f Sc=%5.1f dtop=%.3f 造价=%6.0f万元'
                      % (H, mat, r['D_b'], r['D_t'], r['t1'], r['t2'], r['t3'],
                         r['f1'], r['v_cr'], r['Sc'], r['delta_top'], r['cost'] / 1e4), flush=True)
            else:
                print('H=%4d %5s 无可行设计' % (H, mat), flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(BASE, 'results', 'q3_tower_struct.csv'),
                              index=False, encoding='utf-8-sig')

    rows2 = []
    for v0 in [22, 26, 30, 34, 38, 42]:
        for H in [80.0, 125.0]:
            for mat in ['RC', 'steel']:
                r = design_tower(H, float(v0), mat)
                if r:
                    rows2.append(r)
                    print('v0=%3d H=%4d %5s D_b=%4.1f t1=%.2f 造价=%6.0f万元 (US$%.2fM)'
                          % (v0, H, mat, r['D_b'], r['t1'], r['cost'] / 1e4, r['cost_usd'] / 1e6), flush=True)
    pd.DataFrame(rows2).to_csv(os.path.join(BASE, 'results', 'q3_wind_sens.csv'),
                               index=False, encoding='utf-8-sig')
