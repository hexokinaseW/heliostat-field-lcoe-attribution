# -*- coding: utf-8 -*-
"""
Q3 升级: 塔结构模型 v2
相对 v1 的升级:
1) 横风向共振按 GB50051-2013 5.2.4 正式验算 (锁定区 H1~H2, 等效静风载
   w_ct = |λ|v_cr²φ/(12800ζ), 与对应风速顺风向荷载 SRSS 组合);
2) 钢筒局部失稳按 EN1993-1-6 折减系数 (w_k = 0.01*l_g, l_g=4√(rt));
   RC 筒同法校核(通常不控制); 加劲圈选项: 折减系数×1.5 + 质量×1.08 + 制作×1.12
   (依据: Uys et al. 2007 / Farkas & Jármai 环加劲优化系列);
3) P-Δ 二阶放大 β = 1/(1-N/N_E), N_E = π²EI/(4H²);
4) 阻尼比按规范: RC 0.05, 钢 0.01;
5) 螺旋扰流板(破风圈)选项: 共振载荷×0.1, 顶部1/3 体形系数 1.4, 造价另计
   (规范做法: 三条板120°, 螺距5D, 板宽0.1D, 顶部1/3高度).
"""
import numpy as np
import pandas as pd
from .tower_struct import (RHO_AIR, ALPHA, GUST_DYN, CD_CYL, CD_REC, A_REC, M_REC,
                          ST, V_OP, E_CONC, SIG_ALLOW_C, RHO_CONC, F_Y,
                          E_STEEL, SIG_ALLOW_S, RHO_STEEL, C_CONC, C_FORM,
                          C_REBAR, C_STEEL_T, C_FOUND_0, C_FOUND_K, C_EQUIP,
                          USDCNY, wind_q, section_AW)

ZETA = {'RC': 0.05, 'steel': 0.01}
LAM_TAB = np.array([1.56, 1.55, 1.54, 1.49, 1.42, 1.31, 1.15, 0.94, 0.68, 0.37, 0.0])
LAM_X = np.linspace(0, 1, 11)


def lam_interp(x):
    return float(np.interp(min(max(x, 0.0), 1.0), LAM_X, LAM_TAB))


def resonant_moment(H, v_cr, v_H, D, z, zeta, alpha=ALPHA):
    """GB50051 5.2.4: 跨临界强风共振基底等效弯矩 (N·m); 返回 (M_C, lam, z1, z2)"""
    z1 = H * (v_cr / (1.2 * v_H)) ** (1 / alpha)
    z2 = min(H * (1.3 * v_cr / v_H) ** (1 / alpha), H)
    z1 = min(z1, H)
    lam = abs(lam_interp(z1 / H) - lam_interp(z2 / H))
    w_ct = lam * v_cr ** 2 / (12800.0 * zeta)          # kN/m2
    phi = (z / H) ** 1.5                                # 一阶振型近似
    mask = (z >= z1) & (z <= z2)
    if not mask.any() or z2 <= z1:
        return 0.0, lam, z1, z2
    M_C = w_ct * 1000.0 * np.trapezoid((D * phi * z)[mask], z[mask])   # N·m
    return M_C, lam, z1, z2


def design_tower2(H, v0=30.0, material='RC', taper=0.55,
                  strakes=False, stiffeners=False):
    NZ = 60
    z = np.linspace(0, H, NZ)
    dz = z[1] - z[0]
    q_pk = np.array([wind_q(zi, v0) for zi in z]) * GUST_DYN
    q_op = np.array([wind_q(zi, V_OP) for zi in z])
    v_H = v0 * (H / 10.0) ** ALPHA                       # 塔顶设计风速
    F_rec = wind_q(H, v0) * GUST_DYN * CD_REC * A_REC
    F_rec_op = wind_q(H, V_OP) * CD_REC * A_REC
    E = E_CONC if material == 'RC' else E_STEEL
    rho_m = RHO_CONC if material == 'RC' else RHO_STEEL
    sig_allow = SIG_ALLOW_C if material == 'RC' else SIG_ALLOW_S
    t_min = 0.20 if material == 'RC' else 0.014
    dt = 0.02 if material == 'RC' else 0.002
    crack = 0.5 if material == 'RC' else 1.0
    zeta = ZETA[material]

    best = None
    for D_b in np.arange(8.0, 30.01, 0.5):
        t_min_eff = max(t_min, D_b / 45.0) if material == 'RC' else t_min
        D_t = max(6.0, taper * D_b)
        D = D_b - (D_b - D_t) * z / H
        # 阻力系数: 扰流板使顶部1/3体形系数升至1.4
        Cd = np.where((z > 2 * H / 3) & strakes, 1.4, CD_CYL)
        w = q_pk * Cd * D
        w_op = q_op * CD_CYL * D
        V = np.zeros(NZ); M = np.zeros(NZ)
        V_op = np.zeros(NZ); M_op = np.zeros(NZ)
        for i in range(NZ - 2, -1, -1):
            V[i] = V[i + 1] + 0.5 * (w[i] + w[i + 1]) * dz
            M[i] = M[i + 1] + V[i + 1] * dz + (w[i] / 2 + w[i + 1] / 6) * dz * dz
            V_op[i] = V_op[i + 1] + 0.5 * (w_op[i] + w_op[i + 1]) * dz
            M_op[i] = M_op[i + 1] + V_op[i + 1] * dz
        M += F_rec * (H - z)
        M_op += F_rec_op * (H - z)

        # ---- 先试算频率以得 v_cr(用最小壁厚近似, 迭代一次即可) ----
        t0 = np.full(NZ, t_min_eff)
        A0, _, I0 = section_AW(D, t0)
        m0 = A0 * rho_m
        f1 = (3.5156 / (2 * np.pi)) * np.sqrt(E * I0[0] * 0.55 / (m0.mean() * H ** 4))
        D_ref = D[int(5 / 6 * (NZ - 1))]
        v_cr = f1 * D_ref / ST
        # ---- 共振等效弯矩(跨临界, GB50051) ----
        if strakes:
            M_C = 0.0; lam = 0.0
        else:
            M_C, lam, z1r, z2r = resonant_moment(H, v_cr, v_H, D, z, zeta)
        # 共振风速下顺风向弯矩(均值, 无阵风放大)
        q_cr = np.full(NZ, 0.5 * RHO_AIR * v_cr ** 2) * (z / H) ** (2 * ALPHA) * 0 + \
            0.5 * RHO_AIR * v_cr ** 2 * (z / H) ** (2 * ALPHA)
        w_cr = q_cr * CD_CYL * D
        Vc = np.zeros(NZ); M_Acr = np.zeros(NZ)
        F_rec_cr = 0.5 * RHO_AIR * v_cr ** 2 * CD_REC * A_REC
        for i in range(NZ - 2, -1, -1):
            Vc[i] = Vc[i + 1] + 0.5 * (w_cr[i] + w_cr[i + 1]) * dz
            M_Acr[i] = M_Acr[i + 1] + Vc[i + 1] * dz
        M_Acr += F_rec_cr * (H - z)
        M_comb = np.sqrt(M_Acr ** 2 + M_C ** 2)          # SRSS 组合
        M_des = np.maximum(M, M_comb)                    # 设计弯矩包络

        # ---- 三段壁厚: 强度+失稳 ----
        zones = [(0, int(0.4 * NZ)), (int(0.4 * NZ), int(0.75 * NZ)), (int(0.75 * NZ), NZ)]
        t = np.zeros(NZ)
        feasible = True
        for (i0, i1) in zones:
            ic = i0
            t_try = t_min_eff
            found = None
            while t_try <= D[ic] / 2:
                A, W, _ = section_AW(D[ic], t_try)
                sig = M_des[ic] / W
                if material == 'RC':
                    ok = sig < sig_allow * 0.85
                else:
                    ok = sig < sig_allow
                if ok:
                    # 失稳校核: σ <= alpha_kd * 0.605 * E * t / r
                    r_ic = D[ic] / 2
                    l_g = 4 * np.sqrt(r_ic * t_try)
                    w_k = 0.01 * l_g
                    alpha_kd = 0.62 / (1 + 1.91 * (w_k / t_try) ** 1.44)
                    if stiffeners:
                        alpha_kd *= 1.5
                    sig_buck = alpha_kd * 0.605 * E * t_try / r_ic
                    if sig < sig_buck:
                        found = t_try
                        break
                t_try += dt
            if found is None:
                feasible = False
                break
            t[i0:i1] = found
        if not feasible:
            continue
        if material == 'steel':
            t = np.maximum(t, D / 240.0)

        A_c, W_sec, I_sec = section_AW(D, t)
        m_line = A_c * rho_m * (1.08 if stiffeners else 1.0)
        mass_shell = np.trapezoid(m_line, z)
        N_g = M_REC * 9.81 + np.flip(np.cumsum(np.flip(m_line) * 9.81 * dz))
        # P-Δ 放大
        N_E = np.pi ** 2 * E * I_sec[0] * crack / (4 * H ** 2)
        beta_pd = 1.0 / max(1.0 - N_g[0] / N_E, 0.5)
        sig_c = beta_pd * M_des / W_sec + N_g / A_c
        sig_t = beta_pd * M_des / W_sec - N_g / A_c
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

        # ---- 频率/涡激(按最终截面) ----
        m_avg = mass_shell / H
        f1 = (3.5156 / (2 * np.pi)) * np.sqrt(E * I_sec[0] * crack * 0.55 / (m_avg * H ** 4))
        v_cr = f1 * D_ref / ST
        m_e = m_line[int(5 / 6 * (NZ - 1))]
        Sc = 2 * (2 * np.pi * zeta) * m_e / (RHO_AIR * D_ref ** 2)

        kap = M_op / (E * I_sec * crack)
        th = np.cumsum(kap) * dz
        delta_top = np.cumsum(th) * dz
        delta_top = delta_top[-1]

        # ---- 约束 ----
        if f1 < 0.15 or delta_top > H / 600:
            continue
        if not strakes and v_cr < V_OP * 1.2:      # 工作风涡激保护(频繁风疲劳)
            continue

        # ---- 造价 ----
        h_prem = 1 + 0.3 * max(0.0, (H - 100) / 200.0)
        if material == 'RC':
            V_conc = np.trapezoid(A_c, z)
            surf = np.trapezoid(np.pi * D, z)
            c1 = V_conc * C_CONC * h_prem + surf * C_FORM + mass_rebar / 1000.0 * C_REBAR
        else:
            V_conc = 0.0
            c1 = mass_shell / 1000.0 * C_STEEL_T * h_prem * (1.12 if stiffeners else 1.0)
        # 扰流板造价: 三条6mm板, 板宽0.1D, 顶部1/3, 螺距5D
        if strakes:
            D_top = D[int(5 / 6 * (NZ - 1))]
            m_strake = 3 * (H / 3) * 0.1 * D_top * 0.006 * RHO_STEEL * 1.05
            c1 += m_strake / 1000.0 * 18000.0
        else:
            m_strake = 0.0
        c2 = C_FOUND_0 + C_FOUND_K * max(M[0], M_comb[0]) / 1000.0
        cost = c1 + c2 + C_EQUIP
        rec = dict(H=H, v0=v0, material=material, strakes=strakes,
                   stiffeners=stiffeners, D_b=D_b, D_t=D_t,
                   t1=t[0], t2=t[int(0.5 * NZ)], t3=t[int(0.9 * NZ)],
                   V_conc=V_conc, mass_shell=mass_shell, mass_rebar=mass_rebar,
                   f1=f1, v_cr=v_cr, v_H=v_H, Sc=Sc, delta_top=delta_top,
                   lam_res=lam, M_C_MNm=M_C / 1e6, M_storm_MNm=M[0] / 1e6,
                   beta_pd=beta_pd, sig_max=sig_c.max() / 1e6,
                   c_struct=c1, c_found=c2, cost=cost, cost_usd=cost / USDCNY)
        if best is None or cost < best['cost']:
            best = rec
    return best


if __name__ == '__main__':
    import os
    BASE = r'D:\KimiData\kimi\Workspaces\定日镜场\tower_height_study'
    rows = []
    configs = [('RC', False, False, 'RC'),
               ('RC', True, False, 'RC+扰流板'),
               ('steel', False, False, '钢筒'),
               ('steel', True, True, '钢+加劲圈+扰流板')]
    for H in [60, 80, 100, 125, 150, 170, 190, 210, 230]:
        for mat, sk, stf, name in configs:
            r = design_tower2(float(H), 30.0, mat, strakes=sk, stiffeners=stf)
            if r:
                r['config'] = name
                rows.append(r)
                print('H=%4d %-14s D_b=%4.1f t1=%.2f f1=%.3f v_cr=%4.1f λ=%.2f M_C=%5.1f M_s=%5.1f β=%.2f σ=%4.1f 造价=%6.0f万'
                      % (H, name, r['D_b'], r['t1'], r['f1'], r['v_cr'], r['lam_res'],
                         r['M_C_MNm'], r['M_storm_MNm'], r['beta_pd'], r['sig_max'],
                         r['cost'] / 1e4), flush=True)
            else:
                print('H=%4d %-14s 无可行设计' % (H, name), flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(BASE, 'results', 'q3_tower_struct2.csv'),
                              index=False, encoding='utf-8-sig')
