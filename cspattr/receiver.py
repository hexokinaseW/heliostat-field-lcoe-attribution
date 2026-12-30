"""M4 接收器热层: 通量 -> 膜温/壁温时序.

筒化口径: 接收器分 N_panel 个面板, 每面板均匀通量; 追踪最热面板的关键管.
- 管内传热: Gnielinski 关联式 (熔盐, 湍流).
- 壁温: 一维稳态导热 T_w,o = T_f + q''*(1/h + delta/k).
- 周向温差: ΔT_theta ≈ q''*delta/k_eff (前表面受照, 背阴),
  k_eff 为标定系数 (默认取管导热 k, 通过 K_th 在应力层统一标定).

物性: 太阳盐 (60/40 NaNO3-KNO3) 拟合式见内嵌.
输出: T_f(t) (膜温), T_w(t) (壁温), q''(t) (局部通量), 供 M5/M7.
"""
import numpy as np

# 太阳盐物性 (60/40 NaNO3-KNO3, 290-600 °C)
# 来源: Zavoico 2001 (NREL) / Serrano-López et al. 2013 综述拟合式.
# rho = 2090 - 0.636*T(°C) kg/m3; cp = 1443 + 0.172*T(°C) J/kg/K.
CP_SALT = 1500.0          # J/kg/K (常值回退, 仅兼容性保留)
RHO_SALT = 1900.0         # kg/m3 (常值回退, 仅兼容性保留)


def _cp_salt(T):
    return 1443.0 + 0.172 * T  # J/kg/K


def _rho_salt(T):
    return 2090.0 - 0.636 * T  # kg/m3


def _mu(T):
    """Arrhenius 粘度拟合: T 为盐温 (°C). 550°C 时约 1.8e-3 Pa·s."""
    Tk = T + 273.15
    return 0.0017 * np.exp(2200.0 * (1.0 / Tk - 1.0 / 823.0))


def _k_salt(T):
    return 0.443 + 1.9e-4 * T  # W/m/K


class ReceiverModel:
    def __init__(self, cfg):
        # cfg: {"r_rec", "h_rec", "tube_od", "tube_wall", "n_panels", "n_tubes_panel",
        #       "salt_in_C": 290, "salt_out_C": 565, "abs": 0.94, "k_wall": 21.0,
        #       "flux_limit": 1000e3 (W/m2 AFD 上限)}
        self.cfg = cfg
        self.T_in = cfg.get("salt_in_C", 290.0)
        self.T_out = cfg.get("salt_out_C", 565.0)

    def thermal_step(self, P_rec, P_field, dt_s, T_salt_in=None, cap_flux=True):
        """单时间步热计算.

        流路拓扑 (2026-10-04 修正): 接收器分 n_flow_paths 条并联流路,
        每条流路内面板串联 (UC3M V4: 双蛇形, 2 路 x 9 面板). 故每面板
        流量 = 总流量/n_paths 而非 /n_panels; 这决定管内 Re 与 h_conv.

        P_rec: 接收器拦截功率 W; P_field: 若 TES 满需散焦, 传入散焦前功率.
        cap_flux: True 时 q_flux 截断到 flux_limit (运行口径: 超上限即散焦);
                  False 时不截断 (仅用于 power_cap 反解物理曲线).
        膜温校核位置: 流路出口段 (盐温最高; 流量控制律维持 T_out 恒定, 保守).
        返回 dict: T_film, T_wall, q_flux(最热面板入射通量), T_salt_out,
                   defocus(0/1), dump_power(W).
        """
        c = self.cfg
        abs_ = c.get("abs", 0.94)
        A_total = 2 * np.pi * c["r_rec"] * c["h_rec"]
        n_paths = c.get("n_flow_paths", 2)
        # 盐流量按设计点定: 设计通量下恰好把盐从 T_in 加热到 T_out
        q_design = c.get("flux_design", 450e3)
        cp_mean = _cp_salt(0.5 * (self.T_in + self.T_out))
        mdot_design = q_design * A_total * abs_ / (cp_mean * (self.T_out - self.T_in))
        # 最热面板入射通量: 按瞄准策略峰值因子
        peak_factor = c.get("peak_flux_factor", 1.3)
        q_flux = P_rec / A_total * peak_factor
        if cap_flux:
            q_flux = min(q_flux, c.get("flux_limit", 800e3))
        # 流量控制: 平均通量与设计通量之比调节盐流量 (低载降流量保出口温度)
        q_avg = P_rec / A_total
        mdot_total = mdot_design * max(q_avg / q_design, 0.3)
        mdot_panel = mdot_total / n_paths        # 串联流路: 面板流量 = 路径流量
        # 控制律下出口盐温恒为 T_out; 膜温按流路出口段校核
        T_s = self.T_out if T_salt_in is None else T_salt_in
        # 管壁热阻: 吸收通量 (入射 x abs), 对流项按内径面通量
        d_o, delta = c["tube_od"], c["tube_wall"]
        d_i = d_o - 2.0 * delta
        q_abs = q_flux * abs_
        h_conv = self._h_tube(T_s, mdot_panel)
        k_wall = c.get("k_wall", 20.4)
        T_film = T_s + q_abs * (d_o / d_i) / h_conv
        T_wall = T_s + q_abs * ((d_o / d_i) / h_conv + delta / k_wall)
        defocus = 0
        dump = 0.0
        if T_film > c.get("film_limit_C", 650.0) or q_flux >= c.get("flux_limit", 800e3):
            defocus = 1  # 触发散焦 (调用方应把该时刻通量阶跃记入载荷谱)
            dump = max(0.0, P_field - P_rec)
        return {"T_film": T_film, "T_wall": T_wall, "q_flux": q_flux,
                "T_salt_out": T_s, "defocus": defocus, "dump_power": dump,
                "h_conv": h_conv}

    # ------------------------------------------------------------------
    def power_cap(self, T_salt_in=None):
        """散焦截断功率上限 P_cap (W, 接收器拦截功率口径).

        真实运行行为: 拦截功率升高使膜温趋近 film_limit 时, 运行方散焦
        部分镜子, 使拦截功率不超过 P_cap, 膜温/通量恒不超限. 因此设计
        评估应对年能量做截断 (能量丢弃), 而不是让膜温越限再打罚函数.

        热模型在"通量-流量控制律"下 T_film(P) 单调增:
          q''(P) = P*peak/A_total  (入射峰值通量, 不截断)
          mdot   = mdot_design*max(q''_avg/q''_design, 0.3),  面板流量 = mdot/n_paths
          T_film = T_out + q''*abs*(d_o/d_i)/h(T_out, mdot_panel) + q''*abs*delta/k
        高载段 mdot ∝ P, 对流项 ∝ q''^(1-0.8) 仍增 -> 单调,
        二分反解 T_film(P)=film_limit 得 P_cap;
        若在 film_limit 之前先触及 flux_limit, 则 P_cap 由通量上限决定.
        """
        c = self.cfg
        A_total = 2 * np.pi * c["r_rec"] * c["h_rec"]
        peak = c.get("peak_flux_factor", 1.3)
        q_lim = c.get("flux_limit", 800e3)
        t_lim = c.get("film_limit_C", 650.0)
        # 通量上限对应的拦截功率
        P_flux = q_lim * A_total / peak
        T_at = self.thermal_step(P_flux, 0.0, 3600.0,
                                 T_salt_in=T_salt_in, cap_flux=False)["T_film"]
        if T_at <= t_lim:
            return P_flux          # 通量约束先起作用
        lo, hi = 0.0, P_flux       # 二分反解 T_film(P) = t_lim
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            T_m = self.thermal_step(mid, 0.0, 3600.0,
                                    T_salt_in=T_salt_in, cap_flux=False)["T_film"]
            if T_m > t_lim:
                hi = mid
            else:
                lo = mid
        return lo                  # 取下侧, 保证 T_film(lo) <= t_lim 不触发兜底罚

    def _h_tube(self, T_s, mdot_panel):
        c = self.cfg
        n_t = c.get("n_tubes_panel", 30)
        d = c["tube_od"] - 2.0 * c["tube_wall"]   # 内径 (2026-10-04 修正)
        A_flow = np.pi / 4 * d ** 2
        mdot_t = mdot_panel / n_t
        rho = _rho_salt(T_s)
        u = mdot_t / (rho * A_flow)
        Re = rho * u * d / max(_mu(T_s), 1e-5)
        Pr = _cp_salt(T_s) * _mu(T_s) / _k_salt(T_s)
        if Re < 2300:
            Nu = 4.36
        else:
            f = (0.79 * np.log(Re) - 1.64) ** -2
            Nu = (f / 8) * (Re - 1000) * Pr \
                / (1 + 12.7 * np.sqrt(f / 8) * (Pr ** (2 / 3) - 1))
        return Nu * _k_salt(T_s) / d
