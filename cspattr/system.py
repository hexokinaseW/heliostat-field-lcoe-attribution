"""M9 系统层: 年能量 + TES 约束 + LCOE.

口径: 全部折算到电侧等效. 镜场输出 P_solar (W_th, 接收器入口) 经发电效率
折算为可发电功率; TES 以电侧等效容量建模; 满溢触发散焦事件 (回灌疲劳载荷谱).

LCOE = (CAPEX + PV(O&M) + PV(更换)) / PV(E_net).
"""
import numpy as np


class SystemModel:
    def __init__(self, cost_cfg, tes_hours=6.0, eta_recv=0.88, eta_pb=0.42,
                 use_pysam=False):
        self.cost = cost_cfg
        self.tes_hours = tes_hours
        self.eta_recv = eta_recv
        self.eta_pb = eta_pb
        self.use_pysam = use_pysam
        self._last_A_field = None

    # ------------------------------------------------------------------
    def simulate_year(self, dni, eta_opt_series, dt_h=1.0, P_design=100e6,
                      storage_enabled=True, P_recv_cap=None):
        """dni (W/m2), eta_opt_series (镜场年效率时序). 返回 dict.

        P_recv_cap: 散焦截断功率上限 (W, 拦截功率口径). 真实运行中膜温/通量
        越限前运行方即散焦, 超出 P_cap 的入射功率被丢弃, 不计入年能量;
        丢弃量记入 E_dump_Wh 与 trunc_hours (散焦截断时长).
        """
        A_field = self._last_A_field
        P_inc = dni * A_field * eta_opt_series                  # 拦截功率 W_th
        if P_recv_cap is not None:
            P_recv = np.minimum(P_inc, P_recv_cap)              # 散焦截断
            trunc_mask = P_inc > P_recv_cap
            E_dump_Wh = float(np.sum(P_inc - P_recv) * dt_h)
            trunc_hours = float(np.count_nonzero(trunc_mask) * dt_h)
        else:
            P_recv = P_inc
            E_dump_Wh, trunc_hours = 0.0, 0.0
        P_th = P_recv * self.eta_recv                           # W_th 入盐
        P_e = P_th * self.eta_pb                                # W_e 可发
        P_pb = P_design * self.eta_pb                           # 汽轮机额定 (电)
        E_cap = P_pb * self.tes_hours * 3600.0                  # J (电侧等效)
        P_direct = np.minimum(P_e, P_pb)
        surplus = P_e - P_direct
        n = len(dni)
        soc = 0.0
        E_net = 0.0
        defocus_events = []
        full_hours = 0.0
        # 主循环: 标量运算, 8760 步约 10 ms
        for t in range(n):
            s_t = surplus[t]
            st_t = 0.0
            if storage_enabled:
                space_w = (E_cap - soc) / (dt_h * 3600.0)
                st_t = min(s_t, max(space_w, 0.0))
                soc += st_t * dt_h * 3600.0
                if s_t > st_t > 0.0 or (s_t > 0.0 and space_w <= 0.0):
                    defocus_events.append(t)
                    if space_w <= 0.0:
                        full_hours += dt_h
            elif s_t > 0.0:
                defocus_events.append(t)
            deficit = P_pb - P_direct[t]
            dis = min(deficit, soc / (dt_h * 3600.0)) if storage_enabled else 0.0
            soc -= dis * dt_h * 3600.0
            E_net += (P_direct[t] + dis) * dt_h                 # Wh
        cap_factor = E_net / max(P_pb * n * dt_h, 1e-9)
        return {"E_net": E_net, "defocus_events": defocus_events,
                "full_hours": full_hours, "cap_factor": cap_factor,
                "E_dump_Wh": E_dump_Wh, "trunc_hours": trunc_hours}

    # ------------------------------------------------------------------
    def capex(self, A_field, tower_h, P_recv_th, n_heliostats,
              heliostat_cost_factor=1.0, h_rec=0.0, h_hel=0.0):
        """CAPEX ($). 塔成本: SAM/SolarPILOT 指数模型 (默认, Wagner & Wendelin
        2018; NREL 57625): C = tower_fixed_usd * exp(tower_exp_per_m * h_eff),
        h_eff = tower_h - h_rec/2 + h_hel/2 (有效塔高: 瞄准点至镜心高).
        若配置仅含 tower_usd_m 则回退线性模型 (不推荐, 高塔处低估约 10 倍).
        """
        c = self.cost
        model = c.get("tower_cost_model", "sam_exp")
        h_eff = tower_h - 0.5 * h_rec + 0.5 * h_hel
        if model == "struct_v2":
            # 结构口径 (tower_height_study 支线, RC+扰流板, 直接工程费):
            # design_tower2 全字段含强度/失稳/共振/P-Δ 验算. 绝对值比 SAM
            # EPC 口径低 5.6-8.9 倍且随高度略缓; 仅作机制交叉验证, LCOE
            # 主口径仍为 SAM (与其余 NREL 成本项同源).
            from .tower_struct2 import design_tower2
            from .tower_struct import USDCNY
            rec = design_tower2(float(max(h_eff, 20.0)),
                                c.get("tower_design_v0", 30.0),
                                "RC", strakes=True)
            tower_cost = (rec["cost"] / USDCNY if rec is not None
                          else c["tower_fixed_usd"] * np.exp(
                              c.get("tower_exp_per_m", 0.0113) * h_eff))
        elif "tower_fixed_usd" in c:
            tower_cost = c["tower_fixed_usd"] * np.exp(
                c.get("tower_exp_per_m", 0.0113) * h_eff)
        else:
            tower_cost = c["tower_usd_m"] * tower_h
        return (c["heliostat_usd_m2"] * heliostat_cost_factor * A_field
                + tower_cost
                + c["receiver_usd_kWth"] * P_recv_th / 1000.0
                + c["tes_usd_kWh"] * self.tes_hours * P_recv_th / 1000.0
                + c["pb_usd_kWe"] * P_recv_th * self.eta_pb / 1000.0
                + c["land_usd_m2"] * 1.2 * A_field)

    def lcoe(self, capex, E_net, replacement_npv=0.0, plant_life_y=30.0,
             discount=0.07, om_frac=0.02):
        pv_f = sum(1.0 / (1 + discount) ** y
                   for y in range(1, int(plant_life_y) + 1))
        num = capex + pv_f * om_frac * capex + replacement_npv
        return num / (E_net * pv_f / 1000.0)      # $/kWh

    def bind_field_area(self, A_field):
        self._last_A_field = A_field


def pysam_available():
    try:
        import PySAM  # noqa: F401
        return True
    except ImportError:
        return False
