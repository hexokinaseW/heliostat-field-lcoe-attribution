"""Plant: 把 M1-M10 组装成 evaluate_lcoe(z, factors) 供优化器调用.

物理口径 (2026-10-04 修订):
- M4 膜温上限改为散焦截断: 年能量仿真中拦截功率超过 P_cap
  (receiver.power_cap 反解, 膜温/通量不超限的最大拦截功率) 的部分被丢弃,
  惩罚项仅作兜底; 截断能量 E_dump 与截断时长进入 info.

性能结构:
- 布局级缓存: 同一设计参数的布局/年基准光效/遮挡均值只算一次
  (self._layout_cache), DE 的 1500 次评估中约 95% 命中缓存;
- 年光学: annual_eta 时间分块, 单次全布局年评估 ~0.3-0.8 s (2000 镜);
- 风修正: 用 2 小时间隔子样本估算 sigma_wind 的溢出比 (近似, 已注释);
- 疲劳: 设计日代理 (仅疲劳因子开启时), 全分辨率路径留待实现.
"""
import hashlib
import os
import numpy as np

from .layout import campo_layout
from .optical import OpticalModel
from .sun import solar_position, hottel_dni
from .wind import WindModel
from .soiling import SoilingModel
from .receiver import ReceiverModel
from .stress import StressModel
from .fatigue import rainflow_count, DamageModel
from .lifecycle import replacement_cost_npv
from .system import SystemModel


class Plant:
    def __init__(self, site_cfg, mirror_cfg, receiver_cfg, cost_cfg,
                 factor_cfg):
        self.site = site_cfg
        self.mirror = mirror_cfg
        self.receiver_cfg = receiver_cfg
        self.opt = OpticalModel(site_cfg, mirror_cfg, receiver_cfg, {})
        self.wind = (WindModel(factor_cfg["wind"])
                     if factor_cfg.get("wind") else None)
        self.soiling = (SoilingModel(factor_cfg["soiling"])
                        if factor_cfg.get("soiling") else None)
        self.recv = ReceiverModel(receiver_cfg)
        self.stress = StressModel(factor_cfg.get("stress", {}))
        self.dmg = (DamageModel(factor_cfg["fatigue_curve"])
                    if factor_cfg.get("fatigue_curve") else None)
        self.cost = cost_cfg
        self.factor_cfg = factor_cfg
        self._dmg_real = None
        self.damage_exact = False   # True 时疲劳损伤绕过网格插值 (逐日精确路径)
        self._annual = None
        self._p_cap = None
        self._eval_cache = {}
        self._layout_cache = {}

    # ------------------------------------------------------------------
    def annual_solar(self, dni_source="clear_sky"):
        if self._annual is None:
            start = np.datetime64("2023-01-01T00:30")
            times = start + np.arange(8760) * np.timedelta64(1, "h")
            zen, az, el = solar_position(times, self.site["lat"],
                                         self.site["lon"])
            dni = (hottel_dni(zen, self.site.get("elev_m", 1000))
                   if dni_source == "clear_sky" else
                   (_ for _ in ()).throw(
                       NotImplementedError("实测年序列: scripts/prepare_dni.py 待写")))
            self._annual = (times, zen, az, dni)
        return self._annual

    # ------------------------------------------------------------------
    def _layout_bundle(self, design):
        """布局 + 年基准光效 (无风无积灰, sb 单独存均值). 缓存.

        提速 (2026-10-04): 年光效在系统层本就是标量, 光学求值用 2 h 子采样
        (权重在 DNI 加权比中抵消), 且 base/sb 单次核出 (annual_eta_pair)."""
        sig = hashlib.md5(repr(sorted(design.items())).encode()).hexdigest()
        if sig in self._layout_cache:
            return self._layout_cache[sig]
        times, zen, az, dni = self.annual_solar()
        sub = np.arange(0, len(dni), 2)          # 2 h 子样本
        xy = campo_layout(design, self.mirror["w"], self.mirror["h"])
        A_field = len(xy) * self.mirror["w"] * self.mirror["h"]
        base, sb_eta = self.opt.annual_eta_pair(xy, zen[sub], az[sub], dni[sub],
                                                sb_bins=24)
        bundle = {"xy": xy, "A_field": A_field, "base_eta": base,
                  "sb_factor": sb_eta / max(base, 1e-9)}
        self._layout_cache[sig] = bundle
        return bundle

    # ------------------------------------------------------------------
    def evaluate_lcoe(self, design, factors, detail=False):
        sig = hashlib.md5(repr((design, factors)).encode()).hexdigest()
        if not detail and sig in self._eval_cache:
            return self._eval_cache[sig]
        times, zen, az, dni = self.annual_solar()
        b = self._layout_bundle(design)
        xy, A_field = b["xy"], b["A_field"]
        eta_opt = b["base_eta"] * b["sb_factor"]
        penalty = 0.0

        # ---- M2 风: 散逸可用率 + 指向误差溢出比 (2h 子样本近似) ----
        v_stow, avail, sigma_w = 14.0, 1.0, 0.0
        cost_factor = 1.0
        if factors.get("wind") and self.wind:
            v_stow = design.get("v_stow", 14.0)
            v_mean = self.site.get("wind_mean_ms", 6.0)
            sigma_w = float(self.wind.sigma_wind(v_mean))
            # 可用率随 v_stow 内生 (Weibull 边际分布, Emes 2015 方法);
            # 无 weibull_k 配置时回退场址常数 (旧口径).
            if "weibull_k" in self.wind.cfg:
                avail = self.wind.availability_scalar(v_stow, v_mean)
            else:
                avail = 1.0 - self.site.get("wind_stow_frac", 0.02)
            cost_factor = self.wind.heliostat_cost_factor(v_stow)
            if sigma_w > 0:
                sub = np.arange(0, len(dni), 2)      # 2 小时间隔
                eta_w = self.opt.annual_eta(xy, zen[sub], az[sub], dni[sub],
                                            sb_bins=0, sigma_wind_mrad=sigma_w)
                eta_opt *= avail * eta_w / max(b["base_eta"], 1e-9)

        # ---- M3 积灰 ----
        if factors.get("soiling") and self.soiling:
            rho = self.soiling.reflectivity_series(len(dni), 1.0)
            eta_opt *= float(np.mean(rho)) / self.soiling.rho_clean

        # ---- M9 年能量 (含散焦截断: 超出 P_cap 的拦截功率被丢弃) ----
        P_cap = self._recv_power_cap()
        P_design = self.receiver_cfg.get("P_design_th", 300e6)
        sysm = SystemModel(self.cost,
                           tes_hours=design.get("tes_hours", 6.0)
                           if factors.get("storage") else 0.0)
        sysm.bind_field_area(A_field)
        eta_series = np.where(dni > 1, eta_opt, 0.0)
        year = sysm.simulate_year(dni, eta_series, P_design=P_design,
                                  storage_enabled=bool(factors.get("storage")),
                                  P_recv_cap=P_cap)

        # ---- M4 膜温校核: 截断后峰值工况 + 罚函数兜底 ----
        # 真实行为: 膜温逼近上限前运行方已散焦, 峰值工况按截断功率 P_cap 计;
        # 罚函数仅作兜底 (截断后仍越限的模型边缘情形, 正常不应触发).
        P_peak_inc = dni.max() * A_field * eta_opt
        step = self.recv.thermal_step(min(P_peak_inc, P_cap), P_peak_inc, 3600.0)
        t_lim = self.receiver_cfg.get("film_limit_C", 600.0)
        if step["T_film"] > t_lim + 1e-6:
            penalty += 0.02 * (step["T_film"] - t_lim) / 10.0

        # ---- M8+M10 疲劳 (设计日代理 或 真实谱, 由配置 fatigue_spectrum.mode 选择) ----
        rep_npv, D_year, n_rep = 0.0, 0.0, 0
        if factors.get("fatigue") and self.dmg:
            spec = self.factor_cfg.get("fatigue_spectrum", {})
            if spec.get("mode") == "real_surfrad":
                mdl = self._real_damage_model()
                D_year = (mdl.damage_year(A_field, eta_opt)
                          if self.damage_exact else
                          mdl.damage_interp(A_field, eta_opt))
            else:
                D_year = self._design_day_damage(xy)
            n_rep, rep_npv = replacement_cost_npv(
                D_year, receiver_cost=self.cost.get("receiver_replace_usd", 30e6))

        # ---- LCOE ----
        capex = sysm.capex(A_field, design["tower_h"], P_design, len(xy),
                           heliostat_cost_factor=cost_factor,
                           h_rec=self.receiver_cfg.get("h_rec", 0.0),
                           h_hel=self.mirror.get("h", 0.0))
        lcoe = sysm.lcoe(capex, year["E_net"], replacement_npv=rep_npv) \
            * (1.0 + penalty)
        info = {"eta_opt": eta_opt, "cap_factor": year["cap_factor"],
                "n_heliostats": len(xy), "A_field": A_field,
                "E_net": year["E_net"], "T_film_peak": step["T_film"],
                "D_year": D_year, "n_replacements": n_rep,
                "defocus_events": len(year["defocus_events"]),
                "P_recv_cap_MW": P_cap / 1e6,
                "E_dump_GWhth": year["E_dump_Wh"] / 1e9,
                "trunc_hours": year["trunc_hours"],
                "capex": capex}
        if not detail:
            self._eval_cache[sig] = (lcoe, info)
        return lcoe, info

    # ------------------------------------------------------------------
    def _recv_power_cap(self):
        """散焦截断功率上限 (仅依赖接收器配置, 缓存一次)."""
        if self._p_cap is None:
            self._p_cap = self.recv.power_cap()
        return self._p_cap

    # ------------------------------------------------------------------
    def _real_damage_model(self):
        """惰性构建真实谱损伤模型 (SURFRAD 实测瞬变谱, 见 damage_real.py).

        量级缩放: 实测谱年积分缩放到本场址 Hottel 晴天年积分, 使损伤通道
        的截断行为与系统层年能量口径自洽; 瞬变结构取自实测."""
        if self._dmg_real is None:
            from .damage_real import RealDamageModel, K_TH_CAL
            spec = self.factor_cfg.get("fatigue_spectrum", {})
            root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            data_dir = os.path.join(root, spec.get("data_dir", "data"))
            k_th = spec.get("k_th", K_TH_CAL)
            _, _, _, dni = self.annual_solar()
            hottel_int = float(np.nansum(dni))       # 逐时 W/m2 -> Wh/m2
            probe = RealDamageModel(self.receiver_cfg, self.factor_cfg,
                                    data_dir, 1.0, k_th=k_th)
            scale = hottel_int / probe.annual_dni_integral()
            m = RealDamageModel(self.receiver_cfg, self.factor_cfg,
                                data_dir, scale, k_th=k_th)
            gp = spec.get("grid_path")
            if gp:
                gp = os.path.join(root, gp)
                if os.path.exists(gp):
                    m.load_grid(gp)
            self._dmg_real = m
        return self._dmg_real

    # ------------------------------------------------------------------
    def _design_day_damage(self, xy):
        """晴日+云日 1-min 代理. 占位加速; 全分辨率年仿真待实现."""
        P_design = self.receiver_cfg.get("P_design_th", 300e6)
        A_recv = 2 * np.pi * self.receiver_cfg["r_rec"] * self.receiver_cfg["h_rec"]
        t_min = np.arange(0, 24 * 60)
        shape = np.clip(np.sin((t_min / 60.0 - 6.0) / 12.0 * np.pi), 0, 1)
        q = shape * self.receiver_cfg.get("flux_design", 600e3) * 1.4
        q *= P_design * 0.9 / max(q.max() * A_recv, 1.0)
        rng = np.random.default_rng(0)
        cloudy = rng.random(len(t_min)) < 0.02   # 约每 50 min 一次云事件
        q[cloudy] *= 0.4
        T_wall = np.empty(len(t_min))
        sigma_el = np.empty(len(t_min))
        th = self.recv.thermal_step
        st = self.stress
        for i in range(len(t_min)):
            # 新流路模型下不传 T_salt_in: 膜温/壁温按流路出口段 (565°C) 校核
            step_i = th(q[i] * A_recv, 0, 60.0)
            T_wall[i] = step_i["T_wall"]
            dT = st.dT_theta(step_i["q_flux"], step_i["h_conv"], step_i["T_salt_out"])
            sigma_el[i] = st.elastic_stress(dT, step_i["T_wall"])
        gate = self.receiver_cfg.get("stress_reset_MPa", 30.0)
        cycles = rainflow_count(sigma_el, gate=gate)
        D_f = self.dmg.fatigue_damage(
            cycles, lambda ds, m: self.stress.neuber_strain(ds, 565.0))
        D_c = self.dmg.creep_damage(
            np.full_like(T_wall, sigma_el.mean()), T_wall,
            np.full(len(t_min), 1 / 60.0))
        return (D_f + D_c) * 365.0
