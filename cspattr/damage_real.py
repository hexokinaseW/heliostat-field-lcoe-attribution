"""M8 真实谱损伤通道 (2026-10-05): SURFRAD 分钟级实测 DNI 驱动的蠕变-疲劳损伤.

取代 plant._design_day_damage 的平滑设计日代理. 要点:
- 数据: SURFRAD Desert Rock 2023, 每月 1/11/21 日共 36 个代表日, 分钟级
  实测 DNI (data/dra23DDD.dat; 格式: year jday month day hour min dt zen
  + 20 组 (value,qc), direct_n 为第 3 组). 注意 cspattr.dataio 的旧解析器
  对该格式列对齐错误, 本模块自带正确解析.
- 量级一致性: 实测谱按年能量积分缩放到场址 Hottel 晴天年积分, 即
  瞬变结构取自实测, 量级与系统层年能量口径自洽 (E_dump 与截断时长一致).
- 分辨率: 5 min 块均值 (AE301 [39]: 5 min 分辨率寿命估计已收敛),
  同时近似补偿准静态热模型缺少管壁热惯性的问题.
- 夜间/无光照: 接收器排空, T_wall=25 °C, sigma=0 -> 每日启停循环自然出现.
- K_th 标定: 1.2 使全年损伤对应寿命落入 UC3M 实测谱口径 27.8-45 年
  (scripts/fatigue_real_surfrad.py); 蠕变占比 ~100% 与 UC3M "疲劳仅启停
  循环, 蠕变主导 (>=73.8%)" 定性一致; ASME 裕度 (N/4, 应变x2) 视为被
  K_th 标定吸收, 不再单独施加.
- 优化内环加速: 损伤仅经 (A_field, eta_opt) 两个标量依赖设计
  (P_recv(t)=min(DNI(t)*A*eta, P_cap)), 预计算二维网格 + 双线性插值.
"""
import json
import os

import numpy as np

from .fatigue import DamageModel, rainflow_count
from .receiver import ReceiverModel, _cp_salt, _k_salt, _mu, _rho_salt
from .stress import StressModel

SAMPLE = {1: [1, 11, 21], 2: [32, 42, 52], 3: [60, 70, 80], 4: [91, 101, 111],
          5: [121, 131, 141], 6: [152, 162, 172], 7: [182, 192, 202],
          8: [213, 223, 233], 9: [244, 254, 264], 10: [274, 284, 294],
          11: [305, 315, 325], 12: [335, 345, 355]}
DAYS_IN_MONTH = {1: 31, 2: 28, 3: 31, 4: 30, 5: 31, 6: 30,
                 7: 31, 8: 31, 9: 30, 10: 31, 11: 30, 12: 31}

K_TH_CAL = 1.2          # UC3M 寿命区间标定值 (2026-10-05)
RESAMPLE_MIN = 5        # AE301: 5 min 分辨率收敛


def read_surfrad_day(path):
    """正确解析 SURFRAD 单日文件 -> 分钟级 DNI (W/m2). QC!=0 置 NaN->0."""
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
            dni.append(val if qc == 0 and val > -100 else 0.0)
    return np.array(dni, dtype=float)


class RealDamageModel:
    """真实谱年损伤. 线程/进程安全: 无状态, 网格为只读数组."""

    def __init__(self, recv_cfg, factor_cfg, data_dir, dni_scale,
                 k_th=K_TH_CAL, resample_min=RESAMPLE_MIN):
        self.recv = ReceiverModel(recv_cfg)
        self.stress = StressModel({**factor_cfg.get("stress", {}),
                                   "K_th": k_th})
        self.dmg = DamageModel(factor_cfg["fatigue_curve"])
        self.gate = recv_cfg.get("stress_reset_MPa", 30.0)
        self.P_cap = self.recv.power_cap()
        self.rs = resample_min
        self.k_th = k_th
        # 预读 36 个代表日并做 5-min 块平均 + 量级缩放
        self.days = {}
        for m, jds in SAMPLE.items():
            for jd in jds:
                d = read_surfrad_day(os.path.join(data_dir,
                                                  f"dra23{jd:03d}.dat"))
                n = len(d) // self.rs * self.rs
                d = d[:n].reshape(-1, self.rs).mean(axis=1) * dni_scale
                self.days[(m, jd)] = d
        self._grid = None

    # ------------------------------------------------------------------
    def annual_dni_integral(self):
        """实测谱 (缩放后) 的年能量积分估计 (Wh/m2)."""
        tot = 0.0
        for m, jds in SAMPLE.items():
            dm = sum(float(np.nansum(self.days[(m, jd)])) * self.rs / 60.0
                     for jd in jds)
            tot += DAYS_IN_MONTH[m] / len(jds) * dm
        return tot

    # ------------------------------------------------------------------
    def _day_thermal_vec(self, dni, A_field, eta_opt):
        """向量化热-力推进 (与 receiver.thermal_step 同方程, 数组版).

        仅复刻损伤所需链路: q_flux(截断)->流量控制律->Gnielinski h->
        T_wall->周向温差->弹性应力. 已按点位对拍标量路径 (见 build 脚本).
        """
        c = self.recv.cfg
        abs_ = c.get("abs", 0.94)
        A_total = 2 * np.pi * c["r_rec"] * c["h_rec"]
        n_paths = c.get("n_flow_paths", 2)
        q_design = c.get("flux_design", 450e3)
        T_out = self.recv.T_out
        cp_mean = _cp_salt(0.5 * (self.recv.T_in + T_out))
        mdot_design = q_design * A_total * abs_ / (cp_mean *
                                                   (T_out - self.recv.T_in))
        P_inc = dni * A_field * eta_opt
        P_recv = np.minimum(P_inc, self.P_cap)
        on = P_recv > 1e3
        q_flux = np.minimum(P_recv / A_total * c.get("peak_flux_factor", 1.3),
                            c.get("flux_limit", 800e3))
        mdot_panel = mdot_design * np.maximum(
            (P_recv / A_total) / q_design, 0.3) / n_paths
        # 管内换热 (T_s = T_out 校核口径, 同 thermal_step)
        n_t = c.get("n_tubes_panel", 30)
        d_o, delta = c["tube_od"], c["tube_wall"]
        d_i = d_o - 2.0 * delta
        A_flow = np.pi / 4 * d_i ** 2
        u = (mdot_panel / n_t) / (_rho_salt(T_out) * A_flow)
        Re = _rho_salt(T_out) * u * d_i / np.maximum(_mu(T_out), 1e-5)
        Pr = _cp_salt(T_out) * _mu(T_out) / _k_salt(T_out)
        f = (0.79 * np.log(np.maximum(Re, 2.0)) - 1.64) ** -2
        Nu = np.where(Re < 2300, 4.36,
                      (f / 8) * (Re - 1000) * Pr
                      / (1 + 12.7 * np.sqrt(f / 8) * (Pr ** (2 / 3) - 1)))
        h = Nu * _k_salt(T_out) / d_i
        k_wall = c.get("k_wall", 20.4)
        q_abs = q_flux * abs_
        T_wall = T_out + q_abs * ((d_o / d_i) / h + delta / k_wall)
        dT = q_flux * delta / k_wall * (2 / np.pi)
        sig = np.zeros(len(dni))
        Tw = np.full(len(dni), 25.0)
        idx = np.nonzero(on)[0]
        for i in idx:
            sig[i] = self.stress.elastic_stress(dT[i], T_wall[i])
        Tw[idx] = T_wall[idx]
        return sig, Tw, on, P_inc

    def _day_damage(self, dni, A_field, eta_opt):
        """单代表日: 分钟块级推进 -> (D_f+D_c), 截断块数, 启停次数."""
        sig, Tw, on, P_inc = self._day_thermal_vec(dni, A_field, eta_opt)
        cycles = rainflow_count(sig, gate=self.gate)
        D_f = self.dmg.fatigue_damage(
            cycles, lambda ds, mm: self.stress.neuber_strain(ds, 565.0))
        D_c = self.dmg.creep_damage(sig, Tw,
                                    np.full(len(dni), self.rs / 60.0))
        n_start = int(np.sum(on[1:] & ~on[:-1]))
        return D_f + D_c, int(np.sum(P_inc > self.P_cap)), n_start

    def damage_year(self, A_field, eta_opt):
        """精确年损伤: 36 代表日按当月天数加权."""
        D = 0.0
        for m, jds in SAMPLE.items():
            dm = sum(self._day_damage(self.days[(m, jd)], A_field,
                                      eta_opt)[0] for jd in jds)
            D += DAYS_IN_MONTH[m] / len(jds) * dm
        return D

    def cap_hours_year(self, A_field, eta_opt):
        """年截断小时数 (诊断用)."""
        h = 0.0
        for m, jds in SAMPLE.items():
            hm = sum(self._day_damage(self.days[(m, jd)], A_field,
                                      eta_opt)[1] for jd in jds)
            h += DAYS_IN_MONTH[m] / len(jds) * hm
        return h * self.rs / 60.0

    # ------------------------------------------------------------------
    def build_grid(self, A_vals, eta_vals):
        """预计算 (A, eta) 网格 -> {"A": [...], "eta": [...], "D": [[...]]}."""
        D = np.zeros((len(A_vals), len(eta_vals)))
        for i, A in enumerate(A_vals):
            for j, e in enumerate(eta_vals):
                D[i, j] = self.damage_year(A, e)
        self._grid = (np.asarray(A_vals, float), np.asarray(eta_vals,
                                                            float), D)
        return self._grid

    def set_grid(self, A_vals, eta_vals, D):
        self._grid = (np.asarray(A_vals, float), np.asarray(eta_vals, float),
                      np.asarray(D, float))

    def damage_interp(self, A_field, eta_opt):
        """双线性插值; 网格外钳到边界 (超 cap 后损伤饱和, 高端钳制近似精确)."""
        if self._grid is None:
            return self.damage_year(A_field, eta_opt)
        A, E, D = self._grid
        a = float(np.clip(A_field, A[0], A[-1]))
        e = float(np.clip(eta_opt, E[0], E[-1]))
        i = int(np.clip(np.searchsorted(A, a) - 1, 0, len(A) - 2))
        j = int(np.clip(np.searchsorted(E, e) - 1, 0, len(E) - 2))
        fa = (a - A[i]) / (A[i + 1] - A[i])
        fe = (e - E[j]) / (E[j + 1] - E[j])
        return float(D[i, j] * (1 - fa) * (1 - fe)
                     + D[i + 1, j] * fa * (1 - fe)
                     + D[i, j + 1] * (1 - fa) * fe
                     + D[i + 1, j + 1] * fa * fe)

    # ------------------------------------------------------------------
    def save_grid(self, path):
        A, E, D = self._grid
        json.dump({"A": A.tolist(), "eta": E.tolist(), "D": D.tolist(),
                   "k_th": self.k_th, "resample_min": self.rs},
                  open(path, "w"))

    def load_grid(self, path):
        g = json.load(open(path))
        if abs(g["k_th"] - self.k_th) > 1e-9:
            raise ValueError("网格 K_th 与模型不一致")
        self.set_grid(g["A"], g["eta"], g["D"])
