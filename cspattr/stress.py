"""M5+M6 热应力与弹塑性修正.

M5 热弹性应力 (解析口径, UC3M/Laporte-Azcué 低成本模型思想):
    sigma_el = K_th * E(T)*alpha(T)*ΔT_theta/(1-nu) + sigma_pressure
  K_th 为几何/集中系数 (焊缝, 弯管), 需 FEM 文献标定, 默认占位值.

M6 Neuber 规则:
    Δσ·Δε = (Δσ_el)^2/E   联立 Ramberg-Osgood 循环曲线
    Δε = Δσ/E + (Δσ/K')^(1/n')
  二分法求解 Δσ, 得非弹性应变幅 Δε_in.
"""
import numpy as np


# Haynes 230 弹性模量与平均线膨胀系数 (官方数据表插值)
# 来源: Haynes International H-230 brochure; E 为动态/静态模量典型值,
# alpha 为 25°C 至 T 的平均线膨胀系数. 2026-10-04 替换原 Alloy 617 占位线性式.
_E_TABLE = np.array([  # (T_°C, E_GPa)
    (25, 211), (100, 207), (200, 202), (300, 196), (400, 190),
    (500, 184), (600, 177), (700, 171), (800, 164), (900, 157),
    (1000, 150)])
_ALPHA_TABLE = np.array([  # (T_°C, alpha_1e-6/K, mean 25->T)
    (100, 12.7), (200, 13.0), (300, 13.3), (400, 13.7), (500, 14.0),
    (600, 14.4), (700, 14.8), (800, 15.2), (900, 15.7), (1000, 16.1)])


def _E_haynes230(T_C):
    return float(np.interp(T_C, _E_TABLE[:, 0], _E_TABLE[:, 1])) * 1e9  # Pa


def _alpha_haynes230(T_C):
    return float(np.interp(T_C, _ALPHA_TABLE[:, 0],
                           _ALPHA_TABLE[:, 1])) * 1e-6  # 1/K


class StressModel:
    def __init__(self, cfg):
        # cfg: {"K_th": 1.0, "nu": 0.31, "Kp": 900e6, "np_": 0.15,
        #       "sigma_pressure_MPa": 8.0}
        self.cfg = cfg

    def elastic_stress(self, dT_theta, T_wall, q_flux=None):
        """周向热应力 (MPa). dT_theta: 管周向温差 K."""
        c = self.cfg
        E = _E_haynes230(T_wall)
        alpha = _alpha_haynes230(T_wall)
        sigma_th = c.get("K_th", 1.0) * E * alpha * dT_theta / (1.0 - c.get("nu", 0.31))
        return sigma_th / 1e6 + c.get("sigma_pressure_MPa", 8.0)

    def dT_theta(self, q_flux, h_conv, T_salt):
        """由局部通量估计周向温差: 前表面受照-背阴的截面温差."""
        # ΔT ≈ q'' * δ / k * (2/π) 量级; 经 K_th 统一标定
        delta = self.cfg.get("tube_wall_m", 0.0012)   # UC3M V4 壁厚 1.2 mm
        k_wall = self.cfg.get("k_wall", 20.4)         # Haynes 230 @600°C
        return q_flux * delta / k_wall * (2 / np.pi)

    def neuber_strain(self, dsigma_el_MPa, T_C):
        """Neuber 修正 -> 非弹性应变幅 (无量纲)."""
        c = self.cfg
        E = _E_haynes230(T_C)
        s_el = dsigma_el_MPa * 1e6
        Kp, np_ = c.get("Kp", 900e6), c.get("np_", 0.15)

        def ramberg_osgood(ds):
            return ds / E + (ds / Kp) ** (1.0 / np_)

        # 解 ds*eps = s_el^2/E
        lo, hi = 0.0, s_el * 5
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            f = mid * ramberg_osgood(mid) - s_el ** 2 / E
            if f > 0:
                hi = mid
            else:
                lo = mid
        ds = 0.5 * (lo + hi)
        eps_in = ramberg_osgood(ds) - ds / E
        return eps_in
