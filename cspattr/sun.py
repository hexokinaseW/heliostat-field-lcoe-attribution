"""太阳位置 (NOAA 近似算法) 与 Hottel 晴天 DNI.

精度: 太阳位置约 0.01° 量级 (0.17 mrad), 对光效评估足够;
溢出项对太阳方向误差更敏感, 如需亚 mrad 精度可后续替换为 SPA.
"""
import numpy as np

DEG = np.pi / 180.0


def solar_position(times_utc, lat_deg, lon_deg):
    """返回 (天顶角, 方位角, 高度角) 单位为度.

    times_utc: numpy datetime64 array (UTC) 或标量.
    方位角约定: 从正北顺时针 (0=北, 90=东), 与 SURFRAD/NSRDB 一致.
    """
    t = np.atleast_1d(np.asarray(times_utc, dtype="datetime64[m]"))
    # 年内分 (fractional year, rad)
    doy = (t - t.astype("datetime64[Y]")).astype(float) + 1.0
    minutes_utc = (t.astype("datetime64[m]") -
                   t.astype("datetime64[D]")).astype(float)
    gamma = 2.0 * np.pi / 365.0 * (doy - 1.0 + (minutes_utc / 60.0 - 12.0) / 24.0)
    # 均时差 (min) 与赤纬 (rad), NOAA 公式
    eqtime = 229.18 * (0.000075 + 0.001868 * np.cos(gamma)
                       - 0.032077 * np.sin(gamma)
                       - 0.014615 * np.cos(2 * gamma)
                       - 0.040849 * np.sin(2 * gamma))
    decl = (0.006918 - 0.399912 * np.cos(gamma) + 0.070257 * np.sin(gamma)
            - 0.006758 * np.cos(2 * gamma) + 0.000907 * np.sin(2 * gamma)
            - 0.002697 * np.cos(3 * gamma) + 0.001480 * np.sin(3 * gamma))
    hour_utc = minutes_utc / 60.0
    time_offset = eqtime + 4.0 * lon_deg - 60.0 * 0.0  # UTC 基准
    tst = hour_utc * 60.0 + time_offset              # 真太阳时 (min)
    ha = (tst / 4.0 - 180.0) * DEG                   # 时角
    lat = lat_deg * DEG
    cos_zen = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(ha)
    cos_zen = np.clip(cos_zen, -1.0, 1.0)
    zenith = np.arccos(cos_zen)
    # 方位角 (NOAA)
    az = (np.arctan2(np.sin(ha), np.cos(ha) * np.sin(lat) - np.tan(decl) * np.cos(lat))
          / DEG)
    az = np.mod(az + 180.0, 360.0)
    return zenith / DEG, az, 90.0 - zenith / DEG


def hottel_dni(zenith_deg, elev_m, climate="midlatitude_summer", pressure_mbar=None):
    """Hottel (1976) 晴天直射辐照度 W/m2, 用于列识别与合成晴天序列.

    climate ∈ {tropical_summer, midlatitude_summer, midlatitude_winter,
               subarctic_summer, subarctic_winter}
    """
    r = {"tropical_summer": (0.95, 0.98, 1.02),
         "midlatitude_summer": (0.97, 0.99, 1.02),
         "midlatitude_winter": (1.03, 1.01, 1.00),
         "subarctic_summer": (0.99, 0.99, 1.01),
         "subarctic_winter": (1.06, 1.01, 0.98)}[climate]
    A = elev_m / 1000.0
    a0 = 0.4237 - 0.00821 * (6.0 - A) ** 2
    a1 = 0.5055 + 0.00595 * (6.5 - A) ** 2
    k = 0.2711 + 0.01858 * (2.5 - A) ** 2
    a0, a1, k = a0 * r[0], a1 * r[1], k * r[2]
    z = np.asarray(zenith_deg, dtype=float) * DEG
    cz = np.clip(np.cos(z), 0.02, None)
    tau_b = a0 + a1 * np.exp(-k / cz)
    if pressure_mbar is None:
        pressure_mbar = 1013.25 * (1.0 - 2.2558e-5 * elev_m) ** 5.256
    dni = 1353.0 * tau_b * np.asarray(pressure_mbar) / 1013.25
    dni = np.where(z < 90.0 * DEG, np.maximum(dni, 0.0), 0.0)
    return dni
