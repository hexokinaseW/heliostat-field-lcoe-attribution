"""SURFRAD Level-1 分钟级数据加载 + 物理量列自动识别.

SURFRAD 一级数据为 定宽文本, 每行: 年 月 日 时 分 + 若干 (值, QC) 对.
官方 README 未随数据提供时的列识别策略:
  - 解析所有 (值,QC) 对, 对每个候选列用晴天 Hottel DNI 包络做匹配,
    与理论 DNI 相关性最高的列判为直射 (DNI);
    GHI 列为同时满足正午高值且 ≈ DNI*cos(zen) 的列.
  - 时区: SURFRAD 时间戳为 UTC.
QC 约定: flag=0 为正常值, 其余置 NaN.
"""
import numpy as np
import pandas as pd
from .sun import solar_position, hottel_dni

QC_OK = 0


def load_surfrad_month(path):
    """加载单月文件 -> DataFrame (UTC 时间索引 + 原始列 v0..vN, flag0..)."""
    rows, times = [], []
    with open(path, "r", errors="ignore") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 12:
                continue
            if parts[0].startswith(("1", "2")) and len(parts[0]) == 4 \
                    and parts[1].isdigit():
                y, mo, d, h, mi = map(int, parts[:5])
                nums = parts[6:]  # parts[5]=秒/时角占位, parts[6:] 为 (值,QC) 对
                rows.append(nums)
                times.append(np.datetime64(f"{y:04d}-{mo:02d}-{d:02d}"
                                           f"T{h:02d}:{mi:02d}", "m"))
    n_pairs = max(len(r) for r in rows) // 2
    vals = np.full((len(rows), n_pairs), np.nan)
    for i, r in enumerate(rows):
        for j in range(min(n_pairs, len(r) // 2)):
            try:
                if int(r[2 * j + 1]) == QC_OK:
                    vals[i, j] = float(r[2 * j])
            except (ValueError, IndexError):
                continue
    df = pd.DataFrame(vals, columns=[f"v{j}" for j in range(n_pairs)],
                      index=pd.DatetimeIndex(times, tz="UTC"))
    return df


def identify_dni_ghi(df, lat, lon, elev_m):
    """返回 (dni_col, ghi_col, r_dni). 用晴天包络匹配."""
    zen, az, el = solar_position(df.index.values, lat, lon)
    dni_cs = hottel_dni(zen, elev_m)
    best, best_r = None, -1
    for col in df.columns:
        v = df[col].values
        m = np.isfinite(v) & (zen < 85) & (v > 50)
        if m.sum() < 1000:
            continue
        r = np.corrcoef(v[m], dni_cs[m])[0, 1]
        if r > best_r:
            best_r, best = r, col
    dni_col = best
    # GHI: 高相关且幅值接近 DNI*cos(zen)
    best_g, best_e = None, np.inf
    for col in df.columns:
        if col == dni_col:
            continue
        v = df[col].values
        m = np.isfinite(v) & (zen < 85) & (dni_cs > 200)
        if m.sum() < 1000:
            continue
        pred = df[dni_col].values[m] * np.cos(np.radians(zen[m]))
        e = np.nanmean(np.abs(v[m] - pred)) / max(np.nanmean(pred), 1)
        if e < best_e:
            best_e, best_g = e, col
    return dni_col, best_g, best_r


def load_year(dat_dir, station_prefix="dra", year="23", **site):
    """加载全年并返回 (DataFrame[DNI, GHI], meta)."""
    import glob, os
    frames = []
    files = sorted(glob.glob(os.path.join(dat_dir, f"{station_prefix}{year}*.dat")))
    if not files:
        raise FileNotFoundError(dat_dir)
    for fp in files:
        frames.append(load_surfrad_month(fp))
    df = pd.concat(frames)
    dni_col, ghi_col, r = identify_dni_ghi(df, site["lat"], site["lon"],
                                           site.get("elev_m", 1000))
    out = pd.DataFrame({"DNI": df[dni_col], "GHI": df[ghi_col]})
    meta = {"dni_col": dni_col, "ghi_col": ghi_col, "r_dni_cs": float(r),
            "n_minutes": len(df)}
    return out, meta
