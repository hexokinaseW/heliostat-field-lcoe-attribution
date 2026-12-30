"""M3 积灰层: 反射率衰减与清洗排程 (向量化).

rho(t) = rho_clean * (1 - r_s)^((t - t_last_clean)/24h)
"""
import numpy as np


class SoilingModel:
    def __init__(self, cfg):
        self.r_s = cfg.get("rate_per_day", 0.003)
        self.rho_clean = cfg.get("rho_clean", 0.95)
        self.interval = cfg.get("clean_interval_days", 14)

    def reflectivity_series(self, n_steps, dt_hours, schedule=None):
        """返回长度 n_steps 的反射率时序."""
        if schedule is None:
            period = max(1, int(self.interval * 24 / dt_hours))
            # 向量化: 距上次清洗的时长
            t = np.arange(n_steps)
            dt_days = (t % period) * dt_hours / 24.0
        else:
            t = np.arange(n_steps)
            last = np.zeros(n_steps, dtype=int)
            mark = np.zeros(n_steps, dtype=bool)
            mark[list(schedule)] = True
            # 前向填充最近清洗时刻
            idx = np.where(mark, t, 0)
            last = np.maximum.accumulate(idx)
            dt_days = (t - last) * dt_hours / 24.0
        return self.rho_clean * (1.0 - self.r_s) ** dt_days
