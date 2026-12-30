"""M2 风载层: 指向误差与散逸策略.

两个作用通道:
1) 指向误差: sigma_wind(v) 分段线性查表 -> 注入 M1 的 sigma_tot -> 溢出损失.
2) 散逸/降出力: v > v_stow 时镜子退出 -> 可用率损失; 且产生"散焦事件",
   作为 M7 载荷谱的瞬变输入 (事件列表返回给系统层).

参数来源 (标定依据, 详见规格书 §3):
- 指向误差-风速关系: University of Adelaide / HelioCon 风载系列 (Emes et al.
  Solar Energy 2015/2020; NLR 报告). 默认表为占位, 需按选定文献标定.
- v_stow 成本权衡: 散逸风速 20->10 m/s 可降结构成本约 40% (Adelaide),
  该关系以 cost_factor(v_stow) 进入 CAPEX.
"""
import numpy as np


class WindModel:
    def __init__(self, cfg):
        # cfg: {"points": [[v, sigma_mrad], ...], "v_stow": m/s 或 "design_var": true,
        #       "stow_cost_curve": [[v_stow, cost_factor], ...], "weibull_k": 2.0}
        self.cfg = cfg
        self.points = np.array(cfg.get("points", [[0, 0.0], [10, 0.5], [20, 2.0]]))
        # 方向 2026-10-04 修正: 低散逸风速 -> 结构更便宜 (Emes et al. 2015:
        # 20->10 m/s 降成本 40%); 旧配置方向写反, 是 v_stow 顶界的第二原因.
        self.cost_curve = np.array(cfg.get(
            "stow_cost_curve", [[6, 0.48], [8, 0.52], [10, 0.60],
                                [15, 0.91], [20, 1.00]]))

    def sigma_wind(self, v):
        return np.interp(v, self.points[:, 0], self.points[:, 1])

    def availability(self, v, v_stow):
        """返回 (可用率时序, 散焦事件索引). v 为风速时序."""
        up = v < v_stow
        # 事件: 从可用变为不可用的上升沿 (骤降 -> 热冲击)
        edges = np.where(np.diff(up.astype(int)) == -1)[0]
        return up.astype(float), edges

    def availability_scalar(self, v_stow, v_mean, k=None):
        """散逸可用率标量: 场址风速 Weibull 分布下 v < v_stow 的时间比例.

        A(v_stow) = 1 - exp(-(v_stow/c)^k),  c = v_mean / Gamma(1+1/k).
        方法同 Emes et al. 2015 (Solar Energy 115:441-451): 把 DNI 时序映射到
        风速 Weibull 分布上. 假设昼间风速分布与全天边际分布相同 (标量口径).
        """
        from math import gamma, exp
        k = float(k if k is not None else self.cfg.get("weibull_k", 2.0))
        c = v_mean / gamma(1.0 + 1.0 / k)
        return 1.0 - exp(-((v_stow / c) ** k))

    def heliostat_cost_factor(self, v_stow):
        return float(np.interp(v_stow, self.cost_curve[:, 0],
                               self.cost_curve[:, 1]))
