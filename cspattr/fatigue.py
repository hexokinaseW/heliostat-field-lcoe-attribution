"""M7+M8 rainflow 计数 (应力复位) 与蠕变-疲劳损伤累积.

M7: ASTM E1049 四点法 rainflow, 在转折点提取时带滞回门限 gate (应力复位):
    应力幅低于 gate 的微小波动被滤除, 对应"两次云遮间应力已充分松弛
    不构成疲劳循环"的 reconsolidation 概念 (Becht 2011 / UC3M 口径).

M8: 损伤模型
- 疲劳: D_f = Σ n_j/N_j,  log10 N = A - B*log10(Δε_in[%])   (ASME III-NH
  设计疲劳曲线的双对数线性化; A,B 按合金与温度分档, 占位参数待标定)
- 蠕变: Robinson 时间分数  D_c = Σ Δt_k/t_R(σ_k, T_k)
  t_R = 10^(a0 - a1*log10(σ_MPa) + a2*1000/(T_K))  (Larson-Miller 型拟合占位)
- 交互: ASME III-NH / RCC-MR 线性求和  D = D_f + D_c ≤ D_allow
  (保守包络 D_allow=1; 双线性 D-图留作标定后升级)
"""
import numpy as np


# ----------------------------------------------------------------------
# M7 rainflow
# ----------------------------------------------------------------------
def turning_points(series, gate=0.0):
    """提取转折点序列, 应用滞回门限 (应力复位)."""
    x = np.asarray(series, dtype=float)
    tp = [x[0]]
    for v in x[1:]:
        if abs(v - tp[-1]) >= gate:
            tp.append(v)
        else:
            tp[-1] = (tp[-1] + v) / 2.0  # 门限内波动并入当前点
    # 去除单调段中间点
    out = [tp[0]]
    for v in tp[1:]:
        if len(out) >= 2 and (out[-1] - out[-2]) * (v - out[-1]) > 0:
            out[-1] = v
        else:
            out.append(v)
    return np.array(out)


def rainflow_count(series, gate=0.0):
    """ASTM E1049 四点法. 返回循环表 ndarray: [range, mean, count]."""
    x = turning_points(series, gate)
    stack = []
    cycles = []
    for v in x:
        stack.append(v)
        while len(stack) >= 3:
            X = abs(stack[-2] - stack[-3])
            Y = abs(stack[-1] - stack[-2])
            if X >= Y:
                rng = Y
                mean = 0.5 * (stack[-2] + stack[-1])
                cycles.append([rng, mean, 1.0])
                last = stack[-1]
                stack.pop(); stack.pop(); stack.pop()
                stack.append(last)
            else:
                break
    # 残余: 首尾配对计半循环
    n = len(stack)
    for i in range(n - 1):
        cycles.append([abs(stack[i + 1] - stack[i]),
                       0.5 * (stack[i] + stack[i + 1]), 0.5])
    return np.array(cycles) if cycles else np.zeros((0, 3))


# ----------------------------------------------------------------------
# M8 损伤
# ----------------------------------------------------------------------
class DamageModel:
    def __init__(self, cfg):
        # cfg: {"fatigue": {"A": 2.4, "B": 1.2},   # log10 N = A - B*log10(de%)
        #       "creep": {"a0": 30.0, "a1": 12.0, "a2": -25.0},
        #       "D_allow": 1.0, "creep_T_threshold_C": 480.0}
        self.cfg = cfg

    def N_fatigue(self, deps_in, T_C=565.0):
        """允许循环次数. deps_in: 非弹性应变幅 (无量纲)."""
        A = self.cfg["fatigue"]["A"]
        B = self.cfg["fatigue"]["B"]
        dep = np.maximum(deps_in * 100.0, 1e-6)  # %
        return 10.0 ** (A - B * np.log10(dep))

    def t_rupture(self, sigma_MPa, T_K):
        """蠕变持久寿命 (h)."""
        cr = self.cfg["creep"]
        s = np.maximum(sigma_MPa, 1.0)
        return 10.0 ** (cr["a0"] - cr["a1"] * np.log10(s) + cr["a2"] * 1000.0 / T_K)

    def fatigue_damage(self, cycles, deps_fn):
        """cycles: rainflow 输出; deps_fn(range_MPa, mean_MPa)->deps_in."""
        if len(cycles) == 0:
            return 0.0
        D = 0.0
        for rng, mean, n in cycles:
            ds_el = rng  # 应力幅取全幅 (保守)
            deps = deps_fn(ds_el, mean)
            D += n / self.N_fatigue(deps)
        return D

    def creep_damage(self, sigma_MPa, T_C, dt_h):
        """Robinson 时间分数; 低于温度阈值不计蠕变."""
        T = np.asarray(T_C)
        mask = T >= self.cfg.get("creep_T_threshold_C", 480.0)
        if not np.any(mask):
            return 0.0
        t_r = self.t_rupture(np.asarray(sigma_MPa)[mask], T[mask] + 273.15)
        return float(np.sum(np.asarray(dt_h)[mask] / t_r))

    def total(self, D_f, D_c):
        D = D_f + D_c
        return D, D <= self.cfg.get("D_allow", 1.0)
