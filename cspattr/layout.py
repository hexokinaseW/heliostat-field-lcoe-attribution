"""Campo 径向交错镜场布局生成 (简化口径).

设计变量通过 design dict 传入, 供优化器编码:
    n_heliostats 目标镜子数 (可选, 给定则按功率需求截断)
    r_min, r_max 场区内外半径 (m)
    dm             镜子特征尺寸 (m), 径向间距基准
    radial_mult    径向间距乘子 (Campo ΔR = dm*(1.44/tan α - 1.5) 的缩放)
    azim_mult      周向间距乘子 (碰撞安全裕度)
    offset         奇偶环错开角 (rad)
"""
import numpy as np


def campo_layout(design, mirror_w, mirror_h):
    """返回 (N,2) 镜子中心坐标数组 (x, y), 塔在原点."""
    dm = design.get("dm", max(mirror_w, mirror_h))
    r_min = design["r_min"]
    r_max = design.get("r_max", 6.0 * design["tower_h"])
    radial_mult = design.get("radial_mult", 1.0)
    azim_mult = design.get("azim_mult", 1.0)
    offset = design.get("offset", 0.25 * np.pi)
    # 设计太阳高度角: 环半径越大, 参考高度角越低 (Campo 思想)
    pts = []
    r = r_min
    ring = 0
    while r <= r_max:
        alpha = np.degrees(np.arctan2(design["tower_h"], r))
        alpha = np.clip(alpha, 8.0, None)          # 防止 tan 发散
        dR = dm * (1.44 / np.tan(np.radians(alpha)) - 1.5) * radial_mult
        dR = max(dR, 1.05 * dm)                    # 最小间距保证
        # 碰撞约束: 周向弧长 >= azim_mult * (镜子宽 + 间隙)
        n_az = max(1, int(2 * np.pi * r / (azim_mult * mirror_w)))
        phi0 = offset if ring % 2 else 0.0
        phi = phi0 + 2 * np.pi * np.arange(n_az) / n_az
        pts.append(np.column_stack([r * np.cos(phi), r * np.sin(phi)]))
        r += dR
        ring += 1
    xy = np.vstack(pts)
    if design.get("n_heliostats") and len(xy) > design["n_heliostats"]:
        # 按到塔距离优先保留 (光效通常随距离递减, 简化截断)
        order = np.argsort(np.hypot(xy[:, 0], xy[:, 1]))
        xy = xy[order[: design["n_heliostats"]]]
    return xy


def collision_free(xy, mirror_w, mirror_h, min_gap=1.0):
    """快速碰撞检查 (粗筛): 返回违反间距的镜子索引对数."""
    from scipy.spatial import cKDTree
    dm = np.hypot(mirror_w, mirror_h) + min_gap
    tree = cKDTree(xy)
    pairs = tree.query_pairs(dm)
    return len(pairs)
