"""M10 寿命 -> 更换成本 NPV.

寿命 L = 1/D_year (年) -> 30 年寿期内更换次数 -> 折现成本进 LCOE.
"""
import numpy as np


def replacement_cost_npv(D_year, plant_life_y=30.0, receiver_cost=30e6,
                         discount=0.07, first_receiver_in_capex=True):
    """返回 (更换次数, 折现总成本现值).

    D_year: 年损伤速率 (1/年). 更换成本默认不含首台 (已入 CAPEX).
    """
    if D_year <= 0:
        return 0, 0.0
    L = 1.0 / D_year
    if D_year <= 0 or L >= plant_life_y:
        return 0, 0.0
    n_rep = min(int(np.ceil(plant_life_y / L)) - 1, int(plant_life_y) - 1)
    npv = sum(receiver_cost / (1 + discount) ** (k * L)
              for k in range(1, n_rep + 1))
    return n_rep, npv
