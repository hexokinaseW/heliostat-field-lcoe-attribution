"""2^k 因子归因实验.

每个格子 = (因子组合, 随机种子) 一次完整优化; 产出:
- results.csv: x*, LCOE*, cap_factor, 更换次数 ...
- effects.csv: 主效应 / 交互效应 (对 LCOE* 与关键设计变量)
- regret.csv: 简化设计在全物理模型下的重评估 (设计后悔)

未运行: 需 evaluate_fn 通过 plant.evaluate_lcoe(z, factors) 注入
(见 scripts/run_experiment.py).
"""
import itertools
import json
import numpy as np
import pandas as pd

FACTOR_NAMES = ["wind", "soiling", "storage", "fatigue"]


def generate_cells(n_seeds=5):
    """返回 DataFrame: 每行一个 (combo, seed)."""
    rows = []
    for bits in itertools.product([0, 1], repeat=len(FACTOR_NAMES)):
        factors = dict(zip(FACTOR_NAMES, bits))
        for seed in range(n_seeds):
            rows.append({**{f"f_{k}": v for k, v in factors.items()},
                         "seed": seed})
    return pd.DataFrame(rows)


def compute_effects(results):
    """主效应与两两交互 (以 LCOE* 为例; 对设计变量同理).

    results: DataFrame 需含 f_wind..f_fatigue, seed, lcoe.
    """
    out = []
    y = results.groupby([f"f_{k}" for k in FACTOR_NAMES])["lcoe"].mean()
    for k in FACTOR_NAMES:
        on = y[[idx for idx in y.index if idx[FACTOR_NAMES.index(k)] == 1]].mean()
        off = y[[idx for idx in y.index if idx[FACTOR_NAMES.index(k)] == 0]].mean()
        out.append({"effect": k, "type": "main", "value": on - off})
    for a, b in itertools.combinations(FACTOR_NAMES, 2):
        ia, ib = FACTOR_NAMES.index(a), FACTOR_NAMES.index(b)
        both = y[[i for i in y.index if i[ia] == 1 and i[ib] == 1]].mean()
        a_only = y[[i for i in y.index if i[ia] == 1 and i[ib] == 0]].mean()
        b_only = y[[i for i in y.index if i[ia] == 0 and i[ib] == 1]].mean()
        none_ = y[[i for i in y.index if i[ia] == 0 and i[ib] == 0]].mean()
        out.append({"effect": f"{a}x{b}", "type": "interaction",
                    "value": both - a_only - b_only + none_})
    return pd.DataFrame(out)


if __name__ == "__main__":
    cells = generate_cells(n_seeds=5)
    cells.to_csv("cells_template.csv", index=False)
    print(f"已生成 {len(cells)} 个实验格子模板 -> cells_template.csv")
