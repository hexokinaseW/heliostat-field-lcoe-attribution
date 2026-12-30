# csp_field_attr — 定日镜场 LCOE 归因研究工程

## 这是什么

支撑论文《简化的代价：物理效应归因视角下的定日镜场-接收器协同设计优化》的
代码与数据工程。核心思想：风载/积灰/储能约束/蠕变-疲劳四个物理效应作为因子，
用 2^4 因子设计量化它们对 LCOE 最优设计的**主效应与交互效应**。

## 目录

```
cspattr/            Python 包 (M1-M10 模块, 见各文件 docstring)
config/             场址/镜子/接收器/成本/因子参数 (JSON, 可复现)
data/               SURFRAD 分钟级观测 (Desert Rock 2023, 1-min DNI)
scripts/            验证脚本 (V1 光学, V6 rainflow) 与实验主入口
paper/              论文初稿
results/            (运行后生成) 实验结果 CSV
```

## 快速开始 (尚未运行过, 见 HANDOFF.md)

```bash
pip install -r requirements.txt

# 1) 验证光学层 (分钟级, 轻量)
python scripts/validate_v1_optical.py

# 2) 验证 rainflow (秒级)
python scripts/validate_v6_rainflow.py

# 3) 跑归因实验 (重: 16 格子 x 5 种子 x 1500 次评估, 先估时)
python scripts/run_experiment.py --n_seeds 5 --budget 1500
```

## 重要约定

- 所有标注 `CALIBRATE` 的参数为占位值, 标定清单见规格书 §14;
- 优化内环的疲劳评估用"设计日代理", 全分辨率年仿真只用于最终解验证
  (`evaluate_lcoe(detail=True)` 路径, 待实现);
- 阴影遮挡为几何近似, 精度以 SolarPILOT 对拍为准 (V1)。
