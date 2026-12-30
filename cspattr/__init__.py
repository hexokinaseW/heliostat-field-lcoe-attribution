"""cspattr — 定日镜场 LCOE 归因研究与蠕变-疲劳寿命模型包.

模块映射（对应规格书 v0.1）:
    sun.py      太阳位置 (NOAA 近似) + Hottel 晴天 DNI
    layout.py   Campo 径向交错镜场生成
    optical.py  M1 光学层: 余弦/衰减/遮挡/溢出/通量图
    wind.py     M2 风载层: 指向误差 + 散逸策略
    soiling.py  M3 积灰层: 反射率衰减与清洗
    receiver.py M4 接收器热层: 膜温/壁温
    stress.py   M5+M6 热应力 + Neuber 弹塑性修正
    fatigue.py  M7+M8 rainflow(应力复位) + Miner/Robinson/ASME-NH
    lifecycle.py M10 寿命→更换成本 NPV
    system.py   M9 系统层: 年能量 + TES 约束 + LCOE (含 PySAM 适配桩)
    optimize.py 单目标 DE 优化器 + 设计变量编码
    experiment.py 2^k 因子归因实验
    dataio.py   SURFRAD 分钟级数据加载 + 列自动识别
"""

__version__ = "0.1.0"
