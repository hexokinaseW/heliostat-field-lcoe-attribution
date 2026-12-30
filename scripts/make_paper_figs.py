"""论文插图生成: 图 2-1 框架信息流, 图 4-1 效应, 图 4-2 后悔, 图 4-3 设计迁移.

数据源: results/formal_runs_v2_combined.csv, results/effects_v2.csv,
        results/regret_v2.csv  (2026-10-05 v2: F 开为真实谱损伤口径)
输出: paper/figures/*.png (dpi 200)
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei",
                                   "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "paper", "figures")
os.makedirs(FIG, exist_ok=True)

FCOLS = ["f_wind", "f_soiling", "f_storage", "f_fatigue"]
CN = {"f_wind": "W", "f_soiling": "S", "f_storage": "T", "f_fatigue": "F"}


def cell_label(bits3):
    return "-".join("开" if b else "关" for b in bits3)


# ----------------------------------------------------------------------
# 图 2-1 框架信息流
def fig_framework():
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    ax.set_xlim(0, 10); ax.set_ylim(0, 5); ax.axis("off")

    def box(x, y, w, h, text, fc):
        ax.add_patch(mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08", fc=fc, ec="0.25", lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=10.5)

    def arrow(x1, y1, x2, y2, text="", dy=0.12):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color="0.25", lw=1.4))
        if text:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, text, ha="center",
                    fontsize=9, color="0.25")

    box(0.2, 2.0, 1.7, 1.2, "设计变量 $x$\n(表 2-1)", "#EAF2FB")
    box(2.6, 2.9, 2.1, 1.2, "光学层 M1–M3\n余弦/衰减/阴影遮挡/溢出\n风致误差·积灰", "#FDF3E3")
    box(2.6, 0.7, 2.1, 1.2, "运行层 M9\n年能量·储热状态\n散焦截断 $E_{\\mathrm{dump}}$", "#FDF3E3")
    box(5.4, 2.0, 2.1, 1.2, "热-力-寿命层 M4–M8\n膜温/热应力/rainflow\n蠕变-疲劳损伤", "#FBEAEA")
    box(8.1, 2.0, 1.7, 1.2, "经济性 M10\nCAPEX·更换折现\nLCOE", "#EAF6EA")

    arrow(1.9, 2.6, 2.6, 3.4)
    arrow(1.9, 2.6, 2.6, 1.4)
    arrow(4.7, 3.5, 5.4, 2.9)
    arrow(4.7, 1.3, 5.4, 2.3, "载荷谱 $P_{\\mathrm{recv}}(t)$", dy=-0.35)
    arrow(7.5, 2.6, 8.1, 2.6, "损伤→更换")
    # 反馈: 截断削减能量; LCOE 回馈优化器
    ax.annotate("", xy=(3.65, 1.9), xytext=(6.45, 2.0),
                arrowprops=dict(arrowstyle="-|>", color="0.45", lw=1.1,
                                linestyle="--", connectionstyle="arc3,rad=0.25"))
    ax.text(5.0, 0.15, "膜温逼近上限 → 散焦截断（内生削减 $E_y$，非罚函数）",
            ha="center", fontsize=9, color="0.45")
    # 反馈: LCOE 目标 → 顶层优化器 (沿顶部折线, 不穿过方框)
    ax.plot([8.95, 8.95, 1.05], [3.35, 4.35, 4.35], color="0.45", lw=1.1,
            ls="--")
    ax.annotate("", xy=(1.05, 3.35), xytext=(1.05, 4.35),
                arrowprops=dict(arrowstyle="-|>", color="0.45", lw=1.1,
                                linestyle="--"))
    ax.text(5.0, 4.45, "LCOE 目标函数 → 顶层差分进化（DE）", ha="center",
            fontsize=9, color="0.45")

    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_1_framework.png"), dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------
# 图 4-1 主效应与交互效应
def fig_effects():
    eff = pd.read_csv(os.path.join(ROOT, "results", "effects_v2.csv"))
    name_map = {"wind": "W 风载", "soiling": "S 积灰", "storage": "T 储热",
                "fatigue": "F 疲劳", "windxsoiling": "W×S",
                "windxstorage": "W×T", "windxfatigue": "W×F",
                "soilingxstorage": "S×T", "soilingxfatigue": "S×F",
                "storagexfatigue": "T×F"}
    eff["label"] = eff["effect"].map(name_map)
    eff["kind"] = np.where(eff["type"] == "main", "主效应", "两两交互")
    eff = eff.sort_values("value")
    colors = eff.apply(lambda r: "#C0504D" if r["kind"] == "主效应"
                       else "#9BBB59", axis=1)
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    ax.barh(eff["label"], eff["value"] * 1e3, color=colors, edgecolor="0.25",
            lw=0.6)
    for y, v in enumerate(eff["value"] * 1e3):
        ax.text(v + (0.08 if v >= 0 else -0.08), y, f"{v:+.2f}",
                va="center", ha="left" if v >= 0 else "right", fontsize=9)
    ax.axvline(0, color="0.25", lw=0.8)
    ax.set_xlabel("对最优 LCOE 的效应 ($10^{-3}$ \\$/kWh)")
    ax.set_xlim(-7.6, 2.2)
    ax.legend(handles=[mpatches.Patch(color="#C0504D", label="主效应"),
                       mpatches.Patch(color="#9BBB59", label="两两交互")],
              loc="upper left", fontsize=9, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig4_1_effects.png"), dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------
# 图 4-2 设计后悔
def fig_regret():
    r = pd.read_csv(os.path.join(ROOT, "results", "regret_v2.csv"))
    r = r[r["f_fatigue"] == 0].copy()
    r["label"] = r.apply(lambda row: cell_label(
        (row["f_wind"], row["f_soiling"], row["f_storage"])), axis=1)
    r = r.sort_values("regret_mean", ascending=False)
    x = np.arange(len(r))
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    ax.bar(x, r["regret_mean"] * 1e3, yerr=(r["regret_max"] - r["regret_mean"])
           * 1e3, capsize=3, color="#4F81BD", edgecolor="0.25", lw=0.6,
           error_kw=dict(lw=1, ecolor="0.25"))
    for xi, v in zip(x, r["regret_mean"] * 1e3):
        ax.text(xi, v + 0.25, f"{v:.1f}", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(r["label"], fontsize=9)
    ax.set_xlabel("因子组合（W-S-T）")
    ax.set_ylabel("设计后悔 $R(\\omega)$ ($10^{-3}$ \\$/kWh)")
    ax.set_ylim(0, 9.6)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig4_2_regret.png"), dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------
# 图 4-3 设计迁移 (2x2 面板)
def fig_migration():
    df = pd.read_csv(os.path.join(ROOT, "results", "formal_runs_v2_combined.csv"))
    g = (df[df["f_fatigue"] == 0].groupby(FCOLS[:3])
         .agg(H=("tower_h", "mean"), N=("n_heliostats", "mean"),
              eta=("eta_opt", "mean"), cf=("cap_factor", "mean"),
              v=("v_stow", "mean"), tes=("tes_hours", "mean")))
    g = g.reset_index()
    g["label"] = g.apply(lambda row: cell_label(
        (row["f_wind"], row["f_soiling"], row["f_storage"])), axis=1)
    order = ["关-关-关", "关-开-关", "关-关-开", "关-开-开",
             "开-关-关", "开-开-关", "开-关-开", "开-开-开"]
    g["o"] = g["label"].map({k: i for i, k in enumerate(order)})
    g = g.sort_values("o")
    x = np.arange(len(g))
    panels = [("H", "最优塔高 $H_{\\mathrm{t}}^*$ (m)", "#4F81BD", None),
              ("N", "最优镜子数 $N_{\\mathrm{hel}}^*$ (面)", "#9BBB59", None),
              ("eta", "年均光效 $\\eta_{\\mathrm{opt}}$", "#C0504D", None),
              ("cf", "容量因子 CF", "#8064A2", None)]
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 5.6), sharex=True)
    for ax, (col, title, color, _) in zip(axes.flat, panels):
        vals = g[col] * (100 if col == "eta" else 1)
        ax.bar(x, vals, color=color, edgecolor="0.25", lw=0.6)
        ax.set_title(title, fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels(g["label"], fontsize=8, rotation=30)
        ax.grid(axis="y", alpha=0.3)
    axes.flat[2].set_ylabel("%")
    fig.suptitle("最优设计随因子组合的迁移（W-S-T，5 种子均值）", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(FIG, "fig4_3_migration.png"), dpi=200)
    plt.close(fig)


fig_framework(); fig_effects(); fig_regret(); fig_migration()
print("已生成:", sorted(os.listdir(FIG)))
