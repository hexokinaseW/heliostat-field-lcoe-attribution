"""v2 归因分析: 合并 F 关(旧) + F 开(新, 真实谱损伤), 重算效应与设计迁移,
K_th 灵敏度. 输出:
  results/formal_runs_v2_combined.csv  80 行合并表 (论文口径)
  results/effects_v2.csv               主效应/交互
  results/fatigue_v2_summary.json      论文用汇总数字
"""
import json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cspattr.experiment import FACTOR_NAMES, compute_effects
from cspattr.damage_real import RealDamageModel
from cspattr.sun import solar_position, hottel_dni
from cspattr.lifecycle import replacement_cost_npv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cfg = lambda n: json.load(open(f"{ROOT}/config/{n}.json", encoding="utf-8"))

old = pd.read_csv(f"{ROOT}/results/formal_runs.csv")
new = pd.read_csv(f"{ROOT}/results/formal_runs_fatigue_v2.csv")

# 精确修正: (1) 边界翻转的 7 个 run 已有逐日精确重跑, 直接替换;
# (2) 其余 F 开 run 用精确损伤解析修正 lcoe/D_year/n_replacements.
exact_fp = f"{ROOT}/results/formal_runs_fatigue_v2_exact.csv"
fac_d, recv_cfg, site = cfg("factors_default"), cfg("receiver_default"), cfg("site_dunhuang")
from cspattr.sun import solar_position, hottel_dni
from cspattr.damage_real import RealDamageModel
from cspattr.lifecycle import replacement_cost_npv
times = np.datetime64("2023-01-01T00:30") + np.arange(8760)*np.timedelta64(1,"h")
zen,_,_ = solar_position(times, site["lat"], site["lon"])
scale = float(np.nansum(hottel_dni(zen, site["elev_m"])))
probe = RealDamageModel(recv_cfg, fac_d, f"{ROOT}/data", 1.0)
scale /= probe.annual_dni_integral()
dmg_exact = RealDamageModel(recv_cfg, fac_d, f"{ROOT}/data", scale)
pv_f = sum(1/1.07**y for y in range(1, 31))

if os.path.exists(exact_fp):
    ex = pd.read_csv(exact_fp)
    keys = ["f_wind","f_soiling","f_storage","f_fatigue","seed"]
    new = new.merge(ex[keys], on=keys, how="left", indicator=True)
    n_replaced = (new["_merge"] == "both").sum()
    mask = new["_merge"] == "both"
    new = new[mask == False]  # noqa: E712 留下未被替换的, 替换行追加在后
    new = pd.concat([new.drop(columns=["_merge"]), ex], ignore_index=True)
    print(f"精确重跑替换 {n_replaced} 行")
# 其余行解析修正
for idx in new.index:
    r = new.loc[idx]
    key = (r.f_wind, r.f_soiling, r.f_storage, r.f_fatigue, r.seed)
    if os.path.exists(exact_fp):
        if ((ex.f_wind==key[0])&(ex.f_soiling==key[1])&(ex.f_storage==key[2])
                &(ex.seed==key[4])).any():
            continue   # 已是精确行
    D_ex = dmg_exact.damage_year(r.A_field, r.eta_opt)
    n_old, npv_old = replacement_cost_npv(r.D_year, receiver_cost=18e6)
    n_new_, npv_new = replacement_cost_npv(D_ex, receiver_cost=18e6)
    denom = r.E_net * pv_f / 1000.0
    new.loc[idx, "lcoe"] = r.lcoe - npv_old/denom + npv_new/denom
    new.loc[idx, "D_year"] = D_ex
    new.loc[idx, "n_replacements"] = n_new_
print("F 开行已全部修正为精确损伤口径")

off = old[old.f_fatigue == 0].copy()
comb = pd.concat([off, new], ignore_index=True)
assert len(comb) == 80 and comb[["f_wind","f_soiling","f_storage","f_fatigue","seed"]].drop_duplicates().shape[0] == 80
comb.to_csv(f"{ROOT}/results/formal_runs_v2_combined.csv", index=False)

eff = compute_effects(comb)
eff.to_csv(f"{ROOT}/results/effects_v2.csv", index=False)
print("=== 主效应/交互 (v2) ===")
print(eff.to_string(index=False))

# 同格种子一致性
g = comb.groupby(["f_wind","f_soiling","f_storage","f_fatigue"])["lcoe"]
print("\n同格 5 种子 LCOE sd 最大:", g.std().max())

# F 开 vs F 关 设计迁移 (同 W-S-T 格子对比)
print("\n=== F 开/关最优设计对比 (5 种子均值) ===")
piv = comb.groupby(["f_wind","f_soiling","f_storage","f_fatigue"]).agg(
    lcoe=("lcoe","mean"), tower=("tower_h","mean"), nhel=("n_heliostats","mean"),
    A=("A_field","mean"), D=("D_year","mean"), nrep=("n_replacements","mean"),
    eta=("eta_opt","mean")).reset_index()
for wst in [(0,0,0),(0,0,1),(0,1,0),(0,1,1),(1,0,0),(1,0,1),(1,1,0),(1,1,1)]:
    a = piv[(piv.f_wind==wst[0])&(piv.f_soiling==wst[1])&(piv.f_storage==wst[2])]
    r0 = a[a.f_fatigue==0].iloc[0]; r1 = a[a.f_fatigue==1].iloc[0]
    print(f"WST={wst}: LCOE {r0.lcoe:.4f}->{r1.lcoe:.4f} ({(r1.lcoe-r0.lcoe):+.4f}) | "
          f"N_hel {r0.nhel:.0f}->{r1.nhel:.0f} | A {r0.A/1e4:.1f}->{r1.A/1e4:.1f}万m2 | "
          f"n_rep {r0.nrep:.1f}->{r1.nrep:.1f} | D {r1.D:.2e}")

# ---- K_th 灵敏度 (全开格 5 个新最优解, 精确损伤) ----
fac, recv_cfg, site = cfg("factors_default"), cfg("receiver_default"), cfg("site_dunhuang")
times = np.datetime64("2023-01-01T00:30") + np.arange(8760)*np.timedelta64(1,"h")
zen,_,_ = solar_position(times, site["lat"], site["lon"])
scale = float(np.nansum(hottel_dni(zen, site["elev_m"])))
probe = RealDamageModel(recv_cfg, fac, f"{ROOT}/data", 1.0)
scale /= probe.annual_dni_integral()

pv_f = sum(1/1.07**y for y in range(1, 31))
sens = {}
allon = new[(new.f_wind==1)&(new.f_soiling==1)&(new.f_storage==1)]
for K in (1.15, 1.20, 1.25):
    m = RealDamageModel(recv_cfg, fac, f"{ROOT}/data", scale, k_th=K)
    Ls, lc = [], []
    for r in allon.itertuples(index=False):
        D = m.damage_year(r.A_field, r.eta_opt)
        n_rep, npv = replacement_cost_npv(D, receiver_cost=18e6)
        # 从 v2 lcoe 中剥离旧更换项再加新项
        n_old, npv_old = replacement_cost_npv(r.D_year, receiver_cost=18e6)
        base = r.lcoe - npv_old/(r.E_net*pv_f/1000.0)
        lc.append(base + npv/(r.E_net*pv_f/1000.0))
        Ls.append(1.0/D)
    sens[str(K)] = dict(L=[round(x,1) for x in Ls],
                        lcoe=[round(x,5) for x in lc],
                        lcoe_mean=float(np.mean(lc)))
    print(f"\nK_th={K}: 全开格 L={['%.1f'%x for x in Ls]}, "
          f"LCOE 均值 {np.mean(lc):.4f}")

summary = dict(
    me={r.effect: r.value for r in eff[eff.type=="main"].itertuples()},
    int_={r.effect: r.value for r in eff[eff.type=="interaction"].itertuples()},
    kth_sensitivity=sens,
)
json.dump(summary, open(f"{ROOT}/results/fatigue_v2_summary.json","w"),
          ensure_ascii=False, indent=1)
print("\n已写 formal_runs_v2_combined.csv / effects_v2.csv / fatigue_v2_summary.json")
