"""单条件寻优: 全因子 (wind+soiling+storage+fatigue) 下 DE 最优设计.

授权范围: 用户 2026-10-04 任务 2 明确要求的"某个特定条件下的最优化设计",
非全规模正式计算 (16 格子 x 5 种子仍待命).

实现要点:
- n_jobs>1 时 Windows spawn 要求目标函数可 pickle: 模块级 eval_design,
  worker 进程首次调用时惰性构建 Plant (各自持有独立缓存).
- DE 每代向 --hist 追加断点, 超时中断后可从末行恢复 best_z.

用法: python scripts/optimal_design.py [--budget 480] [--pop 24] [--n-jobs 12]
"""
import argparse, json, os, sys, time

# 多进程下限制每 worker 的 BLAS 线程, 避免 18 核超额订阅
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cspattr.plant import Plant
from cspattr.optimize import DesignSpace, differential_evolution

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FACTORS = {"wind": 1, "soiling":1, "storage": 1, "fatigue": 1}

_PLANT = None
_SPACE = None


def _get_plant():
    global _PLANT, _SPACE
    if _PLANT is None:
        cfg = lambda n: json.load(open(f"{ROOT}/config/{n}.json",
                                       encoding="utf-8"))
        _PLANT = Plant(cfg("site_dunhuang"), cfg("mirror_default"),
                       cfg("receiver_default"), cfg("costs_default"),
                       cfg("factors_default"))
        _SPACE = DesignSpace({"wind": True, "soiling": True,
                              "storage": True, "fatigue": True})
    return _PLANT, _SPACE


def eval_design(z):
    plant, space = _get_plant()
    return plant.evaluate_lcoe(space.decode(z), FACTORS)[0]


def detail(design, label):
    plant, _ = _get_plant()
    lcoe, info = plant.evaluate_lcoe(design, FACTORS, detail=True)
    row = {"label": label, "lcoe": lcoe,
           **{k: (float(v) if isinstance(v, (int, float, np.floating))
                  else v) for k, v in info.items() if k != "defocus_events"},
           **design}
    print(f"[{label}] LCOE={lcoe:.4f} $/kWh, eta={info['eta_opt']*100:.1f}%, "
          f"CF={info['cap_factor']*100:.1f}%, n={info['n_heliostats']}, "
          f"A={info['A_field']/1e4:.1f}万m2, E_net={info['E_net']/1e9:.0f} GWh, "
          f"E_dump={info['E_dump_GWhth']:.1f} GWhth, T_film={info['T_film_peak']:.0f}C, "
          f"D_year={info['D_year']:.2e}, CAPEX={info['capex']/1e6:.0f}M$")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=480)
    ap.add_argument("--pop", type=int, default=24)
    ap.add_argument("--n-jobs", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hist", default=f"{ROOT}/paper/opt_single_hist.jsonl")
    ap.add_argument("--out", default=f"{ROOT}/paper/opt_single_result.json")
    args = ap.parse_args()

    # Gemasolar 实际工程参照 (Sener 官方: 2650x115 m2, 塔 140 m, TES 15 h)
    gema = {"tower_h": 140.0, "r_min": 60.0, "radial_mult": 1.4,
            "azim_mult": 1.6, "n_heliostats": 2650, "v_stow": 14.0,
            "tes_hours": 15.0}
    rows = [detail(gema, "Gemasolar 参照 (本模型口径)")]

    _, space = _get_plant()
    t0 = time.time()
    z_best, f_best, hist = differential_evolution(
        eval_design, space, budget=args.budget, pop_size=args.pop,
        seed=args.seed, n_jobs=args.n_jobs, history_path=args.hist)
    dt = time.time() - t0
    d_best = space.decode(z_best)
    d_best = {k: (int(v) if k == "n_heliostats" else float(v))
              for k, v in d_best.items()}
    print(f"[DE] budget={args.budget} n_jobs={args.n_jobs}: "
          f"LCOE*={f_best:.4f}, 耗时 {dt:.0f}s")
    rows.append(detail(d_best, "DE 最优 (全因子单条件)"))

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"factors": FACTORS, "budget": args.budget,
                   "pop": args.pop, "seed": args.seed, "n_jobs": args.n_jobs,
                   "elapsed_s": dt, "best_design": d_best,
                   "best_lcoe": f_best, "history": hist, "rows": rows},
                  f, ensure_ascii=False, indent=2)
    print(f"[DE] 结果已写入 {args.out}")


if __name__ == "__main__":
    main()
