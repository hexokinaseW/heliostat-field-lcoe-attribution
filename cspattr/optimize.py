"""设计变量编码 + 差分进化 (DE) 单目标优化器.

支持并行种群评估 (n_jobs>1, multiprocessing; Windows 需在 __main__ 保护下调用).
"""
import numpy as np

BOUNDS = {
    # 2026-10-04 放宽: 塔成本改指数模型后 tower_h 不再需要收边界;
    # n_heliostats 上界对齐 Crescent Dunes 10347; tes_hours 上界对齐
    # Atacama-1 17.5 h; r_min 下界放宽至 30 m (近塔排).
    "tower_h": (80.0, 300.0),
    "r_min": (30.0, 250.0),
    "radial_mult": (0.9, 2.0),
    "azim_mult": (1.0, 2.2),
    "n_heliostats": (500, 12000),
    "v_stow": (8.0, 20.0),
    "tes_hours": (0.0, 18.0),
}

_EVAL_FN = None  # 并行 worker 全局句柄


def _init_worker(fn):
    global _EVAL_FN
    _EVAL_FN = fn


def _eval_remote(z):
    return _EVAL_FN(z)


class DesignSpace:
    """按启用的因子生成有序设计变量名与边界."""

    def __init__(self, factors):
        self.names = ["tower_h", "r_min", "radial_mult", "azim_mult",
                      "n_heliostats"]
        if factors.get("wind"):
            self.names.append("v_stow")
        if factors.get("storage"):
            self.names.append("tes_hours")
        self.lo = np.array([BOUNDS[n][0] for n in self.names])
        self.hi = np.array([BOUNDS[n][1] for n in self.names])

    def decode(self, z):
        z = np.clip(z, self.lo, self.hi)
        d = {n: v for n, v in zip(self.names, z)}
        d["n_heliostats"] = int(round(d["n_heliostats"]))
        return d

    def sample(self, rng):
        return self.lo + (self.hi - self.lo) * rng.random(len(self.names))


def differential_evolution(evaluate_fn, space, budget=1500, pop_size=24,
                           seed=0, F=0.8, CR=0.7, n_jobs=1,
                           history_path=None):
    """最小化 evaluate_fn(z)->float. 返回 (best_z, best_f, history).

    history_path: 若给定, 每代向该文件追加一行 JSON 断点
    {"gen", "best_f", "best_z"}, 供超时/中断后恢复最优解."""
    import json as _json
    rng = np.random.default_rng(seed)
    dim = len(space.lo)
    pool = None
    if n_jobs > 1:
        from multiprocessing import Pool
        pool = Pool(n_jobs, initializer=_init_worker, initargs=(evaluate_fn,))

    def eval_batch(Z):
        if pool:
            return np.array(pool.map(_eval_remote, [np.asarray(z) for z in Z]))
        return np.array([evaluate_fn(z) for z in Z])

    def checkpoint(gen, pop_, fit_):
        if not history_path:
            return
        i = int(np.argmin(fit_))
        with open(history_path, "a", encoding="utf-8") as f:
            f.write(_json.dumps({"gen": gen, "best_f": float(fit_[i]),
                                 "best_z": [float(v) for v in pop_[i]]}) + "\n")

    try:
        pop = np.array([space.sample(rng) for _ in range(pop_size)])
        fit = eval_batch(pop)
        hist = [float(fit.min())]
        checkpoint(0, pop, fit)
        for _ in range(budget // pop_size):
            trials = []
            for i in range(pop_size):
                idx = [j for j in range(pop_size) if j != i]
                a, b, c = pop[rng.choice(idx, 3, replace=False)]
                mutant = np.clip(a + F * (b - c), space.lo, space.hi)
                cross = rng.random(dim) < CR
                trials.append(np.where(cross, mutant, pop[i]))
            f_trial = eval_batch(trials)
            better = f_trial < fit
            pop[better] = np.asarray(trials)[better]
            fit[better] = f_trial[better]
            hist.append(float(fit.min()))
            print(f"    DE gen {len(hist)}: best={fit.min():.4f}", flush=True)
            checkpoint(len(hist), pop, fit)
    finally:
        if pool:
            pool.close()
            pool.join()
    best = int(np.argmin(fit))
    return pop[best], float(fit[best]), hist
