"""吞吐基准: 单 wave 种群 (pop=15, n_jobs=17) 150 次评估计时."""
import os, sys, time
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
          "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(v, "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run_formal import EvalFn, _get
from cspattr.optimize import differential_evolution

if __name__ == "__main__":
    for bits in [(0, 0, 0, 0), (1, 1, 1, 1)]:
        _, space, _ = _get(bits)
        t0 = time.time()
        z, f, hist = differential_evolution(EvalFn(bits), space, budget=150,
                                            pop_size=15, seed=0, n_jobs=17)
        dt = time.time() - t0
        print(f"cell={bits}: 150 evals in {dt:.0f}s -> "
              f"{dt / 150 * 1000:.0f} ms/eval, best={f:.4f}", flush=True)
