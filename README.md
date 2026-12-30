# The cost of simplification: heliostat field–receiver co-design attribution

Code and data supporting the manuscript

> Jingkai Wang, *"The cost of simplification: attributing the physical effects
> that matter in heliostat field–receiver co-design optimization"*, submitted to
> *Renewable Energy* (2026).

## What this is

A nested heliostat field–receiver–storage design-optimization framework with a
2^4 full-factorial attribution experiment: wind load, mirror soiling, thermal
storage capacity, and receiver creep–fatigue lifetime are toggled as factors,
and their main effects, two-factor interactions, and design regret on the
optimal LCOE are quantified (16 factor combinations × 5 random seeds ×
identical-budget differential evolution).

- `cspattr/` — Python package with the model modules M1–M10 (optics, wind,
  soiling, receiver thermal, stress, rainflow counting, damage accumulation,
  system economics, optimizer glue).
- `config/` — site / heliostat / receiver / cost / factor parameters (JSON).
- `data/` — SURFRAD minute-level measured DNI (Desert Rock, 2023; 36
  representative days) driving the fatigue damage channel. See
  `DATA_NOTICE.md` for source and redistribution terms.
- `scripts/` — experiment runners and validation scripts, including
  `run_formal.py`, `run_formal_fatigue2.py`, `run_regret_v2.py`,
  `scan_kp_np.py` (Ramberg–Osgood placeholder-parameter sweep),
  `fatigue_real_surfrad.py` (measured-spectrum damage channel).
- `results/` — the CSV/JSON outputs behind all manuscript tables and figures.
- `paper/` — manuscript draft (Chinese) and figures.
- `paper_submission/` — the plane-strain FEM cross-section verification
  (`crosscheck_stress_fem.py` + console log `crosscheck_stress_fem.log`) and
  the figure-generation script for the English manuscript.

## Quick start

```bash
pip install -r requirements.txt

python scripts/validate_v6_rainflow.py     # seconds: rainflow unit test
python scripts/scan_kp_np.py               # minutes: K'/n' sensitivity sweep
python paper_submission/crosscheck_stress_fem.py   # FEM cross-section check
```

The full factorial experiment (80 optimizations) is reproduced by
`scripts/run_formal.py` (fatigue-off cells) and `scripts/run_formal_fatigue2.py`
(fatigue-on cells), then merged by `scripts/analyze_v2.py`; design regret by
`scripts/run_regret_v2.py`. See the in-code docstrings and the manuscript for
the experimental design.

## External datasets used but not redistributed here

- Tube-wall temperature fields of Laporte-Azcué et al. (Solar Energy
  2020;195:355–368), used for the FEM cross-check: Mendeley Data,
  doi:10.17632/wx8v593ky2.1 — download `temperatures.mat` from that DOI into
  `paper_submission/refs/` to run `crosscheck_stress_fem.py`.

## License

Code: MIT (see `LICENSE`). Data: see `DATA_NOTICE.md`.

Contact: Jingkai Wang, Zhejiang University — 13969625696@163.com
