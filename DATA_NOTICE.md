# Data notice

## SURFRAD minute-level DNI (`data/dra23*.dat`, `data/SURFRAD_README.txt`)

Source: NOAA Global Monitoring Laboratory, SURFace RADiation (SURFRAD) budget
network, Desert Rock station ( Nevada, USA), year 2023.
- Public U.S. government data; redistribution with attribution is permitted.
- Citation: NOAA/GML SURFRAD Network, https://gml.noaa.gov/grad/surfrad/
- Files `dra23DDD.dat` use the year-day (DDD = Julian day) naming; the
  minute-resolution `direct_n` field is parsed by
  `cspattr/damage_real.py::read_surfrad_day` (the legacy parser in
  `cspattr/dataio.py` does not handle this format).

## Mendeley dataset (not redistributed)

The tube-wall temperature field used by `paper_submission/crosscheck_stress_fem.py`
is published by Laporte-Azcué et al. on Mendeley Data (CC BY 4.0),
doi:10.17632/wx8v593ky2.1. Download `temperatures.mat` from that DOI into
`paper_submission/refs/`; do not redistribute it inside this repository.
