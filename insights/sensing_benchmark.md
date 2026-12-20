# Sensing performance under process variations

A silicon ring is biased by fabricated sidewall offsets. Each valid layout
is solved in FDFD and in FDTD at cladding index 1.33 and 1.34. Sensitivity
is Δλ/Δn. The figure of merit is S divided by the linewidth λ/Q.

## Setup

- Ring radius 2.0 μm, width 450 nm, grid 25 nm.
- Design cladding n = 1.33, index step Δn = 0.01.
- Process corners: eroded / nominal / dilated at ±20 nm.
- Monte Carlo: 6 normal sidewall offsets.
- The resonance nearest 1550 nm is tracked by field overlap so a bias step does not hop to another azimuthal order.

## Nominal sensor

- Wavelength 1547.35 nm FDFD, 1547.35 nm FDTD.
- Sensitivity 144.0 nm/RIU FDFD, 143.8 nm/RIU FDTD.
- FOM 174.8 FDFD, 183.1 FDTD.
- Loaded Q 1878 FDFD, 1970 FDTD.

## Corners

| Corner | Offset (nm) | λ FDFD (nm) | S FDFD | S FDTD | FOM FDFD | FOM FDTD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| eroded | -20.0 | 1565.72 | 925.2 | 925.2 | 4379.1 | 4446.4 |
| nominal | 0.0 | 1547.35 | 144.0 | 143.8 | 174.8 | 183.1 |
| dilated | 20.0 | 1583.88 | 592.0 | 592.0 | 1330.9 | 1319.4 |

## Stability

- Sensitivity FDFD: mean 399.7 nm/RIU, std 325.9, worst relative move from nominal 567.8%.
- FOM FDFD: mean 1413.7, std 1923.5, worst relative move from nominal 3018.4%.
- FDTD vs FDFD sensitivity: mean relative gap 0.09%, max 0.15%.

## Files

- `sensing_benchmark.json` — corners, Monte Carlo rows, and stability summaries
- `sensing_sensitivity.svg` — sensitivity versus sidewall offset
- `sensing_fom.svg` — figure of merit versus sidewall offset

Reproduce with `backend/.venv/bin/python sensing_benchmark.py` from `backend`.
