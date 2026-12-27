# Sensing performance under process variations

A silicon ring is biased by fabricated sidewall offsets. Each valid layout
is solved in FDFD and in FDTD at cladding index 1.33 and 1.34. Sensitivity
is Δλ/Δn. The figure of merit is S divided by the linewidth λ/Q.

## Setup

- Ring radius 2.0 μm, width 450 nm, grid 10 nm.
- Design cladding n = 1.33, index step Δn = 0.01.
- Process corners: eroded / nominal / dilated at ±20 nm.
- Monte Carlo: 6 normal sidewall offsets.
- The resonance nearest 1550 nm is tracked by field overlap so a bias step does not hop to another azimuthal order.

## Nominal sensor

- Wavelength 1543.46 nm FDFD, 1543.46 nm FDTD.
- Sensitivity 43.4 nm/RIU FDFD, 43.7 nm/RIU FDTD.
- FOM 51.2 FDFD, 51.7 FDTD.
- Loaded Q 1821 FDFD, 1827 FDTD.

## Corners

| Corner | Offset (nm) | λ FDFD (nm) | S FDFD | S FDTD | FOM FDFD | FOM FDTD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| eroded | -20.0 | 1483.00 | 50.3 | 50.5 | 59.6 | 59.6 |
| nominal | 0.0 | 1543.46 | 43.4 | 43.7 | 51.2 | 51.7 |
| dilated | 20.0 | 1596.13 | 37.8 | 38.7 | 44.5 | 45.3 |

## Stability

- Sensitivity FDFD: mean 43.6 nm/RIU, std 4.8, worst relative move from nominal 20.0%.
- FOM FDFD: mean 51.5, std 5.8, worst relative move from nominal 20.5%.
- FDTD vs FDFD sensitivity: mean relative gap 1.10%, max 2.40%.

## Files

- `sensing_benchmark.json` — corners, Monte Carlo rows, and stability summaries
- `sensing_sensitivity.svg` — sensitivity versus sidewall offset
- `sensing_fom.svg` — figure of merit versus sidewall offset

Reproduce with `backend/.venv/bin/python sensing_benchmark.py` from `backend`.
