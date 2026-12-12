# Coupled inverse-design benchmark

Inverse design, foundry brushes, and the silicon Lorentz pole run in one loop.
The compact ring model supplies loaded Q, extinction, and κ. The brush penalty
is inside the gap update. Each recorded design turns that iteration's coupler
density into the permittivity both solvers use.

## Unit tests

Ran `test_inverse.py`, `test_mfs_brush.py`, and `test_dispersive_resonance.py` before the coupled loop.
27 tests, all passed, 0.564 s in the unittest timer (0.812 s wall clock).

## Setup

- Foundry minimum feature 150 nm. Grid 25 nm. Circular brush radius 3 px, enforced width 150 nm. Notch cut 25 nm. Brush smoothing β = 8.
- Coupler length locked at 4 μm and ring radius locked at 10 μm, so the gap is the coupling knob. κ target 0.42. That target sits near a 120 nm gap, which is below the foundry rule.
- Start: gap 80 nm, violation amplitude 1 (a 36 nm rib and a 90 nm sidewall notch).
- Brush weight 111.110, chosen so the gap sweep's minimum of optical loss plus the weighted penalty is at 200 nm.
- Adam gap step 0.018 in scaled coordinates (about 8.1 nm). The weighted loss has a ridge between the κ well near 120 nm and the foundry basin near 180 nm, so the gap step is allowed to climb it. Violation amplitude step 0.14, accepted only when it lowers the loss. 20 iterations.

## Convergence

Coupled loop: loss 3.7822 → 1.9199.
Lowest loss is 1.9129 at iteration 18.
90% of the drop from the start to that lowest loss is in hand at iteration 14 (54.71 s).
Wall time 76.62 s, of which the Lorentz pair averages 3305 ms per call.

Unconstrained loop (brush weight 0): lowest loss 0.0010 at iteration 5 (20.89 s), endpoint loss 0.0669. Wall time 72.61 s.
The table below uses the lowest-loss iterate of each arm. Histories are in `coupled_benchmark.json`.

## Sensor metrics and fabrication

| Metric | Initial | Coupled selected | Unconstrained selected |
| --- | ---: | ---: | ---: |
| Gap (nm) | 80.00 | 174.32 | 118.56 |
| Violation amplitude | 1 | 0.02 | 1 |
| κ | 0.898 | 0.101 | 0.433 |
| κ error | 0.478 | 0.319 | 0.013 |
| Loaded Q | 462.00 | 10160 | 1949 |
| Extinction (dB) | 0.0185 | 0.489 | 0.0908 |
| Circular width penalty | 0.00372 | 0.00254 | 0.00371 |
| Circular gap penalty | 0.00656 | 0.00289 | 0.00619 |
| Notch penalty | 0.0121 | 0.00661 | 0.013 |
| Total brush penalty | 0.0224 | 0.012 | 0.0229 |

Sub-resolution rib and notch penalized: yes.
Width penalty 0.0037 → 0.0025, notch 0.0121 → 0.0066, amplitude 1.00 → 0.02.
With the rib and notch removed, the sweep near 170 nm has width penalty 0.0025 and notch penalty 0.0070. That floor is the smooth edge of the legal guides.
Illegal gap penalized: yes.
Gap penalty 0.0066 → 0.0029. Coupled gap 174.3 nm (meets 150 nm). Unconstrained gap 118.6 nm (misses 150 nm).

Tradeoff against the unconstrained κ match: opening the gap to satisfy the brush
moves κ from 0.433 to 0.101 (target 0.42).
Loaded Q goes from 1949 to 10160 because the ring is less strongly coupled.
Extinction goes from 0.09 dB to 0.49 dB.
Both designs stay over-coupled relative to the ring's round-trip loss, so the extinction stays low; critical coupling on this 4 μm coupler wants a still wider gap.

## Lorentz pole across both solvers

The permittivity is the coupler raster (96×112 at 25 nm): void is ε = 1 and
silicon is ε∞ = 7.768, with the fill fraction weighting the catalog
Lorentz pole (`si`, Δε = 4.31, ω0 = 6.020e+15 rad/s).
FDFD and the FDTD auxiliary update see that same array. The first layout takes
the TMz mode nearest the compact-model ring wavelength; later layouts keep
that mode by overlap. Loaded Q in the table above is still the compact ring model.

- FDFD Q 2674.0, FDTD corrected Q 2690.2, mean relative difference 8.399e-03 (max 2.971e-02).
- Mean relative wavelength difference 1.643e-06. Worst FDTD fit residual 1.240e-07.
- Live FDFD wavelength is 7.91 nm longer than the same mode with permittivity frozen at ω = 0.
- Initial layout 1546.14 nm, coupled selected 1525.88 nm, unconstrained selected 1549.60 nm. The coupled arm's wavelength moves 20.57 nm while the gap and the violations change.
- Silicon energy fraction 0.37 on the initial layout and 0.68 on the coupled selection (compact ring 1550.25 nm).
- At the ring resonance the same pole gives ε = 12.2610 + 0.0071 i.
- 21 calls on the coupled arm, mean 3305 ms, sum 69.40 s.

## Layouts

Gold is silicon, navy is void. Propagation is horizontal and the coupler gap is the vertical opening. The rib is the short vertical mark on the left.

![Initial layout, 80 nm gap and violation amplitude 1](layout_initial.png)

![Coupled layout at the lowest-loss iteration](layout_coupled.png)

![Unconstrained layout at the lowest-loss iteration](layout_unconstrained.png)

![Loss versus iteration](convergence.svg)

![Gap and κ versus iteration](gap_kappa.svg)

![Optical loss and brush penalty versus gap, violation amplitude 0](sweep.svg)

## Files

- `coupled_benchmark.json` — full histories, the gap sweep, and the Lorentz records
- `history.csv` — one row per iteration of each arm

Reproduce with `backend/.venv/bin/python coupled_benchmark.py` from `backend`.
