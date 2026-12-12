# Coupled inverse-design benchmark

Inverse design, foundry brushes, and the silicon Lorentz pole run in one loop.
The compact ring model supplies loaded Q, extinction, and κ. κ is scored against
the power the ring loses in one round trip, which is critical coupling. Gap and
interaction length are both free on one arm. Each recorded design turns that
iteration's density into the permittivity both solvers use: the ring wall at the
locked radius, and the bus at the full interaction length.

## Unit tests

Ran `test_inverse.py`, `test_mfs_brush.py`, and `test_dispersive_resonance.py` before the coupled loop.
28 tests, all passed, 0.726 s in the unittest timer (0.975 s wall clock).

## Setup

- Foundry minimum feature 150 nm. Grid 25 nm. Circular brush radius 3 px, enforced width 150 nm. Notch cut 25 nm. Brush smoothing β = 8.
- Ring radius locked at 10 μm. Round-trip amplitude a = 0.998499, so the critical power coupling is κc = 1 − a² = 0.003000.
- Start: gap 174 nm, interaction length 4 μm, violation amplitude 1. At that length the ring is over-coupled (κ/κc = 34.1). The bus is drawn at that full length, up to a 8 μm cap that still fits in the window.
- With the length held at 4 μm, the gap sweep's κ match is at 300 nm. Lengths from 1.13 μm at 210 nm to 17.01 μm at 400 nm also hit κc inside the 1–200 μm coupler bounds.
- Brush weight 1.162. A 10% κ error costs 0.01, and this weight keeps the brush ripple among legal gaps below that, so the weighted minimum stays on the 300 nm match.
- Adam gap step 0.040 in scaled coordinates (about 18.0 nm). Length step 0.003 (about 0.60 μm). Violation amplitude step 0.14, accepted only when it lowers the loss. 20 iterations.

## Convergence

Gap and length: loss 1092.5320 → 0.0097.
Lowest loss is 0.0097 at iteration 11.
90% of the drop from the start to that lowest loss is in hand at iteration 2 (166.64 s).
Wall time 793.22 s, of which the Lorentz pair averages 52209 ms per call.

Gap only, length held at 4 μm: lowest loss 0.0148 at iteration 17 (983.27 s), endpoint loss 0.0148. Wall time 1004.11 s.
The table below uses the lowest-loss iterate of each arm. Histories are in `coupled_benchmark.json`.

## Sensor metrics and fabrication

| Metric | Initial | Gap and length | Gap only |
| --- | ---: | ---: | ---: |
| Gap (nm) | 174.00 | 227.65 | 298.72 |
| Interaction length (μm) | 4 | 1.447 | 4 |
| κ | 0.102 | 0.00299 | 0.003 |
| κ / κc | 34.05 | 0.996 | 0.999 |
| Loaded Q | 10068 | 186037 | 185720 |
| Extinction (dB) | 0.484 | 52.95 | 65.27 |
| Violation amplitude | 1 | 0 | 0 |
| Total brush penalty | 0.0172 | 0.00834 | 0.0127 |

Gap and length: κ/κc = 0.996 (0% from critical), gap 227.7 nm (meets 150 nm), length 1.45 μm, extinction 0.48 → 52.95 dB, regime critical.
Gap only: κ/κc = 0.999 (0% from critical), gap 298.7 nm (meets 150 nm), length held at 4.00 μm, extinction 65.27 dB, regime critical.
Opening the gap from 174 nm to 299 nm is how the locked-length arm matches κc at 4 μm. Freeing the length gets to κ/κc = 1.00 at 1.45 μm and gap 227.7 nm.
Violation amplitude 1.00 → 0.00 on the joint arm and 0.00 on the gap-only arm.
The sweep at 4 μm still sees an illegal gap: at 80 nm the circular gap penalty is 0.0105, against 0.0032 at 250 nm. A rib and a notch on that slice raise the width penalty from 0.0040 to 0.0043 and the notch penalty from 0.0186 to 0.0194.

## Critical-coupling sweep

κ = sin²(κ₀(gap) · L). One round-trip loss is one curve in the gap–length plane.
At a 210 nm gap the matching length is 1.13 μm. At 300 nm, with L fixed at 4 μm, κ/κc = 0.963 and the extinction is 34.5 dB.
At 1 μm, the shortest allowed coupler, the closest sweep gap is 200 nm (κ/κc = 1.048).

## Lorentz pole across both solvers

The permittivity is the ring wall and the bus (400×192 at 25 nm): void is ε = 1 and
silicon is ε∞ = 7.768, with the fill fraction weighting the catalog
Lorentz pole (`si`, Δε = 4.31, ω0 = 6.020e+15 rad/s).
The curved guide is the 10 μm ring. The straight guide is the bus, the same length the compact model uses in κ.
FDFD and the FDTD auxiliary update see that same array. The first layout takes
the TMz mode nearest the compact-model ring wavelength; later layouts keep
that mode by overlap. The Prony fit drops the first
4000 of 16000 steps so the decay is the settled mode.
Loaded Q in the table above is still the compact ring model: this window holds the
coupling section, and the round trip is the compact circumference.

- FDFD Q 3098.0, FDTD corrected Q 2942.6, mean relative difference 5.283e-02 (max 9.032e-02).
- Mean relative wavelength difference 5.027e-06. Worst FDTD fit residual 3.314e-08.
- Live FDFD wavelength is 6.68 nm longer than the same mode with permittivity frozen at ω = 0.
- Initial layout 1552.40 nm, gap-and-length selected 1551.59 nm, gap-only selected 1552.43 nm. The joint arm's wavelength moves 15.26 nm while the gap and the interaction length change.
- Silicon energy fraction 0.54 on the initial layout and 0.52 on the joint selection (compact ring 1550.25 nm).
- At the ring resonance the same pole gives ε = 12.2610 + 0.0071 i.
- 21 recorded designs on the joint arm, mean Lorentz time 52209 ms.

## Layouts

Gold is silicon, navy is void. The curve is the ring wall at radius 10 μm. The straight guide is the bus, drawn at the full interaction length. The gap is the vertical opening between them.

![Initial layout, 174 nm gap and 4 μm interaction length](layout_initial.png)

![Gap and length at the lowest-loss iteration](layout_joint.png)

![Gap only at the lowest-loss iteration, length held at 4 μm](layout_gap_only.png)

![Loss versus iteration](convergence.svg)

![Gap and interaction length versus iteration](gap_kappa.svg)

![κ/κc versus gap at two interaction lengths](sweep.svg)

![Interaction length that matches the round-trip loss](critical_length.svg)

## Files

- `coupled_benchmark.json` — full histories, the critical-coupling sweep, and the Lorentz records
- `history.csv` — one row per iteration of each arm

Reproduce with `backend/.venv/bin/python coupled_benchmark.py` from `backend`.
