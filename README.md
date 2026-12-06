# Computed Curiosity EP11: Fall Through a Hole in the Earth

How long does it take to fall through a tunnel straight through the Earth? The textbook answer, 42 minutes, assumes a planet of
uniform density. This repository computes the fall through a realistic Earth (the PREM density model) and then switches on the
real-world spoilers one at a time: Earth's rotation, air in the tunnel, shorter chord tunnels, and the trip back and forth.

Video: Computed Curiosity, episode 11 (link in the video description).

## Results (from `results/RESULTS.json`)
| Question | Uniform Earth | PREM Earth |
|---|---|---|
| Surface to antipode, through the centre | 42 min 10 s | **38 min 11 s** (Klotz 2015: 38 min 11 s) |
| Top speed (at the centre) | 7.91 km/s | 9.92 km/s |
| Time to the centre from any depth | 21 min 05 s, every depth | 13 min 41 s (deep) … 19 min 05 s (surface) |
| London-Paris chord (344 km, 2.3 km deep) | 42 min 10 s | 42 min 10 s |
| New York-Los Angeles chord (3,873 km, 302 km deep) | 42 min 10 s | 41 min 51 s |

Rotation (PREM, equator, start at rest relative to the ground): you touch the wall of a 10 m wide tunnel after 27.6 s, 3.7 km
down (1 m: 12.8 s; 1 km: 2 min 08 s; 10 km: 4 min 36 s). Without walls you would come back up 809 km west of the tunnel's far
end. With frictionless walls you still arrive, 3.3 s later than without rotation. A pole-to-pole tunnel has no drift.

Air (sea-level density all the way down, drag set for a 55 m/s skydiver): about 45.7 hours to reach the centre; you overshoot it
by 154 m and stop there. Air a million times thinner than at sea level still leaves you 238 km short of the far surface.

Back and forth: in a vacuum the round trip is 76 min 21 s, forever. With air 10⁻⁶ of sea level, the swing is still 143 km either
side of the centre after 30 days.

## Run it
```
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
make all          # every stage, a few minutes on an Apple M4
make validate     # PREM model, diameter runs and the checks only
```
Stages (`python run.py <stage>`): `prem`, `diameter`, `validate`, `implode`, `rotation`, `air`, `chords`, `passes`, `results`.
Each writes `results/stages/<stage>.json`; `results` writes `RESULTS.json`, `RESULTS.md` and `run_meta.json` (commit, versions,
step sizes, SHA-256 of every film track). Outside a git checkout, set `GIT_COMMIT=<sha>`.
Film tracks (`results/film/*.f32`, float32, positions every 1 s of simulated time) are not in git; `make all` regenerates them.

## Model
- `earth.py`: PREM density polynomials (Dziewonski & Anderson 1981, isotropic), enclosed mass integrated exactly, g(r) = G M(r)/r²;
  a uniform-density Earth with the same total mass; constant gravity (for comparison with Klotz 2015).
- `run.py`: classical RK4, float64, fixed step 0.05 s (0.5 s for the long air runs), g(r) tabulated every 100 m.
- Rotation: 3D in the inertial frame, Ω = 7.292115 × 10⁻⁵ rad/s; drift measured from the tunnel axis in the rotating frame.
- Air: quadratic drag, terminal speed 55 m/s at sea-level density and surface gravity; density factor constant along the tunnel.

## Checks (`results/stages/validate.json`)
V1 PREM polynomials vs Shearer's PREM table (83 rows, within its 0.01 g/cm³ rounding) · V2 uniform Earth vs the exact cosine
solution · V3 scipy DOP853 with the exact g(r) vs our RK4 (PREM one-way agrees to ~10⁻⁶ s) · V4 step halving · V5 energy ·
V6 constant gravity vs 2√(2R/g) · V7 centre pressure 364 GPa vs the table · V8 Coriolis drift vs (1/3)Ωgt³ · V9 g table vs exact.

## Known limits
Spherical, non-rotating density model (no equatorial bulge, so a tunnel aimed at the centre is not plumb at mid-latitudes); point
faller; frictionless walls except where wall contact is the result; air density held at sea level (real air would compress);
the tunnel itself is impossible (364 GPa and thousands of degrees at the centre). It is a thought experiment.

## Sources
Dziewonski & Anderson, Phys. Earth Planet. Inter. 25, 297 (1981) · Klotz, Am. J. Phys. 83, 231 (2015), arXiv:1308.1342 ·
Cooper, Am. J. Phys. 34, 68 (1966) · Simonič, Am. J. Phys. 88, 499 (2020), arXiv:2001.03279 · Shearer, Introduction to
Seismology, Appendix A (PREM table).

## Licence
Code: MIT (see LICENSE). Data and figures: CC BY 4.0. Code and scripts were written with AI assistance and checked by a human.
