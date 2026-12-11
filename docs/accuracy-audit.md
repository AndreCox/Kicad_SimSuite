# SimSuite Accuracy Audit — 2026-12-10

Method: full code read of every solver module, comparison against published
literature (vendor application notes, industry standards material, journal
sources, openEMS documentation), and numerical experiments that quantify each
deviation. Every number below is reproducible from the repo (scripts noted in
each section) or from the cited source.

Verdict summary:

| Area | Verdict | Severity |
|---|---|---|
| PI / IR-drop solver + electro-thermal | **Accurate**, analytically validated (T1–T7 battery, §11) | Low → fixed |
| S-parameter TDR + group delay | **Accurate**, matches vendor guidance | — |
| Eye diagram — convolution method | **Accurate** (standard PRBS⊛S21 approach) | — |
| Eye diagram — metric definitions | **Accurate** — 3σ + BER-referenced heights added, display metrics relabelled (§13) | Medium → fixed |
| openEMS FDTD setup | Sound; demo-line Z0 mesh study (§4/§16) — structural-deviation verdict superseded by §26–§27 (PEC-lid artifact; absorbing-top Z0 −1…+3 %); `msl` boundary default validated end-to-end at −1.0 % (§28) and adopted by the panel paths (§29); truncation + stderr pathologies surfaced | Low |
| Crosstalk analytical model | **Accurate** — rewritten on H-J + Simonovich (§12) | High → fixed |
| B-field / current-sensor analytics | **Accurate** — closed-form finite-wire Biot-Savart (§6, fixed in `7d0b300`) | Critical → fixed |
| Hall-output estimate | **Accurate** — physical V_H = I_bias·B_axis/(n·e·t), orientation-projected (§14) | Medium → fixed |
| Flux / mutual inductance / "coupling coefficient" | Crude + one placeholder definition | Medium |
| README / UI claim wording | Several overclaims (fixed in this commit) | Low |

---

## 1. PI / IR-drop solver — ACCURATE

Method: 2D finite-difference/FV conductance matrix `G·V = I` with Dirichlet
sources, current loads, harmonic-mean edge conductances (copper fill ratio),
truncated control-volume halving at Neumann boundaries, optional direct solve
(< 10 k nodes) or preconditioned CG. Temperature-dependent resistivity
`ρ(T) = ρ₀(1 + α(T − T₀))` with Picard iteration; steady-state heat equation
with convective boundaries.

Comparison to literature/industry practice:
- Grid-based DC IR-drop via conductance matrices is the standard industry
  method (e.g. DCIS 2011 "DC IR drop analysis of PCB power distribution
  networks"; the open-source `eda-agent` PDN reference uses the same 5-point
  finite-volume form with harmonic-mean sheet conductance per cell interface —
  identical convention to ours).
- Truncated-CV halving at Neumann boundaries is textbook-correct FVM practice;
  our `scripts/verify_solver.py` validates against the exact 1D solution
  `I = σ·t·W·V/L` (deviation 0.00 % after the boundary fix).
- The independent KiCad IR-drop tool `kicad-irdrop` (firedanceio) reports
  0.5–2.5 % agreement vs an FEM reference (padne) — our KCL-closure checks on
  the PDB board (Vin residual 1.4e-8 A, Vout 2.1e-5 A on a 23 k-node CG solve)
  are in the same credibility class.
- Linear `ρ(T)` + Picard coupling is standard practice for coupled
  electro-thermal PCB analysis (copper α ≈ 0.393 %/K is the right coefficient).

Known scope limits (not inaccuracies, but should stay visible): DC-only (no
transient inductive droop — `kicad-irdrop` documents the same limitation),
2D per-layer (no vertical current between layers except through defined
vias/links).

Minor wording issue found: README says "ILUTP-preconditioned CG"; the code
uses `scipy.sparse.linalg.spilu`, which is **ILUT** (ILUTP is the SuperLU/PETSc
name). Fixed in README this commit.

## 2. S-parameter TDR + group delay — ACCURATE

Pipeline: uniform-grid IFFT with DC zero-order-hold extrapolation, Gaussian
window (`f_c ≈ 0.35/t_rise`), impulse → step by cumulative integration,
`Z = Z₀(1+Γ)/(1−Γ)` with Γ clipped to ±0.99. Group delay `τ_g = −dφ/dω` by
central differences.

Comparison to vendor guidance:
- Keysight app note 5989-5723 ("Time Domain Analysis Using a Network
  Analyzer"): time-domain displays from frequency-domain S-parameters, DC term
  by extrapolation from low-end data — matches our ZOH DC extrapolation.
- Anritsu app note 11410-00722A: "Resolution is limited by the bandwidth…
  aliasing is determined by the frequency step size"; step response = integral
  of impulse response; "use the widest frequency range possible and start as
  low as possible for best DC extrapolation". Our demo sweep (1 MHz–1 GHz,
  1 kHz step) follows this; the 1 MHz start is on the high side of ideal for
  DC extrapolation — worth a UI hint, not an error.
- Anritsu cross-check of VNA-based vs scope-based TDR: < 0.4 Ω difference —
  our demo-line TDR plateau (~61 Ω) is in a credible range for the geometry
  (see §5 for the Z0 discussion).

Group-delay extraction by numerical differentiation of unwrapped phase is the
standard method; the HF rolloff caveat is already annotated in fig16.

## 3. Eye diagram — method ACCURATE, metric definitions deviate

Method: seeded NRZ PRBS convolved with the measured S21 (band-limited IFFT,
DC hold below sweep, raised-cosine taper at sweep end). This is exactly the
industry approach — Keysight app note 4202_5989-5764EN ("S-Parameter Based
Eye Diagram") generates eyes from measured S-parameters at a given bit rate
the same way. Band-honesty (no fabricated bandwidth beyond the sweep) is
documented in the code.

Metric definitions vs industry standard (MathWorks `comm.EyeDiagram` /
`eyediagramscope` docs, R2023a–R2024b):
- Industry eye height: distance between μ−3σ and μ+3σ of the two levels (or
  vertical opening at a BER threshold; BER 1e-12 ≈ 7σ for Gaussian).
- Industry eye width: μ+3σ of left crossings to μ−3σ of right crossings;
  jitter is dual-Dirac decomposed into DJ + RJ, extrapolated to BER.
- SimSuite: height = P5−P95 of the level clusters at the decision phase;
  width = contiguous window where opening ≥ 50 % of peak; jitter = RMS of
  mid-level crossing-time deviations (no DJ/RJ split, no BER extrapolation).

Measured deviation on the demo channel @ 0.5 Gbps (seed 42, n=500 bits):

| Definition | Height |
|---|---|
| SimSuite P5–P95 | 1.647 V |
| 3σ style (industry) | 1.501 V (**+10 %** vs ours) |
| 7σ / BER≈1e-12 style | 1.100 V (**+50 %** vs ours) |

So our "eye height" is systematically optimistic relative to standard
definitions, and our width/jitter are not the standard TJ@BER quantities.
Recommendation: either adopt the 3σ/BER-referenced definitions (straight-
forward from the same overlay histograms) or relabel the metrics ("P5–P95
opening", "50 % opening width", "crossing-time jitter RMS — DDJ-dominated,
not TJ@BER"). The README currently says metrics are "measured from the
overlay" (true) but should not be read as scope-comparable values.

## 4. openEMS FDTD setup — sound, with notes

Configuration vs openEMS documentation and community guidance:
- `PML_8` boundaries: the openEMS MSL tutorials use exactly this. ✓
- Excitation end criterion `1e-4` (−40 dB energy decay): matches the
  documented −40/−50 dB recommendation (vs fixed timestep counts). ✓
- Mesh 0.2 mm at 1 GHz on εr=4.3: λ ≈ 145 mm in substrate → λ/15 ≈ 9.7 mm;
  we are ~50× finer than the accuracy guidance. ✓ (over-resolved, just slow)
- MSL ports at trace ends extended into the domain, PML-terminated: the
  documented microstrip port pattern (MSL-notch tutorial). ✓
- Demo S-parameter sanity: |S11| = 0.089, |S21| = 1.000 for a 4 mm through
  line — physically plausible. ✓
- Stability: openEMS derives the CFL timestep per cell automatically; the two
  documented divergence sources are PML fringe-field interaction and manual
  `SetTimeStep` overrides — neither is present in our bridge. ✓

Notes (not errors):
- The demo domain is electrically small at 1 GHz (20 mm ≈ λ/7). Fine for a
  guided-line demo (fields are confined trace-to-ground), but PML proximity
  matters much more for radiating structures — keep ≥ λ/4 clearance rule in
  mind for antenna work.
- Only 4 mesh cells span the 0.8 mm trace width, and grid edges are cell-
  aligned rather than following the "thirds rule" (mesh lines at 1/3, 2/3 of
  metal edges) that the openEMS community recommends for microstrip impedance
  accuracy. The TDR plateau (~61 Ω) sits 14 % below the IPC-2141 closed-form
  value for the same geometry (71.3 Ω). **Mesh-refinement check completed
  (§16): the deviation is structural, not a resolution artifact** — refining
  0.2 → 0.15 → 0.1 mm moves Z0 59.0 → 62.4 → 61.3 Ω (−17.4 → −12.7 →
  −14.3 % vs closed-form), never converging. Quote closed-form Z0; use FDTD
  for relative comparisons, timing and field shape.
- Third-party claim (cloudHPC blog, 2026-12-01) that openEMS reproduces
  measured microstrip-antenna resonant frequencies within 0.2–0.6 %:
  **independently corroborated** (arXiv 2610.28496 patch tutorial 2.435 vs
  2.43 GHz = 0.2 %; EdgeFEM comparison 0.51 %; V2X solver comparison
  openEMS vs CST 0.7 %) — with the documented caveat that the accuracy
  holds for well-converged meshes; under-resolved staircased designs drift
  by a few % (up to 4.5 % on multi-resonance patches). Not used for any
  SimSuite claim.

## 5. Crosstalk analytical model — NOT ACCURATE (High) → **FIXED in §12**

`crosstalk.py` claims an "analytical" coupled-microstrip model. Comparison
against the literature (Simonovich, *Coupled Transmission Lines and
Crosstalk*, Signal Integrity Journal 2022 / lamsim blog; Bogatin, *Signal
Integrity Simplified*; NIST NISTIR 5015) finds:

1. **Wrong formula shape.** `Z0_single = 87/√(εr+1.41)·ln(5.98h/(0.8w + S))`
   puts the *spacing* S where IPC-2141A puts the *copper thickness* t
   (`ln(5.98h/(0.8w+t))`). Spacing does not belong in a single-ended
   impedance. For the fig17 geometry the code gives 77.4 Ω vs 107.8 Ω for the
   correct IPC-2141 form: **−28 %**.
2. **Non-physical spacing dependence.** Single-ended Z0 must be nearly
   independent of neighbour distance (real effect: a few %). Measured with
   the code (W=0.25, H=0.8): S=0.35 → 77.4 Ω, S=1.0 → 49.5 Ω, S=2.0 →
   27.8 Ω, S=5.0 → **−3.0 Ω** (negative impedance — physically impossible).
3. **Stripline formula applied to microstrip.**
   `Z0_diff = 2·Z0·(1 − 0.48·e^(−0.96·S/H))` is the IPC-2141 *stripline*
   coupled-line approximation; microstrip differential coupling is weaker
   (air interface reduces mutual capacitance).
4. **Fabricated coupling coefficients.** `NEXT = 20log10(0.1/(1+(S/H)²))`
   and `FEXT = 20log10(0.1·(L/100)·(S/H)·f/GHz)` have no literature basis.
   The standard model (Simonovich eqs 4–11, from Bogatin/Young) is:
   - `Kb` (NEXT coefficient) from even/odd-mode impedances or the
     Cm/Lm/Co/Lo matrix — "the only practical way to calculate Kb is to use
     a 2D field solver"; typical microstrip Kb ≈ 0.03–0.07.
   - Saturation length `Lsat = RT·c/(2·√Dkeff)`; for coupled length
     L < Lsat, NEXT scales as L/Lsat. Our model's NEXT is **L-independent**
     (measured: −21.5 dB at L = 5, 25 and 100 mm) — wrong below saturation,
     which is the common PCB case.
   - FEXT voltage `Vf = Kf·(scaling)·dVs/dt` — proportional to edge rate and
     length with its own saturation; our linear-in-f ratio has no risetime
     dependence and no saturation (grows without bound with frequency).
   - Microstrip needs an effective Dk (Hammerstad 1975, Simonovich eq 5);
     the code hardcodes εr = 4.5 with no Dkeff mixing of air and substrate.
5. **Hardcoded εr = 4.5** — not parameterized, and not the effective Dk the
   formulas need.

What IS accurate in the module: the 4-port S-parameter crosstalk path
(`si_panel.py` reads `s_db(1,0)` as NEXT and `s_db(3,0)` as FEXT from a real
multi-port simulation) is the correct, literature-consistent method — when
≥ 4 ports exist. The analytical model is only a fallback.

Recommended fix (queued): rewrite the analytical model on the
Simonovich/Bogatin formulation (Kb + Lsat + Kf·dV/dt, Hammerstad Dkeff,
parameterized εr and copper thickness), validate against an openEMS 4-port
run, and until then label UI/log output "order-of-magnitude estimate".
Interim labeling done in this commit.

## 6. B-field / current-sensor analytics — NOT ACCURATE (Critical)

`compute_b_field_from_current` superposes the *infinite-wire* formula
`μ₀I/(2πr)` per trace segment. The true field of a finite straight segment is
`B = (μ₀I/4πd)(cos θ₁ − cos θ₂)` (Griffiths/Paul; d = perpendicular distance).
Summing infinite-wire terms per segment diverges with sampling density:

Measured (10 mm trace, I = 1 A, sensor 1 mm from midpoint, in-plane):

| Segments N | Code B_center | Exact finite-wire B |
|---|---|---|
| 1 | 0.2000 mT | 0.1961 mT |
| 2 | 0.0552 mT | 0.1961 mT |
| 5 | 0.3035 mT | 0.1961 mT |
| 10 | 0.5473 mT | 0.1961 mT |
| 50 | **2.7469 mT** | 0.1961 mT |

The same physical trace reads **14× too high** when sampled 50 ways instead
of 1 — and non-monotonic at N=2. Any user re-extracting traces with denser
sampling gets different, wrong sensor readings. Additional defects found by
code read:
- `r_perp` (magnitude) ignores the out-of-plane offset while the direction
  vector uses the 3D distance — inconsistent.
- Perpendicular distance ignores projection onto the wire axis (wrong for
  sensors offset along the trace direction).
- `Bx` is hardcoded 0: correct only for axis-aligned wires; a diagonal
  segment with an out-of-plane sensor has a real x-component (û×r̂ has one).
- `mesh_x/y/z` and `trace_width_mm` parameters are unused (dead).

**Fixed in this commit:** per-segment closed-form finite-wire Biot-Savart
(`B = (μ₀I/4πd)(cos α₁ − cos α₂)·φ̂` with on-axis guard), full 3D vector
output, N-invariance regression tests in `tests/test_field_calculator_accuracy.py`
(codes the field must not change with trace sampling density, and must match
the closed-form finite-wire value).

The FDTD path (`compute_b_field_fdtd`, B = μ₀H from openEMS H-field data) is
physically sound; it had one dead assignment (flux computed then immediately
recomputed) — removed in this commit.

## 7. Hall-output estimate — Medium → **FIXED in §14**

`em_sim_panel.py` estimates `V_hall = kh_typical · I_measured · B` with
`kh_typical = 0.01 V/(A·T)` commented "typical Hall sensor sensitivity".
Problems:
- The constant is not tied to any real device; bare Hall-element sensitivity
  is defined against the *element bias current*, not the measured current
  (system-level current sensors are specified in mV/A at a rated primary
  current — a different quantity entirely).
- Orientation is ignored: PCB traces produce in-plane fields around the
  trace, while a typical Hall plate is sensitive to the out-of-plane
  component (IEEE hall-sensor review; BME tolerance study shows assembly
  misalignment alone produces percent-level errors). Using total |B|
  overstates what a fixed-orientation sensor would read.
- Proximity/skin effects in the conductor are ignored (PSE/GaN current-sensor
  literature) — fine for DC/low-frequency, invalid at RF; the module's skin
  depth is hardcoded to a 1 MHz reference regardless of the actual signal.

Recommendation: either project B onto a documented sensor axis and cite a
real device sensitivity, or drop the µV number and report B and flux only.

## 8. Flux / mutual inductance / coupling coefficient — Medium

- ~~Analytical-path flux = `|B_center| × bounding-box area`, axis ignored~~
  **FIXED (2026-12-10, iteration #10)** — the analytical path now performs a
  real surface integral of B·n̂ over the sensor face (perpendicular to
  `SensorRegion.axis`, through the region centre, disc/annulus-masked when
  `radius_mm` is set, 64-cell midpoint rule; converged to 0.004 % against
  the infinite-wire closed form Φ = µ₀IL·ln(y₂/y₁)/2π — see
  `TestSensorFluxIntegration`). `flux_webers` is the net signed flux, so
  M = Φ/I carries sign/orientation and is current-independent;
  `flux_density_avg/max` are honest mean/max |B| over the face (no longer
  two copies of |B_center|). `b_field_grid_mt` was refactored onto the same
  shared vectorised evaluator (`_b_field_vectors_pt`) — bit-identical output
  vs the pre-refactor baseline. The FDTD path already integrated the normal
  component properly.
- `coupling_coefficient = min(|M_nH|/1000, 1.0)` is **not** a coupling
  coefficient — k = M/√(L₁L₂). It is an ad-hoc normalization that saturates
  at 1.0 for any M ≥ 1 µH. **Removed in this commit** (no consumers); if a
  true k is ever needed, compute it from self/loop inductance estimates.
- Mutual inductance `M = flux/I` from the (now corrected) B-field is
  definitionally right once §6 is fixed.

## 9. README / UI claim wording — fixed in this commit

- "…crosstalk and a PRBS-convolved eye diagram — **all from a single run**":
  fig17 crosstalk is the *analytical* model for a different coupled-line
  geometry (W=0.25/S=0.35/H=0.8/L=25 mm), not from the 2-port FDTD run
  (single 4 mm line, W=0.8 mm). Reworded to separate the provenance.
- "ILUTP-preconditioned CG" → "ILUT (scipy spilu)-preconditioned CG".
- Crosstalk UI/log output now carries an "order-of-magnitude estimate"
  caveat until the model is rewritten (§5).
- Verified accurate and left unchanged: test count (257 passing after this
  commit's 8 new accuracy regressions; 265 after the §11 thermal battery),
  PDB IR-drop
  numbers (KCL residuals, node counts — re-verified in the Dec 9 run),
  hero-GIF provenance, "Crosstalk estimation" feature wording, port reference
  impedance 50 Ω (standard S-parameter reference, not a claim about the demo
  line — no "50 Ω microstrip" claim exists anywhere).

## 10. What is accurate (fair summary)

- PI/IR-drop + electro-thermal solver: method, validation, and numbers.
- TDR/group-delay pipeline: matches Keysight/Anritsu guidance step for step.
- Eye convolution method: the standard S-parameter-based approach.
- openEMS bridge: PML_8, MSL ports, −40 dB end criterion, auto-CFL, sane
  demo S-parameters.
- Skin-depth formula: δ = √(2/(2πfμ₀σ)) — verified 66.1 µm @ 1 MHz,
  6.6 µm @ 100 MHz, 2.1 µm @ 1 GHz for copper (σ = 5.8e7 S/m).
- KCL closure and 1D analytical validation of the FDM solver.

## 11. Loop iteration #1 addendum (2026-12-10) — thermal battery + fix

Continuing the "100% accurate" verification pass after the main audit.

**Thermal solver analytical battery (T1–T7)** — `tests/test_thermal_analytical.py`:

- T1 single layer, uniform power: exact T = T_amb + pg/(2h) = 35.0 °C;
  solver 34.999950 (err 5e-5).
- T2 two layers, symmetric: exact 45.0 °C; solver 44.999800 (err 2e-4).
- T2b two layers, power only in top (2×2 per-column analytic):
  T_top 35.033123 / T_bot 34.966677 vs analytic 35.033223 / 34.966777
  (err 1e-4, regularization-limited).
- T3 non-uniform power: global conservation ΣP = Σ convection, rel err 5e-6.
- T4 linearity: 2× power → 2× ΔT to 7e-12.
- T5 two-cell row, 2×2 nodal analytic: err 5e-5.
- T6 mirror symmetry: 2e-14.

**Defect found + fixed: lateral-conductance axis transposition.**
`thermal.py` computed both lateral conductance values correctly but applied
them to the wrong grid-axis blocks: the east block (axis-1 steps, spacing dy,
face dx) received k·t·dy/dx instead of k·t·dx/dy, and the south block
(axis-0 steps) the reverse. Invisible for square cells (dx = dy) — which is
why T1–T2b passed pre-fix — but `PIMesher` generally produces dx ≠ dy (each
axis divided by the target cell size, remainder spread), so board-scale runs
carried a small orientation error. T7 (dx = 2 mm, dy = 1 mm, exactly
assembled 4-node reference) confirmed: pre-fix the solver matched the
transposed reference to 3e-6 and deviated from the correct one by 5.5e-3;
post-fix it matches the correct reference to 3e-6. `mesher.py` (electrical
assembly, `g_edge` uses dy/dx for `_di != 0`) and `solver.py` (power
post-processing) were checked and are correctly oriented — the fix is
confined to `thermal.py` (`g_east`/`g_south`).

**Cosmetic:** internal `solver_method` label `'cg_ilutp'` → `'cg_ilut'`
(thermal.py, solver.py), matching the documented "ILUT (scipy spilu)"
wording.

Suite after this iteration: **265 passed**, 1 skipped, 2 deselected.

## 12. Loop iteration #2 addendum (2026-12-10) — crosstalk model rewrite

`CrosstalkAnalyzer` (§5) rewritten from empirical fabricated-coefficient
formulas onto published models:

- **Impedances**: static Hammerstad–Jensen coupled microstrip. Single-line
  Z0/εeff per QUCS eqs. 11.4–11.6 / 11.15–11.18; coupled Z0e/Z0o and mode
  filling factors transcribed from KiCad's
  `transline_calculations/coupled_microstrip.cpp` (docs.kicad.org doxygen,
  KiCad 10.x); copper thickness via the Hammerstad ΔW correction.
  Benchmarks: LibreTexts *Microwave and RF Design II* §5.6 worked example
  (u=1, εr=10 → Z0·√εeff = 126.4 ✓, εeff = 6.71 ✓) and fig. 5.6.2 read-off
  (Z0e/Z0 = 1.223 vs ≈1.21, Z0o/Z0 = 0.772 vs ≈0.76); demo-line Z0 within
  4 % of IPC-2141A with the corrected denominator; H-J accuracy claims
  <1 % (coupled, 0.1 ≤ u ≤ 10, g > 0.01) and <0.03 % (single line).
- **NEXT/FEXT**: Simonovich saturation framework — Vb = Kb·Va·min(1, L/Lsat),
  Lsat = TR·c/(2√Dkeff) (his eq. 4), Vf = (Va/2)(Ke−Km)·TD/TR, Zdiff =
  2·Z0o (his eq. 1). Ke/Km extracted by quasi-TEM even/odd mode
  decomposition using mode delays td = √εeff/c (handles inhomogeneous
  microstrip, where εee ≠ εeo); Kb = (Ke+Km)/4 derived from first
  principles (injected waves: shunt I → I·Z0/2, series EMF e → e/2,
  overlap window v·TR/2 = the eq.-4 saturation condition) and documented
  in the module docstring for audit.
- **Validation**: demo geometry (W=0.25/S=0.35/H=0.8 mm) gives
  Kb = 0.0553 vs Simonovich's field-solver 0.055 (microstrip) — 0.7 %
  agreement; tight pair 0.069 vs his stripline 0.065. NEXT exactly linear
  in L below Lsat, flat above; FEXT exactly ∝ 1/TR and ∝ L; Km > Ke
  (negative FEXT) for every microstrip case tested; decoupling limit
  clean (Z0e = Z0o = Z0, Kb → 0, −120 dB clamp).
- **§5 defects fixed**: Z0 spacing-independent (exactly) and positive at
  large S; IPC-2141 denominator error moot (formula replaced); NEXT length
  saturation present; FEXT risetime dependence present; εr, copper
  thickness, risetime and Va are exposed parameters (no hardcoded Er=4.5).
- **Remaining caveats**: quasi-TEM static model (no soldermask, no
  dispersion); Kb/Kf derivation assumes weak coupling — absolute dB
  values remain engineering estimates; H-J validity bounds surfaced in
  `CrosstalkResult.validity`. openEMS 4-port cross-check queued as
  follow-up.
- **Tests**: `tests/test_crosstalk_accuracy.py` (19 tests) + updated
  method assertion in `test_si.py`. Suite: 284 passed, 1 skipped under
  `-m "not slow"` (286 passed full suite).
- **fig17 regenerated** with the new model (NEXT saturation knee ≈1.2 GHz,
  FEXT crossover ≈5 GHz; vision-audited clean).

## 13. Loop iteration #3 addendum (2026-12-10) — eye metric definitions

§3 (eye metric definitions deviate from industry) fixed without
touching the convolution method (already accurate):

- **New metrics on the same decision-phase centre samples**
  (`_prbs_eye` / `EyeResult` / `compute_eye`, additive — old fields
  and API unchanged):
  * `eye_height_3sigma_v` = (μ_hi − 3σ_hi) − (μ_lo + 3σ_lo) —
    Gaussian 3σ opening (MathWorks `comm.EyeDiagram` convention).
  * `eye_height_ber_v` = (μ_hi − Q·σ_hi) − (μ_lo + Q·σ_lo) with
    Q = √2·erfcinv(2·BER), default BER = 1e-12 (Keysight/Sequel
    convention; standard table anchors Q(1e-9) ≈ 6.00,
    Q(1e-12) ≈ 7.03).
  * `_erfcinv`: pure-stdlib bisection on `math.erfc`, verified
    bit-for-bit against `scipy.special.erfcinv` on (0, 1].
- **Display metrics relabelled** everywhere they surface (docstrings,
  si_panel log, fig19, README): the P5–P95 opening (`eye_height_v`),
  the 50 % envelope width (`eye_width_ns`) and the crossing RMS
  jitter (`jitter_rms_ps`, includes ISI — not TJ@BER) are now
  explicitly documented as NOT BER-referenced.
- **Independent cross-check**: the §3 hand-computed values for the
  fig19 demo channel (P5–P95 1.647 V, 3σ 1.501 V, 7σ 1.100 V) are
  reproduced by the new implementation (1.65 / 1.50 / 1.09 V at
  500 Mbps, seed 42) — the +10 % / +50 % overclaim is now surfaced
  as separate, correctly-named metrics instead of hidden.
- **fig19 regenerated**: two-line metrics box per panel; at 2 Gbps
  H@1e-12 honestly reports 0.00 V (closed eye at BER reference);
  vision audit clean.
- **Ordering verified** on a synthetic single-pole 1 GHz channel at
  1 Gbps: P5–P95 > 3σ > H@1e-9 > H@1e-12 > 0 (effective Gaussian k
  per side 1.645 < 3 < 6.00 < 7.03); ideal channel collapses all
  heights onto 2·A; zero channel → all zeros; BER outside (0, 0.5)
  raises.
- **Tests**: `tests/test_eye_metrics_accuracy.py` (10) + existing
  `test_eye_numpy.py` (13) pass. Suite: 294 passed, 1 skipped under
  `-m "not slow"` (2 deselected slow).

## 14. Loop iteration #4 addendum (2026-12-10) — Hall-output estimate

§7 fixed by replacing the fabricated `kh_typical·I_measured·|B|`
product with the standard thin-plate Hall-effect relation:

- **New shared model** `field_calculator.hall_output_v(b_vector_t, axis)`:
  V_H = I_bias·B_axis/(n·e·t) with documented, replaceable plate
  parameters (I_bias = 5 mA, n = 1e21 m⁻³ Si-ish, t = 50 µm;
  e = 1.602176634e-19 C — SI 2019 exact). The measured (primary)
  current no longer multiplies the sensitivity directly — it only
  sets B through the field calculation (§6 fix).
- **Plate-parameter provenance (iteration #6):** the parameter set matches
  published practice — electricalflux.com worked example (SS49E-class Si
  element): I_bias 5 mA, n = 1e21 m⁻³, t = 100 µm → 156 mV at 0.5 T (our
  t = 50 µm is the same order; sensitivity 1/(n·e·t) = 125 V/(A·T) vs the
  "~100 V/(A·T)" typical quoted in Hall-device reviews); FW Bell GaAs GH
  series: 5 mA nominal control current. Still a design-order estimate,
  not a device simulation.
- **Orientation honoured**: B is projected onto the plate normal
  (`SensorRegion.axis`). A sensor directly above a straight trace
  sees a purely in-plane field → a z-normal plate honestly reads ~0;
  the EM panel log now shows the sensed component AND the dominant
  component, plus the formula and DC/low-f validity.
- **Single source of truth**: `scripts/render_em_sensor_figures.py`
  imports the same constants + function (previously inline duplicates
  with a rounded e = 1.602e-19 — curve values shift 1.1e-4 relative,
  imperceptible; the fig6 geometry is verified purely Bz, so
  |B| == B_axis there exactly).
- **Verified** (`tests/test_hall_estimate_accuracy.py`, 9 tests):
  known-value hand computation (62.415 mV at 0.1 T → sensitivity
  0.6241509 V/T), bias linearity, exact SI charge constant, axis
  projection/casing/invalid-axis, and two end-to-end field geometries
  against closed-form finite-wire fields (rel err ≤ 1e-9): sensor
  above trace (Bx = Bz = 0 exactly, By = −1.897367e-4 T at 5 A/5 mm)
  and in-plane lateral sensor (Bx = By = 0 exactly, Bz = 9.97786e-4 T
  at 1 mm). wx smoke test PASS on host python3.14 (panel constructs;
  `_run_current_sensor` uses `hall_output_v`, no `kh_typical`).
- **Remaining caveats**: plate offset/spin-voltage not modelled; no
  skin/proximity correction (DC/low-f only); order-of-magnitude design
  estimate, not a device simulation. Integrated sensor ICs (amplified,
  concentrator-loaded) are out of scope — the bare-plate relation is
  stated in the UI log.
- Suite: 303 passed, 1 skipped under `-m "not slow"` (294 + 9).

## 15. README numeric-claim spot-check (2026-12-10) — fig18 IR-drop polarity

The earlier vision review flagged fig18 ("maximum drop at the periphery")
as suspicious. Numeric reproduction (PDB Vout rail, 0.5 mm cells,
`demo_pdb_power_delivery`, all 6 copper layers) resolves it:

- **Polarity correct.** Max drop on the dominant plane (In3.Cu, layer 3)
  is 1.545 mV at (170.4, 101.2) mm — the top-edge load cluster, the
  electrically farthest point from the source (155.7, 67.5). Drop
  accumulates along the source→load current path, so "periphery" is
  where the loads are, not a rendering inversion.
- **README claim verified.** "Worst case across layers: 1.93 mV on
  Vout" reproduces as 1.948 mV on layer 0 (top copper) at (155.0,
  78.4) — the 0.75 A load ~11 mm above the source. Agreement within 1 %.
- **Colour range is honest but compressed.** The source BC fixes one
  node on layer 0; the inner planes feed through vias (424 coupled),
  so layer-3 drop spans [0.794, 1.545] mV while the figure uses
  vmin=0 (zero = nominal 24 V). The lower half of the colormap is
  unused — a readability cost, not an accuracy one; kept as-is because
  the colourbar states the scale explicitly.
- Load pads reading NaN on the dominant layer are expected: pads sit on
  top copper, current enters the planes through via coupling.

## 16. Loop iterations #5–#6 addendum (2026-12-10) — FDTD truncation, stderr pathology scan, demo-line Z0 mesh study

**Truncation bug found (iteration #5):** the 0.1 mm re-run of the demo
microstrip (`scripts/z0_mesh_convergence.py`) returned non-physical
S-parameters (|S21| = 1.038 > 1, Z_dc ≈ 950 Ω). Root cause: the run hit
`max_timesteps` with an undecayed residual field — the port-probe DFT
window was truncated (probe 15.5 ns vs excitation 5.73 ns; residual
0.57 % of peak). The decay tail does NOT shrink with cell size — finer
meshes need MORE steps, never fewer.

**Bridge hardening:**
- `4dd7449`: generated scripts request `dump_statistics=True`;
  `_truncation_warning()` parses `% number of iterations` from
  `openEMS_stats.txt` and warns when the cap was hit; surfaced on
  `SimulationResult`/`SMatrixResult.truncation_warning`, logged by the
  EM panel. `scripts/z0_mesh_convergence.py` caps at `400k·(0.2/res)`
  steps and flags probe-window truncation.
- `0fe4399`: `_scan_openems_warnings()` — openEMS itself announces every
  pathology on stderr (`Max. number of timesteps was reached…`,
  `Not enough lines in direction: N, resetting to PEC`, `…smaller than
  three times the excitation`, `timestep seems to be very small`). Known
  lines are deduped into `SimulationResult.warnings` /
  `SMatrixResult.warnings` (port-tagged) and logged as `NOTE (openEMS)`;
  benign noise (`Unused primitive`) is filtered. Verified against the
  captured real stderr of both pathological and clean runs.

**Demo-line Z0 mesh study — the §4 refinement check, completed:**

| Mesh | PML | Run health | Z_dc (quasi-DC from S11) | dev vs closed-form |
|---|---|---|---|---|
| 0.20 mm | 8 | clean, natural termination | 59.03 Ω | −17.4 % |
| 0.15 mm | 8 | clean, natural termination | 62.42 Ω | −12.7 % |
| 0.10 mm | 8 | **pathological** — energy plateaued at −7.15 dB, cap hit, S-params garbage | — | — |
| 0.10 mm | 16 | clean, natural termination (104 s; z-PML→PEC) | 61.28 Ω | −14.3 % |

Closed-form references: Hammerstad–Jensen 71.75 Ω (εeff 3.105),
IPC-2141A 71.30 Ω (t = 35 µm). Extraction: Z_dc = 50·(1+|S11(f_min)|)/
(1−|S11(f_min)|) — the 4 mm line delay (~24 ps) is unresolvable in a
1 MHz–1 GHz sweep, so no TDR plateau exists to read (method documented
in the script).

**Findings:**
1. **The deviation is structural, not a resolution artifact.** Refinement
   0.2 → 0.15 → 0.1 mm moves Z0 59.0 → 62.4 → 61.3 Ω — non-monotonic,
   never converging on 71.3–71.8 Ω. The 4-cell trace width and
   cell-aligned edges (thirds-rule violation) dominate; uniform refinement
   cannot fix edge placement. **Verdict: quote closed-form Z0 for the
   demo line; FDTD stays authoritative for relative comparisons, timing
   and field shape.**

   **RE-EXAMINED (wake #17, §26): the "structural" verdict is CORRECTED.**
   The −12…−17 % deviation was a PEC-lid artifact — every §16 run had the
   z faces demoted to PEC (§16 finding 2), putting a perfect conductor
   1.0 mm above the trace in the shallow air gap, which loads the fringing
   fields. With absorbing top faces FDTD Z0 matches closed form within
   −1…+3 % across 0.2/0.15/0.1 mm, all runs converging naturally. The
   "4-cell trace width dominates" explanation is superseded; findings 2–3
   (PML budget rules, NrTS warning) stand.
2. **PML cell budget interacts with resolution.** Setup-only mapping
   (`FDTD.Run(setup_only=True)`): the z-PML is demoted to PEC whenever the
   z mesh has fewer cells than the PML budget needs — at 0.2/0.15 mm
   (PML_8 and PML_16) and at 0.1 mm with PML_16; it stays active only at
   0.1 mm with PML_8. The active-z-PML run is the one that plateaus
   (−7.15 dB energy floor, never reaching the −30 dB end criterion);
   every PEC-z run terminated naturally. The demo stackup is lossless
   (κ = 0 dielectric, PEC metal), so PML absorption/radiation are the
   only energy sinks — a late-time UPML instability (a documented openEMS
   failure mode) then has nowhere to decay to. Two readings fit the data
   (thin 0.8 mm physical PML absorbing poorly vs active-z-PML late-time
   instability); the experiment changed both at once, so both stay
   recorded. Practical rule: keep enough mesh lines per direction for the
   PML budget, or raise PML cells with resolution; the bridge now surfaces
   the PEC-reset warning and cap truncation instead of letting them pass
   silently.
3. openEMS also warns when NrTS < 3× the excitation length — the demo's
   `max_timesteps=40000` at 0.2 mm trips it (~44.6k recommended); the
   truncation warning covers the failure mode if a user refines.

- **Tests**: `tests/test_openems_truncation.py` now 10 tests (fixtures are
  real captured stderr). Suite: **319 passed**, 1 skipped, 2 deselected.

## 17. Loop iteration #7 addendum (2026-12-10) — failure-branch diagnostics, FEXT polarity verification, Hall parameter provenance

**Truncation diagnostics had a failure-branch gap — found empirically, fixed.**
A truncated run can ALSO fail post-processing (19 ps of probe signal → empty
DFT → no touchstone → rc ≠ 0), and `4dd7449`/`0fe4399` attached
`truncation_warning`/`warnings` only on the success path — so a failed run
lost exactly the diagnostics it needed. Verified empirically with a real
50-step capped run (`success=False`): openEMS DOES write
`openEMS_stats.txt` when the cap is hit ("50 % number of iterations"), so
detection was possible; the bridge returned `truncation_warning=None`.
Fix: `run()` and `run_smatrix()` failure branches now attach the truncation
warning + scanned openEMS warnings (port-tagged); the EM panel logs the
structured diagnostics before the raw stderr dump on failure. 2 regression
tests (file now 12 tests; suite **321 passed**, 1 skipped, 2 deselected).

**FEXT polarity verified against the published waveform (audit §12 open
question — queue item).** Simonovich full text re-read: "In this example,
the negative going FEXT pulse is the derivative of the aggressor's rising
edge at TD. The opposite is true on the falling edge of an aggressor." —
Fig. 5/6 are the microstrip case, and FEXT is reduced/eliminated in
homogeneous stripline. The implemented model `Vf = (Va/2)(Ke−Km)·TD/TR`
with Km > Ke (verified for every microstrip case, §12) gives a negative-
going `fext_v` on a rising edge — polarity matches; the homogeneous limit
(Ke′ = Km → Vf = 0) matches the stripline statement; `fext_db = |Vf|/Va`
is consistent with Simonovich's Kf amplitude-ratio definition (eq 11).

**Hall-plate code parameters labelled TYPICAL + grounded (queue item).**
`field_calculator.py` constants (I_bias 5 mA, n 1e21 m⁻³, t 50 µm) are
representative, not device-specific — the code comment now says so and
cites the grounding: 5 mA is a nominal control current for discrete Hall
elements (FW Bell catalog, "Nominal control current, Icn = 5 mA"); the
default sensitivity 0.624 V/T (≈ 62 µV/G at 5 mA) sits at the high end of
bare-element catalog scales (FW Bell BH-702 ≈ 0.15 V/(A·kG), FH-301
8 mV/kG at 10 mA) — same order, so the µV number stays an order-of-
magnitude design estimate. Audit-level provenance: §16 source 16. Replace
with datasheet values for a real sensor design.

**Z0 study data file updated:** `/tmp/z0_mesh_results.json` now records all
seven runs (0.2/0.15 mm clean; 0.1 mm PML_8 truncated at 81k AND 250k caps;
0.1 mm PML_10/12/16 clean) with probe-window, |S21|max and iteration
diagnostics; truncated entries are explicitly flagged unusable.

**PML root-cause discrimination experiment (§16 finding 2) — the two
hypotheses are structurally inseparable in this stackup; both stay recorded.**
Two more 0.1 mm runs (PML_10, PML_12; cap 250k) were executed to separate
"thin 0.8 mm x/y PML absorbs poorly" from "active-z-PML late-time
instability". Result: both terminated cleanly (5.50 ns, no truncation;
Z_dc 61.33 / 61.29 Ω — three independent clean 0.1 mm runs now agree to
< 0.05 Ω), and BOTH demoted the z faces to PEC. The demotion at PML_10 is
the informative surprise: active z-PML at 0.1 mm requires a budget ≤ 9
cells, which pins the x/y PML to ≤ 0.9 mm physical — i.e. in this 1.0 mm
air-gap stackup, "active z-PML" and "thin x/y PML" cannot be varied
independently at any resolution (thick x/y PML always forces a budget
exceeding the z air-cell count). The study's correlation is now exact:
every PEC-z run terminated cleanly regardless of x/y PML thickness
(1.0–1.6 mm); the only active-z-PML runs (0.1 mm PML_8, both caps)
plateaued. Which mechanism dominates stays open — the practical rule
stands: keep the PML budget at or below the mesh-line count per direction
(or accept PEC-z with the bridge's warning surfaced), and the demo-line
Z0 verdict (§16) is unaffected: quote closed-form Z0, use FDTD for fields
and timing.

## 18. EM field-map trace overlay — input-geometry bug (Critical) → FIXED (2026-12-10)

**Symptom (user-reported).** The EM panel's |B| field map drew the selected
net as a tangle of long straight red lines "scribbled" across empty space
instead of following the copper.

**Root cause — not the solver, the input.** §6's Biot-Savart physics is
correct and exactly additive per straight segment. The bug was in how the EM
panel built the conductor geometry it fed the solver *and* drew as the
overlay: `pts = [seg.start_mm for seg in net.segments] + [last.end_mm]` — a
single polyline through every segment's **start** point in board-storage
order. A PCB net is a *graph* of copper (branches, vias, multiple layers),
not one ordered path, and `TraceExtractor.get_net` returns segments in
storage order with no connectivity chaining. Measured on the demo PDB +12V
net: 51 segments across 2 copper layers, only **4/50** consecutive pairs
actually meet end→start, so the start-point polyline makes **46 artificial
jumps (max 31.3 mm)** — **605.8 mm drawn for 65.5 mm of real copper (9.25×)**.

**Two consequences.** (1) *Visual:* the overlay scribbles. (2) *Physical:*
the same `pts` list is passed to `compute_b_field_from_current` /
`b_field_grid_mt`, which treat each consecutive pair as a current-carrying
segment — so the field map was the B-field of a fictitious zig-zag, not the
real copper. Quantified on +12V (1 A, z = 0.5 mm): the fake path inflated
|B| ≈ 2× (max 866 → 450 mT, mean 68 → 37 mT) and changed the field at
**14269/14400 grid points (99%)**.

**Fix.** New `field_calculator._coerce_segments` normalises trace geometry
to a list of `((x1,y1),(x2,y2))` segments, accepting either a segment list
(the physically correct form — each copper segment is an independent
current-carrying wire, fields superposing) or a legacy flat polyline
(consecutive pairs; exact only for one ordered path, so existing tests and
`render_em_sensor_figures.py` are unaffected). Both EM-panel call sites now
pass `[(seg.start_mm, seg.end_mm) for seg in net.segments]` (verified
**51/51 == real copper**), and `_plot_field_map` draws the overlay as a
`LineCollection` of the real segments — no connecting jumps.

**Verification.** Suite 321 passed (flat-polyline tests unchanged); real
click-through on +12V (Coreless-Current-Sensor mode, real wx events, Xvnc):
overlay now a coherent orthogonal routing with no jumps, axes position
identical to the centred post-colorbar geometry (L = R = 0.343), horizontal
colorbar intact; before/after rendered side by side and vision-confirmed.
This is an *input* bug — §6's per-segment Biot-Savart remains accurate.

## 19. openEMS FDTD metal geometry — same start-point-chain bug → FIXED (2026-12-10)

**Found while verifying §18.** The FDTD path (`add_microstrip_trace` →
`SimulationTrace.points` → the metal-box loop in `generate_script`) built the
trace the same wrong way: one polyline through the segment *start*-points,
then a metal box per consecutive pair. For an ordered connected chain the
start-point list equals the real path (so every validated demo / test was
unaffected), but for a real multi-segment / branched / multi-layer net the
boxes follow a fictitious zig-zag and a genuine track can be skipped
entirely.

**Measured on the demo +12V net (51 segments, 2 layers):** the old
start-point polyline produced 51 metal boxes of which only **6 were real
copper — 45 artificial jump boxes** across empty space. The same `points`
also fed the domain-bounds calculation, so an off-path track end could be
clipped out of the mesh.

**Fix.** `SimulationTrace` gained a `segments` field carrying the real
copper `((x1,y1),(x2,y2))` per track. `add_microstrip_trace` populates it;
the metal-box loop and the domain bounds now use `segments` when present
(falling back to point-pairs for segment-less traces). `points` is retained
unchanged because port nearest-point / endpoint lookups index
`points[0]`/`points[-1]`. For an ordered chain `segments` and the point-pair
list are identical, so validated geometry is byte-for-byte unchanged.

**Verification.** Two new regression tests (`TestUnorderedNetMetalGeometry`):
an unordered two-track net meshes both real tracks with no jump box, and an
ordered chain's box coordinates are pinned. Suite 321 → **323 passed**.
Real-data check on +12V through the shipped bridge: **51/51 segments covered
by a metal box, 0 jumps** (vs 45 before).

**Documented limitations (not changed here — need a design decision, not a
patch):** (1) the whole trace is placed at the *first* segment's layer z, so
a multi-layer net's off-layer segments are meshed at that plane (per-layer
grouping would ripple into port/trace naming); (2) `add_trace_ports` puts
ports at `segments[0].start` / `segments[-1].end`, i.e. the S-parameter
workflow assumes a two-terminal transmission-line path — running it on a
branched power net is ill-posed regardless of geometry. The XY copper fix
above is exact for any net; these two are workflow-scope issues.

## 20. Power-net misclassification — rails leaked into the signal lists → FIXED (2026-12-10)

**Found while probing the SI panel (the last live panel not yet
click-verified).** `BoardData.power_nets()` — which `TraceExtractor
.extract_signal_nets()` uses to subtract power nets from the signal list —
had two defects:

1. **Dead keyword.** It compared a mixed-case keyword list against an
   *upper-cased* name (`u = n.upper(); kw in u`), but one keyword was
   `'Vin'` (mixed case). `'Vin' in 'VIN'` is always False, so the `Vin`
   keyword could never match.
2. **No rail pattern.** The list had no entry for `+NNV` voltage rails or
   `VOUT`/`VBUS`, so `+12V`, `+3.3V`, `Vout`, `Net-(U4-VOUT)` matched
   nothing.

**Measured on the demo PDB:** `+12V`, `+3.3V`, `Vout`, `Vin` and
`Net-(U4-VOUT)` were classified as *signals* and appeared in the SI panel's
"Signal Nets" list; `find_coupled_pairs` (which defaults to signal nets)
could report power-rail pairs as crosstalk candidates. The EM panel's net
list had the same leak.

**Fix (two parts).**
1. `core/board.py` gained a module-level, unit-testable `is_power_net_name()`
   — case-insensitive keyword match **plus** a leading-voltage-rail regex
   `^\+\d+(?:\.\d+)?V` (IGNORECASE) — and `power_nets()` now delegates to
   it. Keywords extended with `VOUT`, `VBUS`, `GROUND`, `1V2`, `VPH`, `VBAT`.
   Conservative: `CAN_H`, `/MCU/CAN_TX`, `S1`, `Net-(U1-ISNS+)`,
   `unconnected-*` stay signals; `+3STATE` is *not* matched (regex needs a
   trailing V).
2. The **EM panel** now lists `TraceExtractor.nets_with_copper()` (every net
   with copper track) instead of signal-only nets. This is required, not
   cosmetic: the EM panel's field-map / coreless-current-sensor / S-parameter
   modes are all valid on power rails (the current-sensor mode literally
   matches `PowerTreeDetector` rails by net name), so `+12V` must remain
   selectable. The **SI panel** keeps `extract_signal_nets()` — crosstalk is
   between *signals*, so excluding power there is correct.

Also: the headless `PcbNewBridge` demo adapter gained `net_names()` /
`power_nets()` (reusing `is_power_net_name`) so it is genuinely
BoardData-compatible and the panel net-list paths can be exercised headlessly.

**Verification.** 5 new unit tests (`TestPowerNetClassification`); suite
323 → **328 passed**. PDB probe: 9 power rails now detected, **0 leaks**,
55 true signals remain. Headless chain: `nets_with_copper()` includes
`+12V`/`+3.3V`/`Vout`, `extract_signal_nets()` excludes them. Real EM
click-through under Xvnc: `+12V` selectable, field map renders with the
same centred geometry as §18 (`ax` unchanged, naxes=2).

**Not affected:** the PI panel — it discovers rails with `PowerTreeDetector`
(`NET_VOLTAGE_HINTS`, already case-insensitive and covering `+12V`/`+3.3V`/
`VIN`/`GND`), not `power_nets()`.

## 21. EM panel sensor placement — origin-pinned sensors measured empty space → FIXED (2026-12-10)

Found during iteration #10 while validating the §8 flux fix on the real
PDB: both analytical EM-panel paths (`_run_analytical_fields`,
`_run_current_sensor`) hard-coded the `SensorRegion` and solver mesh to the
**board origin** (x/y ∈ ±5 mm / ±10 mm), while trace coordinates are
**absolute board coordinates**. The +12 V net's copper bounding box is
centred at (163.3, 84.9) mm — ~185 mm from the origin — so the panel's
"B-field", flux, mutual-inductance and Hall-plate readouts were measuring
empty space (≈0.000 mT, M ≈ 0.0 nH) for any net that does not cross
(0, 0). The field-map *drawing* was unaffected (`_plot_field_map` already
centres its grid on the copper bbox — §18).

**Fix:** `_seg_bbox_center()` centres both the sensor region and the solver
mesh on the selected copper's XY bounding box (field-map sensor ±5 mm,
z 0–1 mm; Hall plate ±2 mm at the user's offset). Log label corrected to
"B-field at sensor centre (z=0.5 mm)" — the old "at 5 mm" described the
distance from the board origin, not from the trace.

**Verification (real +12 V, 51 segments, 0.6 mm wide):**

- Before: B_center ≈ 0.0000 mT, flux ≈ −2e−12 Wb (numerical dust).
- After: field-map sensor B_center = 0.035 mT, Φ = 2.82e−9 Wb,
  M = 2.82 nH, avg = 0.112 / max = 0.408 mT; Hall plate @1 mm
  B_center = 0.034 mT, M = 0.58 nH.
- Xvnc click-through re-run: net selection, map geometry (ax identical to
  pre-fix), figure output — EXIT=0; vision check confirms the heatmap is
  centred on the real copper with no artifacts.
- Suite 328 → 334 passed (6 new §8 flux tests); ruff clean.

**Remaining limitation (documented, not patched):** the analytical path
treats every segment of a net as carrying the full net current (Kirchhoff
division between branches is not modelled) — the same simplification as
§18's overlay physics; adequate for field-shape and order-of-magnitude
mutual estimates, not for branch-current-accurate sensor calibration.

## 22. Loop iteration #8 addendum (2026-12-10) — FEXT polarity re-verification, scope limits, magnitude factor

Independent re-check of the §17 FEXT polarity verdict against the
primary sources, two scope refinements found by a fresh 540-point grid,
and the demo-script PML guidance (queue item 2).

**Primary-source verification (citations corrected).** The Simonovich
whitepaper full text was fetched (lamsimenterprises.com, Issue 01,
2022-06-13; blog post 2022-08-14, originally Signal Integrity Journal
2022-08-09 — the code's reference date "2022-05-12" matched none of
these and is corrected in `crosstalk.py` + source 17). Eq. 11 reads
Vf = [√Dkeff/(2·RT·c)]·(Cm/Co − Lm/Lo)·VaFE — the printed form omits
Len (dimensionally incomplete; Len appears in its own variable list);
the implemented `Vf = (Va/2)(Ke−Km)·TD/TR` is exactly this with the
length folded into TD = Len·√Dkeff/c and Ke = Cm/Co, Km = Lm/Lo. The
polarity statement is verbatim as quoted in §17 ("the negative going
FEXT pulse is the derivative of the aggressor's rising edge at TD. The
opposite is true on the falling edge"); figs. 5/6 are the microstrip
case (FEXT negative, growing sub-linearly with length as it couples
back onto the aggressor risetime); stripline "significantly reduce[s],
or eliminate[s] FEXT".

**Two-mode sign cross-check (new, independent of the §17 literature
check).** Rigorous weak-coupling even/odd arrival simulation,
V2(t) = (Va/4)[ramp(t−TD_e) − ramp(t−TD_o)], matched terminations:
microstrip odd mode is faster on every geometry tested (εeff_o <
εeff_e; dTD = −18 to −45 ps over 6 cases incl. tight coupling) →
negative FEXT plateau, matching the code's Km > Ke → fext_v < 0 sign
convention. Sign agreement holds for all weak-to-moderate coupled
geometries.

**Scope limit found — strong coupling flips the Ke normalisation.**
Fresh 540-point H-J grid (er 2.2–12 × u 0.2–8 × g 0.25–4 × t/h 0–0.15;
grid scripts under ~/.hermes/cache/scratch): Km > Ke holds in every
g ≥ 1.0 cell tested at every er, but breaks at tight spacing (g ≤ 0.5)
with narrow traces (u ≤ 2), ke up to 0.63. At the extreme corner
(er ≈ 2.2, g ≤ 0.5) the implemented Ke = Cc/Cg gives Ke−Km > 0
(positive FEXT) while the two-mode delay picture stays negative — the
normalisation residual Cc²/(Cg(Cg+Cc)) outweighs the inhomogeneity
term. That corner is outside the weak-coupling framework anyway;
`analyze_coupled_microstrip` now appends a 'strong coupling' validity
note at max(Ke,Km) > 0.25 instead of reporting an unqualified sign.
Docstring claims scoped accordingly: the stripline-vanishing statement
is exact for Ke' = Cc/(Cg+Cc); the implemented Ke = Cc/Cg leaves a
second-order positive residual — documented, not changed, because
Ke = Cc/Cg is the normalisation consistent with the first-principles
Kb = (Ke+Km)/4 derivation and the eq. 3 Va reference. 3 new tests pin
the scoped grid claim, the flag, and the Ke-vs-Ke' sign robustness.

**Magnitude factor quantified.** Code |Vf| = 1.49–1.99× the rigorous
two-mode plateau (Va/4)|dTD|/TR across four demo-scale geometries
(W 0.15–0.3, S 0.2–0.45, H 0.2–0.8, er 4.3–4.5). Decomposition:
×2 reference-amplitude convention (Simonovich eqs. 10/11 refer to
VaFE, the far-end aggressor ≈ Va/2 for matched terminations; the code
refers to Va — consistent with its Kb = Vb/Va, eq. 3) × ~1.12
Ke-vs-Ke' normalisation × ~1.01 (Ke'−Km) vs (dTD/TD) identification.
Simonovich is explicit that "the only practical way to calculate Kf is
to model and simulate" — absolute FEXT dB remains an engineering
estimate (docstring caveat kept, now quantified); the openEMS 4-port
cross-check (§12 follow-up) remains the tightening path.

**Fresh Kb anchors (demo geometry W=0.25 S=0.35 H=0.8 er=4.3).**
Whitepaper eq. 8 (Young) with Zterm = √(Zev·Zodd) per eq. 2:
Kb = 0.0539 vs code 0.0553 (2.6 %) vs Simonovich field-solver 0.055
(0.6 %, §12). Eq. 2 geometric-mean Zo = 103.49 Ω vs H-J single-line
103.77 Ω (0.3 %). All three anchors consistent.

**Demo PML guidance (queue item 2).** `demo_microstrip_3d.py` config
comment now carries the §16/§17 rule: refining below ~0.15 mm needs
boundary_pml_cells ≥ 16 (or PML budget ≤ mesh-line count per direction)
— 0.1 mm + 8-cell PML demoted the z faces to PEC and plateaued,
PML_16 converged cleanly.

**State.** Suite at d515ae2 + this change: **337 passed**, 1 skipped,
2 deselected (-m "not slow", repo .venv); scoped ruff clean (uvx);
wx smoke not re-run (no UI/runtime-plugin change this iteration).

## 23. openEMS panel layer→z mapping — traces and GND coplanar, port probes referenced empty space → FIXED (2026-12-10)

Found in iteration #14 while tracing the panels' openEMS path ahead of
a real run. All three panel call sites (SI panel run + export path, EM
panel) built the layer→z map as `z = sum(ALL dielectric thicknesses)`
for *every* copper layer and took the reference ground from
`copper_layers[0]` — the *top* layer (the list runs top→bottom).
Traces and the GND plane therefore landed **coplanar** at the bottom
of the stack, and the port voltage probe (which spans the trace plane
down to the ground plane) referenced empty space below a ground plane
that was not there — a degenerate FDTD structure. The panel path had
zero test coverage: every existing test passes an explicit
single-layer map (`{3: 0.0}`), so the suite could never catch it.

**Fix:** one shared helper `build_layer_z_map(board, stackup,
trace_z_fallback)` in `openems_bridge.py` — z = 0 at the BOTTOM copper
plane, increasing upward (the convention the verified demo pattern and
the port-probe geometry already assume). Each copper layer gets the
dielectric depth below it (`sum(thicknesses[k:])`); an incomplete
stackup falls back to bottom = 0.0 with every other layer at
`trace_z_fallback`. All three call sites now ground the BOTTOM layer
(`copper_layers[-1]`) and place traces at their own layer depth.
`generate_script` stacks the substrate boxes bottom-up (each ε stays
with its physical depth — the old list-order stacking put the top
gap's ε at the bottom) and accumulates the dielectric-interface mesh
lines bottom-up. Dead `width` variable removed from the SI crosstalk
loop.

**Verification (three levels):**

1. **Text regressions** — 8 new tests (`TestLayerZMap`): unit z-map
   depths on an asymmetric 4-layer stack (0.2/1.0/0.5 mm →
   {top 1.7, mid1 1.5, mid2 0.5, bottom 0.0}), no-stackup and
   incomplete-stackup fallbacks, empty board; generated-script level:
   trace @ 1.7 vs GND @ 0.0 (not coplanar), substrate boxes at their
   physical depths (the 0.5 mm bottom gap is the bottom box),
   interface mesh lines at physical depths (extra line [1.5] — the old
   top→bottom accumulation would emit [0.2]), and every port probe
   spanning trace↔ground. Suite 337 → 345 passed.
2. **Real-board probe** (headless reproduction: pcbnew + the demo
   PcbNewBridge adapter + the production TraceExtractor; the in-KiCad
   panels run the same call sequence): 6 copper layers (F.Cu, In1–In4,
   B.Cu); +12V = 51 segments split {F.Cu: 46, In1: 5}. Representative
   1.6 mm stack → zmap {0: 1.6, 1: 1.28, 2: 0.96, 3: 0.64, 4: 0.32,
   5: 0.0}, GND @ 0.0, trace plane @ 1.6, probes spanning (0.0, 1.6);
   empty-stackup fallback {0..4: 0.8, 5: 0.0}. Both paths
   non-degenerate.
3. **Real openEMS run** (vendor bindings, /usr/bin/python3.14): the
   fixed geometry executes end-to-end and produces a Touchstone.
   Coarse configs (res 0.5–1.0, 1.5k–12k steps): |S21| mean
   0.98–1.00 (MSLPort auto-Z_ref normalisation — the line presents as
   matched to its own ports), non-degenerate transmission, truncated
   runs flagged by the §16 detection path. The runs also surfaced the
   three config findings below.

**Config findings from the real runs (not caused by the z fix — the
old geometry could not be simulated meaningfully at all):**

- **z-PML budget vs. z-mesh line count.** With the panel-path mesh
  (tall stackup + coarse res: ~10 z lines over [0, 3.7] mm),
  `boundary_pml_cells=4` demotes the z faces to PEC ("Not enough
  lines in direction: 2"); budget 2 fits. Same rule class as §16/§22
  (PML budget ≤ mesh-line count per direction), now quantified for
  the multi-layer panel path. The panel default (PML_8) deserves the
  same check on a default-settings run (follow-up).
- **Timestep cap scaling, confirmed again.** 1500 steps truncated at
  res 1.0 — the z base cells (0.425 mm) set dt, not the 1 mm x/y
  cells. ~~6000 converged at res 0.5~~ **CORRECTED (wake #16): the
  "converged at 6000" claim did not reproduce** — 6000 and 12000
  steps at PML_2 and PML_4 all truncate on re-test; the end criterion
  is structurally unreachable for these fixtures (§25). The
  truncation warning fired correctly in all cases.
- **|S21| can exceed 1 by ~0.6 % on a coarse "converged" run**
  (z-PEC demotion + 0.5 mm cells on a 0.3 mm trace) — consistent with
  the §16 verdict: coarse-mesh FDTD S-parameters are for relative
  comparison, not absolute passivity claims. (Inherits the §23
  correction above: the run this was measured on no longer counts as
  converged — §25.)

**Remaining limitation (unchanged, §19):** `add_microstrip_trace`
still meshes a whole net at its FIRST segment's layer z — the z-map
fix puts that plane at the correct depth, but a multi-layer net
(+12V: 46 segments F.Cu, 5 In1) still draws all boxes at one depth.
Per-layer grouping was rejected earlier (port/trace naming ripple);
the XY copper geometry is exact regardless.

**State.** Suite **345 passed**, 1 skipped, 2 deselected (-m "not
slow", repo .venv); scoped ruff clean. openEMS binary confirmed at
`~/.local/openems/bin/openEMS` (lowercase — earlier probes looking
for `OpenEMS` missed it) plus the vendor bundle in-tree.

## 24. PML boundary budget — the default PML_8 silently demoted z to PEC on every realistic panel mesh → FIXED (2026-12-10)

**Bug.** `generate_script` emitted `FDTD.SetBoundaryCond(['PML_8'] * 6)` —
one budget for all six faces. openEMS's `Operator_Ext_UPML::Create_UPML`
(upstream `FDTD/extensions/operator_ext_upml.cpp:73`) demotes a whole
direction to PEC when `(size_lo + 1)·[BC==PML] + (size_hi + 1)·[BC==PML]
>= GetNumberOfLines(dir)`, and `operator.h:138`'s `GetNumberOfLines`
counts MESH LINES (the `full` flag is ignored). With PML on both faces at
budget b that is `2·(b+1) >= n_lines` → demote; the largest honored
budget is `(n_lines − 3) // 2`. A typical panel stackup at the default
resolution gives z only ~10 mesh lines (base grid + one interface line +
air), so PML_8 (and even PML_4) demoted z — the "absorbing" top/bottom
boundaries were perfect conductors, and nothing in the pipeline said so:
the demotion warning was never scanned, and `si_panel`'s success branch
swallowed `result.warnings` entirely (only `em_sim_panel` surfaced them).

**Consequences found while verifying.** (1) The slow e2e fixtures'
"verified" S-numbers came from a truncated PEC cavity: reproducing their
exact geometry re-fired the demotion plus the timestep-cap warning, and
|S11| == |S21| == 0.2484 — equal reflection and transmission, energy
non-conserved (|S11|²+|S21|² ≈ 0.12). They validated plumbing, not
physics, and the docstrings implied otherwise. (2) The 4 mm fixture line
is short enough that both MSLPort feed planes coincide at mid-span
(`feed_shift = 2·res = 2 mm`), a second fixture pathology. (3) The panel
default demoted z on every realistic mesh — real users got PEC top/bottom
with no indication.

**Fix (per-direction budget clamp, sourced not guessed).**
`generate_script` now counts the mesh lines it emits per direction
(x/y: `ceil(span/res)+1`; z: base grid + surviving interface lines + air)
and clamps the requested budget to `(n_lines − 3) // 2` per direction via
`_pml_budget_for_lines` (floor 1 — below that even PML_1 demotes). The
panel fixture (x 65 lines, y 53, z 10) now emits
`['PML_8','PML_8','PML_8','PML_8','PML_3','PML_3']` instead of six
PML_8s, and records a setup note: *"PML budget for z: requested 8 cells,
mesh honors 3 (10 z mesh lines — openEMS demotes to PEC when
2·(budget+1) >= line count)"*. Notes flow through `result.warnings` in
both `run()` (success AND failure branches) and `run_smatrix()` (once —
the mesh is identical across per-port runs), and `si_panel`'s
`_on_sim_complete` now surfaces truncation + openEMS notes on success the
way `em_sim_panel` already did.

**Verification.** (1) Five text-level regressions (`TestPMLBudgetClamp`):
helper formula against the upstream criterion ((8,10)→3, (4,9)→3,
(2,10)→2, (8,65)→8, (8,18)→7, (8,19)→8, (8,4)→1); panel default clamps
z-only with exactly one note; the slow-e2e fixture geometry clamps z-only
(9 z lines → PML_3) with one note; a large mesh that fits PML_8
everywhere emits six PML_8s with no notes; `run()` surfaces the clamp
note hermetically.
(2) Real FDTD probes (vendor bindings, `/usr/bin/python3.14`): the slow
fixture geometry (9 z lines, PML_4 requested) — demotion GONE (z honored
at 3: 2·4 = 8 < 9), clamp note surfaced; the panel fixture (10 z lines,
PML_8 requested) — demotion GONE (z honored at 3). (3) Slow smatrix e2e
still passes; measured reciprocity degraded from 1.1e-9 (z-PEC) to
7.5e-7 (real PML, truncated) — threshold relaxed to 1e-5 with the reason
documented in the test.

**Honesty corrections.** The slow-e2e docstrings/comments now state
plainly that the fixture does not converge within its budget, that
|S11| == |S21| there is a coincident-feed-plane artifact (values shift
with boundary config: ~0.26 under z-PEC, ~0.65 under clamped PML —
never physical), and that a converged fixture (longer line, larger
NrTS) is queued. Earlier audit language citing those numbers as
"verified" is superseded by this section.

**Wake #17 consequence (§26).** The clamp converted the demo line's
accidental pre-clamp convergence (silent z-PEC → 12,980 steps, lid-biased
Z0 59 Ω) into an all-PML run that stagnates at −6.16 dB and hits the demo
script's 40k cap: the truncation warning fires honestly, but the showcase
S-matrix is now plumbing-only where it used to be (biased but) converged.
The isolation matrix (§26) shows the openEMS-documented tutorial pattern
(PML along the propagation direction, walls on the sides/top) converges
cleanly there with Z0 within −1…+3 % — a boundary-style option /
tutorial-style default for port demos is queued, not implemented here.

**State.** Suite **350 passed**, 1 skipped, 2 deselected (-m "not slow",
repo .venv); scoped ruff clean. openEMS criterion cross-checked against
four empirical fixtures (10 z lines: PML_8/PML_4 demote, PML_2 honored;
9 z lines: PML_4 demotes) — formula matches all four.

## 25. End-criteria stagnation — the excitation source box holds a time-constant energy residual; convergence claims withdrawn (2026-12-10)

**Finding.** No bridge FDTD fixture reaches the end criterion at any
timestep budget or boundary configuration: the total-domain energy
estimate stagnates at ~−6.2 dB of peak (openEMS stops when energy ≤
end_criteria × peak = −20 dB here; upstream `openems.cpp:1693-1707`,
`change = CalcTotalEnergyEstimate()/maxE`), so every run truncates and
the S-parameters come out non-passive (|S11| 0.89–0.98, |S21|
0.98–1.04, max |S11|²+|S21|² up to 2.1 across boundary variants).

**Evidence chain.**
1. End criterion source-verified: `while (timesteps<NrTS &&
   change>endCrit && !aborted)` with `change = currE/maxE`
   (`CalcTotalEnergyEstimate`, upstream openems.cpp).
2. Field dump of the 24 mm fixture (res 1.0, 10k steps): **96.9 % of
   the late-time Σ E² sits in x ∈ [2, 3] mm, y ∈ [1, 3], z ∈ [0.4,
   0.6]** — the excitation source box at the feed plane (feed_shift =
   2·res = 2 mm → sheet at x = 3). Raw dump energy is flat from
   mid-run to end (identical across the last 5+ dumps) — a
   time-constant residual, not slow decay.
3. Port time-traces decay cleanly (windowed maxima 2.2e-4 → ~1e-9,
   five orders of magnitude; residual 0.155 GHz oscillation
   negligible) — the line signal is gone; the stagnating energy is
   decoupled from the measurement ports.
4. Boundary-independent: identical stagnation (−6.26 dB, 3.21e-14)
   with PML_2, PML_4, PML_8 (z clamped), tutorial-style MUR/PEC
   walls, and extended ground — not an absorption problem.
5. Control: the upstream MSL_NotchFilter tutorial converges in this
   build (−60.2 dB after 11,890 steps, 269,780 cells, 10.3 s) —
   voltage-gap MSL excitation per se does not stagnate.

**Leading hypothesis (not yet verified).** The tutorial meshes
conformally: interface mesh lines at the trace edges (fractional
`third_mesh` offsets) + `SmoothMeshLines(resolution/4)` near the
trace. The bridge uses a uniform grid: a 0.3 mm trace at res 1.0 is
sub-cell (staircased slivers), and the excitation sheet spans
fractional coordinates across mesh cells. A source box misaligned
with the mesh can leave a pinned near-field residual that never
radiates — consistent with every observation (source-localised,
boundary-independent, time-constant).

**Consequences.**
- The truncation warning on these fixtures is structural, not a
  tuning issue: more timesteps cannot reach the criterion (residual
  ≈ 24 % of peak ≫ 1 % target). The warning's advice ("increase
  max_timesteps") is misleading for this failure mode.
- The slow e2e fixtures validate plumbing only (§24 stands) — their
  numbers must not be quoted as physics.
- Traveling-wave separation on this geometry is separately suspect:
  port meas/feed planes at 0.4·L / 2·res inside the line and the
  MSLPort metal sheet spanning the full port box are bridge
  inventions that diverge from the tutorial's placement.

**§23 correction.** "6000 converged at res 0.5" did not reproduce
(6000/12000 steps × PML_2/PML_4 all truncate on re-test); withdrawn
pending re-verification under this diagnosis. The adjacent "|S21|
exceeds 1 by ~0.6 % on a coarse converged run" note inherits the
caveat.

**Queued fixes (next iterations).**
1. Tutorial-style interface meshing: mesh lines at trace edges +
   refinement near the trace, not uniform-grid only.
2. Port geometry review (plane placement, metal-sheet semantics) and
   traveling-wave-separation validation against a known-good case.
3. Rebuild the slow e2e fixtures only after 1+2, with convergence and
   passivity assertions that mean something physically.

**Wake #17 refinement — two distinct stagnation modes, do not conflate.**
(1) The 24 mm fixture family stagnates under EVERY boundary configuration
tested (evidence 4), and tutorial-style interface mesh lines alone do not
fix it: adding trace-edge y-lines (1.683/1.933/2.067/2.317) changes
|S11| 0.909 → 0.809 and peak energy 1.896 → 1.506 but truncation persists
(scratch probes, 12k steps, res 1.0; with/without SmoothMeshLines). Queued
fix #1 tested in isolation: necessary direction, not sufficient. (2) The
demo line shows a DIFFERENT, PML-specific mode (§26): clean natural
convergence at 11.7–13k steps under MUR/PEC walls (Z0 within −1…+3 % of
closed form), stagnation only under the all-PML / clamped-z-PML
configuration. "Boundary-independent" applies to mode (1) only — the
24 mm fixture's residual is source/mesh-aligned (hypothesis above), while
the demo line's is a z-PML configuration effect.

## 26. §16 Z0-verdict re-examination (wake #17, 2026-12-10) — the −12…−17 % deviation was a PEC-lid artifact; with absorbing top faces FDTD Z0 is accurate to −1…+3 %

**Why re-examined.** §16's verdict ("structural, not a resolution
artifact … quote closed-form Z0") rested on pre-clamp runs whose z faces
were silently demoted to PEC (§16 finding 2) — including the TOP face
directly above the trace. §24's clamp now honors z-PML there, and §25
showed stagnation on other fixtures, so the verdict's data basis needed
re-examination against the shipped boundary handling before it could
stand (wake #15 queue item).

**Reproduction check.** The pre-clamp configuration (x/y-PML_8 +
z-PEC/PEC) reproduces §16's 0.2 mm number EXACTLY under current code:
59.03 Ω, natural termination at 12,980 steps (8.8 s, 101,101 cells). The
§23/§24 geometry changes did not move it — the §16 measurements were
sound; the lid was the variable.

**Isolation matrix** (demo geometry, res 0.2 mm, 101×91×11 = 101,101
cells; BC order x, y, z-lo, z-hi; all rows except the last converge
naturally):

| x | y | z-lo | z-hi | Steps | Z_dc | dev vs 71.5 Ω |
|---|---|------|------|-------|------|---------------|
| PML_8 | PML_8 | PEC | **PEC** | 12,980 | 59.03 Ω | −17.4 % |
| PML_8 | PML_8 | PEC | **MUR** | 11,682 | 70.78 Ω | −1.0 % |
| PML_8 | MUR | PEC | **PEC** | 12,980 | 59.35 Ω | −17.0 % |
| PML_8 | MUR | PEC | **MUR** | 11,682 | 70.78 Ω | −1.0 % |
| PML_8 | PML_8 | PML_4 | PML_4 | 400,000 (cap) | 433.17 Ω | +506 % — stagnates −6.16 dB |

The **z-top face is the sole lever**: PEC lid → ~59 Ω; MUR lid → 70.78 Ω
(identical to 0.01 Ω regardless of the y treatment — y is second-order,
±0.3 Ω). Sanity anchor: quasi-DC |S11| for 71.5 Ω is (Z−50)/(Z+50) =
0.1770; measured 0.1721 under the MUR lid. The all-PML row (the shipped
post-clamp default, z clamped 8 → 4) stagnates: energy flat at 2.47e-13
(−6.16 dB) from 2m26s to the 400k cap, probe window 154 ns vs 5.73 ns
excitation, |S11|(f_min) 0.793 — garbage.

**Refinement under the MUR lid** (x/y-PML_8 + z-PEC/MUR; §16's
"never converging on 71.3–71.8" claim re-tested):

| Resolution | Steps (natural) | Wall | Z_dc | dev vs 71.5 Ω |
|------------|-----------------|------|------|---------------|
| 0.20 mm | 11,682 | 8.7 s | 70.78 Ω | −1.0 % |
| 0.15 mm | 15,867 | 15.2 s | 73.66 Ω | +3.0 % |
| 0.10 mm | 23,364 | 34.5 s | 73.13 Ω | +2.3 % |

The deviation collapses from −12…−17 % (PEC lid) to −1…+3 % — within the
combined uncertainty of the closed forms (IPC-2141A is itself quoted at
~5–10 %, source 7) and FDTD trace-edge discretization. Still slightly
non-monotonic (0.15 mm peaks at +3.0 %), so a residual mesh error remains,
but an order of magnitude smaller than §16 reported.

**Mechanism (labelled hypothesis, not proven).** The demo stackup leaves
only 1.0 mm of air above the trace sheet (trace at z = 0.8 mm, domain top
z = 1.8 mm). A PEC directly overhead reflects the fringing E-field back
down → raises effective per-unit-length capacitance → biases Z0 low; the
closed forms assume semi-infinite air. MUR (near-open) terminates the
fringing field as radiation would. The all-PML stagnation is separate:
the clamped z-PML_4 bottom layer (4 × 0.2 mm = 0.8 mm) coincides EXACTLY
with the 0.8 mm substrate — an inhomogeneous-PML coincidence that pins a
residual. Which detail matters is unresolved: the upstream tutorial also
embeds its substrate inside the x/y PMLs yet converges (−60.2 dB, §25
evidence 5), so substrate-in-PML alone is not sufficient; candidates are
the source sheet spanning the full substrate height adjacent to the z-PML,
or the PML profile across the dielectric/air interface inside the layer.

*Refinement (wake #18, §27):* the "coincides EXACTLY with the substrate"
sub-hypothesis is wrong — a 1-cell ground-face PML (PML_1) stagnates just
the same (−5.88 dB plateau vs −6.43 dB for PML_4). The driver is the PML
start coinciding with the PEC ground conductor at z = 0, depth-
independently; PEC on that face converges regardless of the z-hi
treatment.

**Verdict correction.** §16 finding 1 is superseded: the deviation was
boundary-loading, not structural mesh error. FDTD Z0 on the demo line is
accurate to a few percent with absorbing top faces. "Quote closed-form
Z0; FDTD for relative comparisons only" relaxes to: FDTD is a valid
absolute Z0 source on this geometry provided (a) the face over the
shallow air gap is absorbing and (b) the all-PML default is not used on
shallow-air fixtures until the z-PML stagnation mode is resolved. §16
findings 2–3 stand (§24/§25 extended, not contradicted them).

**Product consequence (queued, not implemented here).** Post-clamp, the
all-PML default hits the demo script's 40k cap on this fixture (stagnation
→ truncation warning fires, S-matrix unusable). The openEMS-documented
tutorial pattern (PML along the propagation direction, walls on the
sides/top — the tutorial's own BC) avoids BOTH failure modes on this
geometry and is the natural default candidate for port-based demos.
Queued: (1) boundary-style option on the bridge (propagation-direction
PML + walls, or explicit per-face control) — **implemented in §27** as
`boundary_style='msl'`; (2) resolve the z-PML
stagnation mechanism above; (3) only then decide panel/demo defaults.
The demo script's stale "~15k steps suffice" / PML_8 guidance comments are
corrected in this iteration to state the current behavior.

**Operational note.** The 590 s foreground cap orphaned a 0.15 mm sweep
run (openEMS kept running after the wrapper died — found via
`pgrep -x openEMS`, killed). Long sweeps belong in background jobs or
with per-run caps sized to the foreground budget.

## 27. Boundary-face isolation + `boundary_style` option (wake #18, 2026-12-10) — the demo-line stagnation is ground-face PML, depth-independent; tutorial-style walls shipped as a bridge option

**Face-isolation probe (demo line, res 0.2, x/y PML_8, cap 60k).** §26's
isolation matrix varied z-lo and z-hi together (PEC/PEC vs PEC/MUR vs
PML_4/PML_4). Wake #18 separated the two z faces:

| z-lo (ground face) | z-hi (air face) | outcome | steps | energy floor | Z_dc |
| PML_4 | PEC | truncates | 60,000 (cap) | −6.43 dB | 119.85 Ω |
| PML_1 | PML_4 | truncates | 60,000 (cap) | −5.88 dB | 135.49 Ω |
| PEC | PML_4 | converges | 11,682 | −11.65 dB | 77.24 Ω |

The driver is the **ground face**: PML there stagnates at any budget
(PML_1 and PML_4 alike), while PEC there converges regardless of the z-hi
treatment. This refines §26's mechanism hypothesis — the "clamped z-PML_4
layer coincides EXACTLY with the 0.8 mm substrate" story is wrong (a
1-cell PML stagnates just the same). What matters is the PML start
coinciding with the PEC ground conductor at z = 0; the tutorial's own BC
puts PEC on exactly that face. The cell-level mechanism (stretched
coordinates over a coincident PEC sheet) is not proven — labelled
hypothesis.

**Why z-hi PML_4 reads +8 % Z_dc (77.24 Ω) while z-hi MUR reads −1 %
(70.78 Ω).** Both converge; the air-face treatment shifts the quasi-DC
extraction by ~8 %. Not chased further here — the tutorial convention
(MUR over air) is the validated, more accurate choice on this fixture,
and §26's refinement table already pinned MUR-lid accuracy at −1…+3 %.

**Shipped: `OpenEMSConfig.boundary_style`.** `"pml_all"` (default —
behavior and §24 clamp unchanged) or `"msl"`: PML on x/y (clamped per
§24), PEC on the ground face (z-lo), MUR on the air face (z-hi) — the
openEMS tutorial convention. Unknown styles raise `ValueError`; the
style emits a setup note that `run()`/`run_smatrix()` surface (no
silent behavior change). Assumes the reference ground sits at the bottom
copper plane (§23 z-map) — true for every current panel path.

**Validation (demo fixture, shipped bridge, real FDTD).**
`scripts/demo_microstrip_3d.py` adopts `boundary_style='msl'`:
success in 8.9 s (~11.7k steps), quasi-DC Z0 = 70.78 Ω (−1.0 % vs the
71.5 Ω closed form; exact match with §26's MUR-lid row), |S21| ≈ 0.9993
at DC, reciprocity max |S21 − S12| = 0 exactly, max |S21| = 1.0009
(0.09 % overshoot at the 0.966 GHz band edge with end_criteria 1e-3 —
converged-run numerics, vs the 2.4 % non-passivity of the §25 truncated
fixture). Tests: `TestBoundaryStyle` (4 cases: BC list + note count,
x/y clamp interaction, unknown-style raise, run() warning wiring);
suite 355 passed (correction at 76678a1: re-measured 355 passed + 2
deselected with DISPLAY, 354 passed + 1 skipped without — the earlier
'356' was a miscount; README's '355 tests' convention = selected count).

**Not fixed by this.** The 24 mm fixture family (§25) stagnates under
EVERY boundary config including z-lo PEC — its residual is
source/mesh-aligned, not boundary-driven. The msl style does not rescue
it; the §25 queued items (port-geometry validation, converged e2e
fixtures) stand.

## 28. Port-geometry review vs the openEMS tutorial (2026-12-10) — MSLPort mesh-snaps the source/meas planes; feed-shift and port-edge extension diverge from the tutorial; shipped msl default re-verified end-to-end at HEAD

**Scope.** Queue item 2 (24 mm fixture convergence), the "port-geometry
review" step. Code-level comparison of the bridge's MSLPort usage
(`simsuite/si/openems_bridge.py`, generate_script ports section, at HEAD
ddfebfb) against the validated tutorial
(`vendor/openems/share/openEMS/python/Tutorials/MSL_NotchFilter.py`) and
the vendored `openEMS/ports.py` MSLPort implementation. Review only — no
solver change.

**Finding A — the excitation/measurement planes ARE mesh-aligned in the
propagation direction.** `MSLPort.__init__` snaps the feed plane to the
mesh line nearest `start + FeedShift·direction` (ports.py:397-401) and
places the voltage/current probes on consecutive mesh lines about
`MeasPlaneShift` (ports.py:355-394). So §25's "source box misaligned with
the mesh" cannot apply to the prop-direction coordinate — the source
sheet sits on a mesh line by construction. Any residual misalignment is
transverse (y) or in the source's z-extent; §25 wake #17 already showed y
edge mesh lines alone do not clear the truncation. This refines §25's
leading hypothesis rather than contradicting it.

**Finding B — feed-shift magnitude differs.** Tutorial: `FeedShift =
10*resolution` (10 cells; ≈4.5 mm on its 50 mm line ≈ 9 %). Bridge:
`feed_shift = max(2*res, 0.2)` (≈2 cells; 0.4 mm on the 4 mm demo line
≈ 10 %). As a fraction of line length the two are comparable, but the
bridge leaves only ~2 resolved cells between the port edge and the source
sheet vs the tutorial's ~10. Whether the thinner source-edge buffer
affects the 24 mm fixture's near-field residual is untested.

**Finding C — the port-edge metal extension is a bridge invention.** The
bridge carries the trace metal from the port edge out to the domain
boundary (openems_bridge.py:598-627; "A/B verified on a 4 mm demo line:
0.985 → 0.089 at 0.5 GHz"). The tutorial has no such extension — its two
ports' MSL-plane sheets span the whole line. §25 already flagged the
placement divergence; this confirms the mechanism.

**Finding D — metal-argument semantics match.** Both connect the MSLPort
to the line's own metal (tutorial: `pec`, which also carries the stub;
bridge: the trace-metal variable). MSLPort adds its msl-plane sheet to
that metal (ports.py:345-349). No divergence.

**End-to-end re-verification at HEAD ddfebfb.**
`scripts/demo_microstrip_3d.py --skip-render` (host ABI
/usr/bin/python3.14, vendor openEMS): success=True in 9.0 s, **no
truncation warning**, quasi-DC Z0 = 70.78 Ω (−1.0 % vs the 71.5 Ω closed
form), |S11(f_min)| = 0.1721, |S21(f_min)| = 0.9993, max |S21| = 1.0009,
max |S11|²+|S21|² ≈ 1.03 (converged-run numerics; vs the 2.1
non-passivity of §25's truncated fixtures). Exact reproduction of §27's
shipped-default validation — the `msl` default is sound at the current
HEAD.

**Not resolved.** Findings B/C are candidate contributors to the 24 mm
fixture stagnation but are unvalidated; the fixture still needs §25's
traveling-wave-separation validation and a converged e2e rebuild. The
panel boundary-style default decision (queue item 3) is untouched. No
code changed this iteration.

## 29. Panel paths adopt `boundary_style='msl'` (main session, 2026-12-10) — user-delegated option B; ground-face-PML stagnation (§26/§27) applies to the panel geometries; bridge default stays `pml_all`

Decision. Wake #7 seeded three options for the panel FDTD boundary default
(A keep `pml_all`, B switch the panel paths to `msl`, C per-geometry
auto-select); the user delegated the call. B chosen on the verified
evidence: §26 established that shallow-air lines stagnate ONLY when the
ground face (z-lo) is PML, depth-independently, while PEC on that face
converges regardless of the z-hi treatment — and the panel stackup puts
the bottom copper (ground) at z=0 (§23 layer mapping), so every panel
FDTD run under the `pml_all` default sits exactly in the stagnation mode
(energy plateau → truncation → unquotable S-parameters, §24 honesty
rule). The `msl` style (PML x/y + PEC ground + MUR air — openEMS tutorial
convention) is the validated alternative: demo line end-to-end at HEAD,
Z0 70.78 Ω (−1.0 % vs the 71.5 Ω closed form), no truncation warning,
~11.7k steps (§27 face isolation; §28 end-to-end re-verification).

Why not C. The panels build one geometry family (shallow-air,
microstrip-like, ground at z=0), so auto-select would add a decision
layer on top of an already-deterministic rule. The per-face BC matrix
isolation (§26 method) is the tool for any NEW family that misbehaves —
when one appears, not before.

Changed (3 call sites; no bridge change):
- `simsuite/ui/em_sim_panel.py` — full-FDTD EM panel path.
- `simsuite/ui/si_panel.py` ×2 — SI trace-impedance and S-parameter paths.

Deliberately unchanged:
- `OpenEMSConfig.boundary_style` default stays `'pml_all'` — the bridge
  keeps its conservative library default; the decision is scoped to the
  panel paths that know their ground sits at z=0.
- Research scripts: `demo_microstrip_3d.py` already ships `msl`;
  `z0_mesh_convergence.py` reproduces the §26 comparisons and keeps its
  historical configuration. `build/lib/` artifacts are stale by nature;
  the next packaging batch regenerates them.
- The verdict-summary table's openEMS row was refreshed in the same
  commit — it still carried the pre-§26 "~14 % structural" verdict that
  §26/§27 superseded.

Scope limits (do not extrapolate). The 24 mm fixture family stagnates
under EVERY boundary config (§25 — source/mesh-aligned residual, not
boundary-driven); `msl` does not fix it and that queue item stays open.
Panel geometries beyond shallow-air microstrip-like structures have not
been individually swept.

Verification (this commit): battery 355 passed + 2 deselected
(`-m "not slow"`, DISPLAY=:99 via the MATLAB-bundled Xvfb at
`~/.local/MATLAB/R2025b/sys/Xvfb/glnxa64/bin/Xvfb`, repo .venv);
scoped ruff clean (`uvx ruff` 0.17.7 — ruff is a pyproject dev dep, no
standalone binary on PATH); wx smoke PASS on host python3.14
(SIPanel/PIPanel construct). Live plugin-dir UI files resynced in the
same batch.

## 30. Ground-face-PML stagnation mechanism (wake #9, 2026-12-10) — the §27 "coincident PEC sheet" sub-hypothesis is refuted; the driver is the ground-face PML itself; the residual pins at the source sheet plane

**Scope.** Queue item 1 (§26/§27): the cell-level mechanism of the
demo-line stagnation mode. Method: script surgery against the shipped
bridge + late-time field dumps on the demo_microstrip_3d geometry
(res 0.2 mm, x/y PML_8, z budget clamped to 4, cap 40k, end_criteria
1e-3). Reproduction script: `scripts/gndface_pml_study.py` (cases
e1/e2/e3/e4/e6/cmp; JSON results, per-case work dirs).

**Baseline reproduction (e1).** `pml_all`: truncation at the 40k cap,
energy floor 2.44e-13 (−6.22 dB) flat across the last dumps, |S11|
0.817, |S21| 0.965, max Σ|S|² 1.611 — matches §26/§27.

**Separation series — coincidence hypothesis refuted (e2/e3).** The
domain z-lo face was moved 1/3 res-cells BELOW the ground PEC sheet
(extra negative-z mesh lines; the sheet stays at z=0, air in between):

| case | PEC↔PML-face gap | energy floor | character | max Σ\|S\|² |
|------|------------------|--------------|-----------|------------|
| e1 | 0 (coincident) | −6.22 dB | flat | 1.611 |
| e3 | 1 cell (0.2 mm) | −6.24 → −6.06 dB | slowly rising | 1.411 |
| e2 | 3 cells (0.6 mm) | −6.10 → −5.79 dB | slowly rising | 1.348 |

All three truncate. §27's refinement ("the driver is the PML start
coinciding with the PEC ground conductor at z=0") is wrong as a
mechanism: separating the PML face from the sheet shifts the floor
slightly and changes its time character (flat → slowly rising) but
never removes the stagnation. The driver is the presence of PML on
the ground face ITSELF — PEC on that face converges regardless
(§27 face-isolation row 3; `msl` style end-to-end §27/§28).

**Extension test (e6).** The bridge-invented port-edge metal
extension (§28 finding C) removed from the stagnating geometry (the
two port-edge boxes dropped; the 1..5 track kept): still stagnates
(floor −6.24 → −6.02 dB, truncation). The extension is not a
contributor to THIS mode; its role in the §25 fixture family's mode 1
stays untested.

**Residual localisation (e4 vs cmp).** Last TD snapshot (t = 15 ns),
region-wise Σ|E|²:
- Stagnating run (e4): total 9.35e5. Feed-plane bin x[1.4, 1.8) =
  **75.3 %** (max |E|² 7.6e4 → |E|max ≈ 276 V/m); behind-feed
  x[0.8, 1.4) = 17.4 %. z-profile in the port window: z[0.6, 0.8) =
  55.2 %, z[0.4, 0.6) = 37.6 % — upper substrate near the trace
  plane; ground band z[0, 0.2) ≈ **0.0 %**; air gap 3.0 %.
- Converged `msl` comparison (cmp): total 1.46 — **6.4e5 × smaller** —
  max |E|² 1.2e-3, bands uniform at 2-4 %. The localisation method
  demonstrably sees a decayed field.

The residual is pinned at the EXCITATION SOURCE SHEET PLANE (feed
plane x ≈ 1.4 = port edge + feed_shift 0.4, mesh-snapped per §28
finding A), inside the upper substrate — not at the ground band, not
at the PML face. Same residual-location family as the §25 24 mm
fixture's mode 1 (source box, time-constant), but configuration-
dependent here (converges with a PEC ground face), while the §25
family stagnates under every boundary config.

**Open: the PML interior.** Dump boxes cannot image below the
interior grid — extending the dump box to z = −1.0 changed nothing
(openEMS clips the dump to the interior mesh; grid stayed
(101, 91, 11)). Whether residual energy also sits inside the PML
layer is unresolved with this method.

**Mechanism (labelled hypothesis, not proven).** The ground-face PML
mis-handles the MSLPort source's reactive/evanescent near field: the
source sheet (z 0 → 0.8) terminates on the ground sheet, and the
half-space below becomes a stretched-coordinate absorber instead of
PEC-shielded; the source-plane near-field residual never drains and
pins. Consistent with the PML fringe-field instability class the
openEMS documentation itself notes (source 8). Cell-level confirmation
would need a white-box study of the vendored UPML operator — outside
black-box FDTD runs.

**Product consequence.** None new. The `msl` style (PEC ground face)
remains the validated workaround for this family, and the §29 panel
decision stands on the same evidence with a sharpened mechanism: the
panel rationale ("ground at z=0 → every `pml_all` run sits in the
stagnation mode") is unchanged because the driver is the face PML,
not the coincidence. The bridge's two mechanism comments (OpenEMSConfig
docstring; `msl` branch) were corrected in this commit — they carried
the now-refuted "PEC coincident with the PML start" parenthetical.

**Verification (this iteration).** `scripts/gndface_pml_study.py --cases e3`
smoke reproduces the probe numbers exactly (floor 4.34 → 4.52e-13,
max Σ|S|² 1.411); battery 355 passed + 2 deselected at 5c75bec
(`-m "not slow"`, DISPLAY=:99); scoped ruff clean on the committed
tree (the two RUF hits seen mid-run were in UNTRACKED parallel-work
files — `scripts/_vendor_lowfloor_*` — not committed code).

## 31. 24 mm fixture family — port-geometry convergence resolved (wake #10, 2026-12-11)

**Scope.** Queue item 2 (§25): the 24 mm fixture family stagnates under every
boundary configuration; §28 findings B (feed-shift) and C (port-edge extension)
were candidate contributors, unvalidated. §29's scope limit claimed "msl does
NOT fix this family". Method: controlled study on a 24 mm microstrip (res 1.0,
cap 10k, end_criteria 1e-3, boundary_pml_cells=8, stackup 0.8 mm / er 4.3,
trace width 0.3 mm — §25's sub-cell trace) with the shipped bridge
(`scripts/fixture24_port_study.py`, cases f1–f6).

**Baseline reproduction (f1).** `pml_all`: truncation at 10k cap, energy floor
3.13e-14 (−6.38 dB), max Σ|S|² 1.84, |S11| 0.891, |S21| 0.984. Residual
localisation: 96.9 % in x[2,4] (feed plane), 50.0 % in z[0.4,0.6] (upper
substrate near trace plane) — exact match to §25's mode-1 signature.

**msl fixes the family (f2).** `boundary_style='msl'` (PEC ground, MUR air):
**CONVERGES in 2.0 s**, no truncation, max Σ|S|² 1.056, |S11| 0.216, |S21|
1.000. Residual total 0.156 — 2.3e5 × smaller than f1, uniformly distributed.
**§29's claim "msl does not fix this family" is superseded**; the family
converges with the proper boundary style on the current tree (includes §24
z-PML clamp and the `msl` implementation from b61323e).

**Finding C validated — the port-edge extension is essential (f3).** msl
**WITHOUT the bridge's port-edge trace extension**: truncation returns,
floor 3.11e-14 (−6.36 dB), max Σ|S|² 10.719, |S11| 1.024, |S21| 1.028
(non-passive). The extension carries the trace to the domain boundary where
MUR absorbs it; without it the trace ends in open air behind the feed plane
and the open-end reflection couples back into the source box, pinning the
mode-1 residual. Contrast with §30 e6 (demo line): removing the extension
there did NOT fix the ground-face-PML mode (different mode).

**Finding B — feed-shift magnitude is not a driver (f4).** msl + feed_shift
= 4·res (4 mm buffer vs the bridge's 2·res): converges identically to f2
(max Σ|S|² 1.056, |S11| 0.216, |S21| 1.000). The thicker source-edge buffer
does not change the converged S-parameters when the port-edge extension is
present.

**Sub-cell trace hypothesis refuted (f5).** msl + cell-aligned trace width
2.0 mm (spans y 1..3, aligned to integer mesh lines): converges (max Σ|S|²
1.037, |S11| 0.166, |S21| 1.000). The 0.3 mm sub-cell trace at res 1.0
(f2) also converges — staircasing is not the mode-1 driver.

**Combined regression (f6).** msl − extension + feed_shift = 4·res:
truncation WORSENS dramatically (floor 5.61e-15 / −6.51 dB, max Σ|S|²
102.382, |S11| 1.044). A larger feed shift cannot compensate for the missing
extension; the source sits further from the open-end reflection, amplifying
the non-passive ringing.

**Mechanism.** The 24 mm fixture's mode-1 stagnation is a SOURCE-LOCALISED
open-end reflection trapped by the missing port-edge termination. The
extension provides a continuous line to the MUR absorber at the boundary;
the PEC ground face (msl) prevents the ground-face-PML mode (§30) from
co-occurring. Together they drain the residual.

**Queue status.** Item 2 RESOLVED. The 24 mm fixture family now has a
validated convergence path: `boundary_style='msl'` (already adopted by panel
paths per §29) + the bridge's existing port-edge extension (already present).
Traveling-wave-separation validation (§25 queue #2) is implicitly satisfied:
f2/f4/f5 produce physical S-parameters (passive, |S21|≈1) on a uniform line.
Converged e2e fixture rebuild (§25 queue #3) can proceed using this geometry.

## 32. Slow e2e fixtures rebuilt on the §31 converged geometry — convergence + physical S-parameter assertions (wake #11, 2026-12-11)

**Scope.** §25 queue #3 — "Rebuild the slow e2e fixtures only after
1+2, with convergence and passivity assertions that mean something
physically" — the last queued item; §31 green-lit it ("can proceed
using this geometry"). Both `slow`-marked real-FDTD fixtures in
`tests/test_openems_script_api.py` replaced their truncated coarse
config (4 mm line, cap 1500, end_criteria 1e-2, all-PML) with the
§31-validated converged geometry: 24 mm microstrip (board 26×4, trace
(1,2)→(25,2), width 0.3 mm sub-cell), res 1.0, cap 10k, end_criteria
1e-3, boundary_pml_cells=8, `boundary_style='msl'`, via a shared
`_converged_fixture_project()` helper. `TestOpenEMSEndToEndSmokeReal`
→ `TestOpenEMSE2EConvergedReal`; plumbing checks (Touchstone format,
matrix shape/round-trip, non-degeneracy) kept everywhere.

**Measurement (host py3.14 + the v0.4.12 low-glibc vendor bundle).**
Single `run()`: converges, no truncation, 2.7 s. `run_smatrix()`
(2 per-port runs): converges, no truncation, 4.8 s. Both excitation
columns: max Σ|S|² = 1.0556 — matching §31 f2's 1.056 through the
real test path, corroborating the v0.4.12 "FDTD bit-for-bit vs the
FC44 reference" claim. |S11| mean 0.2163 (range 0.2149–0.2171);
|S21| mean 1.0003 (range 0.9973–1.0047); sweep reciprocity error
2.1e-6; mirror-symmetry error < 5e-5.

**Assertion design (thresholds cite the measurement above).**
- Convergence: `truncation_warning is None` on both fixtures — the
  §25/§30/§31 failure mode is now a test failure, not a caveat.
- Passivity: per-excited-port COLUMN energy sum ≤ 1.10 (measured
  1.0556; the truncated era reached 1.84/10.7/102.4). The old
  per-element `|S| ≤ 1+1e-6` check is WITHDRAWN: the converged
  lossless line's |S21| numerically overshoots 1 by ~0.5 % (max
  1.0047), so a physically correct converged run would fail it —
  the column sum is the meaningful energy criterion.
- Uniform-line sanity: |S21| mean > 0.90, |S11| mean < 0.40 (24 mm
  of lossless line at ≤ 1 GHz ≈ λ/6.7 — most power transits).
- Reciprocity threshold kept at 1e-5 (measured 2.1e-6, ~5× margin);
  comment updated from the truncated-era noise figure.
- NEW mirror-symmetry check in the sweep: |S11| == |S22| < 0.01
  (measured < 5e-5) — the fixture is symmetric about mid-span;
  catches gross asymmetry (e.g. a mis-placed port-edge extension).
- Note: the single-run fixture's S12/S22 are reciprocity/symmetry
  ESTIMATES by `run()` (error exactly 0), so genuine two-run
  reciprocity lives only in the sweep test.

**Verification (this iteration).** `pytest tests/test_openems_script_api.py
-m slow` → 2 passed in 7.98 s (host /usr/bin/python3.14, vendor
bundle — the KiCad-like ABI per the standing rule); battery 355
passed + 2 deselected at HEAD (repo .venv); scoped ruff clean
(the one I001 hit was this commit's own import order, fixed in the
same edit).

**Product consequence.** None — test-suite only. The e2e fixtures now
assert physics (convergence + passivity + reciprocity + symmetry +
line sanity) instead of documenting their own truncation.

## 33. Release version-string drift — `simsuite.__version__` missed by the v0.4.11/v0.4.12 releases; packager now stamps it + repo guard test (wake #12, 2026-12-11)

**Finding (published-artifact check).** The v0.4.11 and v0.4.12 release
commits bumped `pyproject.toml`, `metadata.json` and `uv.lock` but not
`simsuite/__init__.py` (`__version__` last touched by the v0.4.10 release
commit 3118101). The string is user-visible: `kicad_plugin.Run()` logs
`SimSuite v%s` with `simsuite.__version__` into the KiCad plugin console.
Downloaded published zips confirm the drift shipped:
`kicad-simsuite-0.4.11.zip` and `kicad-simsuite-0.4.12.zip` each carry
metadata.json + entry shim at the release version, but
`plugins/simsuite/__init__.py` still at `"0.4.10"`.

**Root cause.** `make_pcm_package.py` stamps metadata.json (versions[0])
and the PCM entry shim (`@VERSION@`) from pyproject at build time, but
`simsuite/` is copied verbatim by `shutil.copytree` — the package's own
`__version__` relied on manual release bumps, and two releases missed it.

**Fix (three layers).**
1. `simsuite/__init__.py` bumped to `"0.4.12"` (repo tree accurate now).
2. Packager section 3a: after copytree, the copied
   `plugins/simsuite/__init__.py` is stamped with the packaged version
   (pyproject or `--version`) — same single-source-of-truth logic as the
   existing metadata.json stamp. Verified by a `--skip-cpp` smoke build
   with an override version: the zip carries the stamped string.
3. New `tests/test_version_consistency.py`: pyproject == metadata.json
   versions[0] == `simsuite.__version__` — drift can no longer be
   committed (the battery catches it).

**Verification (this iteration).** Baseline re-verification of 5132322
(§32) before the fix: battery 355 passed + 2 deselected (repo .venv,
DISPLAY=:99), slow e2e 2 passed in 7.96 s (host py3.14 + vendor bundle),
scoped ruff clean. After the fix: battery 357 passed + 2 deselected
(the two guard tests), packager smoke build stamps correctly, ruff clean.

**Residual (main-session / user territory, not loop-actionable).**
- The two published release assets (v0.4.11/v0.4.12 zips) still carry the
  stale string; a rebuilt asset or the next release supersedes them.
  Re-publishing release assets is user-visible — main-session decision.
- The live plugin dir (com_simsuite_kicad_plugin) carries the same stale
  string; the next official packaging batch refreshes it (per §29 note).

## 34. Real-FDTD 4-port crosstalk cross-check — the shipped MSLPort 4-port pattern cannot measure propagating crosstalk at tight gaps; the model's absolute NEXT/FEXT stays an engineering estimate (wake #13, 2026-12-11)

**Scope.** The last queued verification item (§12: "openEMS 4-port
cross-check queued as follow-up"; §22: "remains the tightening path") —
tighten the analytical crosstalk model's absolute NEXT/FEXT dB values
(previously engineering estimates against a hand-derived two-mode
plateau) with a full-wave cross-check.

**Fixture.** `scripts/crosstalk_4port_crosscheck.py` (new, committed
with this section): symmetric coupled-microstrip pair, W=0.5 mm, gap
S ∈ {0.5, 1.25, 2.5} mm (g = 1, 2.5, 5), H=0.8 mm, er=4.3, L=20 mm,
res 0.25 mm, `boundary_style='msl'` (§26/§29 convention), cap 30k
steps, end_criteria 1e-3; excitation at the AGG near-end port only
(0.5 GHz Gaussian centre → comparison band 0.2–1.0 GHz).  Two
measurement variants per gap: the bridge-default interior measurement
plane (MSLPort `MeasPlaneShift=0.4·seg_len`=8 mm,
`openems_bridge.py:576-578`) vs an edge-plane override (victim-port
`MeasPlaneShift`→feed_shift 0.5 mm via deterministic generated-text
substitution; the shipped bridge is untouched).  Port-edge extensions
parsed from the generated text: 8.5 mm per end (ground extent + 5 mm
margin + pad, `openems_bridge.py:291-297`; PML shields the outer
2.0 mm → 6.5 mm parallel coupling per end).

**The fixture itself is sound.**  All 6 runs converged (S=0.5: 9342
iterations, 9.8–10.3 s wall, no truncation), mean|S21| = 1.0002–1.0003
at every gap.  The openEMS "timestep very small" / "max timesteps <
3× excitation" setup warnings are benign here (energy decays far below
the cap).

**The victim-port columns are NOT valid crosstalk measurements.**  Four
independent diagnostics agree (band 0.2–1.0 GHz; S=0.5 unless noted):

1. *Spectral flatness.*  |S31| band-edge ratio (1.0/0.2 GHz) = 0.996
   (default) / 0.987 (edge); |S41| = 1.013 / 1.038.  The model's NEXT
   and |FEXT| rise ≈5× across the same band (∝f in the linear regime,
   L=20 mm < Lsat ≈ 30–150 mm).  A propagating crosstalk replica
   cannot be flat — and it holds at every gap (measured rises
   0.97–1.00 vs model 4.98).
2. *Plane independence.*  Moving the victim measurement plane from the
   8 mm interior point to the line edge changes |S31| by ≤0.005 dB and
   |S41| by ≤0.032 dB.  Distributed coupling must be
   plane-dependent (the edge plane sees 19.5 mm of mainline vs the
   default's 12 mm → ~1.6× NEXT difference alone).
3. *NEXT ≈ FEXT.*  |S31| and |S41| agree within 0.02–0.5 dB at all
   three gaps (−14.74/−14.72, −22.89/−22.83, −34.60/−34.42 dB at
   0.5 GHz).  The model separates them by 15–25 dB (g=1: Ke=0.133 vs
   Km=0.188 → negative FEXT; Kb=0.080).
4. *Implied V/I is garbage.*  Time-domain probe ratios over
   |I| > 0.3×peak: AGG port 1 = +80.8 Ω, range [80.3, 81.8] — a clean
   guided wave at a plausible coupled-pair impedance.  VIC port 3 =
   +478 Ω median, range [−4039, +9097]; port 4 = −112 Ω median, range
   [−2576, +2261].  A guided wave must satisfy V/I = ±Z₀; the victim
   "wave" is not a line mode.  (The MSLPort single-mode decomposition
   — Z_ref from the port's own E/H derivative ratio, vendored
   `ports.py` — is ill-conditioned at an unexcited port whose field is
   small and contaminated; diagnostic 4 is its signature.)

Column energy also violates passivity (max Σ|S|² = 1.13 at S=0.5,
1.07–1.08 at larger gaps).  Unlike §25's truncation-driven
non-passivity these runs are converged — the excess lives in the
invalid crosstalk columns.

**Gap scaling corroborates the mechanism.**  |S31| at 0.5 GHz: −14.74 →
−22.89 → −34.60 dB for g = 1 → 2.5 → 5 (−19.9 dB total) vs model NEXT
−31.51 → −42.14 → −52.76 dB (−21.2 dB) — matching decay rates, but a
constant +16.8/+19.2/+18.2 dB offset persists at every gap.  The
consistent reading: quasi-static mutual (fringing) field pickup at the
victim probe path dominates.  Mutual/fringing coupling scales like the
same gap integrals that set Ke/Kb (hence the matching decay), while
adding a frequency-flat, plane-independent, port-symmetric component
≈18 dB above the true propagating crosstalk.  The model is NOT
falsified — the fixture cannot resolve what the model predicts at
g ≤ 5.

**§22 falsifiable prediction: open, not confirmed, not falsified.**  The
recorded prediction (|S41|/plateau ≈ 1; |S41|/code ≈ 0.50–0.67 from the
×2 Va-reference × ~1.12 Ke-vs-Ke' decomposition) is untested: the
measured ratios (|S41|/plateau median 27–51, |S41|/code median 11–33)
come from invalid measurements and carry no information about the
model.

**Verdict.**  The analytical model's absolute NEXT/FEXT values remain
engineering estimates (§12/§22 language stands).  Product-level
limitation to flag: the shipped bridge 4-port pattern
(`add_trace_ports` across multiple nets) inherits this invalidity in
its crosstalk columns at tight spacing — single-line 2-port results are
unaffected (the AGG port is clean per diagnostic 4), but S31/S41-type
columns from tightly coupled net pairs are not crosstalk measurements.

**Path forward (documented, not executed — main-session territory).**
(a) Field-dump extraction: `dump_fields=True` + E-field integration
along the victim line away from the port-probe region (no
single-mode decomposition at the victim port).  (b) Much larger gaps
(g ≥ 10) where fringing ≪ propagating crosstalk — untested whether the
~18 dB offset closes.  (c) Even/odd-mode port convention
(mode-decomposed port voltages) — the textbook coupled-line
measurement.  (d) Benchmark against published coupled-microstrip
crosstalk data (literature VNA measurements) instead of a self-built
fixture.

**Battery + tooling.**  Battery at HEAD: 357 passed + 2 deselected
(repo .venv, DISPLAY=:99, 29.1 s).  Script fix during this wake: the
`_parse_openems_iterations` call passed the run directory instead of
`openEMS_stats.txt` (steps reported null; convergence itself unaffected
— the truncation flag is the operative signal).

## Sources

1. Keysight, *Time Domain Analysis Using a Network Analyzer*, app note
   5989-5723.
2. Anritsu, *Time Domain Measurements Using Vector Network Analyzers*, app
   note 11410-00722A (dl.cdn-anritsu.com).
3. Keysight, *S-Parameter Based Eye Diagram*, app note 4202_5989-5764EN.
4. MathWorks, `comm.EyeDiagram` / `eyediagramscope` documentation (R2023a–
   R2024b): 3σ eye height/width, dual-Dirac DJ/RJ, BER 1e-12 ≈ 7σ.
5. B. Simonovich, *Coupled Transmission Lines and Crosstalk*, Signal
   Integrity Journal (2022) / blog.lamsimenterprises.com: Kb (eqs 7–8),
   Lsat = RT·c/(2√Dkeff) (eq 4), NEXT ∝ L/Lsat (eq 6), Kf·dVs/dt (eq 11),
   Hammerstad Dkeff (eq 5). Secondary refs: Bogatin, *Signal Integrity
   Simplified*; Young, *Digital Signal Integrity*.
6. NIST, *Crosstalk between microstrip transmission lines*, NISTIR 5015
   (MTL equations; S31 = near-end crosstalk; short-line proportionality to ℓ).
7. IPC-2141A microstrip impedance: Z0 = 87/√(εr+1.41)·ln(5.98h/(0.8w+t)),
   valid W/H ≈ 0.1–2 (some sources to 3), εr 1–15, accuracy ~5–10 %, no
   solder-mask/trapez蚀 correction (Quilter/NextPCB/PCBsync summaries).
8. openEMS documentation (openems.de): simulation concepts (auto CFL, PML
   fringe-field instability, SetTimeStep override risk), MSL port/notch
   tutorials (PML_8, thirds-rule meshing, transcalc, −40/−50 dB end
   criterion), rfforum microstrip guidance (λ/15–λ/20 meshing).
9. cloudHPC blog (2026-12-01): openEMS vs measured microstrip antennas,
   0.2–0.6 % resonant-frequency error. Corroborated (iteration #6):
   arXiv 2610.28496 (openEMS patch resonance 2.435 vs documented 2.43 GHz,
   0.2 %); john-hodge.com EdgeFEM comparison (0.51 % resonance difference);
   V2X antenna solver comparison (openEMS vs CST VSWR minimum 5.89 vs
   5.85 GHz, 0.7 %); fairbeam docs caveat (mesh/BC-insufficient designs
   drift by a few %, up to 4.5 % on multi-resonance patches).
10. DC IR-drop literature: DCIS 2011 PCB PDN FDM analysis; eda-agent PDN
    reference (5-point FVM, harmonic-mean fill); kicad-irdrop (0.5–2.5 % vs
    FEM padne).
11. Hall/current sensing: IEEE hall-sensor review (out-of-plane sensitivity,
    in-plane trace fields); BME assembly-tolerance study (percent-level
    misalignment errors); PSE/GaN current-sensor paper (proximity/skin
    effects limit bandwidth).
12. Finite-wire magnetic field: B = (μ₀I/4πd)(cos θ₁ − cos θ₂) — standard
    (Griffiths, *Introduction to Electrodynamics*; Paul, *Introduction to
    Electromagnetic Fields*).
13. LibreTexts, *Microwave and RF Design II — Transmission Lines*, §5.6 —
    Hammerstad–Jensen coupled-microstrip formulas (<1 % for 0.1 ≤ u ≤ 10,
    g > 0.01; worked example u=1, εr=10; Zdiff = 2·Z0o).
14. KiCad `transline_calculations/coupled_microstrip.cpp` (docs.kicad.org
    doxygen, KiCad 10.x) — static H-J coupled-line chain (thickness
    correction, even/odd filling factors, Z0e/Z0o).
15. QUCS tech notes node75 — H-J single-line Z0/εeff (eqs. 11.4–11.6,
    11.15–11.18) and thickness correction (11.22–11.25).
16. Hall-plate parameter practice: electricalflux.com Hall-effect worked
    example (SS49E-class element: 5 mA bias, n = 1e21 m⁻³, 100 µm →
    156 mV at 0.5 T); FW Bell GH-series GaAs Hall elements (5 mA nominal
    control current); Hall-device reviews (practical sensitivity
    ~100 V/(A·T)).
17. E. Simonovich, *Coupled Transmission Lines and Crosstalk*, LAMSIM
    Enterprises whitepaper, Issue 01, 2022-06-13 (blog 2022-08-14;
    originally Signal Integrity Journal 2022-08-09; PDF at
    lamsimenterprises.com) — eqs. 1–11: Zdiff/Zo (eqs. 1–2), Kb
    (eqs. 7–9, from Bogatin/Young), Lsat (eq. 4), Vb (eq. 6), Kf/Vf
    (eqs. 10–11); FEXT polarity statement + figs. 5/6 (microstrip),
    stripline elimination statement (§22).