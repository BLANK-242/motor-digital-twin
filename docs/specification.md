# Technical specification

Models, residuals, diagnosis procedure and evaluation protocol. The section numbers (7.0 to 7.8) are the ones cited in the code comments.

The models are integrated with **`scipy.integrate.solve_ivp`**, except the thermal balance, solved exactly.

## 7.0 Twin, plant and residuals

*Why a separate plant:* if the same model produced the "measurements" and the predictions, the twin would be tested against itself.

**D1. Plant ≠ twin.** Level A's "measurements" come from a separate simulated machine, the **plant**. It uses the same equations with "true" parameters drawn 5 to 10 % away from the twin's nominal values, plus effects the twin does not model:
- in the plant's electrical equation, the copper resistance rises with temperature: `R(T) = R20·(1 + α_Cu·(T − 20))`, where `R20` is the resistance at 20 °C (Ω), `T` the winding temperature (°C) and `α_Cu ≈ 3.93·10⁻³ K⁻¹` for annealed copper; **since 2026-12-20 the twin models R(T) too** (with its own predicted temperature), so this effect is no longer a plant-only one;
- in the plant's thermal balance, extra losses that depend on speed: iron losses `p_fe = k_fe·ω²` (W, with `k_fe` in W·s²/rad², eddy-current dominated, illustrative) and the friction losses `b·ω²` (W) (**since 2026-12-21 the twin has one lumped, fitted loss `k_ω·ω̂²`**);
- the cooling of a self-ventilated motor depends on speed, `R_th(ω)` (**since 2026-12-21 the twin has its own speed-dependent cooling law**, with a different exponent);
- a ripple on the load torque;
- an ambient probe with its own noise and a small offset: the twin gets `T_amb` through that probe, not the true value.

The plant's signals go through the acquisition chain (noise, ADC) before anything uses them.

The twin keeps constant parameters, **fitted by least squares on healthy plant runs** over a stated operating range.
- **Identification:** use voltage steps and ramps covering the operating range, and estimate in sequence: electrical, mechanical, load, thermal.
- **Range:** keep it to where the quadratic fan law holds.
- **Check:** the twin's healthy residuals are checked on **held-out healthy runs** (other seeds, other operating points).

**D2. Twin inputs and outputs.**
- **Inputs known in operation:** the supply voltage `U(t)` (V), the ambient temperature `T_amb(t)` (°C, an ambient probe), and, for the vibration part only, the measured speed `ω_mes(t)` (rad/s).
- **Load:** it follows the fan/pump law `C_load = c_L·ω·|ω|` (N·m), with `c_L` (N·m·s²/rad²) fitted on healthy data, so no torque sensor is needed.
- **Predicted outputs:** the current `î` (A), the speed `ω̂` (rad/s), the winding temperature `T̂` (°C) and the 1× vibration amplitude `Â1×(ω_mes)` (mm/s peak).
- **Timing:** every prediction goes through the same simulated chain as the measurement (filter and sampling; no noise, no ADC) before residuals are computed. The anti-aliasing filter delays the signal by 1.39 ms for fc = 300 Hz, order 4.

**D3. Structured residuals.** Each residual is sensitive to a known group of faults:
- `r_i = i_mes − î` and `r_ω = ω_mes − ω̂` come from the electromechanical model, driven by U and the load law;
- `r_T,k = T_k,mes − T̂(î)`, for each temperature probe `k`, comes from the thermal model driven by the *predicted* current;
- `r_T*,k = T_k,mes − T̂(i_mes)` comes from the thermal model driven by the *measured* current;
- `r_1× = A1×,mes − Â1×(ω_mes)` comes from the 1-DOF unbalance model at the measured speed;
- for 2× and 3× `fr` (misalignment) and the envelope bands at BPFO, BPFI and BSF (bearings), the twin has no physics. Their reference is a **healthy baseline learned from data**.

Expected signatures: + means high, − low, 0 normal, and "c" conditional (it depends on the magnitudes and on the plant effects of D1). Each row is checked by simulation across operating points. Rows that still overlap after validation are reported as a **fault group**, or the answer is « indéterminé ».

| Fault (injected in the plant or a sensor) | r_i | r_ω | r_T | r_T* | r_1× | 2×/3× | envelope |
|---|---|---|---|---|---|---|---|
| Mechanical overload: load `c_L` up | + | − | + | 0 (c: speed-dependent cooling) | 0 | 0 | 0 |
| Mechanical overload: friction `b` up | + | − | + | + (c: friction heat) | 0 | 0 | 0 |
| Degraded cooling (`R_th` up) | 0 (c: R(T)) | 0 (c: R(T)) | + | + | 0 | 0 | 0 |
| Unbalance | 0 | 0 | 0 | 0 | + | 0 | 0 |
| Misalignment | 0 | 0 | 0 | 0 | 0 or + | + | 0 |
| Bearing fault | 0 | 0 | 0 | 0 | 0 or + | 0 | + |
| Current-sensor drift (reads high) | + | 0 | 0 | − | 0 | 0 | 0 |
| Speed-sensor fault | 0 | ≠ 0 | 0 | 0 | ≠ 0 (the 1× line is not at the measured speed) | 0 | 0 |
| One temperature probe faulty | 0 | 0 | that probe only | that probe only | 0 | 0 | 0 |

A loss of speed is not a separate row: a speed drop with more current belongs to the mechanical-overload group.

Overload and degraded cooling are told apart by `r_i` and `r_ω` even when `r_T*` is blurred. `r_T*` mainly separates a current-sensor drift from a real overload. Unbalance and misalignment are told apart by 2×/3×. An advanced bearing fault can add the friction (overload) signature to its envelope signature.

**D4. Redundancy.**
- Isolation is claimed for the temperature-probe pair only, with both probes at the same place in the winding.
- The expected agreement is `|T_A − T_B| ≤ U_AB`.
- `U_AB` comes from the temperature-chain uncertainty budget (D6). The budget must include an installation term (the temperature gradient between the two probe positions), not only the sensor specifications.
- Until the budget exists, `U_AB` comes from the spread of `T_A − T_B` on healthy training runs.
- The 3-step procedure of §7.6 is unchanged.
- A common-mode fault (the same offset on both probes) looks like degraded cooling. It is tested and reported as a known limit.

**D5. Evaluation protocol.**
- **Splits and tuning:**
  - Split by whole runs and fault realizations **before** any tuning.
  - Estimate `μ_r` and `σ_r` on healthy training runs.
  - Choose `k` (3 to 5) and `T_p` (s) together, by an ROC computed on the full detector (threshold and persistence) over training runs, healthy and faulty.
  - **Freeze** the thresholds before the test runs, which use other seeds, parameter draws and operating points.
- **Report on the test runs:**
  - detection probability per fault-size bin;
  - false alarms per hour (Poisson, exposure-based 95 % interval) and per run;
  - detection delay from fault onset (median and 95th percentile, with bootstrap intervals);
  - the isolation confusion matrix including « indéterminé », with run-level bootstrap intervals.
- **Success rule:** report the wrong-attribution rate with its 95 % upper bound. With 0 wrong in n runs the bound is about 3/n, so aim for zero observed and n ≥ 60 (bound below 5 %). « Indéterminé » counts as a missed isolation, not as an error.
- State the operating points covered and the number of runs.

**D6. Sensors and uncertainty.**
- One real sensor per quantity, chosen from datasheets. Their specifications replace the illustrative values in the chain.
- One uncertainty budget for the temperature chain (probe tolerance, ADC quantization, noise). It gives `U_AB` (D4) and a lower bound for `σ_r`.
- Optionally, a sensor time constant (first-order lag) in the chain.

## 7.1 `models/dc_motor.py`: electrical + mechanical (DC motor)
```
L·di/dt = U − R·i − K·ω
J·dω/dt = K·i − b·ω − C_charge
```
`U` voltage (V) · `i` current (A) · `R` armature resistance (Ω) · `L` inductance (H) · `K` torque / back-EMF constant (N·m/A = V·s/rad) · `ω` speed (rad/s) · `J` inertia (kg·m²) · `b` viscous friction (N·m·s/rad) · `C_charge` load torque (N·m). The motor torque is `K·i`.
**Test:** at no load (`C_charge = 0`), the steady-state speed is `ω_ss = K·U / (R·b + K²)` and the current is `i_ss = b·ω_ss / K`.
Note `τ_e = L/R` is in milliseconds: use an adaptive solver, not explicit Euler with a large step.

## 7.2 `models/thermal.py`: first order
```
C_th·dT/dt = P_pertes − (T − T_amb)/R_th ,   P_pertes ≈ R·i² ,   τ = R_th·C_th
```
**Simplification:** Joule losses only; mechanical and iron losses are neglected at first.
**Tests:** steady state `T_ss = T_amb + P·R_th`; at `t = τ` the rise reaches 63.2 % of `T_ss − T_amb`.
Illustrative values: `T_amb = 25 °C`, `P = 80 W`, `C_th = 2400 J/K`, `R_th = 0.5 K/W` (so `τ = 20 min`); noise σ = 0.3 °C.

## 7.3 `models/vibration.py`: 1-DOF rotor, unbalance only
```
m·ẍ + c·ẋ + k·x = m_u·e·Ω²·cos(Ω·t) ,   Ω = 2π·fr
```
**Test:** steady-state amplitude `X = m_u·e·Ω² / √((k − m·Ω²)² + (c·Ω)²)`.
This model represents **radial unbalance only**. The other faults are **injected as separate signal components**:
- misalignment = 2× and 3× `fr` harmonics (often with 1×), axial component;
- bearing fault = periodic impacts at the fault frequency, exciting a structural resonance (this is what the envelope analysis recovers);
- plus measurement noise.

## 7.4 `acquisition/`: simulated measurement chain
- Simulate the "analog" signal on a much finer time grid (oversampled, standing in for continuous time), apply a **simulated pre-sampling (anti-aliasing) filter** on that grid as an approximation of an analog low-pass (e.g. Butterworth), then **sample** at `fe`, then add noise at the ADC input, then **quantize**. *(The noise goes in **before** quantization so the output stays on the ADC grid, as a real converter's codes do; sensor faults also act at the ADC input, so the ADC flags the saturation they cause; the fine grid must be at least 20·fc, or the simulated filter is no longer the analog one. See `src/motor_twin/acquisition/chain.py`.)* Quantization step: **`q = (V_max − V_min) / 2^N`**. For a bipolar range `[−FS, +FS]`, that is `q = 2·FS / 2^N`, which is what `quantize(x, n_bits, full_scale)` implements (mid-rise, saturating at the extremes). The filter is a software simulation, not a physical front end.
- Show and quantify **aliasing** when the filter is removed or `fe` is too low (Shannon: `fe > 2·f_max`).
- **Sensor-fault injectors:** drift (linear ramp), offset, frozen (stuck) value, saturation, added noise. Each has a start time and a magnitude.

## 7.5 `signal/`: processing
- **Spectrum:** `single_sided_spectrum` and `dominant_frequency` **return PEAK amplitude** (window coherent gain corrected; DC/Nyquist not doubled). **RMS = peak / √2 holds only for one sinusoidal component** (one spectral line). The RMS of a whole signal (broadband, impulsive, several components) is computed **from the samples**, `sqrt(mean(x²))`, never from a peak. Name things explicitly (`amplitude_peak`, `amplitude_rms`), and state the convention on every spectrum axis. **One convention per indicator**, carried in the function name, the unit, the plot label, the tests and the report tables.
- **Welch PSD** (`scipy.signal.welch`).
- **Envelope:** band-pass around a resonance → `scipy.signal.hilbert` → magnitude → spectrum of the envelope.
- **Indicators:** RMS, peak, crest factor, kurtosis, amplitudes at 1×, 2× and 3× `fr`, envelope amplitude at the bearing fault frequencies.
- **Bearing fault frequencies** (ideal ball bearing; `φ` in degrees in docs, **convert to radians in code**):
  ```
  BPFO = (N_b/2)·fr·(1 − (d/D)·cos φ)
  BPFI = (N_b/2)·fr·(1 + (d/D)·cos φ)
  BSF  = (D/(2d))·fr·(1 − (d/D)²·cos² φ)
  ```
  This needs the bearing geometry (`N_b`, `d`, `D`, `φ`) from the bearing's datasheet, plus the shaft speed.

## 7.6 `diagnosis/`
- `r = y_mes − ŷ_jumeau` per quantity. On healthy data, estimate the residual's mean `μ_r` and standard deviation `σ_r`. Alarm when **`|r − μ_r| > k·σ_r` persists for a duration `T_p`** (expressed in **seconds**: `M = T_p·fe` samples), or over a moving-average window. The comparison is two-sided, so faults in both directions are caught; the persistence rule stops single noisy samples from raising alarms.
- **Statistical protocol:** estimate `μ_r` and `σ_r` on **healthy training windows**, and measure false alarms on **separate healthy test windows**. Residual samples are correlated in time, so evaluate on blocks or windows, not on individual samples. Choose `k` (3 to 5) and `T_p` with ROC curves, and report the false-alarm rate both **per recording** and **per hour of operation**.
- **Isolating a faulty sensor (two redundant channels A and B):**
  - A and B agree, and both residuals against the twin are normal → healthy.
  - A and B agree, and both residuals are abnormal → **machine fault** (supporting evidence, not proof: a common-mode fault such as a shared supply could do the same).
  - A and B disagree → **the twin decides**, but only with a clear margin: one residual is clearly abnormal (`> k·σ_r`) **and** the other is clearly normal (e.g. `< k·σ_r / 2`). Then the abnormal channel is « capteur défaillant (A or B) ». This is only trusted once the twin has been validated on healthy data at the current operating point.
  - Any other disagreement (both residuals abnormal, neither abnormal, or a margin that is too small) → « incohérence capteurs, source indéterminée ».
- The procedure then gives one of: `sain`, `capteur suspect`, `capteur défaillant (<capteur>)`, `incohérence capteurs, source indéterminée`, `balourd`, `désalignement`, `défaut de roulement (BPFO|BPFI|BSF)`, `refroidissement dégradé`, `surcharge`, `indéterminé`.
- **ROC curves** on simulated healthy vs faulty runs to choose `k` and `T_p` (see the statistical protocol above).

## 7.7 `data/`: CWRU loader (level B)
The official site (read 2026-11-26) states:
- a 2 hp Reliance electric motor, with accelerometers at the 12 o'clock position on the drive end and the fan end (sometimes also on the base plate);
- **12 000 samples/s**, plus **48 000 samples/s** for drive-end bearing faults;
- single-point faults of 0.007 to 0.040 in on the inner race, the balls and the outer race;
- loads of 0 to 3 hp, speeds 1797 to 1720 rpm;
- **MATLAB `.mat` files**, with signals named DE, FE, BA, time and RPM.

The sampling rate depends on the experiment a file belongs to, so each file's `fs`, channels, load, speed, fault location and size are recorded in `data/manifest.csv`.
**Avoiding leakage:** the detection threshold is fitted on **healthy data only**. If anything is tuned on faulty data (the ROC choice of `k`, any classifier), split **by recording** (whole files, ideally by load level), never by segments cut from the same recording, which are correlated in time. The split is in the manifest. The site states no licence or terms of use, so the raw files are not redistributed: they go in `data/raw/` (git-ignored), and `data/README.md` lists the sources.

## 7.8 `dashboard/`
Live view: the signals, the twin's prediction, the residuals with thresholds, and the diagnosis state. A **fault-injection control** sets the scenario.
- **Library:** Streamlit, charts in Altair. Run `uv run streamlit run src/motor_twin/dashboard/app.py`.
- **Data** (`dashboard/pipeline.py`): one test machine is built once (twin fitted on a healthy 2 h run, 6 healthy calibration runs; about 40 s, cached on disk), then each scenario is one simulated 1 h run at 1 Hz. The thresholds are the ones the evaluation froze on the training machines; nothing is tuned on the displayed machine.
- **Time cursor**: the diagnosis shown at instant t is exactly `diagnose_slow(run, calibration, detector, until=t)`, including its settle window (« indéterminé » for max(2·T_p, 60 s) after the first alarm of r_i, r_ω, r_T, r_T*). The tests check this equality at several instants for every synthetic fault (`tests/test_dashboard_pipeline.py`).
- **Page**: diagnosis card (status icon + word, label, alarm time, expected diagnosis and verdict), the 3-step trace, the live signature table; tabs Signaux (measured vs twin), Résidus (z with the ±k band and alarm markers), Données (tables, CSV). Scenario controls in the sidebar, all bound to the URL so a scenario is a shareable link. Labelled « simulation logicielle » on every view.
