# Digital twin of a DC motor

*[Version française](README.fr.md)*

When a motor sensor reads something odd, is the machine failing or is the sensor lying? This project answers that question for a simulated DC motor. A physics-based model (the **digital twin**) predicts what each sensor should read. The gap between measurement and prediction (the **residual**) is used to detect a fault, name it, and tell a machine fault from a faulty sensor.

It matters because the wrong answer is expensive: stopping a healthy machine for a bad probe, or trusting a probe while the machine overheats.

![Dashboard: a mechanical overload is diagnosed 10 s after it is injected](docs/images/dashboard_overload.png)

*The dashboard (in French): a 40 % overload is injected at 20 min and diagnosed as "surcharge mécanique" (mechanical overload) 10 s later.*

Two-person course project (signal processing and sensors), Master's in Intelligent Industrial Systems (S2I), ENSIAS, 2026-2027.

## Results

**Simulated motor.** Three test machines the detector had never seen, thresholds frozen beforehand, 456 runs with a fault and 30 healthy runs.

| Question | Result |
|---|---|
| Is the fault detected? | 448 of 456 (98 %, 95 % CI 97–99 %) |
| False alarms | 0 in 218.8 simulated operating hours (95 % CI: up to 0.017 per hour) |
| How fast? | median 32 s; the slowest 5 % (slow drifts) take 15 min or more |
| Is the wrong part blamed? | never in the 448 detected runs; when unsure, the answer is "undetermined" |

![Confusion matrix on the test machines](docs/images/confusion_matrix.png)

*True cause (rows) against diagnosis (columns). From top to bottom: current sensor, speed sensor, temperature probe A, probe B, suspect sensor, degraded cooling, healthy, mechanical overload. "Indéterminé" means undetermined.*

**Real bearing recordings** from the public [CWRU data set](https://engineering.case.edu/bearingdatacenter), recorded by others. Exploratory, because only 4 healthy recordings exist.

| Question | Result |
|---|---|
| Is the faulty bearing detected? | 36 of 36 faulty recordings, and 0 of 4 healthy ones flagged |
| Which part of the bearing? | 26 of 36 correct |

### Limits

- No physical test bench was built. The motor is simulated and its parameters are illustrative, so the first table says how the method behaves, not how it would do in a factory.
- Current-sensor faults are always detected but named in only 33 of 72 runs; the other 39 are answered "undetermined".
- The 8 missed faults are all small speed-sensor offsets.
- A wrong ambient-temperature probe, or the same offset on both winding probes, is mistaken for degraded cooling.
- On the CWRU recordings, ball and outer-race faults get confused.

## How it works

```mermaid
flowchart LR
    U[Supply voltage] --> P[Simulated motor<br/>with injected faults]
    U --> T[Digital twin<br/>fitted on a healthy run]
    P --> A[Acquisition chain<br/>filter, sampling, noise, ADC,<br/>sensor faults]
    A --> R[Residual =<br/>measured − predicted]
    T --> R
    R --> D[Detector<br/>beyond ±3σ for 10 s]
    D --> S[3-step diagnosis]
    S --> O[Machine fault, faulty sensor<br/>or undetermined]
```

- **Motor and twin are different models.** The simulated motor has its own parameters and effects the twin does not model. Otherwise the twin would be tested against itself.
- **Acquisition chain.** Anti-aliasing filter, sampling, noise, ADC quantization and saturation, plus sensor faults: drift, offset, stuck value, extra noise.
- **Diagnosis in 3 steps.** (1) Is each sensor signal plausible? (2) Do the two temperature probes agree? (3) Which fault matches the pattern of the residuals? An overload, for example, raises the current and lowers the speed; degraded cooling only raises the temperature.
- **Vibration.** Welch spectrum, envelope analysis and bearing fault frequencies, applied to simulated signals and to the CWRU recordings.

The equations, fault signatures and evaluation protocol are in [`docs/specification.md`](docs/specification.md).

## Run it

You need [uv](https://docs.astral.sh/uv/), which installs Python 3.12 or later if it is missing.

```bash
git clone https://github.com/BLANK-242/motor-digital-twin.git
cd motor-digital-twin
uv sync
uv run streamlit run src/motor_twin/dashboard/app.py    # dashboard; the first start takes 1 to 2 min
```

| What | Command |
|---|---|
| Tests | `uv run pytest` |
| Lint and types | `uv run ruff check .` and `uv run pyright` |
| Evaluation on the simulated motor, short version | `uv run python scripts/demo_diagnostic.py --quick` |
| Full evaluation, the first table above (about 15 min) | `uv run python scripts/demo_diagnostic.py` |
| Twin fitting and residuals | `uv run python scripts/demo_jumeau.py` |
| Aliasing, then quantization | `uv run python scripts/demo_repliement.py` and `uv run python scripts/demo_quantification.py` |
| Evaluation on the CWRU recordings | `uv run python scripts/demo_cwru_eval.py` |

Scripts write their figures to `outputs/`. The CWRU files are not included because the site states no licence; [`data/README.md`](data/README.md) says where to get them. The remaining demos are in the [French README](README.fr.md#commandes). The dashboard, figures and code comments are in French.

## Layout

| Folder | Content |
|---|---|
| `src/motor_twin/models/` | motor, thermal and vibration models, simulated machine, twin and its fitting |
| `src/motor_twin/acquisition/` | simulated measurement chain, sensor faults, sensors from datasheets |
| `src/motor_twin/signal/` | spectrum, Welch PSD, envelope, bearing frequencies, indicators |
| `src/motor_twin/diagnosis/` | residuals, detector, 3-step diagnosis, evaluation, CWRU protocol |
| `src/motor_twin/dashboard/` | Streamlit dashboard |
| `scripts/` | demos and evaluations |
| `tests/` | pytest suite, including checks against analytic solutions |
| `matlab/` | signal-processing subset for MATLAB, run under GNU Octave |
| `docs/` | technical specification, sensor choice |

## Rights

© 2026, the project's authors. No open-source licence has been chosen, so the code is here to read. To reuse it, open an issue. The CWRU recordings belong to their owners and are not included.
