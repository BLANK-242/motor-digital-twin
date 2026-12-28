"""`python -m motor_twin`: print what the package provides."""

from motor_twin import __version__

SUBPACKAGES = {
    "models": "physical models of the twin (DC motor, thermal, vibration)",
    "acquisition": "simulated measurement chain (sampling, quantization, sensor faults)",
    "signal": "signal processing (spectra, envelope, indicators)",
    "diagnosis": "residuals, thresholds and the diagnosis procedure",
    "data": "loaders for public datasets (CWRU)",
    "dashboard": "live view of signals, residuals and diagnosis",
}


def main() -> None:
    print(f"motor_twin {__version__}")
    for name, role in SUBPACKAGES.items():
        print(f"  motor_twin.{name:<12} {role}")


if __name__ == "__main__":
    main()
