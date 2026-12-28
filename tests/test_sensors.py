from __future__ import annotations

import math

import pytest

from motor_twin.acquisition.sensors import (
    ACS724_20AB,
    SensorSpec,
    accelerometer_chain,
    current_chain,
    encoder_speed_resolution,
    pt100_tolerance,
    temperature_budget,
)


def test_pt100_tolerance() -> None:
    assert pt100_tolerance(0, "A") == pytest.approx(0.15)  # TE class A intercept.
    assert pt100_tolerance(100, "A") == pytest.approx(0.35)  # 0.15 + 0.002*100.
    assert pt100_tolerance(100, "B") == pytest.approx(0.80)  # 0.30 + 0.005*100.
    with pytest.raises(ValueError):
        pt100_tolerance(350, "A")
    with pytest.raises(ValueError):
        pt100_tolerance(0, "C")


def test_noise_over() -> None:
    density = SensorSpec(
        "d", "d", "m", "acceleration", "m/s²", -1, 1, None, None, None, 2, "", "illustrative"
    )
    assert density.noise_over(16) == pytest.approx(8)  # 2*sqrt(16).
    rms = SensorSpec("r", "r", "m", "current", "A", -1, 1, None, 4, 16, None, "", "illustrative")
    assert rms.noise_over(16) == pytest.approx(4)  # rms at its reference bandwidth.
    assert rms.noise_over(4) == pytest.approx(2)  # sqrt bandwidth scaling.


def test_chains_and_encoder() -> None:
    assert encoder_speed_resolution(600, 0.1) == pytest.approx(2 * math.pi / 60)  # formula P*tau.
    chain = current_chain(1.0)
    assert chain.noise_rms == pytest.approx(ACS724_20AB.noise_over(0.5))  # Nyquist bandwidth.
    assert chain.adc is not None and (chain.adc.v_min, chain.adc.v_max) == (
        -20,
        20,
    )  # preset range.
    accel = accelerometer_chain(12000.0)
    assert accel.aa_filter is not None and accel.aa_filter.cutoff == pytest.approx(4800)  # 0.4*fe.


def test_temperature_budget() -> None:
    budget = temperature_budget(
        80, "A", converter_lsb_c=0.03, noise_rms_c=0.04, installation_c=0.2, k=2
    )
    per_probe = [0.31 / math.sqrt(3), 0.015 / math.sqrt(3), 0.04]  # class A at 80 °C, LSB/2, noise
    installation = 0.2 / math.sqrt(3)  # gradient between the two positions, uniform
    uc = math.sqrt(sum(u * u for u in per_probe) + installation**2)
    assert budget.combined_u == pytest.approx(uc)  # root-sum-square propagation.
    assert budget.expanded_u == pytest.approx(2 * uc)  # k=2 coverage.
    # Pair: each probe's own errors are independent (counted twice), the gradient once.
    pair = 2 * math.sqrt(2 * sum(u * u for u in per_probe) + installation**2)
    assert budget.pair_expanded_u == pytest.approx(pair)
    assert [line.status for line in budget.lines] == [
        "verified",
        "illustrative",
        "illustrative",
        "illustrative",
    ]
