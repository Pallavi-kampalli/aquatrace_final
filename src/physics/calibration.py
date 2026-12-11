"""Physical calibration, geometry, unit conversion, and uncertainty configs.

All physical quantities carry explicit units in attribute and parameter names:
- Lengths / heights / distances: centimetres (cm) or metres (m)
- Cross-sectional area: square centimetres (cm^2) or square metres (m^2)
- Volumetric flows: litres per minute (L/min)
- Frequency: hertz (Hz = pulses / s)
- Calibration factors: pulses per litre (pulses / L)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

CM_PER_M = 100.0
CM2_PER_M2 = 10_000.0
CM3_PER_LITRE = 1_000.0
SECONDS_PER_MINUTE = 60.0
# Storage conversion: (cm^2 * cm/s) -> L/min: (cm^3/s) * 60 / 1000 = 0.06
CM3_PER_S_TO_LPM = SECONDS_PER_MINUTE / CM3_PER_LITRE


def _is_finite_number(value: object) -> bool:
    """Return True if value is a finite real scalar (not bool, None, NaN, inf)."""
    if value is None or isinstance(value, bool):
        return False
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(numeric)


# High-accuracy 5-point Gauss-Legendre nodes/weights on [-1, 1] for V(h) = int A(h) dh
_GL5_NODES = (
    -0.9061798459386640,
    -0.5384693101056831,
    0.0,
    0.5384693101056831,
    0.9061798459386640,
)
_GL5_WEIGHTS = (
    0.2369268850561891,
    0.4786286704993665,
    0.5688888888888889,
    0.4786286704993665,
    0.2369268850561891,
)


def _integrate_area_cm3(area_fn: Callable[[float], float], h_cm: float, subintervals: int = 8) -> float:
    """Integrate A(u) du from 0 to h_cm using composite 5-point Gauss-Legendre quadrature."""
    if h_cm == 0.0:
        return 0.0
    step = h_cm / float(subintervals)
    total = 0.0
    for idx in range(subintervals):
        a = idx * step
        b = a + step
        mid = 0.5 * (a + b)
        half = 0.5 * (b - a)
        sub_sum = 0.0
        for node, weight in zip(_GL5_NODES, _GL5_WEIGHTS):
            u = mid + half * node
            area_val = float(area_fn(u))
            if not math.isfinite(area_val) or area_val <= 0.0:
                raise ValueError("area_lookup_cm2 must return finite positive values across [0, h_cm].")
            sub_sum += weight * area_val
        total += half * sub_sum
    return total


@dataclass(frozen=True)
class ContainerGeometry:
    """Physical geometry and HC-SR04 mounting configuration for a single container.

    Attributes:
        sensor_reference_height_cm: Height of the HC-SR04 transducer reference plane
            above the container floor (h = 0 cm at container bottom), in cm.
        cross_sectional_area_cm2: Constant horizontal cross-sectional area in cm^2.
            Must be provided unless ``area_lookup_cm2`` or ``volume_lookup_litres``
            is supplied for variable-area containers.
        min_valid_distance_cm: Minimum valid HC-SR04 sensing distance (deadband),
            in cm. Defaults to 0.0; configure empirically (e.g., ~2.0 cm for HC-SR04).
        max_valid_distance_cm: Maximum valid HC-SR04 sensing distance in cm.
            Defaults to ``sensor_reference_height_cm`` when None.
        area_lookup_cm2: Optional callable ``f(height_cm) -> area_cm2`` for variable-
            cross-section containers. Volume V(h) is integrated automatically.
        volume_lookup_litres: Optional exact volume function ``V(height_cm) -> litres``
            (monotonically increasing from 0 at bottom). Takes precedence over
            numerical integration of ``area_lookup_cm2`` when supplied.
    """

    sensor_reference_height_cm: float
    cross_sectional_area_cm2: float | None = None
    min_valid_distance_cm: float = 0.0
    max_valid_distance_cm: float | None = None
    area_lookup_cm2: Callable[[float], float] | None = None
    volume_lookup_litres: Callable[[float], float] | None = None

    def __post_init__(self) -> None:
        if not _is_finite_number(self.sensor_reference_height_cm) or self.sensor_reference_height_cm <= 0.0:
            raise ValueError("sensor_reference_height_cm must be a finite value > 0.")

        if not _is_finite_number(self.min_valid_distance_cm) or self.min_valid_distance_cm < 0.0:
            raise ValueError("min_valid_distance_cm must be a finite value >= 0.")

        effective_max = (
            float(self.sensor_reference_height_cm)
            if self.max_valid_distance_cm is None
            else float(self.max_valid_distance_cm)
        )
        if not math.isfinite(effective_max) or effective_max <= float(self.min_valid_distance_cm):
            raise ValueError("max_valid_distance_cm must be finite and > min_valid_distance_cm.")
        object.__setattr__(self, "max_valid_distance_cm", effective_max)

        if (
            self.cross_sectional_area_cm2 is None
            and self.area_lookup_cm2 is None
            and self.volume_lookup_litres is None
        ):
            raise ValueError(
                "One of cross_sectional_area_cm2, area_lookup_cm2, or volume_lookup_litres must be provided."
            )

        if self.cross_sectional_area_cm2 is not None:
            if (
                not _is_finite_number(self.cross_sectional_area_cm2)
                or float(self.cross_sectional_area_cm2) <= 0.0
            ):
                raise ValueError("cross_sectional_area_cm2 must be finite and > 0.")

        if self.area_lookup_cm2 is not None and not callable(self.area_lookup_cm2):
            raise TypeError("area_lookup_cm2 must be callable when provided.")
        if self.volume_lookup_litres is not None and not callable(self.volume_lookup_litres):
            raise TypeError("volume_lookup_litres must be callable when provided.")

    @property
    def is_variable_area(self) -> bool:
        """Return True when geometry defines height-dependent area or volume."""
        return self.area_lookup_cm2 is not None or self.volume_lookup_litres is not None

    def area_at_height_cm2(self, height_cm: float | None = None) -> float:
        """Return container cross-sectional area in cm^2 (supports variable geometry)."""
        if self.area_lookup_cm2 is not None:
            if height_cm is None or not _is_finite_number(height_cm):
                raise ValueError("Valid finite height_cm is required for variable-area geometry.")
            area = float(self.area_lookup_cm2(float(height_cm)))
            if not math.isfinite(area) or area <= 0.0:
                raise ValueError("area_lookup_cm2 returned non-finite or non-positive area.")
            return area

        if self.volume_lookup_litres is not None:
            if height_cm is None or not _is_finite_number(height_cm):
                raise ValueError("Valid finite height_cm is required for volume_lookup_litres geometry.")
            h = float(height_cm)
            eps = min(0.05, max(1e-4, 0.05 * max(h, 1e-2)))
            lo = max(0.0, h - eps)
            hi = min(float(self.sensor_reference_height_cm), h + eps)
            if hi <= lo:
                raise ValueError("Cannot differentiate volume_lookup_litres at degenerate height.")
            dv_l = float(self.volume_lookup_litres(hi)) - float(self.volume_lookup_litres(lo))
            area = (dv_l * CM3_PER_LITRE) / (hi - lo)
            if not math.isfinite(area) or area <= 0.0:
                raise ValueError("Derived area dV/dh from volume_lookup_litres must be positive and finite.")
            return area

        assert self.cross_sectional_area_cm2 is not None
        return float(self.cross_sectional_area_cm2)

    def area_at_height_m2(self, height_cm: float | None = None) -> float:
        """Return container cross-sectional area converted to m^2."""
        return self.area_at_height_cm2(height_cm) / CM2_PER_M2

    def volume_at_height_litres(self, height_cm: float | None) -> float:
        """Return contained volume V(h) in litres by exact function or integral of A(h) dh."""
        if height_cm is None or not _is_finite_number(height_cm):
            raise ValueError("Valid finite height_cm is required for volume calculation.")
        h = float(height_cm)
        if h < 0.0 or h > float(self.sensor_reference_height_cm):
            raise ValueError("height_cm must lie within [0, sensor_reference_height_cm].")

        if self.volume_lookup_litres is not None:
            vol = float(self.volume_lookup_litres(h))
            if not math.isfinite(vol) or vol < 0.0:
                raise ValueError("volume_lookup_litres must return finite values >= 0.")
            return vol

        if self.area_lookup_cm2 is not None:
            return _integrate_area_cm3(self.area_lookup_cm2, h) / CM3_PER_LITRE

        assert self.cross_sectional_area_cm2 is not None
        return float(self.cross_sectional_area_cm2) * h / CM3_PER_LITRE


@dataclass(frozen=True)
class LevelConversionResult:
    """Result of converting a single HC-SR04 distance measurement into upward water height."""

    measured_distance_cm: float | None
    water_height_cm: float | None
    water_height_m: float | None
    is_valid: bool
    reason: str


def distance_cm_to_height_cm(
    measured_distance_cm: float | None,
    geometry: ContainerGeometry,
) -> LevelConversionResult:
    """Convert HC-SR04 distance reading into upward water height: h = H_sensor - d.

    Missing, non-finite, or physically impossible distance readings are rejected
    explicitly and never silently substituted.
    """
    if not _is_finite_number(measured_distance_cm):
        return LevelConversionResult(
            measured_distance_cm=None,
            water_height_cm=None,
            water_height_m=None,
            is_valid=False,
            reason="MISSING_OR_NONFINITE_DISTANCE",
        )

    dist = float(measured_distance_cm)
    assert geometry.max_valid_distance_cm is not None

    if dist < float(geometry.min_valid_distance_cm):
        return LevelConversionResult(
            measured_distance_cm=dist,
            water_height_cm=None,
            water_height_m=None,
            is_valid=False,
            reason="DISTANCE_BELOW_MIN_VALID_RANGE",
        )

    if dist > float(geometry.max_valid_distance_cm):
        return LevelConversionResult(
            measured_distance_cm=dist,
            water_height_cm=None,
            water_height_m=None,
            is_valid=False,
            reason="DISTANCE_ABOVE_MAX_VALID_RANGE",
        )

    height_cm = float(geometry.sensor_reference_height_cm) - dist
    if height_cm < 0.0 or height_cm > float(geometry.sensor_reference_height_cm):
        return LevelConversionResult(
            measured_distance_cm=dist,
            water_height_cm=None,
            water_height_m=None,
            is_valid=False,
            reason="IMPOSSIBLE_WATER_HEIGHT",
        )

    return LevelConversionResult(
        measured_distance_cm=dist,
        water_height_cm=height_cm,
        water_height_m=height_cm / CM_PER_M,
        is_valid=True,
        reason="OK",
    )


def convert_distance_series_to_height_cm(
    distances_cm: pd.Series | list[float | None] | np.ndarray,
    geometry: ContainerGeometry,
) -> tuple[pd.Series, pd.Series]:
    """Convert a sequence of HC-SR04 distances (cm) to water heights (cm) and reasons.

    Invalid or missing observations remain NaN in the returned height series.
    """
    heights: list[float] = []
    reasons: list[str] = []
    for val in distances_cm:
        res = distance_cm_to_height_cm(val, geometry)
        heights.append(np.nan if res.water_height_cm is None else res.water_height_cm)
        reasons.append(res.reason)
    return (
        pd.Series(heights, dtype="float64", name="water_height_cm"),
        pd.Series(reasons, dtype="object", name="level_conversion_reason"),
    )


@dataclass(frozen=True)
class FlowMeterCalibration:
    """Configurable empirical calibration model for a ZJ-S201 water-flow sensor.

    Formula:
        flow_lpm = pulse_frequency_hz * 60.0 / pulses_per_litre

    ``pulses_per_litre`` must be supplied explicitly from empirical bench calibration;
    no universal constant is assumed.
    """

    pulses_per_litre: float
    min_valid_frequency_hz: float = 0.0
    max_valid_frequency_hz: float | None = None
    zero_flow_deadband_hz: float = 0.0

    def __post_init__(self) -> None:
        if not _is_finite_number(self.pulses_per_litre) or float(self.pulses_per_litre) <= 0.0:
            raise ValueError("pulses_per_litre must be a finite empirical value > 0.")
        if not _is_finite_number(self.min_valid_frequency_hz) or float(self.min_valid_frequency_hz) < 0.0:
            raise ValueError("min_valid_frequency_hz must be finite and >= 0.")
        if not _is_finite_number(self.zero_flow_deadband_hz) or float(self.zero_flow_deadband_hz) < 0.0:
            raise ValueError("zero_flow_deadband_hz must be finite and >= 0.")
        if self.max_valid_frequency_hz is not None:
            if (
                not _is_finite_number(self.max_valid_frequency_hz)
                or float(self.max_valid_frequency_hz) <= float(self.min_valid_frequency_hz)
            ):
                raise ValueError("max_valid_frequency_hz must be finite and > min_valid_frequency_hz.")

    def frequency_hz_to_flow_lpm(self, pulse_frequency_hz: float | None) -> FlowCalibrationResult:
        """Convert pulse frequency (Hz) to volumetric flow rate (L/min)."""
        if not _is_finite_number(pulse_frequency_hz):
            return FlowCalibrationResult(
                pulse_frequency_hz=None,
                flow_lpm=None,
                is_valid=False,
                reason="MISSING_OR_NONFINITE_FREQUENCY",
            )

        freq = float(pulse_frequency_hz)
        if freq < float(self.min_valid_frequency_hz):
            return FlowCalibrationResult(
                pulse_frequency_hz=freq,
                flow_lpm=None,
                is_valid=False,
                reason="FREQUENCY_BELOW_MIN_VALID",
            )

        if self.max_valid_frequency_hz is not None and freq > float(self.max_valid_frequency_hz):
            return FlowCalibrationResult(
                pulse_frequency_hz=freq,
                flow_lpm=None,
                is_valid=False,
                reason="FREQUENCY_ABOVE_MAX_VALID",
            )

        effective_freq = 0.0 if freq < float(self.zero_flow_deadband_hz) else freq
        flow_lpm = effective_freq * SECONDS_PER_MINUTE / float(self.pulses_per_litre)
        return FlowCalibrationResult(
            pulse_frequency_hz=freq,
            flow_lpm=flow_lpm,
            is_valid=True,
            reason="OK",
        )


@dataclass(frozen=True)
class FlowCalibrationResult:
    """Result of ZJ-S201 frequency-to-flow conversion and health check."""

    pulse_frequency_hz: float | None
    flow_lpm: float | None
    is_valid: bool
    reason: str


def pulses_to_frequency_hz(pulse_count: float | int | None, elapsed_seconds: float | None) -> float | None:
    """Convert raw pulse count over elapsed time (s) to frequency (Hz).

    Returns None when pulse count or elapsed time is missing, non-finite, or invalid.
    """
    if not _is_finite_number(pulse_count) or not _is_finite_number(elapsed_seconds):
        return None
    pulses = float(pulse_count)
    dt_s = float(elapsed_seconds)
    if pulses < 0.0 or dt_s <= 0.0:
        return None
    return pulses / dt_s


@dataclass(frozen=True)
class UncertaintyConfig:
    """Documented 1-sigma measurement and geometry uncertainties (never invented).

    Leave any field as ``None`` if its uncertainty has not been empirically measured;
    residual uncertainty will be reported as unavailable (``None``) whenever required
    component uncertainties are missing.
    """

    water_level_sigma_cm: float | None = None
    water_level_rate_sigma_cm_per_s: float | None = None
    container_area_sigma_cm2: float | None = None
    registered_flow_sigma_lpm: float | None = None
    refill_flow_sigma_lpm: float | None = None

    def __post_init__(self) -> None:
        for field_name in (
            "water_level_sigma_cm",
            "water_level_rate_sigma_cm_per_s",
            "container_area_sigma_cm2",
            "registered_flow_sigma_lpm",
            "refill_flow_sigma_lpm",
        ):
            val = getattr(self, field_name)
            if val is not None:
                if not _is_finite_number(val) or float(val) < 0.0:
                    raise ValueError(f"{field_name} must be finite and >= 0 when provided.")
