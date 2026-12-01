"""Analytical melt-pool / energy-density model for laser powder bed fusion.

The heat-flow model is the classical Rosenthal moving-point-source solution
for a semi-infinite body.  It is used as a *verified analytical* melt-pool
model, not as a high-fidelity process simulation.  Every public function
states its units explicitly.

Governing equation (moving frame, source travelling in +x):

    alpha * laplacian(T) + v * dT/dx = 0        away from the source,

with source strength Q = absorptivity * power [W] and thermal conductivity
k [W/(m K)].  The closed-form solution implemented here is

    T(x,y,z) = T0 + Q / (2*pi*k_mm*R) * exp(-v*(R+x)/(2*alpha)),
    R = sqrt(x**2 + y**2 + z**2),

where coordinates are in mm relative to the laser focus, ``x > 0`` is ahead
of the source, ``k_mm = k/1000`` is in W/(mm K), ``alpha`` is in mm^2/s and
``v`` is in mm/s.  The exponent makes unit analysis consistent: v*R/alpha
is dimensionless.
"""

from __future__ import annotations

import math

import numpy as np

# Reference material parameters for IN718 (illustrative, room/high-temperature
# average).  These are assumptions of this minimal model, not measured values.
ABSORPTIVITY = 0.35  # dimensionless
CONDUCTIVITY_W_M_K = 11.0  # W/(m K)
DIFFUSIVITY_MM2_S = 3.0  # mm^2/s
AMBIENT_C = 25.0  # degC
LIQUIDUS_C = 1330.0  # degC (IN718 approximate liquidus)


def volumetric_energy_density(
    power_w: float, speed_mm_s: float, hatch_mm: float, layer_mm: float
) -> float:
    """Return volumetric energy density VED = P / (v * h * t) in J/mm^3.

    ``W / (mm/s * mm * mm) == J/mm^3``.  All inputs must be strictly positive.
    """
    values = (power_w, speed_mm_s, hatch_mm, layer_mm)
    if any(not math.isfinite(value) or value <= 0.0 for value in values):
        raise ValueError("power, speed, hatch and layer must be finite and positive")
    return power_w / (speed_mm_s * hatch_mm * layer_mm)


def rosenthal_temperature(
    x_mm: float | np.ndarray,
    y_mm: float | np.ndarray,
    z_mm: float | np.ndarray,
    power_w: float,
    speed_mm_s: float,
    absorptivity: float = ABSORPTIVITY,
    conductivity_w_m_k: float = CONDUCTIVITY_W_M_K,
    diffusivity_mm2_s: float = DIFFUSIVITY_MM2_S,
    ambient_c: float = AMBIENT_C,
) -> float | np.ndarray:
    """Rosenthal moving-point-source temperature in degC.

    Coordinates are relative to the laser focus and expressed in mm;
    ``x > 0`` is the direction of travel.  The source is point-like, so the
    temperature diverges at R -> 0; do not evaluate at the origin.
    """
    if power_w <= 0.0 or speed_mm_s <= 0.0:
        raise ValueError("power_w and speed_mm_s must be positive")
    if conductivity_w_m_k <= 0.0 or diffusivity_mm2_s <= 0.0:
        raise ValueError("conductivity and diffusivity must be positive")

    x = np.asarray(x_mm, dtype=float)
    y = np.asarray(y_mm, dtype=float)
    z = np.asarray(z_mm, dtype=float)
    radius = np.sqrt(x * x + y * y + z * z)
    if np.any(radius == 0.0):
        raise ValueError("Rosenthal solution is singular at the point source (R=0)")

    k_mm = conductivity_w_m_k / 1000.0  # W/(mm K)
    source_w = absorptivity * power_w  # W
    exponent = -speed_mm_s * (radius + x) / (2.0 * diffusivity_mm2_s)
    temperature = ambient_c + source_w / (2.0 * math.pi * k_mm * radius) * np.exp(exponent)
    return float(temperature) if temperature.ndim == 0 else temperature


def rosenthal_pde_residual(
    power_w: float = 300.0,
    speed_mm_s: float = 800.0,
    diffusivity_mm2_s: float = DIFFUSIVITY_MM2_S,
) -> float:
    """Max absolute residual of alpha*lap(T) + v*dT/dx at interior points.

    The residual is evaluated by centred finite differences on a set of
    points away from the singularity.  Units are K/s: alpha [mm^2/s] * K/mm^2
    and v [mm/s] * K/mm both reduce to K/s.  A value close to zero verifies
    that the implemented closed form actually solves the governing equation.
    """
    step = 2.0e-4  # mm
    points = (
        (0.30, 0.25, 0.10),
        (-0.30, 0.20, 0.05),
        (0.10, 0.45, 0.15),
        (-0.10, 0.35, 0.20),
        (0.05, -0.30, 0.25),
    )

    def temp(x: float, y: float, z: float) -> float:
        return float(
            rosenthal_temperature(
                x,
                y,
                z,
                power_w=power_w,
                speed_mm_s=speed_mm_s,
                diffusivity_mm2_s=diffusivity_mm2_s,
            )
        )

    largest = 0.0
    for px, py, pz in points:
        lap = (
            temp(px + step, py, pz)
            + temp(px - step, py, pz)
            + temp(px, py + step, pz)
            + temp(px, py - step, pz)
            + temp(px, py, pz + step)
            + temp(px, py, pz - step)
            - 6.0 * temp(px, py, pz)
        ) / step**2
        dx = (temp(px + step, py, pz) - temp(px - step, py, pz)) / (2.0 * step)
        largest = max(largest, abs(diffusivity_mm2_s * lap + speed_mm_s * dx))
    return largest


def melt_pool_length_mm(
    power_w: float,
    absorptivity: float = ABSORPTIVITY,
    conductivity_w_m_k: float = CONDUCTIVITY_W_M_K,
    liquidus_c: float = LIQUIDUS_C,
    ambient_c: float = AMBIENT_C,
) -> float:
    """Analytic trailing melt-pool length in mm (focus to liquidus, behind source).

    Behind the source (x < 0, y = z = 0) the Rosenthal exponent vanishes, so
    T = T0 + Q/(2*pi*k*R) and the liquidus contour is at
    R = Q / (2*pi*k*(T_liq - T0)).
    """
    if liquidus_c <= ambient_c:
        raise ValueError("liquidus_c must exceed ambient_c")
    k_mm = conductivity_w_m_k / 1000.0
    return absorptivity * power_w / (2.0 * math.pi * k_mm * (liquidus_c - ambient_c))


def melt_pool_half_width_mm(
    power_w: float,
    speed_mm_s: float,
    absorptivity: float = ABSORPTIVITY,
    conductivity_w_m_k: float = CONDUCTIVITY_W_M_K,
    diffusivity_mm2_s: float = DIFFUSIVITY_MM2_S,
    liquidus_c: float = LIQUIDUS_C,
    ambient_c: float = AMBIENT_C,
) -> float:
    """Transverse melt-pool half-width in mm, found by bisection on T=T_liq.

    Evaluated in the source plane (x = 0, z = 0).  Temperature decreases
    monotonically with transverse distance, so a bisection is well posed.
    """
    if liquidus_c <= ambient_c:
        raise ValueError("liquidus_c must exceed ambient_c")

    def excess(radius_mm: float) -> float:
        return float(
            rosenthal_temperature(
                0.0,
                radius_mm,
                0.0,
                power_w=power_w,
                speed_mm_s=speed_mm_s,
                absorptivity=absorptivity,
                conductivity_w_m_k=conductivity_w_m_k,
                diffusivity_mm2_s=diffusivity_mm2_s,
                ambient_c=ambient_c,
            )
        ) - liquidus_c

    low, high = 1.0e-5, 1.0e-2
    while excess(high) > 0.0 and high < 10.0:
        high *= 2.0
    if excess(high) > 0.0:
        raise RuntimeError("no liquidus crossing found within 10 mm")
    for _ in range(80):
        mid = 0.5 * (low + high)
        if excess(mid) > 0.0:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)
