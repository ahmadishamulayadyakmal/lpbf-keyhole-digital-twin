"""Physics / unit checks for the analytical melt-pool model."""

import math

import pytest

from lpbf_twin.physics import (
    melt_pool_half_width_mm,
    melt_pool_length_mm,
    rosenthal_pde_residual,
    rosenthal_temperature,
    volumetric_energy_density,
)


def test_volumetric_energy_density_units_and_value():
    # W / (mm/s * mm * mm) == J/mm^3
    ved = volumetric_energy_density(300.0, 800.0, 0.11, 0.04)
    assert ved == pytest.approx(300.0 / (800.0 * 0.11 * 0.04))
    assert ved == pytest.approx(85.227, abs=1e-3)
    assert volumetric_energy_density(300.0, 1600.0, 0.11, 0.04) == pytest.approx(
        ved / 2.0
    )


def test_volumetric_energy_density_rejects_bad_inputs():
    with pytest.raises(ValueError):
        volumetric_energy_density(0.0, 800.0, 0.11, 0.04)
    with pytest.raises(ValueError):
        volumetric_energy_density(300.0, -1.0, 0.11, 0.04)


def test_rosenthal_satisfies_steady_advection_diffusion_equation():
    # alpha*lap(T) + v*dT/dx must vanish away from the point source.
    residual = rosenthal_pde_residual(power_w=300.0, speed_mm_s=800.0)
    assert residual < 1.0  # K/s, finite-difference truncation scale
    assert math.isfinite(residual)


def test_rosenthal_symmetry_and_decay_behind_source():
    ahead = rosenthal_temperature(0.20, 0.0, 0.0, 300.0, 800.0)
    behind = rosenthal_temperature(-0.20, 0.0, 0.0, 300.0, 800.0)
    transverse = rosenthal_temperature(0.0, 0.20, 0.0, 300.0, 800.0)
    assert ahead < behind  # long tail trails the moving source
    assert transverse == pytest.approx(ahead)
    assert (
        rosenthal_temperature(-0.40, 0.0, 0.0, 300.0, 800.0)
        < rosenthal_temperature(-0.20, 0.0, 0.0, 300.0, 800.0)
    )


def test_rosenthal_rejects_singular_origin():
    with pytest.raises(ValueError):
        rosenthal_temperature(0.0, 0.0, 0.0, 300.0, 800.0)


def test_melt_pool_dimensions_have_sensible_magnitude_and_trends():
    length = melt_pool_length_mm(300.0)
    width = 2.0 * melt_pool_half_width_mm(300.0, 800.0)
    expected_length = 0.35 * 300.0 / (2.0 * math.pi * 0.011 * (1330.0 - 25.0))
    assert length == pytest.approx(expected_length, rel=1e-9)
    assert 0.0 < width < length
    assert 0.01 < width < 0.20  # mm, i.e. 10--200 micrometre

    assert melt_pool_half_width_mm(300.0, 1600.0) < melt_pool_half_width_mm(
        300.0, 800.0
    )
    assert melt_pool_half_width_mm(420.0, 800.0) > melt_pool_half_width_mm(
        300.0, 800.0
    )
