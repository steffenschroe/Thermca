import numpy as np
import pytest
from numpy.testing import assert_allclose

from thermca._materials import Fluid
from thermca.lib.fluids import air
from thermca.lib.free_convection import (
    horizontal_cylinder,
    horizontal_cylinder_gap,
    horizontal_cylinder_gap_fast,
    horizontal_gap,
    vertical_cylinder,
    vertical_cylinder_gap,
    vertical_gap,
)


@pytest.mark.filterwarnings('error')
@pytest.mark.parametrize('correlation', [vertical_cylinder, horizontal_cylinder])
def test_cylinder_convection_at_equilibrium(correlation):
    film = correlation()
    equilibrium = film(20.0, 20.0, air)
    hot = film(60.0, 20.0, air)
    assert np.ndim(equilibrium) == 0
    expected = (
        0.0
        if correlation is vertical_cylinder
        else 0.60**2 * air.interpolate_conductivity(20.0)
    )
    assert_allclose(equilibrium, expected)
    assert hot > equilibrium
    assert_allclose(
        film(np.array([20.0, 60.0]), np.array([20.0, 20.0]), air),
        [equilibrium, hot],
    )


@pytest.mark.parametrize(
    ('radius', 'delta'),
    [(0.00001, 1.0), (100.0, 1.0)],
    ids=['below_range', 'above_range'],
)
@pytest.mark.parametrize('array_input', [False, True])
def test_horizontal_cylinder_warns_for_out_of_range_rayleigh(
    radius, delta, array_input
):
    # Rayleigh scales with diameter cubed, so use small and large diameters
    # to cross the respective limits without relying on roundoff near equilibrium.
    film = horizontal_cylinder(surface_radius=radius)
    surface_temperature = (
        np.array([20.0, 20.0 + delta]) if array_input else 20.0 + delta
    )
    with pytest.warns(UserWarning, match='Rayleigh number outside'):
        assert np.all(np.isfinite(film(surface_temperature, 20.0, air)))


def _air_gap_rayleigh(gap):
    # The 20 °C and 40 °C walls set the mean air temperature to 30 °C.
    conductivity = air.interpolate_conductivity(30.0)
    diffusivity = conductivity / air.interpolate_volumetric_capacity(30.0)
    viscosity = air.interpolate_viscosity(30.0)
    return 9.81 * 20.0 * gap**3 / (303.15 * diffusivity * viscosity)


def _vertical_enclosure_nusselt(rayleigh, aspect_ratio):
    # ElSherbiny, Raithby and Hollands (1982), Heat Transfer by Natural
    # Convection Across Vertical and Inclined Air Layers
    return max(
        0.0605 * rayleigh ** (1 / 3),
        0.104 * rayleigh**0.293 / (1 + (6310 / rayleigh)**1.36)**0.293,
        0.242 * (rayleigh / aspect_ratio)**0.272,
    )


@pytest.mark.parametrize('width', [0.02, 0.04, 0.08])
def test_vertical_gap_against_elsherbiny(width):
    height = 1.0
    expected = _vertical_enclosure_nusselt(_air_gap_rayleigh(width), height / width)
    film = vertical_gap(width=width, height=height)(40.0, 20.0)
    nusselt = film * width / air.interpolate_conductivity(30.0)
    # The two empirical correlations differ across this Rayleigh range.
    assert_allclose(nusselt, expected, rtol=0.20)


@pytest.mark.parametrize('height', [0.005, 0.02, 0.038])
def test_horizontal_gap_against_hollands(height):
    # Hollands et al. (1976), Free Convective Heat Transfer Across Inclined
    # Air Layers, at zero inclination with the lower wall heated
    rayleigh = _air_gap_rayleigh(height)
    expected = (
        1.0
        + 1.44 * max(0.0, 1.0 - 1708.0 / rayleigh)
        + max(0.0, (rayleigh / 5830.0) ** (1 / 3) - 1.0)
    )
    film = horizontal_gap(height=height)(40.0, 20.0)
    nusselt = film * height / air.interpolate_conductivity(30.0)
    assert_allclose(nusselt, expected, rtol=0 if rayleigh < 1708 else 0.15)


@pytest.mark.filterwarnings('error')
def test_vertical_annulus_against_conduction_and_flat_enclosure():
    inner_radius, outer_radius, height = 1.0, 1.02, 1.0
    gap = outer_radius - inner_radius
    film = vertical_cylinder_gap(
        inner_radius=inner_radius, outer_radius=outer_radius, height=height
    )
    conductivity = air.interpolate_conductivity(30.0)
    # Radial conduction per unit area uses the geometric mean cylinder radius.
    conduction = conductivity / (
        np.sqrt(inner_radius * outer_radius) * np.log(outer_radius / inner_radius)
    )
    assert_allclose(film(30.0, 30.0), conduction)

    # With gap/radius = 0.02, a flat air enclosure provides an approximate
    # convection benchmark. Allow 30% for the different empirical correlations.
    expected = _vertical_enclosure_nusselt(_air_gap_rayleigh(gap), height / gap)
    hot = film(40.0, 20.0)
    assert_allclose(hot * gap / conductivity, expected, rtol=0.30)
    assert_allclose(
        film(np.array([30.0, 40.0]), np.array([30.0, 20.0])),
        [conduction, hot],
    )


@pytest.mark.parametrize(
    'correlation', [horizontal_cylinder_gap, horizontal_cylinder_gap_fast]
)
@pytest.mark.parametrize(
    ('inner_radius', 'outer_radius'),
    [(0.025, 0.05), (0.05, 0.10), (0.10, 0.15)],
)
def test_horizontal_annulus_against_raithby_hollands(correlation, inner_radius, outer_radius):
    # Raithby–Hollands effective conductivity correlation as presented in
    # Incropera et al., Fundamentals of Heat and Mass Transfer, for concentric
    # horizontal cylinders with a heated inner cylinder.
    log_ratio = np.log(outer_radius / inner_radius)
    inner_diameter = 2 * inner_radius
    outer_diameter = 2 * outer_radius
    characteristic_length = log_ratio ** (4 / 3) / (
        inner_diameter ** (-3 / 5) + outer_diameter ** (-3 / 5)
    ) ** (5 / 3)
    rayleigh = _air_gap_rayleigh(characteristic_length)
    conductivity = air.interpolate_conductivity(30.0)
    prandtl = (
        air.interpolate_viscosity(30.0)
        * air.interpolate_volumetric_capacity(30.0)
        / conductivity
    )
    expected = 0.386 * (prandtl * rayleigh / (0.861 + prandtl))**0.25

    film = correlation(inner_radius=inner_radius, outer_radius=outer_radius)
    # Normalize by the radial conduction coefficient on the geometric mean
    # cylinder area to compare against the effective conductivity ratio.
    conduction = conductivity / (np.sqrt(inner_radius * outer_radius) * log_ratio)
    assert_allclose(film(30.0, 30.0), conduction)

    # The empirical fits use different geometry and Prandtl dependencies.
    hot = film(40.0, 20.0)
    assert_allclose(hot / conduction, expected, rtol=0.15)
    # Both functions deliberately reuse the heated-inner result for reverse heating.
    assert_allclose(
        film(np.array([40.0, 20.0, 30.0]), np.array([20.0, 40.0, 30.0])),
        [hot, hot, conduction],
    )


@pytest.mark.filterwarnings('error')
@pytest.mark.parametrize(
    ('prandtl', 'gap_rayleigh', 'effective_ratio'),
    [
        (0.7, 2.2e2, 1.045250748),
        (0.7, 2.5e3, 1.519958922),
        (0.7, 2.5e4, 2.422467753),
        (0.7, 2.51e6, 6.999959386),
        (0.7, 1.0e7, 10.010579616),
        (0.7, 7.7e7, 18.106434360),
        (0.01, 1.0e5, 1.977362710),
        (1000.0, 1.0e5, 3.420478464),
    ],
)
def test_horizontal_annulus_kuehn_goldstein(prandtl, gap_rayleigh, effective_ratio):
    # Reference values for radius ratio 2.6 from a scalar Brent solve of
    # the wall heat balance, using Fant (1987), Eq. 2.15, for the wall
    # terms and DOE report OSTI 808039, Eqs. 16 and 19–22, for the balance
    # and conduction blend. The Pr=0.7 cases span the 1978 experiment's
    # gap-based Rayleigh interval. The other cases exercise the general fit.
    viscosity = 1e-5
    conductivity = viscosity / prandtl
    fluid = Fluid(
        density=1.0, specific_heat=1.0, conductivity=conductivity, viscosity=viscosity
    )

    # Scale the geometry to attain the specified Rayleigh number at a fixed
    # wall temperature difference and mean temperature.
    gap = (gap_rayleigh * 303.15 * viscosity * conductivity / (9.81 * 20.0))**(1 / 3)
    inner_radius = gap / 1.6
    outer_radius = 2.6 * inner_radius
    factor = 1.25
    film = horizontal_cylinder_gap(
        inner_radius=inner_radius, outer_radius=outer_radius, gap_fluid=fluid, factor=factor
    )
    conduction = conductivity / (np.sqrt(inner_radius * outer_radius) * np.log(2.6))
    expected = factor * conduction * effective_ratio
    assert_allclose(film(40.0, 20.0), expected, rtol=1e-8)

    # Reverse heating deliberately reuses the heated-inner result.
    assert_allclose(
        film(np.array([30.0, 20.0]), np.array([30.0, 40.0])),
        [factor * conduction, expected],
        rtol=1e-8,
    )
