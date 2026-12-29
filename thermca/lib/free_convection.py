"""Library of functions to calculate free convection film coefficients
on surfaces of bodies

- The functions return `FilmFunc` functions, which can be used as
  arguments in :class:`~thermca.FilmLink` elements.
- Units after SI standard and temperature in °C if not otherwise stated
"""

from typing import Tuple
from warnings import warn

from numpy import (
    abs,
    any,
    exp,
    log,
    log1p,
    maximum,
    ndarray,  # for type hints
    sqrt,
    where,
)

from thermca._materials import Fluid
from thermca._utils._func_tools import curry
from thermca.lib.fluids import air

__all__ = [
    'vertical_surface',
    'horizontal_top_surface',
    'vertical_gap',
    'horizontal_gap',
    'horizontal_cylinder_gap',
    'horizontal_cylinder_gap_fast',
    'vertical_cylinder_gap',
    'horizontal_cylinder_in_air',
    'vertical_cylinder',
    'horizontal_cylinder',
]


def _bound_layer_props(
    surface_temperature: ndarray, fluid_temperature: ndarray, fluid: Fluid
) -> Tuple[ndarray, ndarray, ndarray]:
    """Helper function to calculate the temperature dependent fluid
    properties of the convection boundary layer.

    Args:
        surface_temperature: Surface temperature
        fluid_temperature: Bulk fluid temperature
        fluid: Fluid
    """
    bound_layer_temp = (surface_temperature + fluid_temperature) / 2.0
    condy = fluid.interpolate_conductivity(bound_layer_temp)
    vol_capy = fluid.interpolate_volumetric_capacity(bound_layer_temp)
    visc = fluid.interpolate_viscosity(bound_layer_temp)
    return condy, vol_capy, visc


def _gap_bound_layer_props(
    bound_layer_temp: ndarray, fluid: Fluid
) -> Tuple[ndarray, ndarray, ndarray]:
    """Helper function to calculate the temperature dependent fluid
    properties of the convection boundary layer in gaps.

    Args:
        surface_temperature: Surface temperature
        fluid_temperature: Bulk fluid temperature
        fluid: Fluid
    """
    condy = fluid.interpolate_conductivity(bound_layer_temp)
    vol_capy = fluid.interpolate_volumetric_capacity(bound_layer_temp)
    visc = fluid.interpolate_viscosity(bound_layer_temp)
    return condy, vol_capy, visc


@curry
def vertical_surface(
    surface_temperature: ndarray,
    fluid_temperature: ndarray,
    fluid: Fluid,
    surface_height=0.5,
    factor=1.0,
) -> ndarray:
    """Free convection on a vertical surface [Jun00]_

    Args:
        surface_temperature: Surface temperature
        fluid_temperature: Bulk fluid temperature
        fluid: Fluid
        surface_height: Surface height
        factor: Factor by which the result gets multiplied

    Returns:
        Film coefficients
    """
    condy, vol_capy, visc = _bound_layer_props(
        surface_temperature, fluid_temperature, fluid
    )
    prandtl = visc * vol_capy / condy
    temp_diff = surface_temperature - fluid_temperature
    grashof = (
        9.81
        * abs(temp_diff)
        * surface_height**3
        / ((273.15 + fluid_temperature) * visc**2)
    )
    rayleigh = prandtl * grashof
    # TODO: may be handle each link separate because now sublinks of one link can have different film coefficients
    h = where(
        rayleigh <= 5.0e8,
        0.55 * rayleigh**0.25 * condy / surface_height,
        0.14 * rayleigh**0.33 * condy / surface_height,
    )
    # nusselt = alpha * surf_height / conductivity
    return h * factor


@curry
def horizontal_top_surface(
    surface_temperature: ndarray,
    fluid_temperature: ndarray,
    fluid: Fluid,
    surface_width=0.5,
    factor=1.0,
) -> ndarray:
    """Free convection on a horizontal top surface [Jun10]_

    Args:
        surface_temperature: Surface temperature
        fluid_temperature: Bulk fluid temperature
        fluid: Fluid
        surface_width: Surface width
        factor: Factor by which the result gets multiplied

    Returns:
        Film coefficients
    """
    half_surf_width = surface_width / 2  # Characteristic length
    condy, vol_capy, visc = _bound_layer_props(
        surface_temperature, fluid_temperature, fluid
    )
    prandtl = visc * vol_capy / condy
    temp_diff = surface_temperature - fluid_temperature
    grashof = (
        9.81
        * abs(temp_diff)
        * half_surf_width**3
        / ((273.15 + fluid_temperature) * visc**2)
    )
    rayleigh = prandtl * grashof

    h = where(
        rayleigh > 1.6e5,
        0.14 * rayleigh**0.33 * condy / half_surf_width,
        where(
            rayleigh < 3e2,
            1.02 * rayleigh**0.125 * condy / half_surf_width,
            0.5 * rayleigh**0.25 * condy / half_surf_width,
        ),
    )
    # nusselt = alpha * surf_height / conductivity
    return h * factor


@curry
def vertical_gap(
    surface0_temperature: ndarray,
    surface1_temperature: ndarray,
    fluid=None,
    gap_fluid: Fluid = air,
    width=0.1,
    height=1.0,
    factor=1.0,
):
    """Free convection in a vertical gap [VDI10]_

    Natural convection heat transfer in a closed vertical gap.

    Args:
        surface0_temperature: Surface temperature
        surface1_temperature: Surface temperature
        fluid: Not used
        gap_fluid: Fluid in the vertical enclosure
        width: Gap width
        height: Gap height
        factor: Factor by which the result gets multiplied

    Returns:
        Film coefficients
    """
    bound_layer_temp = (surface0_temperature + surface1_temperature) / 2.0
    condy, vol_capy, visc = _gap_bound_layer_props(bound_layer_temp, gap_fluid)
    prandtl = visc * vol_capy / condy
    temp_diff = surface0_temperature - surface1_temperature
    grashof = 9.81 * abs(temp_diff) * width**3 / ((273.15 + bound_layer_temp) * visc**2)
    rayleigh = prandtl * grashof
    nusselt = where(
        rayleigh < 1e7,
        0.42 * prandtl**0.012 * rayleigh**0.25 * (height / width) ** -0.25,
        0.049 * rayleigh**0.33,
    )
    h = where(nusselt >= 1.0, nusselt * condy / width, condy / width)  # heat conduction
    return h * factor


@curry
def horizontal_gap(
    surface0_temperature: ndarray,
    surface1_temperature: ndarray,
    fluid=None,  # for convenient use
    gap_fluid: Fluid = air,
    height=1.0,
    factor=1.0,
):
    """Free convection in a horizontal gap [VDI10]_

    Natural convection heat transfer in a closed horizontal gap.

    Args:
        surface0_temperature: Surface temperature
        surface1_temperature: Surface temperature
        fluid: Not used
        gap_fluid: Fluid in the horizontal enclosure
        height: Gap height
        factor: Factor by which the result gets multiplied

    Returns:
        Film coefficients
    """
    bound_layer_temp = (surface0_temperature + surface1_temperature) / 2.0
    condy, vol_capy, visc = _gap_bound_layer_props(bound_layer_temp, gap_fluid)
    prandtl = visc * vol_capy / condy
    temp_diff = surface0_temperature - surface1_temperature
    grashof = (
        9.81 * abs(temp_diff) * height**3 / ((273.15 + bound_layer_temp) * visc**2)
    )
    rayleigh = prandtl * grashof
    nusselt = where(rayleigh < 2.2e4, 0.208 * rayleigh**0.25, 0.092 * rayleigh**0.33)
    h = where(
        rayleigh > 1708.0, nusselt * condy / height, condy / height
    )  # heat conduction
    return h * factor


@curry
def horizontal_cylinder_gap(
    surface0_temperature: ndarray,
    surface1_temperature: ndarray,
    fluid=None,  # for convenient use
    gap_fluid: Fluid = air,
    inner_radius=0.1,
    outer_radius=0.2,
    factor=1.0,
):
    """Free convection in a horizontal cylindrical gap [KG76]_ [KG78]_

    Models natural convection in concentric horizontal cylindrical annuli
    using the Kuehn–Goldstein wall correlations and conduction transition.
    Fluid properties are evaluated at the mean wall temperature. The
    correlation is for a heated inner cylinder. For a heated outer cylinder,
    the same coefficient is used as an approximation by taking the magnitude
    of the wall temperature difference.

    The concentric-cylinder experiments in [KG78]_ covered gap-based
    Rayleigh numbers from 220 to 7.7e7 at Prandtl number about 0.7 and
    an outer-to-inner radius ratio of 2.6.

    Args:
        surface0_temperature: Inner cylinder surface temperature
        surface1_temperature: Outer cylinder surface temperature
        fluid: Not used
        gap_fluid: Fluid in the cylindrical enclosure
        inner_radius: Inner gap radius
        outer_radius: Outer gap radius
        factor: Factor by which the result gets multiplied

    Returns:
        Film coefficients using the cylinder area at the geometric mean
        radius as the reference area for radial conduction
    """
    bound_layer_temp = (surface0_temperature + surface1_temperature) / 2.0
    condy, vol_capy, visc = _gap_bound_layer_props(bound_layer_temp, gap_fluid)
    prandtl = visc * vol_capy / condy
    temp_diff = abs(surface0_temperature - surface1_temperature)
    rayleigh_per_length_cubed = (
        9.81 * prandtl * temp_diff / ((273.15 + bound_layer_temp) * visc**2)
    )
    inner_rayleigh = rayleigh_per_length_cubed * (2 * inner_radius) ** 3
    outer_rayleigh = rayleigh_per_length_cubed * (2 * outer_radius) ** 3

    # Each wall correlation uses its own diameter and wall-to-bulk
    # temperature difference. The Prandtl corrections are from the general fit.
    inner_laminar_factor = 0.518 * (1 + (0.559 / prandtl) ** 0.6) ** (-5 / 12)
    outer_laminar_factor = 0.587 * (
        (1 + 0.6 / prandtl**0.7) ** -5 + (0.4 + 2.6 * prandtl**0.7) ** -5
    ) ** (-1 / 5)
    outer_conduction_term = (2 / (1 - exp(-0.25))) ** (5 / 3)

    # Bracket the bulk temperature as a fraction of the wall temperature
    # difference from the outer wall. At balance, the fraction equals the
    # outer wall resistance divided by the sum of both wall resistances.
    lower, upper = 0.0, 1.0
    for _ in range(32):
        fraction = (lower + upper) / 2
        inner_ra = inner_rayleigh * (1 - fraction)
        outer_ra = outer_rayleigh * fraction
        inner_plane_nu = (
            (inner_laminar_factor * inner_ra**0.25) ** 15
            + (0.1 * inner_ra ** (1 / 3)) ** 15
        ) ** (1 / 15)
        outer_laminar_nu = (
            outer_conduction_term + (outer_laminar_factor * outer_ra**0.25) ** (5 / 3)
        ) ** (3 / 5)
        outer_plane_nu = (outer_laminar_nu**15 + (0.1 * outer_ra ** (1 / 3)) ** 15) ** (
            1 / 15
        )

        # These are twice the inverse wall Nusselt numbers. At zero
        # Rayleigh the floor avoids division by zero and convection is negligible.
        inner_resistance = log1p(2 / maximum(inner_plane_nu, 1e-300))
        outer_resistance = -log1p(-2 / outer_plane_nu)
        below_bulk = fraction * (inner_resistance + outer_resistance) < outer_resistance
        lower = where(below_bulk, fraction, lower)
        upper = where(below_bulk, upper, fraction)

    # Normalize the series convection resistance by radial conduction.
    # The 1978 fit blends the two heat transfer limits with a 15th-power norm.
    log_ratio = log(outer_radius / inner_radius)
    convection_ratio = log_ratio / (inner_resistance + outer_resistance)
    effective_ratio = (1 + convection_ratio**15) ** (1 / 15)
    conduction = condy / (sqrt(inner_radius * outer_radius) * log_ratio)
    return factor * conduction * effective_ratio


@curry
def horizontal_cylinder_gap_fast(
    surface0_temperature: ndarray,
    surface1_temperature: ndarray,
    fluid=None,
    gap_fluid: Fluid = air,
    inner_radius=0.1,
    outer_radius=0.2,
    factor=1.0,
):
    """Fast approximation for free convection in a concentric horizontal annulus.

    Uses an area-corrected Itoh-style power law [Ito70]_ with a radial
    conduction limit. The correlation is for a heated inner cylinder.
    For a heated outer cylinder it reuses the same coefficient at the
    magnitude of the wall temperature difference as an approximation.

    In local benchmarks, the fast variant was 28× faster for scalar
    calls and 55× for 32-element arrays. Across air and water cases,
    the fast variant predicted coefficients 29% lower to 26% higher
    than Kuehn–Goldstein. For air at a radius ratio of 2.6, deviations
    ranged from −15% to +10%.

    Args:
        surface0_temperature: Inner cylinder surface temperature
        surface1_temperature: Outer cylinder surface temperature
        fluid: Not used
        gap_fluid: Fluid in the cylindrical enclosure
        inner_radius: Inner gap radius
        outer_radius: Outer gap radius
        factor: Factor by which the result gets multiplied

    Returns:
        Film coefficients using the cylinder area at the geometric mean
        radius as the reference area
    """
    mean_temp = (surface0_temperature + surface1_temperature) / 2.0
    condy, vol_capy, visc = _gap_bound_layer_props(mean_temp, gap_fluid)
    prandtl = visc * vol_capy / condy
    temp_diff = abs(surface0_temperature - surface1_temperature)

    # This length gives the radial conduction coefficient on the geometric
    # mean cylinder area and is also the length used in the Rayleigh number.
    conduction_length = sqrt(inner_radius * outer_radius) * log(
        outer_radius / inner_radius
    )
    rayleigh = (
        9.81
        * prandtl
        * temp_diff
        * conduction_length**3
        / ((273.15 + mean_temp) * visc**2)
    )
    # The mean Nusselt number is normalized by pure radial conduction.
    return factor * condy / conduction_length * maximum(1.0, 0.2 * rayleigh**0.25)


@curry
def vertical_cylinder_gap(
    surface0_temperature: ndarray,
    surface1_temperature: ndarray,
    fluid=None,  # for convenient use
    gap_fluid: Fluid = air,
    inner_radius=0.1,
    outer_radius=0.2,
    height=1.0,
    factor=1.0,
):
    """Free convection in a vertical cylindrical gap [VDI10]_

    Natural convection heat transfer in a vertical cylindrical annuli.
    Existing correlations are made for heat transfer from inner to
    outer cylinder surfaces [VDI10]_. For the other direction there are
    no correlations found.
    Here, the correlation from [VDI10]_ is used and the simplified
    assumption is made, that the correlation is valid for heat transfer
    in both directions.

    Args:
        surface0_temperature: Surface temperature
        surface1_temperature: Surface temperature
        fluid: Not used
        gap_fluid: Fluid in the cylindrical enclosure
        inner_radius: Inner gap radius
        outer_radius: Outer gap radius
        height: Gap height
        factor: Factor by which the result gets multiplied

    Returns:
        Film coefficients
    """
    bound_layer_temp = (surface0_temperature + surface1_temperature) / 2.0
    condy, vol_capy, visc = _gap_bound_layer_props(bound_layer_temp, gap_fluid)
    prandtl = visc * vol_capy / condy
    temp_diff = surface0_temperature - surface1_temperature
    char_width = sqrt(outer_radius * inner_radius) * log(outer_radius / inner_radius)
    grashof = (
        9.81 * abs(temp_diff) * char_width**3 / ((273.15 + bound_layer_temp) * visc**2)
    )
    rayleigh = prandtl * grashof

    # Use the reciprocal regime parameter so zero Rayleigh gives zero
    # rather than requiring a division by zero at equal wall temperatures.
    height_rayleigh = rayleigh * (height / char_width) ** 3
    inverse_n = height_rayleigh**0.25 * (inner_radius / height)
    low_n = inverse_n > 1.0 / 0.2
    mid_n = inverse_n > 1.0 / 1.48
    c1 = where(low_n, 0.48, where(mid_n, 0.93, 0.49))
    c2 = where(low_n, 854.0, where(mid_n, 1646.0, 862.0))
    n1 = where(low_n, 0.75, where(mid_n, 0.84, 0.95))
    n2 = where(low_n, 0.0, where(mid_n, 0.36, 0.8))

    nusselt = (c1 * rayleigh * (height / char_width) ** 2) / (
        c2 * (height / outer_radius) ** 4 * (inner_radius / height)
        + height_rayleigh**n1 * (inner_radius / height) ** n2
    )
    h = where(
        nusselt > 1.0,
        nusselt * condy / char_width,
        condy / char_width,  # Heat conduction
    )
    return h * factor


@curry
def horizontal_cylinder_in_air(
    surface_temperature,
    air_temperature,
    fluid=None,  # For convenient use
    radius=0.5,
    factor=1.0,
):
    """Free convection on a horizontal cylinder in air [Jun10]_

    Args:
        surface_temperature: Surface temperature
        air_temperature: Bulk fluid (air) temperature
        fluid: Not used
        radius: Cylinder radius
        factor: Factor by which the result gets multiplied

    Returns:
        Film coefficients
    """
    temp_diff = abs(surface_temperature - air_temperature)
    return (
        1.34 * temp_diff**0.33 + 0.164 * (temp_diff / (radius * 2) ** 7) ** 0.1
    ) * factor


@curry
def vertical_cylinder(
    surface_temperature: ndarray,
    fluid_temperature: ndarray,
    fluid: Fluid,
    surface_height=0.5,
    surface_radius=0.5,
    factor=1.0,
) -> ndarray:
    """Free convection on a vertical cylinder [Jun10]_

    Args:
        surface_temperature: Surface temperature
        fluid_temperature: Bulk fluid temperature
        fluid: Fluid
        surface_height: Cylinder surface height
        surface_radius: Cylinder surface radius
        factor: Factor by which the result gets multiplied

    Returns:
        Film coefficients
    """
    condy, vol_capy, visc = _bound_layer_props(
        surface_temperature, fluid_temperature, fluid
    )
    prandtl = visc * vol_capy / condy
    temp_diff = surface_temperature - fluid_temperature
    grashof = (
        9.81
        * abs(temp_diff)
        * surface_height**3
        / ((273.15 + fluid_temperature) * visc**2)
    )
    rayleigh = prandtl * grashof

    # TODO: may be handle each link separate because now sublinks of one link can have different film coefficients
    laminar = rayleigh <= 5.0e8
    exponent = where(laminar, 0.25, 0.33)
    scale = where(laminar, 0.55, 0.14) * condy / surface_height
    h_wall = scale * rayleigh**exponent
    # Combine the Grashof powers in the curvature term so it tends to zero
    # at equal temperatures. The correction contributes Gr**(-0.225).
    curvature = 1.43 * (surface_height / (2 * surface_radius)) ** 0.9
    h = h_wall + scale * curvature * prandtl**exponent * grashof ** (exponent - 0.225)
    # nusselt = alpha * surf_height / conductivity
    return h * factor


@curry
def horizontal_cylinder(
    surface_temperature: ndarray,
    fluid_temperature: ndarray,
    fluid: Fluid,
    surface_radius=0.5,
    factor=1.0,
) -> ndarray:
    """Free convection on a horizontal cylinder [Chu75]_

    Args:
        surface_temperature: Surface temperature
        fluid_temperature: Bulk fluid temperature
        fluid: Fluid
        surface_radius: Cylinder surface radius
        factor: Factor by which the result gets multiplied

    Returns:
        Film coefficients
    """
    dia = surface_radius * 2
    condy, vol_capy, visc = _bound_layer_props(
        surface_temperature, fluid_temperature, fluid
    )
    prandtl = visc * vol_capy / condy
    temp_diff = surface_temperature - fluid_temperature
    grashof = 9.81 * abs(temp_diff) * dia**3 / ((273.15 + fluid_temperature) * visc**2)
    rayleigh = prandtl * grashof

    # At equilibrium the correlation has a finite limit and heat flow is zero.
    in_range = (1e-5 < rayleigh) & (rayleigh < 1e12)
    if any((temp_diff != 0) & ~in_range):
        warn(
            "Rayleigh number outside the valid range "
            "1e-5 < Ra_D < 1e12 for the horizontal cylinder.",
            stacklevel=2,
        )
    nusselt = (
        0.60 + 0.387 * rayleigh**0.1667 / (1 + (0.559 / prandtl) ** 0.5625) ** 0.2963
    ) ** 2
    return nusselt * condy / dia * factor
