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
    empty_like,
    log,
    ndarray,  # for type hints
    sqrt,
    where,
)

from thermca._utils._func_tools import curry
from thermca.lib.fluids import air
from thermca._materials import Fluid

__all__ = [
    'vertical_surface',
    'horizontal_top_surface',
    'vertical_gap',
    'horizontal_gap',
    'horizontal_cylinder_gap',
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
    condy, vol_capy, visc = _bound_layer_props(surface_temperature, fluid_temperature, fluid)
    prandtl = visc * vol_capy / condy
    temp_diff = surface_temperature - fluid_temperature
    grashof = 9.81 * abs(temp_diff) * surface_height**3 / ((273.15 + fluid_temperature) * visc**2)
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
    condy, vol_capy, visc = _bound_layer_props(surface_temperature, fluid_temperature, fluid)
    prandtl = visc * vol_capy / condy
    temp_diff = surface_temperature - fluid_temperature
    grashof = (
        9.81 * abs(temp_diff) * half_surf_width**3 / ((273.15 + fluid_temperature) * visc**2)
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
    # TODO: test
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
    # TODO: test
    bound_layer_temp = (surface0_temperature + surface1_temperature) / 2.0
    condy, vol_capy, visc = _gap_bound_layer_props(bound_layer_temp, gap_fluid)
    prandtl = visc * vol_capy / condy
    temp_diff = surface0_temperature - surface1_temperature
    grashof = 9.81 * abs(temp_diff) * height**3 / ((273.15 + bound_layer_temp) * visc**2)
    rayleigh = prandtl * grashof
    nusselt = where(rayleigh < 2.2e4, 0.208 * rayleigh**0.25, 0.092 * rayleigh**0.33)
    h = where(rayleigh > 1708.0, nusselt * condy / height, condy / height)  # heat conduction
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
    """Free convection in a horizontal cylindrical gap [Ito70]_

    Natural convection heat transfer in horizontal cylindrical annuli.
    Existing correlations, are made for heat transfer from inner to
    outer cylinder surfaces [VDI10]_. For the other direction there are
    no correlations found.
    Here, the correlation from [Ito70]_ is used and the simplified
    assumption is made, that the correlation is valid for heat transfer
    in both directions.

    Args:
        surface0_temperature: Surface temperature
        surface1_temperature: Surface temperature
        fluid: Not used
        gap_fluid: Fluid in the cylindrical enclosure
        inner_radius: Inner gap radius
        outer_radius: Outer gap radius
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
    nusselt = 0.2 * rayleigh**0.25 * sqrt(outer_radius / inner_radius)

    h = where(
        nusselt > 1.0,
        nusselt * condy / char_width,
        condy / char_width,  # heat conduction
    )
    return h * factor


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
    # TODO: test
    bound_layer_temp = (surface0_temperature + surface1_temperature) / 2.0
    condy, vol_capy, visc = _gap_bound_layer_props(bound_layer_temp, gap_fluid)
    prandtl = visc * vol_capy / condy
    temp_diff = surface0_temperature - surface1_temperature
    char_width = sqrt(outer_radius * inner_radius) * log(outer_radius / inner_radius)
    grashof = (
        9.81 * abs(temp_diff) * char_width**3 / ((273.15 + bound_layer_temp) * visc**2)
    )
    rayleigh = prandtl * grashof

    n = (rayleigh * (height / char_width) ** 3) ** -0.25 * (height / inner_radius)
    c1 = empty_like(n)
    c2 = empty_like(n)
    n1 = empty_like(n)
    n2 = empty_like(n)
    # Good speed only with numba
    for i in range(len(n)):
        if n[i] < 0.2:
            c1[i], c2[i], n1[i], n2[i] = 0.48, 854.0, 0.75, 0.0
        elif n[i] < 1.48:
            c1[i], c2[i], n1[i], n2[i] = 0.93, 1646.0, 0.84, 0.36
        else:
            c1[i], c2[i], n1[i], n2[i] = 0.49, 862.0, 0.95, 0.8

    nusselt = (c1 * rayleigh * (height / char_width) ** 2) / (
        c2 * (height / outer_radius) ** 4 * (inner_radius / height)
        + (rayleigh * (height / char_width) ** 3) ** n1 * (inner_radius / height) ** n2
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
    condy, vol_capy, visc = _bound_layer_props(surface_temperature, fluid_temperature, fluid)
    prandtl = visc * vol_capy / condy
    temp_diff = surface_temperature - fluid_temperature
    grashof = 9.81 * abs(temp_diff) * surface_height**3 / ((273.15 + fluid_temperature) * visc**2)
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
    condy, vol_capy, visc = _bound_layer_props(surface_temperature, fluid_temperature, fluid)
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
