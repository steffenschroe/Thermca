"""Functions to calculate radiation film coefficients on surfaces

- The functions return `FilmFunc` functions, which can be used as
  arguments in :class:`~thermca.FilmLink` elements.
- Units after SI standard and temperature in °C if not otherwise stated
"""
from __future__ import annotations
from typing import TypeVar

from numpy import ndarray  # for type hints

from thermca._utils._func_tools import curry
from thermca._materials import Fluid

__all__ = ['resulting_emissivity', 'thermal_radiation', 'thermal_radiation_room']

_ScalarOrArray = TypeVar('_ScalarOrArray', float, ndarray)


def resulting_emissivity(
    emissivity0: _ScalarOrArray,
    emissivity1: _ScalarOrArray,
    view0: _ScalarOrArray,
    view1: _ScalarOrArray,
) -> _ScalarOrArray:

    """Resulting emissivity of two surfaces in thermal radiation
    exchange

    Hint:
        `emissivity0*emissivity1` gives a roughness approximation of the lower limit of
         the resulting emissivity. In case of high emissivities
         (typically on electrically non-conducting surfaces) the error
         is low [Jun10]_.

    Args:
        emissivity0: Emissivity of surface 0
        emissivity1: Emissivity of surface 1
        view0: View factor of surface 0 viewing to surface 1
        view1: View factor of surface 1 viewing to surface 0

    Returns:
        Resulting emissivity of two surface emissivities in
        thermal radiation exchange
    """
    return emissivity0 * emissivity1 / (1. - (1. - emissivity0) * (1. - emissivity1) * view0 * view1)


@curry
def thermal_radiation(
    surface0_temperature: ndarray,
    surface1_temperature: ndarray,
    fluid: Fluid = None,
    view=1.,
    resulting_emissivity=.95,
    factor=1.,
) -> ndarray:
    """Thermal radiation between two surfaces

    Args:
        surface0_temperature: Temperature of first surface
        surface1_temperature: Temperature of second surface
        fluid: Not used
        view: View factor of surface 0 viewing to surface 1
        resulting_emissivity: Resulting emissivity of two surface emissivities in
            thermal radiation exchange
        factor: Factor by which the result gets multiplied

    Returns:
        Film coefficients
    """
    abs_surf0_temp, abs_surf1_temp = surface0_temperature + 273.15, surface1_temperature + 273.15
    # Prevent zero division in the temperature function
    # (x**4 - y**4)/(x - y) -> (x**2 + y**2)*(x + y)
    return (
        5.6703e-8
        * view
        * resulting_emissivity
        * (abs_surf0_temp**2 + abs_surf1_temp**2)
        * (abs_surf0_temp + abs_surf1_temp)
    ) * factor


@curry
def thermal_radiation_room(
    surface_temperature: ndarray,
    surroundings_temperature: ndarray,
    fluid: Fluid = None,
    view=1.,
    emission_coefficient=.95,
    factor=1.,
) -> ndarray:
    """Thermal radiation between surfaces and room environment

    It contains a temperature dependent approximation that is very good
    with both temperatures in the range of 0°C to 40°C and has small
    deviations from 40°C to 100°C.
    The resulting emissivity of the surface and the
    surrounding surfaces is assumed as the factor of the two
    emissivities, with surroundings at .8. This approximation is very
    good with small and high emissivities. This fits the real world,
    because typically either small or high emissivities occur.

    Args:
        surface_temperature: Temperature of first surface
        surroundings_temperature: Temperature of surrounding air and
            surrounding surfaces in radiation exchange
        fluid: Not used
        view: View factor of surface 0 viewing to surface 1
        emission_coefficient: Emission coefficient of the surface
        factor: Factor by which the result gets multiplied

    Returns:
        Film coefficients
    """
    # Cpython constant folding: expression parts with side by side standing constant
    # numbers are preevaluated by the byte code compiler
    return (
        view
        * emission_coefficient
        * (.8 * 5.6703e-8 * 4.)
        * ((surface_temperature + surroundings_temperature) / 2. + 273.15) ** 3.
    ) * factor
