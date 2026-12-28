"""Library of functions to calculate forced convection film
coefficients on surfaces of bodies

- The functions return `FilmFunc` functions, which can be used as
  arguments in :class:`~thermca.FilmLink` elements.
- Units after SI standard and temperature in °C if not otherwise stated
"""

from math import tau

from numpy import where, sin, sqrt
from numpy import ndarray  # for type hints

from thermca._utils._func_tools import curry
from thermca._materials import Fluid
from thermca.lib.free_convection import _bound_layer_props

__all__ = [
    'pipe',
    'rotating_cylinder_in_air',
    'rotating_disc_in_air',
    'rotating_cone_in_air',
    'rotating_cylinder_air_gap',
    'plate',
    'cylinder_cross_flow',
]


@curry
def pipe(
        surface_temperature: ndarray,
        fluid_temperature: ndarray,
        fluid: Fluid,
        velocity=.5,
        length=.5,
        hydraulic_radius=.1,
        factor=1.,
) -> ndarray:
    """Forced convection in pipes [Buc78]_

    Args:
        surface_temperature: Surface temperature
        fluid_temperature: Bulk fluid temperature
        fluid: Fluid
        velocity: Fluid velocity
        length: Pipe length as characteristic length
        hydraulic_radius: Hydraulic radius
        factor: Factor by which the result gets multiplied

    Returns:
        Film coefficients
    """
    hydr_diam = 4. * hydraulic_radius
    condy, vol_capy, visc = _bound_layer_props(surface_temperature, fluid_temperature, fluid)
    prandtl = visc*vol_capy/condy
    reynolds = velocity*hydr_diam/visc
    h = where(reynolds <= 2300,
              # laminar flow
              1.86*(hydr_diam/length*reynolds*prandtl)**.33*condy/hydr_diam
              *(visc*fluid.interpolate_density((surface_temperature + fluid_temperature)/2.)
                 /(fluid.interpolate_viscosity(surface_temperature)*fluid.interpolate_density(surface_temperature))
                 )**.14,
              # turbulent flow
              .0235*reynolds**.8*prandtl**.48*condy/hydr_diam)
    return h*factor
    # nusselt = alpha * surf_height / conductivity


@curry
def rotating_cylinder_in_air(
        surface_temperature: ndarray = None,
        air_temperature: ndarray = None,
        fluid: Fluid = None,  # for convenient use
        rotation_frequency=1.,
        radius=1.,
        factor=1.,
) -> float:
    """Forced convection of a rotating cylindrical surface in air
    [Jun10]_

    Args:
        surface_temperature: Not used
        air_temperature: Not used
        fluid: Not used
        rotation_frequency: Rotation frequency
        radius: Cylinder radius
        factor: Factor by which the result gets multiplied

    Returns:
        Film coefficients
    """
    return 3.75*rotation_frequency**.7*radius**.4*factor


@curry
def rotating_disc_in_air(
        surface_temperature: ndarray = None,
        air_temperature: ndarray = None,
        fluid: Fluid = None,  # for convenient use
        rotation_frequency=1.,
        radius=1.,
        factor=1.,

) -> float:
    """Forced convection of a rotating disc surface in air [Jun10]_

    Args:
        surface_temperature: Not used
        air_temperature: Not used
        fluid: Not used
        rotation_frequency: Rotation frequency
        radius: Outer radius
        factor: Factor by which the result gets multiplied

    Returns:
        Film coefficients
    """
    return 2.73*rotation_frequency**.8*radius**.6*factor


@curry
def rotating_cone_in_air(
        surface_temperature: ndarray = None,
        air_temperature: ndarray = None,
        fluid: Fluid = None,  # for convenient use
        rotation_frequency=1.,
        radius=1.,
        cone_angle=0,
        factor=1.,
) -> float:
    """Forced convection of a rotating cone surface in air [Jun10]_

    Args:
        surface_temperature: Not used
        air_temperature: Not used
        fluid: Not used
        rotation_frequency: Rotation frequency
        radius: Outer radius
        cone_angle: Angle from axle to cone surface in radians
            e.g. pi/2 for a disc
        factor: Factor by which the result gets multiplied

    Returns:
        Film coefficients
    """
    return 2.73*(rotation_frequency/sin(cone_angle))**.8*radius**.6*factor


@curry
def rotating_cylinder_air_gap(
        surface0_temperature: ndarray = None,
        surface1_temperature: ndarray = None,
        fluid: Fluid = None,  # for convenient use
        rotation_frequency=1.,
        radius=1.,
        gap=1.,
        factor=1.,
) -> float:
    """Forced convection in a rotating cylindrical air gap [Jun10]_

    Convection film coefficient that connects a pair of smooth
    opposing cylindrical surfaces with an air gap in between.
    The cylinder surface of the rotor rotates.

    Args:
        surface0_temperature: Not used
        surface1_temperature: Not used
        fluid: Not used
        rotation_frequency: Rotor rotation frequency
        radius: Gap radius
        gap: Gap width
        factor: Factor by which the result gets multiplied

    Returns:
        Film coefficients
    """
    return .765*(rotation_frequency*radius)**.666/gap**.333*factor


@curry
def plate(
        surface_temperature: ndarray,
        fluid_temperature: ndarray,
        fluid: Fluid,
        velocity=.5,
        length=.5,
        factor=1.,
) -> ndarray:
    """Forced convection for longitudinal flow on a plane plate [Jun10]_.

    Args:
        surface_temperature: Surface temperature
        fluid_temperature: Bulk fluid temperature
        fluid: Fluid
        velocity: Fluid velocity
        length: Surface length as characteristic length
        factor: Factor by which the result gets multiplied

    Returns:
        Film coefficients
    """
    condy, vol_capy, visc = _bound_layer_props(surface_temperature, fluid_temperature, fluid)
    prandtl = visc*vol_capy/condy
    reynolds = velocity*length/visc
    # print(f'laminar {reynolds <= 3e5}')
    h = where(reynolds <= 3e5,
              .664*sqrt(reynolds)*prandtl**.33*condy/length,  # laminar flow
              .037*reynolds**.8*prandtl**.48*condy/length)  # turbulent flow
    return h*factor
    # nusselt = h * surf_height / conductivity

@curry
def cylinder_cross_flow(
        surface_temperature: ndarray,
        fluid_temperature: ndarray,
        fluid: Fluid,
        velocity=.5,
        radius=.5,
        factor=1.,
) -> ndarray:
    """Forced convection for transverse flow on a cylinder [Jun10]_.

    Args:
        surface_temperature: Surface temperature
        fluid_temperature: Bulk fluid temperature
        fluid: Fluid
        velocity: Fluid velocity
        radius: Radius
        factor: Factor by which the result gets multiplied

    Returns:
        Film coefficients
    """
    condy, vol_capy, visc = _bound_layer_props(surface_temperature, fluid_temperature, fluid)
    prandtl = visc*vol_capy/condy
    length = .5*tau*radius
    reynolds = velocity*length/visc
    h = where(reynolds <= 3e5,
              (.3 + .664*sqrt(reynolds)*prandtl**.33)*condy/length,  # laminar flow
              (.3 + .037*reynolds**.8*prandtl**.48)*condy/length)  # turbulent flow
    return h*factor
