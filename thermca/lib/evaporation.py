"""Library of functions to calculate evaporation film coefficients

    - The functions return `FilmFunc` functions, which can be used as
      arguments in :class:`~thermca.FilmLink` elements.
    - Units after SI standard and temperature in °C if not otherwise stated
"""

from numpy import exp
from numpy import ndarray  # for type hints

from thermca._utils._func_tools import curry
from thermca._materials import Fluid

__all__ = ['free_forced_water_to_air']


@curry
def free_forced_water_to_air(
    water_temperature: ndarray,
    air_temperature: ndarray,
    fluid: Fluid = None,
    relative_humidity=0.6,
    velocity=1.0,
    factor=1.0,
) -> ndarray:
    """Free and forced evaporation from heated water bodies in to air
    [Ada90]_

    Args:
        water_temperature: Bulk water temperature
        air_temperature: Air temperature
        fluid: Not used
        velocity: Air velocity
        relative_humidity: Relative humidity in air
        factor: Factor by which the result gets multiplied

    Returns:
        Film coefficients
    """

    def sat_press(temp):
        """Saturation vapor pressure in hPa (Magnus formula)"""
        return 6.112 * exp(17.62 * temp / (243.12 + temp))

    delta_temp = water_temperature - air_temperature
    free_conv = 2.7 * delta_temp**0.33
    # Proposed approach seems not to work well with very small areas typical
    # in e.g. technical domains
    # forced_conv = 5.1e-4*area**-.05*velocity
    # Lake Hefner approach is used for now, future investigation needed regarding
    # small areas typical in the technical field
    forced_conv = 3.8 * velocity
    flux = (free_conv**2 + forced_conv**2) ** 0.5 * (
        sat_press(water_temperature) - relative_humidity * sat_press(air_temperature)
    )
    # Resulting heat flow is driven by vapor pressure not by temperature difference
    return flux / delta_temp * factor
