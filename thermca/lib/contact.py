"""Thermal contact film coefficients

Example:
    >>> from thermca import *
    >>> c0 = .13  # Conductivity oil
    >>> c1 = 50.  # Conductivity steel
    >>> rz1 = 1e-6  # Roughness after fine grinding
    >>> tensile_strength = 7.5e8  # Tensile strength hardened steel
    >>> hardness = 250e7  # Hardened steel 250 HV,  1 HV = 1e7 N/m**2
    >>> pressure = .0001  # Contact pressure
    >>> film0 = c0 / (rz1 + rz1)  # Rough approximation
    >>> film1 = contact.metals(c0, c1, rz1, pressure, tensile_strength)
    >>> film2 = contact.solids(c0, c1, rz1, pressure, hardness)
    >>> print(f"{film0=:.1f} {film1=:.1f} {film2=:.1f}")
    film0=65000.0 film1=435500.0 film2=65000.0
"""

__all__ = ['metals', 'solids']


def metals(gap_conductivity, conductivity, roughness, pressure, tensile_strength, conductivity2=None, roughness2=None):
    """Thermal contact of metal surfaces

    Source: [Jun10]_

    Attainable roughness Rz:
        milling 6.3e-6, fine milling 1.6e-6, turning 25e-6, grinding 0.6e-6,
        fine grinding 0.1e-6, cylindrical grinding 0.25e-6, drilling 25.e-6,
        scraping 2.5e-6, honing 0.4e-6, shaving 2.5e-6, polish 0.04e-6

    Conversion of roughness degrees:
        Rz ≈ (3) ... 4 ... (7) * Ra

    Args:
        gap_conductivity: Conductivity of gap filling material
        conductivity: Conductivity of the metal
        roughness: Roughness Rz of the metal surface as defined in
            ISO 4287
        pressure: Contact pressure
        tensile_strength: Tensile strength of the softer surface
        conductivity2: If given, it's the conductivity of the second contact
            partner, otherwise the conductivity is the same
        roughness2: If given, it's the roughness of the second contact
            partner, otherwise the roughness is the same

    Returns:
        Film coefficient of the contact
    """
    conductivity2 = conductivity if conductivity2 is None else conductivity2
    roughness2 = roughness if roughness2 is None else roughness2
    sum_rough = roughness + roughness2
    if sum_rough >= 30e-6:
        k = 1.0
    elif sum_rough >= 15e-6:
        k = (30e-6 / sum_rough) ** 0.33
    else:
        k = 15e-6 / sum_rough
    film0 = gap_conductivity / sum_rough
    condy_row = conductivity * conductivity2 / (conductivity + conductivity2)
    cond_pres = (pressure / tensile_strength * k) ** 0.86
    film1 = 928.0 * condy_row * cond_pres
    return 6.7 * (film0 + film1)


def solids(gap_conductivity, conductivity, roughness, pressure, hardness, conductivity2=None, roughness2=None):
    """Thermal contact of solid surfaces

    Jungnickel [Jun10]_ approximation considers the ratio of direct
    contact area to nominal area corresponding to the ratio of surface
    pressure to the hardness of the softer partner.

    Conversion of hardness degrees, HV, HB, HK in 1e7 N/m**2:
        HV ≈ 1.05 * HB
        HV ≈ 194. + 0.08 * HRC**2.14
        HV ≈ 76. + 0.0047 * HRB**2.30
        HV ≈ 1.59 * HK
        HV ≈ 85. + 0.75 * HSD**1.53
        HV ≈ 86. + 3.2e−6 * HSA**4.
        HV ≈ 3.35 * HM**3

    Args:
        gap_conductivity: Conductivity of gap filling material
        conductivity: Conductivity of the metal
        roughness: Roughness Rz of the metal surface as defined in
            ISO 4287
        pressure: Contact pressure
        hardness: Hardness HV of the softer surface
        conductivity2: If given, it's the conductivity of the second contact
            partner, otherwise the conductivity is the same
        roughness2: If given, it's the roughness of the second contact
            partner, otherwise the roughness is the same

    Returns:
        Film coefficient of the contact
    """
    conductivity2 = conductivity if conductivity2 is None else conductivity2
    roughness2 = roughness if roughness2 is None else roughness2
    return (pressure / hardness) / (roughness / conductivity + roughness2 / conductivity2) + (1 - pressure / hardness) / (
        (roughness + roughness2) / gap_conductivity
    )
