"""Library for heat loss and conductance functions of bearings

- Library contend is located in the `bearing` module.
- Units after SI standard and temperature in °C if not otherwise stated
"""

from math import tau

from numpy import exp, log, sqrt, sin, hstack, geomspace, abs as aabs
from scipy import interpolate

from thermca.lib.fluids import oil_vg68

__all__ = [
    'heat_loss',
    'contact_heat_loss',
    'inner_race_heat_loss_share',
    'seal_heat_loss',
    'conductance',
    'roller_count',
    'roller_radius',
    'contact_conductance',
]


def heat_loss(
        bearing_type='grooved ball',
        mean_radius=.03,
        rotation_frequency=(1000./60*tau),
        load=1000.,
        lubricant=oil_vg68,
        lubricant_type='grease',
        factor=1.
):
    """Heat loss of roller bearings by Palmgren model [Jun10]_

    Returns a `HeatFunc` function for use as argument in `HeatSource`
    elements. It takes the temperature dependent lubricant viscosity into
    account, which may change over simulation time. Additionally the
    arguments `rotation_frequency`, `load` and `factor` may be time
    dependent.

    Load dependent on axial load ax_l, radial load rad_l and
    axial load factor ax_f (see manufacturer data, symbol Y) [Sch13]_:

    +------------------+-----------------------------+-------------------------+
    | Bearing type     | Single bearing              | Double bearing          |
    +==================+=============================+=========================+
    | Grooved ball     | 3.3*ax_l - .1*rad_l         |                         |
    +------------------+-----------------------------+-------------------------+
    | Angular contact  | ax_l - .1*rad_l             | 1.4*ax_l - .1*rad_l     |
    | ball single row  |                             |                         |
    +------------------+-----------------------------+-------------------------+
    | Angular contact  | 1.4*ax_l - .1*rad_l         |                         |
    | ball double row  |                             |                         |
    +------------------+-----------------------------+-------------------------+
    | Four point       | 1.5*ax_l - 3.6*rad_l        |                         |
    +------------------+-----------------------------+-------------------------+
    | Tapered roller   | highest value of            | highest value of        |
    |                  | 2*ax_f + 3.6*rad_l or rad_l | 1.21*ax_f*ax_l or rad_l |
    +------------------+-----------------------------+-------------------------+
    | Spherical roller | 1.6*ax_l/e if ax_l/rad_l > e                          |
    |                  | rad_l*(1 + .6*(ax_l/(e*rad_l)**3)) if ax_l/rad_l <= e |
    +------------------+-------------------------------------------------------+
    | Cylindr. roller  | if ax_l > 0 add additional axial dependent torque     |
    +------------------+-------------------------------------------------------+

    .. warning::

        load = rad_l if load < rad_l

    Args:
        bearing_type: Bearing type, may be one of the following:
            'grooved ball',
            'angular contact ball single row',
            'angular contact ball double row',
            'four point',
            'spherical roller',
            'tapered roller',
            'cylindrical roller cage',
            'full complement cylindrical roller',
            'needle roller',
            'grooved ball thrust',
            'axial cylindrical roller',
            'axial needle roller',
        mean_radius: Mean bearing radius
        rotation_frequency: Rotation frequency
        load: Bearing load force
        lubricant: Lube base fluid
        lubricant_type: Lube type, one of the following:
            'grease', 'oil bath', 'oil bath vertical shaft',
            'oil injection', 'oil air'
        factor: Factor by which the result gets multiplied

    Returns:
        Heat loss function
    """

    bearing_types = (
        'grooved ball',
        'angular contact ball single row',
        'angular contact ball double row',
        'four point',
        'spherical roller',
        'tapered roller',
        'cylindrical roller cage',
        'full complement cylindrical roller',
        'needle roller',
        'grooved ball thrust',
        'axial cylindrical roller',
        'axial needle roller',
    )
    idx = bearing_types.index(bearing_type)
    if lubricant_type == 'grease':
        f0_grease_values = (1, 2, 4, 6, 6, 6, .8, 5, 12, 5.5, 9, 14)
        f0 = f0_grease_values[idx]
    else:
        f0_oil_bath_values = (2, 3.3, 6.5, 6, 6, 6, 3, 5, 12, 1.5, 3.5, 5)
        if lubricant_type == 'oil bath':
            f0 = f0_oil_bath_values[idx]
        elif lubricant_type == 'oil bath vertical shaft' or lubricant_type == 'oil injection':
            f0 = 2*f0_oil_bath_values[idx]
        elif lubricant_type == 'oil air':
            f0 = .5*f0_oil_bath_values[idx]
        else:
            raise ValueError('The given ' + lubricant_type + ' is not a supported lubricant type.')
    # f1 for 10 % dynamic load
    f1_values = (.00022, .00046, .00046, .00046, .00060, .00040, .00030, .00055, .00200, .00037, .00150, .00150,)
    f1 = f1_values[idx]

    def rlr_bearing_loss_func(
            temperature,
            rotation_frequency=rotation_frequency,
            load=load,
            k0=(128*mean_radius**3),
            k1=(36008*f0*mean_radius**3),
            k2=(.5*f1*mean_radius),
            viscosity=lubricant.interpolate_viscosity,
            factor=factor,
    ):
        v = viscosity(temperature)*aabs(rotation_frequency)
        if v < 2e-4:
            m0 = k0
        else:
            m0 = k1*v**.666
        return ((m0 + k2*load)*rotation_frequency)*factor

    return rlr_bearing_loss_func


def contact_heat_loss(
        bearing_type='angular contact ball',
        mean_radius=(.0425/2.),
        roller_radius=(.0045/2.),
        roller_length=.01,
        roller_count=40,
        contact_angle=.436,
        load=2700,
        rotation_frequency=(1000./60*tau),
        lubricant=oil_vg68,
        sealed=True,
        factor=1.,
):
    """Heat loss of roller bearings by a contact model [Jun10]_

    Returns a `HeatFunc` function for use as argument in `HeatSource`
    elements. It takes the temperature dependent lubricant viscosity into
    account, which may change over simulation time. Additionally, the
    arguments `rotation_frequency` and `factor` may be time
    dependent.

    Args:
        bearing_type: Bearing type, may be one of the following:
            'angular contact ball' and 'spherical roller'
        mean_radius: Mean bearing radius
        load: Load as axial outer force on the bearing
        rotation_frequency: Rotation frequency
        roller_radius: Roller radius
        roller_length: Roller length
        roller_count: Roller number
        contact_angle: Contact angle
        lubricant: Lube base fluid
        sealed: If the ball screw is sealed
        factor: Factor by which the result gets multiplied

    Returns:
        Heat loss function
    """

    # Returns a simple function of the form:
    # heat_loss = k0*rotation_frequency*(rotation_frequency*exp(k1/(temperature + 95)))**k2.
    # The function parameters are calculated by a friction model of the
    # rolling contact: equation 9.49 from [Jun10]_.

    red_mod = 2.31e11  # Reduced elastic modulus
    lube_visc = lubricant.interpolate_viscosity(40)
    # Coefficients of Vogel-Cameron viscosity model [Jun10]_ equation 4.23
    k1 = log(lubricant.interpolate_viscosity(20)/lube_visc)/(1/(20 + 95) - 1/135)  # B
    a = lube_visc/exp(k1/135)  # A
    visc_press_coeff = .000000129*(lube_visc**.204)    # α'
    matl_coeff = visc_press_coeff*red_mod  # G
    # The calculated friction torque of the rolling contact gets multiplied
    # by the seal friction factor to take seal friction in to account.
    seal_factor = 2. if sealed else 1.
    if bearing_type == 'angular contact ball':
        cont_force = load/(roller_count*sin(contact_angle))  # F_k
        cont_load_coeff = cont_force/(red_mod*roller_radius**2)  # W
        pitch_circle_ratio = mean_radius/roller_radius  # t_m
        k2 = .5386
        k0 = (roller_count*4.31*matl_coeff**-.2*cont_load_coeff**-.569
              *(lubricant.interpolate_density(40)*a*pitch_circle_ratio
                /(2*red_mod))**k2
              *cont_force*mean_radius
              *seal_factor)
    elif bearing_type == 'spherical roller':
        cont_force = load/roller_count  # F_k
        cont_load_coeff = cont_force/(red_mod*roller_radius*roller_length)  # W
        pitch_circle_ratio = mean_radius/roller_radius  # t_m
        k2 = .598
        k0 = (roller_count*85.7*matl_coeff**-.352*cont_load_coeff**-.575
              *(lubricant.interpolate_density(40)*a*pitch_circle_ratio
                /(2*red_mod))**k2
              *cont_force*mean_radius
              *seal_factor)
    else:
        raise ValueError(
            f"The given {bearing_type} is not a supported bearing type."
        )

    def rlr_bearing_cont_loss_func(
            temperature,
            rotation_frequency=rotation_frequency,
            k0=k0,
            k1=k1,
            k2=k2,
            factor=factor,
    ):
        return (k0*rotation_frequency*(aabs(rotation_frequency)*exp(k1/(temperature + 95)))**k2)*factor
    return rlr_bearing_cont_loss_func


def inner_race_heat_loss_share(
        mean_radius=.035,
        roller_radius=.0095,
        contact_angle=.628
):
    """Inner race share of bearing heat loss [Jun10]_

    The bearing heat loss is created on the inner and the outer race.
    This function calculates the normalised share of the inner race.
    Valid for: mean_radius/rol_elem_rad > 3

    Args:
        mean_radius: Mean bearing radius
        roller_radius: Roller radius
        contact_angle: Contact angle

    Returns:
        Normalised heat loss share
    """
    return .5 + 1.08 * roller_radius / mean_radius * (1. - sin(contact_angle)) ** .37


def seal_heat_loss(
        seal_radius=.05,
        outer_radius=.06,
        bearing_type='grooved ball',
        rotation_frequency=tau*1000./60,
        factor=1.,
):
    """Total seal heat loss of roller bearing [SKF06]_

    Returns a `HeatFunc` function, which can be used as argument in
    `HeatSource` elements.
    The arguments `rotation_frequency` and `factor` may be time dependent.

    Args:
        bearing_type: Bearing type, may be one of the following:
            'grooved ball',
            'angular contact ball',
            'self-aligning ball',
            'spherical roller',
            'cylindrical roller',
        seal_radius: Radius of seal contact
        outer_radius: Outer bearing radius
        rotation_frequency: Rotation frequency
        factor: Factor by which the result gets multiplied

    Returns:
        Heat loss function
    """
    if bearing_type == 'grooved ball':
        b = 2.25
        if outer_radius <= .031:
            ks1, ks2 = .023, 2
        elif .031 < outer_radius <= .04:
            ks1, ks2 = .018, 20
        elif .04 < outer_radius <= .05:
            ks1, ks2 = .018, 15
        else:
            ks1, ks2 = .018, 0
    elif (bearing_type == 'angular contact ball'
          or bearing_type == 'self-aligning ball'):
        b = 2
        ks1, ks2 = .014, 10
    elif bearing_type == 'cylindrical roller':
        b = 2
        ks1, ks2 = .032, 50
    elif bearing_type == 'spherical roller':
        b = 2
        ks1, ks2 = .057, 50
    else:
        raise ValueError(
            f"The given {bearing_type} is not a supported bearing type."
        )

    def seal_heat_loss_func(
            temperature=None,
            rotation_frequency=rotation_frequency,
            torque=(ks1*(seal_radius*2000)**b + ks2)/1000,
            factor=factor,):
        return aabs(rotation_frequency)*torque*factor

    return seal_heat_loss_func


def conductance(
        inner_radius=.035,
        roller_radius=.0095,
        roller_count=14,
        rotation_frequency=tau*1000./60,
        factor=1.,
):
    """Radial heat conductance of rolling bearing [Sch93]_

    Returns a `CondFunc` function, which can be used as argument in
    `ConductanceLink` elements.
    The argument `rotation_frequency` may be time-dependent.

    Args:
        inner_radius: Inner bearing radius
        roller_radius: Roller radius
        roller_count: Roller number
        rotation_frequency: Bearing rotation frequency
        factor: Factor by which the result gets multiplied

    Returns:
        Conductance function
    """

    def rolling_bearing_cond_func(
            temp0=None,
            temp1=None,
            material=None,
            rotation_frequency=rotation_frequency,
            k0=roller_count * 590. * (2.*roller_radius)**2. * factor,
            k1=(2*inner_radius + 2*roller_radius) / 2000.,
            k2=-log(2.*roller_radius) + 7,
    ):
        # prevent too small conductances on small speeds
        rotation_frequency = aabs(rotation_frequency)
        rotation_frequency = 1. if rotation_frequency < 1. else rotation_frequency
        return k0*sqrt(log(rotation_frequency*k1) + k2)

    return rolling_bearing_cond_func


def roller_count(inner_radius, bearing_type='angular contact ball'):
    """Estimated number of bearing rollers

    'angular contact ball': valid from 0.01 to 0.12, created with 72 series data from Coredemar;
    'grooved ball': valid from 0.004 to 0.13, created with 60 series data from HCH
    """
    if bearing_type == 'angular contact ball':
        return 5. + 14. * (1. - exp(-.046 * inner_radius))
    elif bearing_type == 'grooved ball':
        return 6.4 + 8.4 * (1. - exp(-.046 * inner_radius))
    else:
        raise ValueError(f"The given {bearing_type} is not a supported bearing type.")


def roller_radius(inner_radius, bearing_type='angular contact ball'):
    """Estimated radius of bearing rollers

    'angular contact ball': valid from 0.01 to 0.12, created with 72 series data from Coredemar;
    'grooved ball': valid from 0.004 to 0.13, created with 60 series data from HCH
    """
    if bearing_type == 'angular contact ball':
        return .001849 + inner_radius * .1819
    elif bearing_type == 'grooved ball':
        return (-3.755 + inner_radius * 2000.)**.4485 / 1000.
    else:
        raise ValueError(f"The given {bearing_type} is not a supported bearing type.")


def contact_conductance(
        contact_temperature=40.,
        bearing_type='angular contact ball',
        mean_radius=.0425,
        roller_radius=.0045,
        roller_length=.01,
        roller_count=40,
        contact_angle=.436,
        load=2700,
        rotation_frequency=(.75 * 1000. / 60 * tau),
        lubricant=oil_vg68,
        factor=1.
):
    """Conductance of roller bearings by a contact model [Jun10]_
    page 175

    Returns a `CondFunc` function, which can be used as argument in
    `ConductanceLink` elements.
    The argument `rotation_frequency` may be time-dependent.

    Args:
        contact_temperature: Temperature in the rolling contact
        bearing_type: Bearing type, may be one of the following:
            'angular contact ball' and 'spherical roller'
        mean_radius: Mean bearing radius
        roller_radius: Roller radius
        roller_length: Roller length, not needed in case
            of 'spherical roller'
        roller_count: Number of Rollers
        contact_angle: Contact angle
        load: Load as axial outer force on the bearing
        rotation_frequency: Rotation frequency, may be time-dependent input
        lubricant: Lube base fluid
        factor: Factor by which the result gets multiplied

    Returns:
        Conductance function
    """
    max_rot_freq = 1000.  # 60000 1/min
    rot_freq_pts = hstack([[1e-32], geomspace(.5, max_rot_freq, 12)])
    red_mod = 2.31e11  # E' Reduced elastic modulus
    lube_visc = lubricant.interpolate_viscosity(contact_temperature)
    lube_dyn_visc = lube_visc * lubricant.interpolate_density(contact_temperature)  # η0
    lube_condy = lubricant.interpolate_conductivity(contact_temperature)
    steel_condy = 32.8  # solids.bearing_steel.interpolate_conductivity(30.)
    steel_diff = steel_condy / (7850. * 480.)
    speed_coeff = lube_dyn_visc * rot_freq_pts * mean_radius / (2. * red_mod * roller_radius)  # U
    if bearing_type == 'angular contact ball':
        cont_force = load / (roller_count * sin(contact_angle))  # F_k
        cont_load_coeff = cont_force / (red_mod * roller_radius ** 2.)  # W
        contact_conductance = (
                1.8 * steel_condy * roller_radius * cont_load_coeff ** .3333
                * (1. + cont_load_coeff ** .1667 * (rot_freq_pts * roller_radius * mean_radius / steel_diff) ** .5)
        )
        film_cond = .22 * lube_condy * roller_radius * cont_load_coeff ** .83 * speed_coeff ** -.67
        filling_oil_cond = .05 * steel_condy * roller_radius
    elif bearing_type == 'spherical roller':
        cont_force = load / roller_count  # F_k
        cont_load_coeff = cont_force / (red_mod * roller_radius * roller_length)  # W
        contact_conductance = (
                .32 * steel_condy * roller_length * cont_load_coeff ** .08615
                * (1. + 1.13 * cont_load_coeff ** .25 * (rot_freq_pts * roller_radius * mean_radius / steel_diff) ** .5)
        )
        film_cond = .041 * lube_condy * roller_length * cont_load_coeff ** .72 * speed_coeff ** -.7
        filling_oil_cond = .12 * steel_condy * roller_length
    else:
        raise ValueError(
            f"The given {bearing_type} is not a supported bearing type."
        )
    rot_freq_pts[0] = 0.
    rlr_cond = (contact_conductance * film_cond / (2 * contact_conductance + film_cond) + filling_oil_cond)
    conductance = roller_count * rlr_cond * factor

    # No math. approximation function found because resulting curves differ strongly
    interp_func = interpolate.interp1d(rot_freq_pts, conductance)

    def rolling_bearing_cont_cond_func(
            temp0=None,
            temp1=None,
            material=None,
            rotation_frequency=rotation_frequency,
    ):
        return interp_func(aabs(rotation_frequency))

    return rolling_bearing_cont_cond_func
