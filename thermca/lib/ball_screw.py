"""Library for heat loss and conductance functions of ball screw drives

    - Library contend is located in the `ball_screw` module.
    - Units after SI standard and temperature in °C if not otherwise stated
"""

from math import tau, pi

from numpy import hstack, cos, exp, arctan, geomspace, log, sin, abs as aabs
from scipy import interpolate

from thermca._materials import Fluid
from thermca.lib.fluids import oil_vg68

__all__ = ['SINGLE_NUT', 'DOUBLE_NUT', 'contact_loss', 'contact_conductance']

SINGLE_NUT = 'single nut'
DOUBLE_NUT = 'double nut'


def contact_loss(
    ball_screw_type=SINGLE_NUT,
    nominal_radius=.08 / 2.,
    pitch=.02,
    ball_radius=.003 / 2,
    circulation_count=3.,
    preload=2700,
    rotation_frequency=1000. / 60 * tau,
    contact_angle=tau / 8,
    lubricant: Fluid = oil_vg68,
    sealed=True,
    factor=1.,
):
    """Heat loss of ball screw drive by a contact model [Jun10]_

    Returns a `HeatFunc` function for use as argument in `HeatSource`
    elements. It takes the temperature dependent lubricant viscosity into
    account, which may change over simulation time. Additionally, the
    arguments `rotation_frequency`, `addend` and `factor` may be time-dependent.

    Args:
        ball_screw_type: Ball screw type, may be one of the following:
            SINGLE_NUT for a single-nut with balls in 4-point-contact,
            DOUBLE_NUT for a double-nut with balls in 2-point-contact
        nominal_radius: Nominal radius of the ball screw
        pitch: Pitch of the thread
        ball_radius: Ball radius
        circulation_count: Number of ball circulations
        preload: Preload as axial force
        rotation_frequency: Rotation frequency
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
    pitch_angle = arctan(pitch / (tau * nominal_radius))
    ball_count = circulation_count * nominal_radius * pi / (cos(pitch_angle) * ball_radius)
    cont_force = preload / (ball_count * sin(contact_angle) * cos(pitch_angle))
    cont_load_coeff = cont_force / (red_mod * ball_radius**2)  # W
    pitch_circle_ratio = nominal_radius / ball_radius
    lube_visc = lubricant.interpolate_viscosity(40)
    # Coefficients of Vogel-Cameron viscosity model [Jun10]_ equation 4.23
    k1 = log(lubricant.interpolate_viscosity(20) / lube_visc) / (1 / (20 + 95) - 1 / 135)  # B
    a = lube_visc / exp(k1 / 135)  # A
    visc_press_coeff = .000000129 * (lube_visc**.204)  # α'
    matl_coeff = visc_press_coeff * red_mod  # G
    # The calculated friction torque of the rolling contact gets multiplied
    # by the seal friction factor to take seal friction in to account.
    seal_factor = 2. if sealed else 1.
    if ball_screw_type == SINGLE_NUT:
        k2 = .4936
        k0 = (
            ball_count
            * 9.16
            * matl_coeff**-.2
            * cont_load_coeff**-.5
            * (
                lubricant.interpolate_density(40)
                * a
                * pitch_circle_ratio
                / (2 * red_mod * cos(pitch_angle))
            )
            ** k2
            * cont_force
            * nominal_radius
            / cos(pitch_angle)
            * seal_factor
        )
    elif ball_screw_type == DOUBLE_NUT:
        k2 = .512
        k0 = (
            ball_count
            * 9.16
            * matl_coeff**-.2
            * cont_load_coeff**-.516
            * (
                lubricant.interpolate_density(40)
                * a
                * pitch_circle_ratio
                / (2. * red_mod * cos(pitch_angle))
            )
            ** k2
            * cont_force
            * nominal_radius
            / cos(pitch_angle)
            * seal_factor
        )
    else:
        raise ValueError(
            f"The given {ball_screw_type} is not a supported ball screw type."
        )

    def ball_screw_cont_loss_func(
        temperature,  # ball screw temperature
        rotation_frequency=rotation_frequency,
        k0=k0,
        k1=k1,
        k2=k2,
        factor=factor,
    ):
        rotation_frequency = aabs(rotation_frequency)
        return (k0 * rotation_frequency * (rotation_frequency * exp(k1 / (temperature + 95.))) ** k2) * factor

    return ball_screw_cont_loss_func


def contact_conductance(
    contact_temperature=40.,
    ball_screw_type=SINGLE_NUT,
    nominal_radius=(.08 / 2.),
    pitch=.02,
    ball_radius=(.003 / 2.),
    circulation_count=3.,
    preload=2700,
    contact_angle=(tau / 8.),
    rotation_frequency=(100. / 60. * tau),
    lubricant: Fluid = oil_vg68,
    factor=1.,
):
    """Conductance of ball screw drive by a contact model [Jun10]_
    page 175

    Returns a `CondFunc` function, which can be used as argument in
    `ConductanceLink` elements.
    The argument `rotation_frequency` may be time-dependent.

    Args:
        contact_temperature: Temperature in the rolling contact
        ball_screw_type: Ball screw type, may be one of the following:
            SINGLE_NUT for a single-nut with balls in 4-point-contact,
            DOUBLE_NUT for a double-nut with balls in 2-point-contact
        nominal_radius: Nominal radius of the ball screw
        pitch: Pitch of the thread
        ball_radius: Ball radius
        circulation_count: Number of ball circulations
        preload: Preload as axial force
        contact_angle: Contact angle
        rotation_frequency: Rotation frequency, may be time-dependent input
        lubricant: Lube base fluid
        factor: Factor by which the result gets multiplied

    Returns:
        Conductance function
    """
    max_rot_freq = 200.  # 12000 1/min
    rot_freq_pts = hstack([[1e-32], geomspace(.5, max_rot_freq, 12)])
    red_mod = 2.31e11  # E' Reduced elastic modulus
    pitch_angle = arctan(pitch / (tau * nominal_radius))
    ball_count = circulation_count * nominal_radius * pi / (cos(pitch_angle) * ball_radius)
    cont_force = preload / (ball_count * sin(contact_angle) * cos(pitch_angle))
    lube_visc = lubricant.interpolate_viscosity(contact_temperature)
    lube_dyn_visc = lube_visc * lubricant.interpolate_density(contact_temperature)  # η0
    lube_condy = lubricant.interpolate_conductivity(contact_temperature)
    steel_condy = 32.8  # solids.bearing_steel.interpolate_conductivity(30.)
    steel_diff = steel_condy / (7850. * 480.)
    speed_coeff = (
        lube_dyn_visc
        * rot_freq_pts
        * nominal_radius
        / (2. * red_mod * pitch_angle * ball_radius)
    )  # U
    cont_load_coeff = cont_force / (red_mod * ball_radius**2.)  # W
    contact_conductance = (
        1.8
        * steel_condy
        * ball_radius
        * cont_load_coeff**.3333
        * (
            1.
            + cont_load_coeff**.1667
            * (rot_freq_pts * ball_radius * nominal_radius / steel_diff) ** .5
        )
    )
    film_cond = (
        .22 * lube_condy * ball_radius * cont_load_coeff**.83 * speed_coeff**-.67
    )
    filling_oil_cond = .05 * steel_condy * ball_radius
    rot_freq_pts[0] = 0.
    if ball_screw_type == SINGLE_NUT:
        rlr_cond = (
            2. * contact_conductance * film_cond / (2 * contact_conductance + film_cond) + filling_oil_cond
        )
    elif ball_screw_type == DOUBLE_NUT:
        rlr_cond = (
            contact_conductance * film_cond / (2 * contact_conductance + film_cond) + filling_oil_cond
        )
    else:
        raise ValueError(
            f"The given {ball_screw_type} is not a supported ball screw type."
        )
    conductance = ball_count * rlr_cond * factor

    # No math. approximation function found because resulting curves differ strongly
    interp_func = interpolate.interp1d(rot_freq_pts, conductance)

    def ball_screw_cont_cond_func(
        temp0=None,
        temp1=None,
        material=None,
        rotation_frequency=rotation_frequency,
    ):
        return interp_func(aabs(rotation_frequency))

    return ball_screw_cont_cond_func
