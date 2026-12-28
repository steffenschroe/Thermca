"""Test transient solutions of lumped parameter systems"""

import math
from math import tau

import pytest
from numpy.testing import assert_allclose
# fmt: off
from numpy import (
    array, sin, cos, pi, zeros, exp, set_printoptions, max as amax, abs as aabs,
    allclose, genfromtxt, log
)
# fmt: on
from thermca.lib import lp_parts
from thermca._lpm._asm import Assembly
from thermca._lpm._cube import Cube
from thermca._lpm._cyl import Cylinder, EQUAL_RAD, EQUAL_VOL
from thermca._lpm._lp_cyl import LPCyl
from thermca._lpm._asm import Surface
from thermca._materials import Solid
from thermca._model import Model
from thermca._network import Network
from thermca._source import HeatSource
from thermca._lpm._lp_part import LPPart
from thermca._pointnodes import BoundaryNode, StationaryNode
from thermca._links import FilmLink
import thermca.lib.lp_parts


@pytest.mark.parametrize('temp_dependent', [False, True])
def test_single_lp_node_with_constant_film(temp_dependent):
    with Assembly() as asm:
        cube = Cube(width=1., height=1., depth=1.)
        face = cube.face
        Surface(name='outer', faces=[face.left, face.right, face.bottom, face.top,
                                  face.back, face.front])
    with Model() as model:
        part = LPPart(asm, material=Solid(conductivity=2., density=2., specific_heat=12.),
                      initial_temperature=10., temperature_dependent=temp_dependent)
        FilmLink(part.surface.outer, BoundaryNode(temperature=20.), film=4.)

    result = Network(model).simulate((0., 10.), method='LSODA', relative_tolerance=1e-9,
                                absolute_tolerance=1e-11, progress_bar=False)

    # Each face has a 4 W/K film in series with a 4 W/K body margin.
    # Six faces give 12 W/K in parallel and the body has a capacity of 24 J/K.
    expected = 20. - 10. * exp(-result.time() / 2.)
    assert_allclose(result[part].temperature(), expected, rtol=0., atol=1e-7)


def make_lp_cyl(lgth_div, rad_div, mode, lgth=2.0, inner=0.5, outer=1.5):
    return LPCyl(
        name="c",
        lgth=lgth,
        inner_rad=inner,
        outer_rad=outer,
        lgth_div=lgth_div,
        rad_div=rad_div,
        posn=zeros(3),
        dirn=array([1.0, 0.0, 0.0]),
        rad_div_mode=mode,
    )


@pytest.mark.parametrize("mode", [EQUAL_RAD, EQUAL_VOL])
def test_radial_series_cond(mode):
    """One column of rings in series (conductance = 1 / series_cond(1/conductance)) must equal
    tau*L / ln(r_last/r_first), the conductance of a hollow cylinder wall."""
    c = make_lp_cyl(lgth_div=1, rad_div=5, mode=mode)
    _, gy, _ = c.node_geras()
    r = c.rad_node_lctns()
    series_cond = 1.0 / sum(1.0 / gy[i, i + 1] for i in range(4))
    assert series_cond == pytest.approx(tau * c.lgth / log(r[-1] / r[0]))


@pytest.mark.parametrize("mode", [EQUAL_RAD, EQUAL_VOL])
def test_axial_series_cond(mode):
    """One ring of columns in series (series_cond = 1 / sum(1/conductance)) must equal
    base area / distance between the first and last node."""
    c = make_lp_cyl(lgth_div=6, rad_div=1, mode=mode)
    gx, _, _ = c.node_geras()
    x = c.axial_node_lctns()
    area = tau / 2.0 * (c.outer_rad**2 - c.inner_rad**2)
    series_cond = 1.0 / sum(1.0 / gx[i, i + 1] for i in range(5))
    assert series_cond == pytest.approx(area / (x[-1] - x[0]))


def test_1d_heat_flow_in_cyl_and_block_linked_by_film_coef():
    """Test one dimensional heat flow on cyl and block bodies

    The test scenario is a rod with heat flow driven by a temperature
    and a heat boundary condition at each end. The rod has adiabatic
    lateral surfaces.The rod is modeled by a cylinder and a block and
    tested one after each other. The temperature and heat boundary
    conditions are modeled with node elements for higher accuracy. The
    body of the rods are connected to the nodes by film link elements.
    """

    def calculate_pde(rod):
        l = rod.length
        a = rod.conductivity / (rod.density * rod.specific_heat)  # thermal diffusivity
        la = rod.conductivity
        tx0 = rod.initial_temperature  # start temperature rod
        q0 = rod.heat_flux
        t1 = rod.end_face_temp
        result = zeros((len(rod.result_times), len(rod.result_lctns)))
        for itime, time in enumerate(rod.result_times):
            for ip, p in enumerate(rod.result_lctns):

                def inf_sum(time, x):
                    sum = 0.0
                    for n in range(1, 50):
                        kn = (2.0 * n - 1.0) * pi / 2.0
                        fn = (
                            2.0
                            / kn**2.0
                            * (
                                tx0 * kn * sin(kn)
                                - t1 * kn * sin(kn)
                                + q0 / la * (l * cos(kn) - l)
                            )
                        )
                        sum += fn * exp(-a * kn**2 / l**2 * time) * cos(kn * x / l)
                    return sum

                result[itime, ip] = t1 - q0 / la * (p[0] - l) + inf_sum(time, p[0])
        return result

    def simulate(rod):
        with Assembly() as rod_asm:
            if rod.body == 'cyl':
                cyl_rod = Cylinder(
                    length=rod.length,
                    length_divisions=rod.node_count,
                    name='cyl',
                )
                Surface(name='begin', faces=[cyl_rod.face.base])
                Surface(name='end', faces=[cyl_rod.face.end])
            elif rod.body == 'block':
                block_rod = Cube(
                    width=rod.length,
                    width_divisions=rod.node_count,
                    name='block',
                )
                Surface(name='begin', faces=[block_rod.face.left])
                Surface(name='end', faces=[block_rod.face.right])

        test_matl = Solid(
            conductivity=rod.conductivity,
            density=rod.density,
            specific_heat=rod.specific_heat,
        )

        with Model() as model:
            rod_part = LPPart(
                assembly=rod_asm,
                material=test_matl,
                initial_temperature=rod.initial_temperature,
                name='rod',
            )
            # Compensate for absent margin conductance:
            # Heat applied to surfaces of LPParts is fed in nodes located
            # inside the part. The margin conductance will not be
            # considered. For comparison with precise PDE solutions, this
            # is compensated for by a stationary node.
            stat_node = StationaryNode()
            FilmLink(rod_part.surface.begin, stat_node, film=1e32)
            HeatSource(stat_node, heat=rod.heat_flux * rod_part.surface.begin.area())
            # Boundary temperatures on part surfaces are not possible
            # Use a linked temperature bound node instead
            bound_node = BoundaryNode(temperature=rod.end_face_temp)
            FilmLink(rod_part.surface.end, bound_node, film=1e32)
        result = Network(model).simulate(
            time_span=(rod.result_times[0], rod.result_times[-1])
        )
        return result[rod_part].temperature(rod.result_times, rod.result_lctns)

    def analyse_results(rod, pde_temps, sim_temps):
        set_printoptions(formatter={'float': '{: .3f}'.format})
        for ip in range(len(rod.result_lctns)):
            print()
            print("Position          : ", rod.result_lctns[ip])
            print("Times             : ", rod.result_times)
            print("Temp. simulation  : ", sim_temps.T[ip])
            print("Temp. PDE-solution: ", pde_temps.T[ip])
            print("Absolute deviation: ", sim_temps.T[ip] - pde_temps.T[ip])
            rel_deviation = (sim_temps.T[ip] - pde_temps.T[ip]) / amax(pde_temps.T[ip])
            print("Relative deviation: ", rel_deviation)
            max_rel_deviation = amax(aabs(rel_deviation))
            print("Max. rel. devitat.: ", max_rel_deviation)
            assert max_rel_deviation < 0.041, (
                "The simulated temperature has a too " "large relative deviation."
            )

    class Rod:
        body = None
        node_count = 5
        length = 1.0
        conductivity = 1.0
        density = 1.0
        specific_heat = 1.0
        initial_temperature = 0.0
        heat_flux = 1.0
        end_face_temp = 0.0
        result_lctns = array(
            [(0.3, 0.0, 0.0), (0.7, 0.0, 0.0)]
        )  # On node locations because of missing interpolation
        result_times = array([0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10])

    for body in ['cyl', 'block']:
        Rod.body = body
        print(f"\n\n** Body: {body}")
        print("\n* Initial values\n")
        analyse_results(Rod, calculate_pde(Rod), simulate(Rod))
        print("\n* Doubled conductivity\n")
        Rod.conductivity = 2.0
        analyse_results(Rod, calculate_pde(Rod), simulate(Rod))
        print("\n* Doubled capacity\n")
        Rod.conductivity = 1.0
        Rod.density = 2.0
        analyse_results(Rod, calculate_pde(Rod), simulate(Rod))
        print("\n* Doubled length\n")
        Rod.density = 1.0
        Rod.length = 2.0
        Rod.result_lctns = array([(0.6, 0.0, 0.0), (1.4, 0.0, 0.0)])
        analyse_results(Rod, calculate_pde(Rod), simulate(Rod))


def test_2d_heat_flow_on_blocks_connected_by_film_coefs_stationary():
    """Test 2d conductance through assembled blocks in steady state

    Two merged blocks on top of each other with equal height form a
    square in the x-y-plane. Temperature boundary conditions are
    applied on the left and the right of the square. The left is full
    bound while the right is only bound on the lower block. The
    stationary temperature field is used to calculate the thermal
    conductance of this constricted heat flow. It is compared to a
    reference conductance based on a high resolution model.
    """
    spatial_div = 8
    test_matl = Solid(conductivity=1.0, density=1.0, specific_heat=1.0)
    with Assembly() as asm:
        lower = Cube(
            width=1.0,
            height=0.5,
            width_divisions=spatial_div,
            height_divisions=spatial_div // 2,
        )
        upper = Cube(
            position=(0, 0.5, 0.0),
            width=1.0,
            height=0.5,
            width_divisions=spatial_div,
            height_divisions=(spatial_div // 2),
        )
        Surface(name='left', faces=[lower.face.left, upper.face.left])
        Surface(name='right', faces=[lower.face.right])

    with Model() as model:
        block = LPPart(
            assembly=asm,
            material=test_matl,
            initial_temperature=0.0,
            name='block',
        )
        stat_node = StationaryNode()
        FilmLink(block.surface.left, stat_node, film=1e32)
        HeatSource(stat_node, heat=1.0)
        # Boundary temperatures on part surfaces are not possible
        # Use a linked temperature bound node instead
        bound_node = BoundaryNode(temperature=0.0)
        FilmLink(block.surface.right, bound_node, film=1e32)
    net = Network(model)
    sim_duration = 5.0
    result = net.simulate([0, sim_duration])
    # conductance for simulation and pde
    # conductance = heat/delta_temp
    sim_cond = 1.0 / abs(result[block.surface.left].temperature(sim_duration))
    ref_cond = 0.81927  # measured at spatial resolution of 640x640
    # print('calculated conductance:   ', sim_cond)
    # print('reference conductance:   ', ref_cond)
    assert allclose(sim_cond, [ref_cond], rtol=0.02), (
        'The simulated conductance is not close enough to the ' 'expected result!'
    )


@pytest.mark.parametrize('heat_in_body', [True, False])
def test_3d_heat_flow_on_block_with_heat_and_film_bcs(heat_in_body):
    """Test 3D heat flow on block body with heat and film BCs

    Test on steel plate with transient three-dimensional heat flow.
    The plate has the dimensions of .5 x 1. x .05 in m. The initial
    temperature is 20. °C. The heat flow is caused by 1 kW heat input
    at the bottom. The other surfaces are coupled with a HTC of
    10 W/(m²K) to environment at 20 °C.
    """
    steel = Solid(density=8000.0, specific_heat=500.0, conductivity=50.0)

    with Assembly() as asm:
        block = Cube(
            width=0.5,
            height=1.0,
            depth=0.05,
            width_divisions=20,
            height_divisions=80,
            depth_divisions=2,
        )
        Surface(
            name='upper_faces',
            faces=[
                block.face.left,
                block.face.right,
                block.face.front,
                block.face.back,
                block.face.top,
            ],
        )
        Surface(name='bottom', faces=[block.face.bottom])

    init_temp = 20.0
    with Model() as model:
        cuboid = LPPart(assembly=asm, material=steel, initial_temperature=init_temp, name='cuboid')
        env = BoundaryNode(temperature=20.0, position=(-0.3, 0.5, 0.025), name='environment')
        FilmLink(cuboid.surface.upper_faces, env, 10.0)

        if heat_in_body:
            HeatSource(cuboid.surface.bottom, 1000.0)
        else:
            stat_node = StationaryNode()
            FilmLink(cuboid.surface.bottom, stat_node, film=1e32)
            HeatSource(stat_node, heat=1000.0)

    net = Network(model)

    # Ansys 12800 quadratic and regular hexahedron elements
    # dt_0 = 1e-2, dt_min = 1e-3, dt_max = 20
    ansys_res = genfromtxt(
        'cuboid flat ansys.csv', delimiter=';', names=True, case_sensitive=True
    )
    # Use 10 points in time from Ansys reference time data
    skip = math.ceil(len(ansys_res['Time']) / 10)
    ansys_res = ansys_res[::skip]
    # Skip first times because of big relative deviations
    ansys_res = ansys_res[2:]
    ref_time = ansys_res['Time']
    ref_bottom = ansys_res['Bottom']
    ref_top_vert = ansys_res['Top_vertex']
    ref_btm_vert = ansys_res['Bottom_vertex']

    res = net.simulate([0.0, ref_time[-1]], method='LSODA')
    # Test results on mean surface temperatures and node temperatures
    sim_bottom = res[cuboid.surface.bottom].temperature(ref_time)
    sim_btm_vert, sim_top_vert = (
        res[cuboid].temperature(ref_time, location=[(0.0, 0.0, 0.05), (0.5, 1.0, 0.05)]).T
    )
    # print(rtol(ref_bottom-initial_temperature, sim_bottom-initial_temperature))
    # print(rtol(ref_top_vert-initial_temperature, sim_top_vert-initial_temperature))
    # print(rtol(ref_btm_vert-initial_temperature, sim_btm_vert-initial_temperature))
    if heat_in_body:
        assert allclose(ref_bottom - init_temp, sim_bottom - init_temp, rtol=0.03)
        assert allclose(ref_top_vert - init_temp, sim_top_vert - init_temp, rtol=0.009)
        assert allclose(ref_btm_vert - init_temp, sim_btm_vert - init_temp, rtol=0.02)
    else:
        assert allclose(ref_bottom - init_temp, sim_bottom - init_temp, rtol=0.03)
        assert allclose(ref_top_vert - init_temp, sim_top_vert - init_temp, rtol=0.009)
        assert allclose(ref_btm_vert - init_temp, sim_btm_vert - init_temp, rtol=0.01)


def test_part_multi_film_on_surf():
    """Test 3D heat flow with 2 film BCs on one surface

    The test scenario is a steel plate with transient 3D heat flow.
    The plate has the dimensions of .5 x 1. x .05 in m. The initial
    temperature is 20. °C. The heat flow is caused by 1 kW heat input
    at the bottom. The other surfaces are coupled with a HTC of
    10 W/(m²K) to environment at 20 °C. The HTC is split to two
    environments.
    """
    init_temp = 20.0

    steel = Solid(density=8000.0, specific_heat=500.0, conductivity=50.0)

    with Assembly() as asm:
        block = Cube(
            width=0.5,
            height=1.0,
            depth=0.05,
            width_divisions=20,
            height_divisions=80,
            depth_divisions=2,
        )
        Surface(
            name='upper_faces',
            faces=[
                block.face.left,
                block.face.right,
                block.face.front,
                block.face.back,
                block.face.top,
            ],
        )
        Surface(name='bottom', faces=[block.face.bottom])

    with Model() as model:
        cuboid = LPPart(assembly=asm, material=steel, initial_temperature=init_temp, name='cuboid')
        HeatSource(cuboid.surface.bottom, 1000.0)
        env0 = BoundaryNode(temperature=20.0, position=(-0.3, 0.25, 0.025), name='environment0')
        FilmLink(cuboid.surface.upper_faces, env0, 2.0)
        env1 = BoundaryNode(temperature=20.0, position=(-0.3, 0.75, 0.025), name='environment1')
        FilmLink(cuboid.surface.upper_faces, env1, 8.0)

    net = Network(model)
    # Ansys 12800 quadratic and regular hexahedron elements
    # dt_0 = 1e-2, dt_min = 1e-3, dt_max = 20
    ansys_res = genfromtxt(
        'cuboid flat ansys.csv', delimiter=';', names=True, case_sensitive=True
    )
    # Use 10 points in time from Ansys reference time data
    skip = math.ceil(len(ansys_res['Time']) / 10)
    ansys_res = ansys_res[::skip]
    # Skip first times because of big relative deviations
    ansys_res = ansys_res[2:]
    ref_time = ansys_res['Time']
    ref_bottom = ansys_res['Bottom']
    ref_top_vert = ansys_res['Top_vertex']
    ref_btm_vert = ansys_res['Bottom_vertex']

    res = net.simulate([0.0, ref_time[-1]], method='LSODA')
    # Test results on mean surface temperatures and node temperatures
    sim_bottom = res[cuboid.surface.bottom].temperature(ref_time)
    sim_btm_vert, sim_top_vert = (
        res[cuboid].temperature(ref_time, location=[(0.0, 0.0, 0.05), (0.5, 1.0, 0.05)]).T
    )
    # print(rtol(ref_bottom-initial_temperature, sim_bottom-initial_temperature))
    # print(rtol(ref_top_vert-initial_temperature, sim_top_vert-initial_temperature))
    # print(rtol(ref_btm_vert-initial_temperature, sim_btm_vert-initial_temperature))
    assert allclose(ref_bottom - init_temp, sim_bottom - init_temp, rtol=0.03)
    assert allclose(ref_top_vert - init_temp, sim_top_vert - init_temp, rtol=0.008)
    assert allclose(ref_btm_vert - init_temp, sim_btm_vert - init_temp, rtol=0.03)


def test_two_linked_lp_parts0():
    """Test 3D heat flow with two linked LP-parts

    The test scenario is a steel plate with transient 3D heat flow.
    The plate has the dimensions of .5 x 1. x .05 in m. The initial
    temperature is 20. °C. The heat flow is caused by 1 kW heat input
    at the bottom. The other surfaces are coupled with a HTC of
    10 W/(m²K) to environment at 20 °C. The HTC is split to two
    environments.
    """

    steel = Solid(density=8000.0, specific_heat=500.0, conductivity=50.0)

    with Assembly() as lower_asm:
        block = Cube(
            width=0.5,
            height=0.5,
            depth=0.05,
            width_divisions=8,
            height_divisions=60,
            depth_divisions=1,
        )
        Surface(
            name='middel',
            faces=[
                block.face.left,
                block.face.right,
                block.face.front,
                block.face.back,
            ],
        )
        Surface(name='top', faces=[block.face.top])
        Surface(name='bottom', faces=[block.face.bottom])

    with Assembly() as upper_asm:
        block = Cube(
            width=0.5,
            height=0.5,
            depth=0.05,
            width_divisions=2,
            height_divisions=40,
            depth_divisions=1,
        )
        Surface(
            name='upper_faces',
            faces=[
                block.face.left,
                block.face.right,
                block.face.front,
                block.face.back,
                block.face.top,
            ],
        )
        Surface(name='bottom', faces=[block.face.bottom])

    with Model() as model:
        lower_cuboid = LPPart(
            assembly=lower_asm, material=steel, initial_temperature=20.0, name='lower_cuboid'
        )
        upper_cuboid = LPPart(
            position=(0.0, 0.5, 0.0),
            assembly=upper_asm,
            material=steel,
            initial_temperature=20.0,
            name='upper_cuboid',
        )
        env = BoundaryNode(temperature=20.0, position=(-0.3, 0.5, 0.025), name='environment')
        HeatSource(lower_cuboid.surface.bottom, 1000.0)
        FilmLink.multiple(
            [lower_cuboid.surface.middel, upper_cuboid.surface.upper_faces], env, 10.0
        )
        FilmLink(lower_cuboid.surface.top, upper_cuboid.surface.bottom, 1000.0)

    net = Network(model)

    # Ansys 12800 quadratic and regular hexahedron elements
    # dt_0 = 1e-2, dt_min = 1e-3, dt_max = 20
    ansys_res = genfromtxt(
        'cuboid flat ansys.csv', delimiter=';', names=True, case_sensitive=True
    )
    # Use 10 points in time from Ansys reference time data
    skip = math.ceil(len(ansys_res['Time']) / 10)
    ansys_res = ansys_res[::skip]
    ref_time = ansys_res['Time']
    ref_bottom = ansys_res['Bottom']

    res = net.simulate(
        [0.0, ref_time[-1]],
    )
    sim_bottom = res[lower_cuboid.surface.bottom].temperature(ref_time)
    assert allclose(ref_bottom, sim_bottom, rtol=0, atol=3.0)


@pytest.mark.parametrize('film_is_function', [True, False])
def test_two_linked_lp_parts1(film_is_function):
    """Test 3D heat flow with two linked LP-parts

    The test scenario are two horizontally connected blocks.
    Het flow from left to right driven by temperature bound nodes on
    the left and right surface of the blocks. Conductance of the
    connected blocks is measured and compared to a reference value.
    """

    material = Solid(density=1.0, specific_heat=1.0, conductivity=1.0)

    def film_func(surf_temp, surround_temp, fluid=None):
        return 1e32

    with Model() as model:
        left_block = lp_parts.block(
            material=material,
            width=1.0,
            width_divisions=2,
        )
        right_block = lp_parts.block(
            material=material,
            position=(1.0, 0.0, 0),
            width=2.0,
            width_divisions=2,
        )
        left_node = BoundaryNode(temperature=1.0, position=(-0.5, 0.5, 0.5), name='left_node')
        # left_node = StationaryNode(position=(-.5, .5, .5), name='left_node')
        HeatSource(left_node, 1.0)
        right_node = BoundaryNode(temperature=0.0, position=(3.5, 0.5, 0.5), name='right_node')
        left_link = FilmLink(left_block.surface.left, left_node, 1e32)
        FilmLink(right_block.surface.right, right_node, 1e32)
        film = film_func if film_is_function else 1e32
        block_link = FilmLink(left_block.surface.right, right_block.surface.left, film)

    net = Network(model)
    sim_duration = 25.0
    result = net.simulate([0, sim_duration])
    # Overall conductance from left to right for simulation and pde
    # conductance = heat/delta_temp
    sim_cond = abs(result[left_link].heat(sim_duration))
    # sim_cond = abs(result[left_node].temperature(sim_duration))
    ref_cond = 0.3333
    # print('calculated conductance:   ', sim_cond)
    # print('reference conductance:   ', ref_cond)
    assert allclose(sim_cond, ref_cond, rtol=0.02)
    sim_cond = abs(result[block_link].heat(sim_duration))
    assert allclose(sim_cond, ref_cond, rtol=0.02)
    sim_film = abs(result[block_link].film(sim_duration))
    assert allclose(sim_film, 1e32, rtol=0.02)


def test_film_func():
    """Test film given by function over time

    Test on steel plate with transient three-dimensional heat flow.
    The plate has the dimensions of .5 x 1. x .05 in m. The initial
    temperature is 20. °C. The heat flow is caused by 1 kW heat input
    at the bottom. The other surfaces are coupled with a HTC of
    10 W/(m²K) to environment at 20 °C.
    """

    def film_10(surf_temp, surround_temp, fluid=None):
        """Gets called in every solution step"""
        return 10.0

    steel = Solid(density=8000.0, specific_heat=500.0, conductivity=50.0)

    with Assembly() as assembly:
        block = Cube(
            width=0.5,
            height=1.0,
            depth=0.05,
            width_divisions=20,
            height_divisions=80,
            depth_divisions=2,
        )
        Surface(
            name='upper_faces',
            faces=[
                block.face.left,
                block.face.right,
                block.face.front,
                block.face.back,
                block.face.top,
            ],
        )
        Surface(name='bottom', faces=[block.face.bottom])

    initial_temperature = 20.0
    with Model() as model:
        cuboid = LPPart(assembly=assembly, material=steel, initial_temperature=initial_temperature, name='cuboid')
        env = BoundaryNode(temperature=20.0, position=(-0.3, 0.5, 0.025), name='environment')
        FilmLink(cuboid.surface.upper_faces, env, film_10)
        HeatSource(cuboid.surface.bottom, 1000.0)

    net = Network(model)

    # Ansys 12800 quadratic and regular hexahedron elements
    # dt_0 = 1e-2, dt_min = 1e-3, dt_max = 20
    ansys_res = genfromtxt(
        'cuboid flat ansys.csv', delimiter=';', names=True, case_sensitive=True
    )
    # Use 10 points in time from Ansys reference time data
    skip = math.ceil(len(ansys_res['Time']) / 10)
    ansys_res = ansys_res[::skip]
    # Skip first times because of big relative deviations
    ansys_res = ansys_res[2:]
    ref_time = ansys_res['Time']
    ref_bottom = ansys_res['Bottom']
    ref_top_vert = ansys_res['Top_vertex']
    ref_btm_vert = ansys_res['Bottom_vertex']

    res = net.simulate([0.0, ref_time[-1]], method='LSODA')
    # Test results on mean surface temperatures and node temperatures
    sim_bottom = res[cuboid.surface.bottom].temperature(ref_time)
    sim_btm_vert, sim_top_vert = (
        res[cuboid].temperature(ref_time, location=[(0.0, 0.0, 0.05), (0.5, 1.0, 0.05)]).T
    )
    # print(rtol(ref_bottom-initial_temperature, sim_bottom-initial_temperature))
    # print(rtol(ref_top_vert-initial_temperature, sim_top_vert-initial_temperature))
    # print(rtol(ref_btm_vert-initial_temperature, sim_btm_vert-initial_temperature))
    assert allclose(ref_bottom - initial_temperature, sim_bottom - initial_temperature, rtol=0.03)
    assert allclose(ref_top_vert - initial_temperature, sim_top_vert - initial_temperature, rtol=0.009)
    assert allclose(ref_btm_vert - initial_temperature, sim_btm_vert - initial_temperature, rtol=0.02)


def test_temp_dependent_condy():
    """Test rod with temperature dependent conductivity

    The test scenario is a rod with transient axial heat flow. The
    heat flow is caused by one temperature bound base and one heat
    loaded base. The lateral surfaces are adiabatic.
    """

    class Rod:
        length = 1.0
        conductivity = array([[0.0, 5.0], [0.1, 0.5]])
        density = 1.0
        specific_heat = 2.0
        initial_temp = 1.0
        heat_flux = 1.0  # On left end x = 0.
        border_temp = 0.0  # On right end x = 1.
        result_lctns = [(0.3, 0.0, 0.0)]

    # Reference temperature at x = .3, calculated with lumped parameter model
    # fmt: off
    ref_times = array([0.01, 1.244, 2.252, 3.177, 4.055, 4.905, 5.734, 6.548, 7.354, 8.152, 8.945, 9.736])
    ref_temps = array([1.0, 1.773, 2.199, 2.47, 2.657, 2.787, 2.88, 2.946, 2.994, 3.028, 3.052, 3.07])
    # fmt: on
    with Assembly() as rod_asm:
        # 1x.05x.05
        cyl_rod = Cylinder(
            length=1.0,
            length_divisions=350,  # 5 * x
            name='cyl',
        )
        Surface(name='begin', faces=[cyl_rod.face.base])
        Surface(name='end', faces=[cyl_rod.face.end])

    test_matl = Solid(
        conductivity=Rod.conductivity,
        density=Rod.density,
        specific_heat=Rod.specific_heat,
    )

    with Model() as model:
        rod_part = LPPart(
            assembly=rod_asm,
            material=test_matl,
            initial_temperature=Rod.initial_temp,
            temperature_dependent=True,
            name='rod',
        )
        # Compensate for absent margin conductance:
        # Heat applied to surfaces of LPParts is fed in nodes located
        # inside the part. The margin conductance will not be
        # considered. For comparison with precise PDE solutions, this
        # is compensated for by a stationary node.
        stat_node = StationaryNode()
        FilmLink(rod_part.surface.begin, stat_node, film=1e32)
        HeatSource(stat_node, heat=Rod.heat_flux * rod_part.surface.begin.area())
        # Boundary temperatures on part surfaces are not possible
        # Use a linked temperature bound node instead
        bound_node = BoundaryNode(temperature=Rod.border_temp)
        FilmLink(rod_part.surface.end, bound_node, film=1e32)

    result = Network(model).simulate(time_span=(ref_times[0], ref_times[-1]), method='LSODA')
    temps = result[rod_part].temperature(ref_times, Rod.result_lctns).ravel()
    # print(f"{ref_temps=}")
    # print(f"{temperatures=}")
    # print(f"{temperatures-ref_temps=}")
    assert allclose(ref_temps, temps, rtol=0, atol=0.005)


def test_temp_dependent_dens():
    """Test rod with temperature dependent density

    The test scenario is a rod with transient axial heat flow. The
    heat flow is caused by one temperature bound base and one heat
    loaded base. The lateral surfaces are adiabatic.
    """

    class Rod:
        length = 1.0
        conductivity = 0.2
        density = array([[0.0, 5.0], [1.0, 0.5]])
        specific_heat = 2.0
        initial_temp = 1.0
        heat_flux = 1.0  # On left end x = 0.
        border_temp = 0.0  # On right end x = 1.
        result_lctns = [(0.3, 0.0, 0.0)]

    # Reference temperature at x = .3, calculated with lumped parameter model
    ref_times = array(
        [0.01, 1.212, 2.304, 3.325, 4.297, 5.236, 6.148, 7.043, 7.925, 8.798, 9.665]
    )
    ref_temps = array(
        [1.0, 1.769, 2.28, 2.631, 2.88, 3.057, 3.184, 3.275, 3.341, 3.388, 3.422]
    )

    with Assembly() as rod_asm:
        # 1x.05x.05
        cyl_rod = Cylinder(
            length=1.0,
            length_divisions=350,  # 5 * x
            name='cyl',
        )
        Surface(name='begin', faces=[cyl_rod.face.base])
        Surface(name='end', faces=[cyl_rod.face.end])

    test_matl = Solid(
        conductivity=Rod.conductivity,
        density=Rod.density,
        specific_heat=Rod.specific_heat,
    )

    with Model() as model:
        rod_part = LPPart(
            assembly=rod_asm,
            material=test_matl,
            initial_temperature=Rod.initial_temp,
            temperature_dependent=True,
            name='rod',
        )
        # Compensate for absent margin conductance:
        # Heat applied to surfaces of LPParts is fed in nodes located
        # inside the part. The margin conductance will not be
        # considered. For comparison with precise PDE solutions, this
        # is compensated for by a stationary node.
        stat_node = StationaryNode()
        FilmLink(rod_part.surface.begin, stat_node, film=1e32)
        HeatSource(stat_node, heat=Rod.heat_flux * rod_part.surface.begin.area())
        # Boundary temperatures on part surfaces are not possible
        # Use a linked temperature bound node instead
        bound_node = BoundaryNode(temperature=Rod.border_temp)
        FilmLink(rod_part.surface.end, bound_node, film=1e32)

    result = Network(model).simulate(time_span=(ref_times[0], ref_times[-1]), method='LSODA')
    temps = result[rod_part].temperature(ref_times, Rod.result_lctns).ravel()
    # print(f"{ref_temps=}")
    # print(f"{temperatures=}")
    # print(f"{temperatures-ref_temps=}")
    assert allclose(ref_temps, temps, rtol=0, atol=0.006)


def rtol(sim, ref):
    return abs(ref - sim) / abs(ref)
