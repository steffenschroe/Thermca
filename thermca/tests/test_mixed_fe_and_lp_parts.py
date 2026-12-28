"""Test transient solutions of linked LP- and FE-systems"""

import math

from numpy import allclose, genfromtxt

from thermca._lpm._asm import Assembly
from thermca._lpm._cube import Cube
from thermca._lpm._cyl import Cylinder, EQUAL_RAD
from thermca._lpm._asm import Surface, ForcedContacts
from thermca._lpm._lp_system import LPSystem
from thermca._materials import Solid
from thermca._model import Model
from thermca._network import Network
from thermca._source import HeatSource, FluxSource
from thermca._lpm._lp_part import LPPart
from thermca._pointnodes import BoundaryNode
from thermca._links import FilmLink
from thermca._mesh import Mesh
from thermca._fem._fe_part import FEPart


def test_linked_lp_and_fe_part():
    """Test linked LP- and FE-part with transient 3d heat flow

    Test steel plate modelled as two connected cuboids of different
    type. One modelled as finite element based part and one as lumped
    parameter based block.

    The plate has the dimensions of 0.5 x 1.0 x 0.05 in m. The initial
    temperature is 20.0 °C. The heat flow is caused by 1 kW heat input
    at the bottom. The other surfaces are coupled with a HTC of
    10 W/(m²K) to environment at 20 °C.
    """

    steel = Solid(
        density=8000.,
        specific_heat=500.,
        conductivity=50.)

    # half_flat_cuboid: .5x.5x.05; body: 'cuboid', surfs: 'bottom', 'middel', 'top'
    half_cuboid = Mesh.read('half_flat_cuboid.med')

    with Assembly() as asm:
        block = Cube(
            width=.5,
            height=.5,
            depth=.05,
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
            ]
        )
        Surface(name='bottom', faces=[block.face.bottom])

    with Model() as model:
        lower_cuboid = FEPart(
            half_cuboid, steel,
            initial_temperature=20.,
            reduced_degrees_of_freedom=10,
            name='lower_cuboid')
        upper_cuboid = LPPart(
            position=(0., .5, 0.),
            assembly=asm,
            material=steel,
            initial_temperature=20.,
            name='upper_cuboid'
        )
        env = BoundaryNode(
            temperature=20.,
            position=(-.3, .5, .025),
            name='environment')
        HeatSource(lower_cuboid.surface.bottom, 1000.)
        FilmLink.multiple(
            [lower_cuboid.surface.middel, upper_cuboid.surface.upper_faces],
            env,
            10.)
        FilmLink(lower_cuboid.surface.top, upper_cuboid.surface.bottom, 1000.)

    net = Network(model)

    # Ansys 12800 quadratic and regular hexahedron elements
    # dt_0 = 1e-2, dt_min = 1e-3, dt_max = 20
    ansys_res = genfromtxt('cuboid flat ansys.csv', delimiter=';', names=True, case_sensitive=True)
    # Use 10 points in time from Ansys reference time data
    skip = math.ceil(len(ansys_res['Time']) / 10)
    ansys_res = ansys_res[::skip]
    ref_time = ansys_res['Time']
    ref_bottom = ansys_res['Bottom']

    res = net.simulate(
        [0., ref_time[-1]],
    )
    sim_bottom = res[lower_cuboid.surface.bottom].temperature(ref_time)
    assert allclose(ref_bottom, sim_bottom, rtol=0, atol=2.)


def test_parts_with_unequal_heat_sources_on_connected_surfaces():
    """Transient radial heat flow over connected LP- and FE-parts

    The test aims at the thermal connection of unequal surface areas
    by film coefficients and additionally with unequal heat sources on
    the connected surfaces of different element types.

    The parts are short concentrically arranged steel tubes. The inner
    tube has an inner radius of 0.01 and an outer radius of 0.05. The
    outer tube has an inner radius of 0.06 and an outer radius of 1.0.
    The end surfaces of the tubes are adiabatic. The connection between
    the outer and inner tube is modelled with a film coefficient of
    500. The heat flow is driven by unequal heat sources on the gap
    surfaces (150. on inner tube outer surface, 250. on outer tube
    inner surface). The outer surface of the outer ring is connected
    to temperature bound node with a film coefficient of 50. The
    initial temperature is 20.
    """
    inner_source_ref_res = genfromtxt('rings_with_gap_sources.csv',  delimiter=',', names=True)
    ref_times = inner_source_ref_res['time']
    ref_outer_tube_outer = inner_source_ref_res['outer_tube_outer']
    outer_mesh = Mesh.read('outer_tube.med')
    init_temp = 20.
    gap_film = 500.
    outer_film = 50.

    steel = Solid(
        conductivity=25.,
        density=8000.,
        specific_heat=500.)

    with Assembly() as asm:
        inner_cyl = Cylinder(
            inner_radius=.01,
            radial_divisions=7,
            outer_radius=.05,
            length=.05,
            name='inner_cyl'
        )
        Surface(
            name='inner',
            faces=[inner_cyl.face.inner],
        )
        Surface(
            name='outer',
            faces=[inner_cyl.face.outer],
        )

    with Model() as fem_model:
        inner_tube = LPPart(
            assembly=asm,
            material=steel,
            initial_temperature=init_temp,
            name='inner_tube',
        )
        outer_tube = FEPart(
            mesh=outer_mesh,
            material=steel,
            initial_temperature=init_temp,
            name='outer_tube',
        )
        env = BoundaryNode(
            temperature=init_temp,
            position=(0., .13, .025),
            name='environment')
        FilmLink(inner_tube.surface.outer, outer_tube.surface.inner, gap_film)
        FilmLink(outer_tube.surface.outer, env, outer_film)
        FilmLink(inner_tube.surface.inner, env, outer_film)
        HeatSource(inner_tube.surface.outer, 150.)
        HeatSource(outer_tube.surface.inner, 250.)
    # fem_model.plot().show()
    net = Network(fem_model)
    # net.plot().show()
    res = net.simulate((0., 3. * 60 * 60))
    outer_tube_outer_temps = res[outer_tube.surface.outer].temperature(time=ref_times)
    # print(f"{ref_outer_tube_outer=}, \n{outer_tube_outer_temps=}")
    # print("dtemp_max: ", max(abs(ref_outer_tube_outer-outer_tube_outer_temps)))
    num_temps = len(ref_outer_tube_outer)
    assert allclose(ref_outer_tube_outer, outer_tube_outer_temps, rtol=0., atol=5.)
    assert allclose(
        (ref_outer_tube_outer - init_temp)[num_temps // 5:],
        (outer_tube_outer_temps - init_temp)[num_temps // 5:],
        rtol=.05, atol=0.
    )

