"""Test transient solutions with film and conductance functions"""

import math

import pytest
from numpy import allclose, genfromtxt

from thermca._lpm._asm import Assembly
from thermca._lpm._cube import Cube
from thermca._lpm._asm import Surface
from thermca._materials import Solid, Fluid
from thermca._model import Model
from thermca._network import Network
from thermca._source import HeatSource
from thermca._lpm._lp_part import LPPart
from thermca._pointnodes import BoundaryNode
from thermca._links import FilmLink, ConductanceLink


def test_film_two_identcal_funcs():
    """Test film given by two identical functions

    Test on steel plate with transient three-dimensional heat flow.
    The plate has the dimensions of .5 x 1. x .05 in m. The initial
    temperature is 20. °C. The heat flow is caused by 1 kW heat input
    at the bottom. The other surfaces are coupled with a HTC of
    10 W/(m²K) to environment at 20 °C.
    """

    test_air = Fluid(density=1., specific_heat=1.5, conductivity=1.5, viscosity=2.)

    def film_5(surf_temp, surround_temp, fluid):
        """Gets called in every solution step"""
        films = (
            fluid.interpolate_volumetric_capacity(surf_temp)
            + fluid.interpolate_conductivity(surround_temp)
            + fluid.interpolate_viscosity(surf_temp)
        )  # Shoud create a vector filled with 5.
        return films

    steel = Solid(density=8000., specific_heat=500., conductivity=50.)

    with Assembly() as assembly:
        block = Cube(
            width=.5,
            height=1.,
            depth=.05,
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

    initial_temperature = 20.
    with Model() as model:
        cuboid = LPPart(assembly=assembly, material=steel, initial_temperature=initial_temperature, name='cuboid')
        env = BoundaryNode(
            temperature=20.,
            position=(-.3, .5, .025),
            name='environment'
        )
        FilmLink(cuboid.surface.upper_faces, env, film_5, material=test_air)
        env2 = BoundaryNode(
            temperature=20.,
            position=(-.3, .5, .025),
            name='environment'
        )
        FilmLink(cuboid.surface.upper_faces, env2, film_5, material=test_air)
        HeatSource(cuboid.surface.bottom, 1000.)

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

    res = net.simulate([0., ref_time[-1]], method='LSODA')
    # Test results on mean surface temperatures and node temperatures
    sim_bottom = res[cuboid.surface.bottom].temperature(ref_time)
    sim_btm_vert, sim_top_vert = (
        res[cuboid].temperature(ref_time, location=[(0., 0., .05), (.5, 1., .05)]).T
    )
    # print(rtol(ref_bottom-initial_temperature, sim_bottom-initial_temperature))
    # print(rtol(ref_top_vert-initial_temperature, sim_top_vert-initial_temperature))
    # print(rtol(ref_btm_vert-initial_temperature, sim_btm_vert-initial_temperature))
    assert allclose(ref_bottom - initial_temperature, sim_bottom - initial_temperature, rtol=.03)
    assert allclose(ref_top_vert - initial_temperature, sim_top_vert - initial_temperature, rtol=.008)
    assert allclose(ref_btm_vert - initial_temperature, sim_btm_vert - initial_temperature, rtol=.03)


def test_film_two_different_funcs():
    """Test film given by two different functions

    Test on steel plate with transient three-dimensional heat flow.
    The plate has the dimensions of .5 x 1. x .05 in m. The initial
    temperature is 20. °C. The heat flow is caused by 1 kW heat input
    at the bottom. The other surfaces are coupled with a HTC of
    10 W/(m²K) to environment at 20 °C.
    """

    test_air = Fluid(density=1., specific_heat=1.5, conductivity=1.5, viscosity=2.)

    def film_5_0(surf_temp, surround_temp, fluid):
        """Gets called in every solution step"""
        films = (
            fluid.interpolate_volumetric_capacity(surf_temp)
            + fluid.interpolate_conductivity(surround_temp)
            + fluid.interpolate_viscosity(surf_temp)
        )  # Shoud create a vector filled with 5.
        return films

    def film_5_1(surf_temp, surround_temp, fluid):
        """Gets called in every solution step"""
        films = (
            fluid.interpolate_volumetric_capacity(surf_temp)
            + fluid.interpolate_conductivity(surround_temp)
            + fluid.interpolate_viscosity(surf_temp)
        )  # Shoud create a vector filled with 5.
        return films

    steel = Solid(density=8000., specific_heat=500., conductivity=50.)

    with Assembly() as assembly:
        block = Cube(
            width=.5,
            height=1.,
            depth=.05,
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

    initial_temperature = 20.
    with Model() as model:
        cuboid = LPPart(assembly=assembly, material=steel, initial_temperature=initial_temperature, name='cuboid')
        env = BoundaryNode(
            temperature=20.,
            position=(-.3, .5, .025),
            name='environment'
        )
        FilmLink(cuboid.surface.upper_faces, env, film_5_0, material=test_air)
        env2 = BoundaryNode(
            temperature=20.,
            position=(-.3, .5, .025),
            name='environment'
        )
        FilmLink(cuboid.surface.upper_faces, env2, film_5_1, material=test_air)
        HeatSource(cuboid.surface.bottom, 1000.)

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

    res = net.simulate([0., ref_time[-1]], method='LSODA')
    # Test results on mean surface temperatures and node temperatures
    sim_bottom = res[cuboid.surface.bottom].temperature(ref_time)
    sim_btm_vert, sim_top_vert = (
        res[cuboid].temperature(ref_time, location=[(0., 0., .05), (.5, 1., .05)]).T
    )
    # print(rtol(ref_bottom-initial_temperature, sim_bottom-initial_temperature))
    # print(rtol(ref_top_vert-initial_temperature, sim_top_vert-initial_temperature))
    # print(rtol(ref_btm_vert-initial_temperature, sim_btm_vert-initial_temperature))
    assert allclose(ref_bottom - initial_temperature, sim_bottom - initial_temperature, rtol=.03)
    assert allclose(ref_top_vert - initial_temperature, sim_top_vert - initial_temperature, rtol=.008)
    assert allclose(ref_btm_vert - initial_temperature, sim_btm_vert - initial_temperature, rtol=.03)


def test_cond_two_identcal_funcs():
    """Test conductance given by two identical functions

    Test on steel plate with transient three-dimensional heat flow.
    The plate has the dimensions of .5 x 1. x .05 in m. The initial
    temperature is 20. °C. The heat flow is caused by 1 kW heat input
    at the bottom. The other surfaces are coupled with a HTC of
    10 W/(m²K) to environment at 20 °C.
    """

    test_air = Fluid(density=1., specific_heat=1.5, conductivity=1.5, viscosity=2.)

    def cond_5(surf_temp, surround_temp, fluid):
        """Gets called in every solution step"""
        films = (
            fluid.interpolate_volumetric_capacity(surf_temp)
            + fluid.interpolate_conductivity(surround_temp)
            + fluid.interpolate_viscosity(surf_temp)
        )  # Shoud create a vector filled with 5.
        return films * 1.125  # film * area

    steel = Solid(density=8000., specific_heat=500., conductivity=50.)

    with Assembly() as assembly:
        block = Cube(
            width=.5,
            height=1.,
            depth=.05,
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

    initial_temperature = 20.
    with Model() as model:
        cuboid = LPPart(assembly=assembly, material=steel, initial_temperature=initial_temperature, name='cuboid')
        env = BoundaryNode(
            temperature=20.,
            position=(-.3, .5, .025),
            name='environment'
        )
        ConductanceLink(cuboid.surface.upper_faces, env, cond_5, material=test_air)
        env2 = BoundaryNode(
            temperature=20.,
            position=(-.3, .5, .025),
            name='environment'
        )
        ConductanceLink(cuboid.surface.upper_faces, env2, cond_5, material=test_air)
        HeatSource(cuboid.surface.bottom, 1000.)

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

    res = net.simulate([0., ref_time[-1]], method='LSODA')
    # Test results on mean surface temperatures and node temperatures
    sim_bottom = res[cuboid.surface.bottom].temperature(ref_time)
    sim_btm_vert, sim_top_vert = (
        res[cuboid].temperature(ref_time, location=[(0., 0., .05), (.5, 1., .05)]).T
    )
    # print(rtol(ref_bottom-initial_temperature, sim_bottom-initial_temperature))
    # print(rtol(ref_top_vert-initial_temperature, sim_top_vert-initial_temperature))
    # print(rtol(ref_btm_vert-initial_temperature, sim_btm_vert-initial_temperature))
    assert allclose(ref_bottom - initial_temperature, sim_bottom - initial_temperature, rtol=.03)
    assert allclose(ref_top_vert - initial_temperature, sim_top_vert - initial_temperature, rtol=.008)
    assert allclose(ref_btm_vert - initial_temperature, sim_btm_vert - initial_temperature, rtol=.03)


def test_cond_two_different_funcs():
    """Test conductance given by two different functions

    Test on steel plate with transient three-dimensional heat flow.
    The plate has the dimensions of .5 x 1. x .05 in m. The initial
    temperature is 20. °C. The heat flow is caused by 1 kW heat input
    at the bottom. The other surfaces are coupled with a HTC of
    10 W/(m²K) to environment at 20 °C.
    """

    test_air = Fluid(density=1., specific_heat=1.5, conductivity=1.5, viscosity=2.)

    def cond_0(surf_temp, surround_temp, fluid):
        """Gets called in every solution step"""
        films = (
                fluid.interpolate_volumetric_capacity(surf_temp)
                + fluid.interpolate_conductivity(surround_temp)
                + fluid.interpolate_viscosity(surf_temp)
        )  # Shoud create a vector filled with 5.
        return films * 1.125  # film * area

    def cond_1(surf_temp, surround_temp, fluid):
        """Gets called in every solution step"""
        films = (
                fluid.interpolate_volumetric_capacity(surf_temp)
                + fluid.interpolate_conductivity(surround_temp)
                + fluid.interpolate_viscosity(surf_temp)
        )  # Shoud create a vector filled with 5.
        return films * 1.125  # film * area

    steel = Solid(density=8000., specific_heat=500., conductivity=50.)

    with Assembly() as assembly:
        block = Cube(
            width=.5,
            height=1.,
            depth=.05,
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

    initial_temperature = 20.
    with Model() as model:
        cuboid = LPPart(assembly=assembly, material=steel, initial_temperature=initial_temperature, name='cuboid')
        env = BoundaryNode(
            temperature=20.,
            position=(-.3, .5, .025),
            name='environment'
        )
        ConductanceLink(cuboid.surface.upper_faces, env, cond_0, material=test_air)
        env2 = BoundaryNode(
            temperature=20.,
            position=(-.3, .5, .025),
            name='environment'
        )
        ConductanceLink(cuboid.surface.upper_faces, env2, cond_1, material=test_air)
        HeatSource(cuboid.surface.bottom, 1000.)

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

    res = net.simulate([0., ref_time[-1]], method='LSODA')
    # Test results on mean surface temperatures and node temperatures
    sim_bottom = res[cuboid.surface.bottom].temperature(ref_time)
    sim_btm_vert, sim_top_vert = (
        res[cuboid].temperature(ref_time, location=[(0., 0., .05), (.5, 1., .05)]).T
    )
    # print(rtol(ref_bottom-initial_temperature, sim_bottom-initial_temperature))
    # print(rtol(ref_top_vert-initial_temperature, sim_top_vert-initial_temperature))
    # print(rtol(ref_btm_vert-initial_temperature, sim_btm_vert-initial_temperature))
    assert allclose(ref_bottom - initial_temperature, sim_bottom - initial_temperature, rtol=.03)
    assert allclose(ref_top_vert - initial_temperature, sim_top_vert - initial_temperature, rtol=.008)
    assert allclose(ref_btm_vert - initial_temperature, sim_btm_vert - initial_temperature, rtol=.03)


def rtol(sim, ref):
    return abs(ref - sim) / abs(ref)
