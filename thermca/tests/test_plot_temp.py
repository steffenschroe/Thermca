"""Spatial temperatures on actual off-screen PyVista meshes."""

import numpy as np
from numpy.testing import assert_allclose
import pytest
import pyvista as pv

from thermca import (
    Assembly, BoundaryNode, COLOR_BAR, ConductanceLink, Cube, Cylinder, FEPart, FilmLink, LPPart,
    FluxSource, HeatSource, MaterialNode, Model, Network, Node, SIMULATION_SPAN, Solid,
    StationaryNode, Surface,
)
from thermca.tests.test_fe_lumped_properties import two_bodies


@pytest.fixture
def plotter():
    scene = pv.Plotter(off_screen=True)
    yield scene
    scene.close()


@pytest.fixture
def solid():
    return Solid(conductivity=1., density=1., specific_heat=1.)


@pytest.mark.parametrize('mor_dof', [None, 2])
@pytest.mark.parametrize('surface', [True, False])
def test_fe_field(plotter, solid, mor_dof, surface):
    with Model() as model:
        part = FEPart(two_bodies(), solid, position=(2., 1., 0.), reduced_degrees_of_freedom=mor_dof)
        FilmLink(part.surface.bottom, BoundaryNode(10.), 1.)
        FilmLink(part.surface.top, BoundaryNode(50.), 1.)
    result = Network(model).simulate((0., .2), progress_bar=False)
    time = result.time()[-2:].mean()
    target = part.surface.top if surface else part
    assert result[target].plot_temperature(time=time, plotter=plotter) is plotter
    mesh = plotter.mesh
    # The tetrahedra share one internal triangle. Four plus four minus two.
    assert mesh.n_cells == (1 if surface else 6)
    expected = result[part].temperature(time=[time], location=mesh.points - part.position)[0]
    assert_allclose(mesh.point_data['Temperature'], expected)
    assert_allclose(plotter.mapper.scalar_range, [expected.min(), expected.max()])


def test_lp_faces_and_time_limits(plotter, solid):
    with Assembly() as asm:
        block = Cube(width_divisions=3, height_divisions=2, depth_divisions=2)
        Surface('left', [block.face.left])
        Surface('visible', [block.face.top, block.face.front])
    with Model() as model:
        part = LPPart(asm, material=solid, position=(3., 4., 5.), initial_temperature=0.)
        FilmLink(part.surface.left, BoundaryNode(100.), 5.)
    result = Network(model).simulate((0., .1), progress_bar=False)
    result[part.surface.visible].plot_temperature(time_scale_type=SIMULATION_SPAN, plotter=plotter)
    mesh = plotter.mesh
    assert mesh.n_cells == 12
    centers = mesh.cell_centers().points - part.position
    expected = result[part].temperature(location=centers)
    assert_allclose(mesh.cell_data['Temperature'], expected[-1])
    assert_allclose(plotter.mapper.scalar_range, [expected.min(), expected.max()])
    assert_allclose(mesh.bounds, [3., 4., 4., 5., 5., 6.])


@pytest.mark.parametrize('inner', [0., .25])
def test_cylinder_cap_and_wall(plotter, solid, inner):
    with Assembly() as asm:
        cyl = Cylinder(inner_radius=inner, radial_divisions=2, length_divisions=3)
        Surface('base', [cyl.face.base])
        Surface('wall', [cyl.face.outer])
    with Model() as model:
        part = LPPart(asm, material=solid, initial_temperature=0.)
        FilmLink(part.surface.wall, BoundaryNode(100.), 1.)
    result = Network(model).simulate((0., .1), progress_bar=False)
    result[part.surface.base].plot_temperature(plotter=plotter)
    mesh = plotter.mesh
    assert mesh.area == pytest.approx(np.pi * (1. - inner**2), rel=.004)
    assert (mesh.compute_cell_sizes()['Area'] > 0).all()
    # The wall heats the outer radial ring first.
    rings = mesh.cell_data['Temperature'].reshape(2, -1)
    assert rings[0].max() < rings[1].min()
    result[part].plot_temperature(plotter=plotter, hide=(COLOR_BAR,))
    assert_allclose(plotter.mesh.bounds, [0., 1., -1., 1., -1., 1.])


def test_model_plot_draws_links_and_sources(plotter, solid, monkeypatch):
    from thermca._plot import _primitives

    with Assembly() as assembly:
        block = Cube()
        Surface('right', [block.face.right])
    with Model() as model:
        part = LPPart(assembly, material=solid, position=(3., 0., 0.))
        node = Node(capacity=1., position=(2., 0., 0.))
        FilmLink(part.surface.right, node, film=1.)
        HeatSource(node, heat=1.)
        FluxSource(part.surface.right, flux=1.)

    points = []
    monkeypatch.setattr(_primitives, 'points', lambda positions, *args, **kwargs: points.append(positions))
    model.plot(plotter=plotter)

    expected = [[2., 0., 0.], [4., .5, .5]]
    assert_allclose(points[0], expected[::-1])
    assert_allclose(points[1], expected)


def test_model_temperature_scale_and_links(plotter, solid):
    with Assembly() as asm:
        Cube()
        second = Cube(position=(1., 0., 0.))
        Surface('end', [second.face.right])
    with Model() as model:
        block = LPPart(asm, material=solid, initial_temperature=20.)
        part = FEPart(two_bodies(), solid, position=(3., 0., 0.), initial_temperature=30.)
        FilmLink(block.surface.end, part.surface.bottom, 1.)
        FilmLink(part.surface.top, BoundaryNode(80., position=(4., 1., 1.)), 1.)
        Node(capacity=1., initial_temperature=-5., position=(-1., 0., 0.))
    result = Network(model).simulate((0., .1), progress_bar=False)
    result.plot_temperature(plotter=plotter, hide=(), draw_2d=True)
    actors = [actor for actor in plotter.actors.values() if isinstance(actor, pv.Actor)]
    fields = [actor.mapper.dataset for actor in actors
              if 'Temperature' in actor.mapper.dataset.array_names]
    assert sorted(mesh.n_cells for mesh in fields) == [6, 10]
    assert any(actor.mapper.dataset.n_lines == 2 for actor in actors)
    assert len(plotter.scalar_bars) == 1
    for actor in actors:
        if actor.mapper.scalar_visibility:
            assert_allclose(actor.mapper.scalar_range, [-5., 80.])


def test_single_state_fixed_limits_and_validation(plotter):
    with Model() as model:
        Node(capacity=1., initial_temperature=35.)
    result = Network(model).simulate((0., 0.), progress_bar=False)
    result.plot_temperature(plotter=plotter, color_limits=(0., 100.), hide=(COLOR_BAR,))
    assert_allclose(plotter.mapper.scalar_range, [0., 100.])
    assert len(plotter.scalar_bars) == 0
    with pytest.raises(ValueError, match='time'):
        result.plot_temperature(time=-1., plotter=plotter)
    with pytest.raises(ValueError, match='color_limits'):
        result.plot_temperature(color_limits=(1., 0.), plotter=plotter)


def test_isothermal_nodes_and_reused_plotter(plotter, solid):
    with Model() as model:
        node = MaterialNode(volume=1., material=solid, initial_temperature=20.)
        midpoint = StationaryNode(position=(1., 0., 0.))
        ConductanceLink(node, midpoint, 1.)
        ConductanceLink(midpoint, BoundaryNode(20., position=(2., 0., 0.)), 1.)
    result = Network(model).simulate((0., .1), progress_bar=False)
    result.plot_temperature(plotter=plotter)
    assert_allclose(plotter.mapper.scalar_range, [19.5, 20.5])
    assert_allclose(plotter.mesh.point_data['colors'], 20.)
    count = len(plotter.actors)
    result[midpoint].plot_temperature(plotter=plotter)
    assert len(plotter.actors) > count
    assert len(plotter.scalar_bars) == 1
    assert_allclose(plotter.mesh.point_data['colors'], [20.])
