"""Spatial temperatures on actual off-screen PyVista meshes."""

import numpy as np
from numpy.testing import assert_allclose
import pytest
import pyvista as pv

from thermca import (
    Asm, BoundNode, COLOR_BAR, CondLink, Cube, Cyl, FEPart, FilmLink, LPPart,
    MatlNode, Model, Network, Node, SIM_SPAN, Solid, StatNode, Surf,
)
from thermca.tests.test_fe_lumped_properties import two_bodies


@pytest.fixture
def plotter():
    scene = pv.Plotter(off_screen=True)
    yield scene
    scene.close()


@pytest.fixture
def solid():
    return Solid(condy=1., dens=1., spec_heat=1.)


@pytest.mark.parametrize('mor_dof', [None, 2])
@pytest.mark.parametrize('surface', [True, False])
def test_fe_field(plotter, solid, mor_dof, surface):
    with Model() as model:
        part = FEPart(two_bodies(), solid, posn=(2., 1., 0.), mor_dof=mor_dof)
        FilmLink(part.surf.bottom, BoundNode(10.), 1.)
        FilmLink(part.surf.top, BoundNode(50.), 1.)
    result = Network(model).sim((0., .2), progress_bar=False)
    time = result.time()[-2:].mean()
    target = part.surf.top if surface else part
    assert result[target].plot_temp(time=time, plotter=plotter) is plotter
    mesh = plotter.mesh
    # The tetrahedra share one internal triangle. Four plus four minus two.
    assert mesh.n_cells == (1 if surface else 6)
    expected = result[part].temp(time=[time], lctn=mesh.points - part.posn)[0]
    assert_allclose(mesh.point_data['Temperature'], expected)
    assert_allclose(plotter.mapper.scalar_range, [expected.min(), expected.max()])


def test_lp_faces_and_time_limits(plotter, solid):
    with Asm() as asm:
        block = Cube(width_div=3, hgt_div=2, depth_div=2)
        Surf('left', [block.face.left])
        Surf('visible', [block.face.top, block.face.front])
    with Model() as model:
        part = LPPart(asm, matl=solid, posn=(3., 4., 5.), init_temp=0.)
        FilmLink(part.surf.left, BoundNode(100.), 5.)
    result = Network(model).sim((0., .1), progress_bar=False)
    result[part.surf.visible].plot_temp(time_scale_type=SIM_SPAN, plotter=plotter)
    mesh = plotter.mesh
    assert mesh.n_cells == 12
    centers = mesh.cell_centers().points - part.posn
    expected = result[part].temp(lctn=centers)
    assert_allclose(mesh.cell_data['Temperature'], expected[-1])
    assert_allclose(plotter.mapper.scalar_range, [expected.min(), expected.max()])
    assert_allclose(mesh.bounds, [3., 4., 4., 5., 5., 6.])


@pytest.mark.parametrize('inner', [0., .25])
def test_cylinder_cap_and_wall(plotter, solid, inner):
    with Asm() as asm:
        cyl = Cyl(inner_rad=inner, rad_div=2, lgth_div=3)
        Surf('base', [cyl.face.base])
        Surf('wall', [cyl.face.outer])
    with Model() as model:
        part = LPPart(asm, matl=solid, init_temp=0.)
        FilmLink(part.surf.wall, BoundNode(100.), 1.)
    result = Network(model).sim((0., .1), progress_bar=False)
    result[part.surf.base].plot_temp(plotter=plotter)
    mesh = plotter.mesh
    assert mesh.area == pytest.approx(np.pi * (1. - inner**2), rel=.004)
    assert (mesh.compute_cell_sizes()['Area'] > 0).all()
    # The wall heats the outer radial ring first.
    rings = mesh.cell_data['Temperature'].reshape(2, -1)
    assert rings[0].max() < rings[1].min()
    result[part].plot_temp(plotter=plotter, hide=(COLOR_BAR,))
    assert_allclose(plotter.mesh.bounds, [0., 1., -1., 1., -1., 1.])


def test_model_temperature_scale_and_links(plotter, solid):
    with Asm() as asm:
        Cube()
        second = Cube(posn=(1., 0., 0.))
        Surf('end', [second.face.right])
    with Model() as model:
        block = LPPart(asm, matl=solid, init_temp=20.)
        part = FEPart(two_bodies(), solid, posn=(3., 0., 0.), init_temp=30.)
        FilmLink(block.surf.end, part.surf.bottom, 1.)
        FilmLink(part.surf.top, BoundNode(80., posn=(4., 1., 1.)), 1.)
        Node(capy=1., init_temp=-5., posn=(-1., 0., 0.))
    result = Network(model).sim((0., .1), progress_bar=False)
    result.plot_temp(plotter=plotter, hide=(), draw_2d=True)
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
        Node(capy=1., init_temp=35.)
    result = Network(model).sim((0., 0.), progress_bar=False)
    result.plot_temp(plotter=plotter, clim=(0., 100.), hide=(COLOR_BAR,))
    assert_allclose(plotter.mapper.scalar_range, [0., 100.])
    assert len(plotter.scalar_bars) == 0
    with pytest.raises(ValueError, match='time'):
        result.plot_temp(time=-1., plotter=plotter)
    with pytest.raises(ValueError, match='clim'):
        result.plot_temp(clim=(1., 0.), plotter=plotter)


def test_isothermal_nodes_and_reused_plotter(plotter, solid):
    with Model() as model:
        node = MatlNode(vol=1., matl=solid, init_temp=20.)
        midpoint = StatNode(posn=(1., 0., 0.))
        CondLink(node, midpoint, 1.)
        CondLink(midpoint, BoundNode(20., posn=(2., 0., 0.)), 1.)
    result = Network(model).sim((0., .1), progress_bar=False)
    result.plot_temp(plotter=plotter)
    assert_allclose(plotter.mapper.scalar_range, [19.5, 20.5])
    assert_allclose(plotter.mesh.point_data['colors'], 20.)
    count = len(plotter.actors)
    result[midpoint].plot_temp(plotter=plotter)
    assert len(plotter.actors) > count
    assert len(plotter.scalar_bars) == 1
    assert_allclose(plotter.mesh.point_data['colors'], [20.])
