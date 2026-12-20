"""Plot scales and geometry at the boundary between solvers and PyVista."""

from unittest.mock import Mock, patch

import numpy as np
import pytest
from numpy.testing import assert_allclose

from thermca import (
    Asm, BoundNode, Cube, Cyl, FilmLink, HeatSource, LPPart, Model, Network,
    Node, Solid, Surf,
)
from thermca.lpm.cyl import EQUAL_RAD
from thermca.lpm.lp_system import LPSystem
from thermca.plot import primitives as pp, result as plot
from thermca.static_bcs import FilmBC, HeatBC, TempBC


@pytest.fixture
def material():
    return Solid(condy=1., dens=1., spec_heat=1.)


def test_point_scale_balanced_sources_without_parts():
    with Model() as model:
        HeatSource(Node(capy=1.), 1.)
        HeatSource(Node(capy=1., posn=(1., 0., 0.)), -1.)
    result = Network(model).sim((0., 1.), progress_bar=False)
    assert len(result._data.times) > 1
    with patch.object(pp, 'heat_sources') as sources:
        result.plot(time_scale_type=plot.POINT_IN_TIME, draw_elements=False,
                    plotter=Mock())
    radii = sources.call_args.args[2]
    assert len(radii) == 2 and radii[0] > 0.
    assert_allclose(radii[0], radii[1])


@pytest.mark.parametrize('film', [False, True])
def test_static_equilibrium_and_hidden_temperature(material, film):
    with Asm() as asm:
        cube = Cube(width_div=2)
        left = Surf('left', [cube.face.left])
        right = Surf('right', [cube.face.right])
    system = LPSystem(asm, 0., material, False)
    bc = FilmBC(right, 1., 0.) if film else TempBC(right, 0.)
    result = system.solve([TempBC(left, 0.), bc])
    with np.errstate(divide='raise', invalid='raise'), patch.object(
        pp, 'tube_cones'
    ) as cones, patch.object(pp, 'temp_clamping') as clamps:
        result.plot(draw_asm=False, hide=(pp.TEMP,), plotter=Mock())
    assert_allclose(cones.call_args.args[1], 0.)
    assert sum(len(call.args[0]) for call in clamps.call_args_list) == 2


def test_static_heat_source_area_weights(material):
    with Asm() as asm:
        cyl = Cyl(rad_div=2, rad_div_mode=EQUAL_RAD)
        base = Surf('base', [cyl.face.base])
        end = Surf('end', [cyl.face.end])
    result = LPSystem(asm, 0., material, False).solve(
        [HeatBC(base, 4.), TempBC(end, 0.)]
    )
    with patch.object(pp, 'heat_sources') as sources:
        result.plot(draw_asm=False, geo_scale_type=pp.AREA, plotter=Mock())
    # Equal radial widths give annular areas and applied powers in ratio 1:3.
    radii = sources.call_args.args[2]
    assert_allclose((radii / radii[0])**2, [1., 3.])


@pytest.mark.parametrize('mode', [plot.POINT_IN_TIME, plot.SIM_SPAN])
def test_lp_plot_extrema_and_frame_count(material, mode):
    with Asm() as asm:
        cube = Cube(width_div=5)
        Surf('left', [cube.face.left])
        Surf('right', [cube.face.right])
    with Model() as model:
        for i, initial in enumerate((100., -50.)):
            part = LPPart(asm, matl=material, init_temp=initial, posn=(4., i*2., 3.))
            for surf in part.surf:
                FilmLink(surf, BoundNode(temp=0.), 100.)
    net = Network(model)
    result = net.sim((0., .1), progress_bar=False)
    assert_allclose(plot._part_bounds(net), [[4., 0., 3.], [5., 3., 4.]])
    ti = len(result._data.times) // 2
    with patch.object(pp, 'glowing_scaled_spheres') as spheres, patch.object(
        plot, 'get_lp_part_dat', wraps=plot.get_lp_part_dat
    ) as frames, patch.object(plot, '_LPGeometry', wraps=plot._LPGeometry) as geometry:
        result.plot(time=result._data.times[ti], time_scale_type=mode,
                    draw_elements=False, plotter=Mock())
    temps = spheres.call_args.args[2]
    limits = spheres.call_args.kwargs['clim']
    assert geometry.call_count == 2
    if mode == plot.POINT_IN_TIME:
        assert frames.call_count == 2
        assert_allclose(limits, [temps.min(), temps.max()])
    else:
        assert frames.call_count == 2 * len(result._data.times)
        assert_allclose(limits, [-50., 100.])


def test_lp_scale_counts_only_drawn_paths(material):
    with Asm() as asm:
        cube = Cube()
        Surf('left', [cube.face.left])
    with Model() as model:
        part = LPPart(asm, matl=material, init_temp=10.)
        FilmLink(part.surf.left, BoundNode(temp=0., posn=(0., .5, .5)), 2.)
    result = Network(model).sim((0., .1), progress_bar=False)
    with patch.object(pp, 'cond_cylinders') as cylinders, patch.object(
        pp, 'tube_cones'
    ) as cones:
        result.plot(time=0., symbol_size=.03, draw_elements=False,
                    time_scale_type=plot.POINT_IN_TIME, plotter=Mock())
    # Unit projected area gives each family .01 m^2. The film and margin
    # each carry half that budget, without a third equivalent network link.
    assert_allclose(cylinders.call_args.args[1]**2, [.005 * .1666] * 2)
    assert_allclose(cones.call_args.args[1]**2, [.005 / 1.732] * 2)
