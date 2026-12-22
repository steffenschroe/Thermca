"""Sampling uses the integrator's continuous solution and current inputs."""

import numpy as np
import pytest

from thermca import HeatSource, Input, Model, Network, Node


@pytest.mark.parametrize('method', ['RK23', 'RK45', 'LSODA'])
def test_output_times(method):
    with Model() as model:
        node = Node(1.)
        HeatSource(node, Input([[0., 0.], [.4, 10.], [.5, 0.]]))
    times = [.39, .4, .405, .45, .5, .6]
    result = Network(model).sim((0., 1.), output_times=times, method=method, progress_bar=False)
    np.testing.assert_array_equal(result.time(), times)
    np.testing.assert_allclose(result[node].temp(), [0., 0., .05, .5, 1., 1.], atol=1e-10)
    np.testing.assert_allclose(result[node].heat_src(), [0., 10., 10., 10., 0., 0.])


def test_sampling_interval_and_validation():
    with Model() as model:
        Node(1.)
    net = Network(model)
    result = net.sim((1., 2.), output_interval=.4, progress_bar=False)
    np.testing.assert_allclose(result.time(), [1., 1.4, 1.8, 2.])
    np.testing.assert_array_equal(net.sim((1., 1.), output_interval=.1).time(), [1.])
    for times in ([], [1., 1.], [-1.], [2.], [np.nan], [[0.]]):
        with pytest.raises(ValueError):
            net.sim((0., 1.), output_times=times)
    for options in (dict(output_interval=0.), dict(output_times=[0.], output_interval=1.),
                    dict(output_interval=1., num_res_skip=1), dict(t_eval=[0.])):
        with pytest.raises(ValueError):
            net.sim((0., 1.), **options)


def test_part_capacity_history_tracks_temperature():
    from thermca import BoundNode, FEPart, FilmLink, Solid
    from thermca.tests.test_mesh import mesh

    solid = Solid(condy=1., dens=1., spec_heat=[[0., 100.], [1., 2.]])
    with Model() as model:
        part = FEPart(mesh=mesh, matl=solid, temp_dependent=True)
        FilmLink(part.surf.front, BoundNode(50.), 1.)
    result = Network(model).sim((0., 1.), output_interval=.5, progress_bar=False)
    history = result[part].capy()
    assert history[0] == pytest.approx(part.vol())
    assert history[0] < history[1] < history[2]
    assert result[part].capy(.25) == pytest.approx(history[:2].mean())
