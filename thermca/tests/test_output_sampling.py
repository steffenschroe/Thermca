"""Sampling uses the integrator's continuous solution and current inputs."""

import numpy as np
import pytest

from thermca import HeatSource, Input, Model, Network, Node


@pytest.mark.parametrize('method', ['RK23', 'RK45', 'LSODA'])
def test_output_times(method):
    with Model() as model:
        node = Node(1.0)
        HeatSource(node, Input([[0.0, 0.0], [0.4, 10.0], [0.5, 0.0]]))
    times = [0.39, 0.4, 0.405, 0.45, 0.5, 0.6]
    result = Network(model).simulate(
        (0.0, 1.0), output_times=times, method=method, progress_bar=False
    )
    np.testing.assert_array_equal(result.time(), times)
    np.testing.assert_allclose(
        result[node].temperature(), [0.0, 0.0, 0.05, 0.5, 1.0, 1.0], atol=1e-10
    )
    np.testing.assert_allclose(
        result[node].heat_source(), [0.0, 10.0, 10.0, 10.0, 0.0, 0.0]
    )


def test_sampling_interval_and_validation():
    with Model() as model:
        Node(1.0)
    net = Network(model)
    result = net.simulate((1.0, 2.0), output_interval=0.4, progress_bar=False)
    np.testing.assert_allclose(result.time(), [1.0, 1.4, 1.8, 2.0])
    np.testing.assert_array_equal(
        net.simulate((1.0, 1.0), output_interval=0.1).time(), [1.0]
    )
    for times in ([], [1.0, 1.0], [-1.0], [2.0], [np.nan], [[0.0]]):
        with pytest.raises(ValueError):
            net.simulate((0.0, 1.0), output_times=times)
    for options in (
        dict(output_interval=0.0),
        dict(output_times=[0.0], output_interval=1.0),
        dict(output_interval=1.0, result_stride=2),
        dict(t_eval=[0.0]),
        dict(result_stride=0),
        dict(result_stride=1.5),
        dict(result_stride=True),
    ):
        with pytest.raises(ValueError):
            net.simulate((0.0, 1.0), **options)


def test_result_stride_counts_accepted_steps():
    with Model() as model:
        Node(1.0)
    network = model.validate()
    options = dict(first_step=0.125, max_step=0.125, progress_bar=False)
    all_steps = network.simulate((0.0, 1.0), **options).time()
    every_third_step = network.simulate((0.0, 1.0), result_stride=3, **options).time()
    np.testing.assert_array_equal(all_steps, np.arange(9) / 8)
    np.testing.assert_array_equal(every_third_step, all_steps[[0, 3, 6, 8]])


def test_part_capacity_history_tracks_temperature():
    from thermca import BoundaryNode, FEPart, FilmLink, Solid
    from thermca.tests.test_mesh import mesh

    solid = Solid(
        conductivity=1.0, density=1.0, specific_heat=[[0.0, 100.0], [1.0, 2.0]]
    )
    with Model() as model:
        part = FEPart(mesh=mesh, material=solid, temperature_dependent=True)
        FilmLink(part.surface.front, BoundaryNode(50.0), 1.0)
    result = Network(model).simulate(
        (0.0, 1.0), output_interval=0.5, progress_bar=False
    )
    history = result[part].capacity()
    assert history[0] == pytest.approx(part.volume())
    assert history[0] < history[1] < history[2]
    assert result[part].capacity(0.25) == pytest.approx(history[:2].mean())
