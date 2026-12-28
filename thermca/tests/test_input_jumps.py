"""Input jumps must be resolved even between large adaptive steps."""

import numpy as np
import pytest

from thermca import BoundaryNode, HeatSource, Input, Model, Network, Node


@pytest.mark.parametrize('method', ['RK23', 'RK45', 'LSODA'])
def test_short_pulse_and_simultaneous_boundary_jump(method):
    with Model() as model:
        node = Node(1.)
        power = Input([[0., 0.], [.4, 10.], [.5, 0.], [1., 100.]])
        ambient = Input([[.2, 20.], [.4, 25.], [.8, 30.]])
        boundary = BoundaryNode(ambient.get_value)
        HeatSource(node, lambda temperature: power.value)
    net = Network(model)
    result = net.simulate((0., 1.), method=method, progress_bar=False,
                     first_step=.7, result_stride=101)
    assert np.all(np.diff(result.time()) > 0)
    # A 10 W pulse lasting 0.1 s adds exactly 1 J to a 1 J/K node.
    np.testing.assert_allclose(result[node].temperature([.4, .45, .5, 1.]), [0., .5, 1., 1.], atol=1e-10)
    np.testing.assert_allclose(result[node].heat_source([.39, .4, .49, .5, 1.]), [0, 10, 10, 0, 100])
    np.testing.assert_allclose(result[boundary].temperature([0., .4, .8]), [20., 25., 30.])
    # A repeated solve can start inside a pulse and end exactly at its falling edge.
    result = net.simulate((.45, .5), method=method, progress_bar=False)
    assert result[node].temperature()[-1] == pytest.approx(.5)
    assert result[node].heat_source()[-1] == 0.


@pytest.mark.parametrize('table', [
    [], [1, 2], [[0]], [[0, 1, 2]], [[0, 1], [0, 2]], [[2, 1], [1, 2]],
    [[np.nan, 1]], [[0, np.inf]],
])
def test_bad_input_is_never_registered(table):
    with Model() as model:
        with pytest.raises(ValueError):
            Input(table)
    assert not model._get_all_elems_of_type(Input)


def test_time_span_validation_preserves_initial_state_evaluation():
    with Model() as model:
        Node(1.)
    net = Network(model)
    for span in [(1, 0), (0, np.inf), (np.nan, 1)]:
        with pytest.raises(ValueError, match='time_span'):
            net.simulate(span)
    np.testing.assert_array_equal(net.simulate((1, 1)).time(), [1])


@pytest.mark.parametrize('mode,energy', [('previous', 2.), ('linear', 3.), ('nearest', 3.)])
def test_direct_input_shared_by_source_and_boundary(mode, energy):
    with Model() as model:
        power = Input([[0., 0.], [2., 2.], [3., 0.]], interpolation=mode)
        body = Node(1.)
        HeatSource(body, power)
        ambient = BoundaryNode(power)
    result = Network(model).simulate((0., 4.), progress_bar=False)
    assert result[body].temperature()[-1] == pytest.approx(energy)
    np.testing.assert_allclose(result[body].heat_source(), result[ambient].temperature())


def test_independent_inputs_on_links_and_sources():
    from thermca import ConductanceLink
    with Model() as model:
        body = Node(1.)
        link = ConductanceLink(body, BoundaryNode(Input([[0., 10.]])), Input([[0., 2.]]))
        HeatSource(body, Input([[0., 3.]]))
    result = Network(model).simulate((0., 0.))
    assert result[link].conductance()[0] == 2.
    assert result[body].heat_source()[0] == 3.
    with pytest.raises(ValueError, match='interpolation'):
        Input([[0., 1.]], interpolation='unknown')
