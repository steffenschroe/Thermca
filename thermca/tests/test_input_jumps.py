"""Input jumps must be resolved even between large adaptive steps."""

import numpy as np
import pytest

from thermca import BoundNode, HeatSource, Input, Model, Network, Node


@pytest.mark.parametrize('method', ['RK23', 'RK45', 'LSODA'])
def test_short_pulse_and_simultaneous_boundary_jump(method):
    with Model() as model:
        node = Node(1.)
        power = Input([[0., 0.], [.4, 10.], [.5, 0.], [1., 100.]])
        ambient = Input([[.2, 20.], [.4, 25.], [.8, 30.]])
        boundary = BoundNode(ambient.get_value)
        HeatSource(node, lambda temp: power.value)
    net = Network(model)
    result = net.sim((0., 1.), method=method, progress_bar=False,
                     first_step=.7, num_res_skip=100)
    assert np.all(np.diff(result.time()) > 0)
    # A 10 W pulse lasting 0.1 s adds exactly 1 J to a 1 J/K node.
    np.testing.assert_allclose(result[node].temp([.4, .45, .5, 1.]), [0., .5, 1., 1.], atol=1e-10)
    np.testing.assert_allclose(result[node].heat_src([.39, .4, .49, .5, 1.]), [0, 10, 10, 0, 100])
    np.testing.assert_allclose(result[boundary].temp([0., .4, .8]), [20., 25., 30.])
    # A repeated solve can start inside a pulse and end exactly at its falling edge.
    result = net.sim((.45, .5), method=method, progress_bar=False)
    assert result[node].temp()[-1] == pytest.approx(.5)
    assert result[node].heat_src()[-1] == 0.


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
            net.sim(span)
    np.testing.assert_array_equal(net.sim((1, 1)).time(), [1])


@pytest.mark.parametrize('mode,energy', [('previous', 2.), ('linear', 3.), ('nearest', 3.)])
def test_direct_input_shared_by_source_and_boundary(mode, energy):
    with Model() as model:
        power = Input([[0., 0.], [2., 2.], [3., 0.]], interpolation=mode)
        body = Node(1.)
        HeatSource(body, power)
        ambient = BoundNode(power)
    result = Network(model).sim((0., 4.), progress_bar=False)
    assert result[body].temp()[-1] == pytest.approx(energy)
    np.testing.assert_allclose(result[body].heat_src(), result[ambient].temp())


def test_independent_inputs_on_links_and_sources():
    from thermca import CondLink
    with Model() as model:
        body = Node(1.)
        link = CondLink(body, BoundNode(Input([[0., 10.]])), Input([[0., 2.]]))
        HeatSource(body, Input([[0., 3.]]))
    result = Network(model).sim((0., 0.))
    assert result[link].cond()[0] == 2.
    assert result[body].heat_src()[0] == 3.
    with pytest.raises(ValueError, match='interpolation'):
        Input([[0., 1.]], interpolation='unknown')
