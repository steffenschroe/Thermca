import numpy as np
import pytest

from thermca import BoundNode, CondLink, Model, Network, Node


@pytest.mark.parametrize('method', ['RK45', 'RK23', 'LSODA'])
@pytest.mark.parametrize('skip', [0, 2])
def test_recorded_properties_match_accepted_state(method, skip):
    with Model() as model:
        body = Node(capy=1., init_temp=0.)
        boundary = BoundNode(temp=1.)
        link = CondLink(body, boundary, cond=lambda temp, env, matl: 1. + temp)
    result = Network(model).sim(
        time_span=(0., 2.), method=method, progress_bar=False,
        rel_tol=1e-6, abs_tol=1e-9, num_res_skip=skip,
    )
    temperatures = result[body].temp()
    # The constitutive relation must hold at every saved temperature,
    # regardless of the integration error in the temperature itself.
    np.testing.assert_allclose(result[link].cond(), 1. + temperatures, rtol=1e-12)
    # dT/dt = (1 + T)(1 - T), with T(0) = 0, has solution tanh(t).
    np.testing.assert_allclose(temperatures, np.tanh(result.time()), atol=1e-5, rtol=1e-5)
    assert result.time()[-1] == 2.


@pytest.mark.parametrize('method', ['RK45', 'RK23', 'LSODA'])
def test_saving_results_does_not_recalculate_derivatives(method, monkeypatch):
    from thermca import solver

    counts = {'properties': 0, 'derivatives': 0}
    original_convert = solver.cond_to_differential_equation_representation
    original_solve = solver.simple_solve_ivp

    def conductance(temp, env, matl):
        counts['properties'] += 1
        return 1. + temp

    def convert(*args):
        counts['derivatives'] += 1
        return original_convert(*args)

    def solve(*args, **kwargs):
        result = original_solve(*args, **kwargs)
        counts['nfev'] = result.nfev
        return result

    monkeypatch.setattr(solver, 'cond_to_differential_equation_representation', convert)
    monkeypatch.setattr(solver, 'simple_solve_ivp', solve)
    with Model() as model:
        body = Node(capy=1.)
        boundary = BoundNode(temp=1.)
        CondLink(body, boundary, cond=conductance)
    result = Network(model).sim((0., 2.), method=method, progress_bar=False)
    # One initial evaluation plus the solver's own evaluations, with none for saving.
    assert counts['derivatives'] == counts['nfev'] + 1
    saved_steps = len(result.time()) - 1
    extra_refreshes = saved_steps if method == 'LSODA' else 0
    assert counts['properties'] == counts['derivatives'] + extra_refreshes
