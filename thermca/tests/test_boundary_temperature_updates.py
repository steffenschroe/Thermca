"""Link functions must receive boundary temperatures for the current time."""

import numpy as np

from thermca import Model, Node, BoundaryNode, ConductanceLink, Input, Network


def test_link_function_sees_boundary_temperature_at_simulation_start():
    with Model() as model:
        body = Node(capacity=1.0, initial_temperature=0.0)
        boundary = BoundaryNode(temperature=lambda: 100.0)
        link = ConductanceLink(body, boundary, conductance=lambda t0, t1, material: 1.0 + t1)

    result = Network(model).simulate(time_span=(0.0, 0.0))

    np.testing.assert_allclose(result[boundary].temperature(), [100.0])
    np.testing.assert_allclose(result[link].conductance(), [101.0])


def test_link_function_sees_updated_input_even_when_solver_time_goes_backwards():
    with Model() as model:
        temperature = Input([[0.0, 100.0], [1.0, 200.0]])
        body = Node(capacity=1.0)
        boundary = BoundaryNode(temperature=temperature.get_value)
        ConductanceLink(body, boundary, conductance=lambda t0, t1, material: 1.0 + t1)

    network = Network(model)
    temperatures = network.init_temp.copy()
    body_index = network.elem_idx[body][0]
    boundary_index = network.elem_idx[boundary][0]

    # Adaptive solvers may retry an earlier time. Each evaluation must use
    # that time's input, rather than the previous call's boundary temperature.
    for time, expected_temperature in [(0.0, 100.0), (1.0, 200.0), (0.5, 100.0)]:
        network._set_time_dependent_properties(time, temperatures, [], [], [])
        assert temperatures[boundary_index] == expected_temperature
        assert (
            network.run_cond[body_index, boundary_index] == 1.0 + expected_temperature
        )
        assert (
            network.clean_run_cond[body_index, boundary_index]
            == 1.0 + expected_temperature
        )
