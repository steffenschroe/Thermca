"""Body capacities and the steady-state FE conductance reduction."""

from unittest.mock import Mock

import numpy as np
import pytest
from numpy.testing import assert_allclose

from thermca import (
    BoundaryNode,
    FEPart,
    FilmLink,
    Mesh,
    Model,
    Network,
    Solid,
)
from thermca._fem._fe_system import FESystem
from thermca._plot import _primitives as pp


def two_bodies(second_surface=(1, 3, 4)):
    points = [
        (0.0, 0.0, -1.0),
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    ]
    return Mesh(
        points,
        [[[0, 1, 2, 3]], [[1, 2, 3, 4]], [[0, 1, 2]], [second_surface]],
        ['tetra', 'tetra', 'triangle', 'triangle'],
        ['lower', 'upper', 'bottom', 'top'],
    )


def test_lumped_conductance_matches_constrained_fe_heat_inputs():
    materials = [
        Solid(conductivity=2.0, density=3.0, specific_heat=4.0),
        Solid(conductivity=5.0, density=6.0, specific_heat=7.0),
    ]
    with Model() as model:
        part = FEPart(two_bodies(), materials)
        FilmLink(part.surface.bottom, BoundaryNode(10.0), film=1.0)
    system = Network(model).fe_part_to_io[part].fe_sys
    conductance = system.lump_cond_matrix
    assert_allclose(part.lumped_conductance(), conductance)
    assert_allclose(conductance, conductance.T)
    assert_allclose(conductance.sum(axis=1), 0.0, atol=1e-12)
    assert_allclose(system.lump_body_capys, [2.0, 7.0])
    assert_allclose([body.capacity() for body in part.body], system.lump_body_capys)
    assert_allclose(system.lump_body_capys.sum(), system.lump_capy)

    # Both unit tetrahedra have equal nodal volume weights. Each triangular
    # surface contributes one third of its area to each of its three nodes.
    averages = np.array(
        [[1, 1, 1, 1, 0], [0, 1, 1, 1, 1], [1, 1, 1, 0, 0], [0, 1, 0, 1, 1]],
        dtype=float,
    )
    averages /= averages.sum(axis=1, keepdims=True)
    prescribed = np.array([12.0, 15.0, 9.0, 21.0])
    constrained = np.block(
        [
            [system.L.toarray(), -averages.T],
            [averages, np.zeros((4, 4))],
        ]
    )
    heat_inputs = np.linalg.solve(constrained, np.r_[np.zeros(5), prescribed])[5:]
    assert_allclose(conductance @ prescribed, heat_inputs, atol=1e-12)


def test_body_capacities_count_only_each_bodys_volume_at_shared_nodes():
    materials = [
        Solid(conductivity=1.0, density=1.0, specific_heat=[[0.0, 100.0], [1.0, 3.0]]),
        Solid(conductivity=2.0, density=2.0, specific_heat=4.0),
    ]
    mesh = two_bodies()
    system = FESystem(
        mesh.extract_type('tetra'),
        mesh.extract_type('triangle'),
        0.0,
        materials,
        True,
    )
    initial = system.lump_cond_matrix.copy()
    temperatures = np.array([0.0, 20.0, 40.0, 60.0, 80.0])
    system.update_material_properties(temperatures)
    capacities = system.body_capacities(temperatures)
    assert_allclose(capacities, [(1.0 + 0.02 * 30.0) / 6.0, 8.0 / 6.0])
    assert_allclose(capacities.sum(), system.M_diag.sum())
    assert_allclose(system.lump_cond_matrix, initial)


@pytest.mark.parametrize(
    ('second_surface', 'conductivity', 'message'),
    [
        ((0, 1, 2), 1.0, 'temperature averages must be independent'),
        ((1, 3, 4), 0.0, 'thermally connected mesh'),
    ],
)
def test_lumped_conductance_rejects_undefined_reductions(
    second_surface, conductivity, message
):
    materials = [
        Solid(conductivity=1.0, density=1.0, specific_heat=1.0),
        Solid(conductivity=conductivity, density=1.0, specific_heat=1.0),
    ]
    with Model() as model:
        part = FEPart(two_bodies(second_surface), materials)
        FilmLink(part.surface.bottom, BoundaryNode(10.), film=1.)
    with pytest.raises(ValueError, match=message):
        part.lumped_conductance()
    from thermca._plot._result import _get_fe_part_dat

    system = Network(model).fe_part_to_io[part].fe_sys
    with pytest.warns(UserWarning, match=message):
        capacities, _, _, _, pairs, _, _ = _get_fe_part_dat([part], [system])
    assert_allclose(capacities, [1. / 6., 1. / 6.])
    assert pairs.shape == (0, 2)


@pytest.mark.parametrize('mor_dof', [None, 2])
def test_static_condensation_plot_draws_body_capacities_and_floating_links(
    monkeypatch, mor_dof
):
    materials = [
        Solid(conductivity=2.0, density=3.0, specific_heat=4.0),
        Solid(conductivity=5.0, density=6.0, specific_heat=7.0),
    ]
    with Model() as model:
        part = FEPart(
            two_bodies(),
            materials,
            position=(2.0, 3.0, 4.0),
            reduced_degrees_of_freedom=mor_dof,
        )
        FilmLink(part.surface.bottom, BoundaryNode(10.0), film=1.0)
        FilmLink(part.surface.top, BoundaryNode(20.0), film=1.0)
    net = Network(model)
    result = net.simulate((0.0, 0.2), progress_bar=False)
    spheres, lines, cylinders = Mock(), Mock(), Mock()
    monkeypatch.setattr(pp, 'glowing_scaled_spheres', spheres)
    monkeypatch.setattr(pp, 'lines', lines)
    monkeypatch.setattr(pp, 'colored_cond_cylinders', cylinders)
    plotter = Mock()
    assert (
        result.plot(draw_elements=False, colored_surfaces=True, plotter=plotter) is plotter
    )

    centroids = np.array([[0.25, 0.25, -0.25], [0.25, 0.25, 0.25]]) + part.position
    positions, radii, temps = spheres.call_args.args[:3]
    assert_allclose(positions, centroids)
    assert_allclose((radii / radii[0]) ** 2, [1.0, 7.0 / 2.0])
    points = part._body_mesh.points
    nodal_temps = result[part].temperature(location=points)[-1]
    expected_temps = [
        nodal_temps[:4].mean(),
        nodal_temps[1:].mean(),
    ]
    assert_allclose(temps, expected_temps)

    matrix = net.fe_part_to_io[part].fe_sys.lump_cond_matrix
    # Each surface is a face of only one tetrahedron, even though it shares
    # vertices with the other. The indirect coefficients remain in the matrix.
    assert abs(matrix[0, 3]) > 1e-12
    assert abs(matrix[1, 2]) > 1e-12
    entries = [(0, 1), (0, 2), (1, 3)]
    link_points, link_pairs = lines.call_args.args[:2]
    assert_allclose(link_points[:2], centroids)
    np.testing.assert_array_equal(link_pairs, entries)
    _, radii, _, _, colors = cylinders.call_args.args
    conductances = []
    for i, j in entries:
        free = [k for k in range(len(matrix)) if k not in (i, j)]
        temps = np.zeros(len(matrix))
        temps[i] = 1.
        temps[free] = np.linalg.solve(matrix[np.ix_(free, free)], -matrix[free, i])
        conductances.append((matrix @ temps)[i])
    conductances = np.array(conductances)
    assert_allclose(net.fe_part_to_io[part].fe_sys.lump_link_conductances[
        tuple(np.array(entries).T)
    ], conductances)
    assert_allclose(
        (radii[: len(entries)] / radii[0]) ** 2, conductances / conductances[0]
    )
    for (_, j), color in zip(entries, colors):
        expected = pp.tab10_colors[j - 2] if j >= 2 else pp.color_themes[pp.DEFAULT]['cond_cyl']
        assert_allclose(color, expected)

    from thermca._plot._result import POINT_IN_TIME, _part_bounds

    assert_allclose(_part_bounds(net), [[2., 3., 3.], [3., 4., 5.]])
    with monkeypatch.context() as context:
        hidden_lines = Mock()
        context.setattr(pp, 'lines', hidden_lines)
        result.plot(draw_elements=False, hide=(pp.CONNECTION,), plotter=plotter,
                    time_scale_type=POINT_IN_TIME)
        hidden_lines.assert_not_called()
        temps = np.r_[result._data.net_temps[-1], spheres.call_args.args[2]]
        assert_allclose(spheres.call_args.kwargs['clim'], [temps.min(), temps.max()])
