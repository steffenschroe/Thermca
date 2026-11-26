"""Body capacities and the steady-state FE conductance reduction."""

from unittest.mock import Mock

import numpy as np
import pytest
from numpy.testing import assert_allclose

from thermca import (
    BODY_SFC_NETWORK,
    BoundNode,
    FEPart,
    FilmLink,
    Mesh,
    Model,
    Network,
    Solid,
)
from thermca.fem.fe_system import FESystem
from thermca.plot import primitives as pp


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
        Solid(condy=2.0, dens=3.0, spec_heat=4.0),
        Solid(condy=5.0, dens=6.0, spec_heat=7.0),
    ]
    with Model() as model:
        part = FEPart(two_bodies(), materials, lump_cond_meth=BODY_SFC_NETWORK)
        FilmLink(part.surf.bottom, BoundNode(10.0), film=1.0)
    system = Network(model).fe_part_to_io[part].fe_sys
    conductance = system.lump_cond_matrix
    assert_allclose(part.lumped_conductance(), conductance)
    assert_allclose(conductance, conductance.T)
    assert_allclose(conductance.sum(axis=1), 0.0, atol=1e-12)
    assert_allclose(system.lump_body_capys, [2.0, 7.0])
    assert_allclose([body.capy() for body in part.body], system.lump_body_capys)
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
        Solid(condy=1.0, dens=1.0, spec_heat=[[0.0, 100.0], [1.0, 3.0]]),
        Solid(condy=2.0, dens=2.0, spec_heat=4.0),
    ]
    mesh = two_bodies()
    system = FESystem(
        mesh.extract_type('tetra'),
        mesh.extract_type('triangle'),
        0.0,
        materials,
        BODY_SFC_NETWORK,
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
        Solid(condy=1.0, dens=1.0, spec_heat=1.0),
        Solid(condy=conductivity, dens=1.0, spec_heat=1.0),
    ]
    with Model():
        part = FEPart(two_bodies(second_surface), materials)
    with pytest.raises(ValueError, match=message):
        part.lumped_conductance()


@pytest.mark.parametrize('mor_dof', [None, 2])
def test_static_condensation_plot_draws_body_capacities_and_signed_links(
    monkeypatch, mor_dof
):
    materials = [
        Solid(condy=2.0, dens=3.0, spec_heat=4.0),
        Solid(condy=5.0, dens=6.0, spec_heat=7.0),
    ]
    with Model() as model:
        part = FEPart(
            two_bodies(),
            materials,
            posn=(2.0, 3.0, 4.0),
            mor_dof=mor_dof,
            lump_cond_meth=BODY_SFC_NETWORK,
        )
        legacy = FEPart(
            two_bodies(), materials, posn=(5.0, 3.0, 4.0), lump_cond_meth=None
        )
        for fe_part in (part, legacy):
            FilmLink(fe_part.surf.bottom, BoundNode(10.0), film=1.0)
            FilmLink(fe_part.surf.top, BoundNode(20.0), film=1.0)
    net = Network(model)
    result = net.sim((0.0, 0.2), progress_bar=False)
    spheres, lines, cylinders = Mock(), Mock(), Mock()
    monkeypatch.setattr(pp, 'glowing_scaled_spheres', spheres)
    monkeypatch.setattr(pp, 'lines', lines)
    monkeypatch.setattr(pp, 'colored_cond_cylinders', cylinders)
    plotter = Mock()
    assert (
        result.plot(draw_elements=False, colored_sfcs=True, plotter=plotter) is plotter
    )

    centroids = np.array([[0.25, 0.25, -0.25], [0.25, 0.25, 0.25]]) + part.posn
    legacy_center = legacy._net_dat.posn + legacy._net_dat.dock_lctn
    positions, radii, temperatures = spheres.call_args.args[:3]
    assert_allclose(positions, np.vstack((centroids, legacy_center)))
    assert_allclose((radii / radii[0]) ** 2, [1.0, 7.0 / 2.0, 9.0 / 2.0])
    points = part._body_mesh.points
    nodal_temps = result[part].temp(lctn=points)[-1]
    expected_temps = [
        nodal_temps[:4].mean(),
        nodal_temps[1:].mean(),
        result[legacy].temp()[-1],
    ]
    assert_allclose(temperatures, expected_temps)

    matrix = net.fe_part_to_io[part].fe_sys.lump_cond_matrix
    # Each surface is a face of only one tetrahedron, even though it shares
    # vertices with the other. The indirect coefficients remain in the matrix.
    assert abs(matrix[0, 3]) > 1e-12
    assert abs(matrix[1, 2]) > 1e-12
    entries = [(0, 1), (0, 2), (1, 3)]
    link_points, link_pairs = lines.call_args.args[:2]
    assert_allclose(link_points[:2], centroids)
    np.testing.assert_array_equal(link_pairs, entries + [(4, 5), (4, 6)])
    _, radii, _, _, colors = cylinders.call_args.args
    conductances = np.array([-matrix[i, j] for i, j in entries])
    assert_allclose(
        (radii[: len(entries)] / radii[0]) ** 2, abs(conductances / conductances[0])
    )
    for (i, j), cond, color in zip(entries, conductances, colors):
        expected = (
            (0.63, 0.18, 0.60)
            if cond < 0.0
            else (
                pp.tab10_colors[j - 2]
                if j >= 2
                else pp.color_themes[pp.DEFAULT]['cond_cyl']
            )
        )
        assert_allclose(color, expected)
    assert_allclose(colors[-2:], pp.tab10_colors[2:4])
