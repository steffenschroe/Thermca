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
def test_static_condensation_plot_draws_body_capacities_and_floating_links(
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
    assert_allclose(colors[-2:], pp.tab10_colors[2:4])
def test_center_plane_links_for_two_material_cuboid():
    from skfem import MeshTet
    from thermca import SFC_TO_CENTER_PLANE
    from thermca.plot.result import _get_fe_part_dat

    mesh = MeshTet.init_tensor(
        np.linspace(0., 1., 5), np.linspace(0., .5, 3), np.linspace(0., .25, 3)
    )
    points, cells = mesh.p.T, mesh.t.T
    left = points[cells].mean(axis=1)[:, 0] < .5
    faces = mesh.facets[:, mesh.boundary_facets()].T
    x = points[faces].mean(axis=1)[:, 0]
    cuboid = Mesh(
        points, [cells[left], cells[~left], faces[x == 0.], faces[x == 1.]],
        ['tetra', 'tetra', 'triangle', 'triangle'], ['a', 'b', 'left', 'right'],
    )
    materials = [Solid(condy=k, dens=1., spec_heat=1.) for k in (2., 4.)]
    with Model() as model:
        part = FEPart(cuboid, materials, lump_cond_meth=SFC_TO_CENTER_PLANE)
        FilmLink(part.surf.left, BoundNode(10.), film=1.)
    conductance = part.lumped_conductance(method=SFC_TO_CENTER_PLANE)
    system = Network(model).fe_part_to_io[part].fe_sys
    capacities, _, _, _, links, values, _ = _get_fe_part_dat([part], [system])
    assert_allclose(system.lump_cond_matrix, conductance)
    # Each half-body has a length of 0.25 m and area 0.125 m².
    # The two half-body resistances also give the center-to-center link.
    assert_allclose(-conductance[0, 2], 1.)
    assert_allclose(-conductance[1, 3], 2.)
    assert_allclose(-conductance[0, 1], 1. / (1. / 1. + 1. / 2.))
    assert_allclose(conductance[[0, 1, 2], [3, 2, 3]], 0.)
    assert_allclose(conductance.sum(axis=1), 0., atol=1e-12)
    assert_allclose(capacities, [0.0625, 0.0625])
    np.testing.assert_array_equal(links, [[0, 1], [0, 2], [1, 3]])
    assert_allclose(values, [2. / 3., 1., 2.])


def test_surface_star_combines_independent_body_resistances():
    from skfem import MeshTet
    from thermca import SFC_TO_SFC

    mesh = MeshTet.init_tensor(
        np.linspace(0., 1., 9), np.linspace(0., .5, 5), np.linspace(0., .25, 5)
    )
    points, cells, faces = mesh.p.T, mesh.t.T, mesh.facets.T
    left = points[cells].mean(axis=1)[:, 0] < .5
    x, y, z = points[faces].mean(axis=1).T
    ends = faces[x == 0.], faces[x == 1.]
    tops = faces[(y == .5) & (x < .5)], faces[(y == .5) & (x > .5)]
    bottoms = faces[(y == 0.) & (x < .5)], faces[(y == 0.) & (x > .5)]
    fronts = faces[(z == .25) & (x < .5)], faces[(z == .25) & (x > .5)]
    interface = faces[x == .5]
    materials = [Solid(condy=k, dens=1., spec_heat=1.) for k in (2., 4.)]

    def fit(blocks, patches, mats):
        model_mesh = Mesh(
            points, [*blocks, *patches],
            ['tetra'] * len(blocks) + ['triangle'] * len(patches),
            [f'body_{i}' for i in range(len(blocks))]
            + [f'face_{i}' for i in range(len(patches))],
        )
        with Model():
            part = FEPart(model_mesh, mats)
        return part.lumped_conductance(method=SFC_TO_SFC)

    separate = [
        fit([block], [interface, end, top, bottom, front], material)
        for block, end, top, bottom, front, material in zip(
            (cells[left], cells[~left]), ends, tops, bottoms, fronts, materials
        )
    ]
    combined = fit([cells[left], cells[~left]], [*ends, *tops, *bottoms, *fronts], materials)
    # The isolated fits expose each interface arm directly. In the combined
    # model those arms are replaced by one body-to-body resistance in series.
    assert_allclose(combined[0, [2, 4, 6, 8]], separate[0][0, 2:])
    assert_allclose(combined[1, [3, 5, 7, 9]], separate[1][0, 2:])
    assert combined[0, 8] < 0. and combined[1, 9] < 0.
    expected = 1. / sum(1. / -star[0, 1] for star in separate)
    assert expected > 0.
    assert_allclose(-combined[0, 1], expected)
    assert_allclose(combined.sum(axis=1), 0., atol=1e-12)


def test_surface_star_omits_underdetermined_bodies():
    from thermca import SFC_TO_SFC

    material = Solid(condy=1., dens=1., spec_heat=1.)
    with Model():
        part = FEPart(two_bodies(), material)
    with pytest.warns(UserWarning, match='underdetermined') as warnings:
        conductance = part.lumped_conductance(method=SFC_TO_SFC)
    assert len(warnings) == 2
    assert_allclose(conductance, 0.)
