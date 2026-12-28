"""Test full FE state-space"""

import numpy as np
import pytest
from scipy.sparse import diags

from thermca import Mesh, Solid
from thermca._fem._fe_system import FESystem
from thermca._fem._ffe_io import FFEIO
from thermca.tests.test_mesh import mesh


@pytest.mark.parametrize('temp_dependent', [False, True])
def test_film_on_insulating_body_uses_correct_nodes(temp_dependent):
    # Two unit tetrahedra share a face. Node 0 is exclusive to the insulator.
    points = np.array([[0., 0., -1.], [0., 0., 0.], [1., 0., 0.],
                       [0., 1., 0.], [0., 0., 1.]])
    bodies = Mesh(points, [[[1, 2, 3, 4]], [[0, 1, 2, 3]]],
                  ['tetra', 'tetra'], ['conductor', 'insulator'])
    surface = Mesh(points, [[[2, 1, 0]]], ['triangle'], ['exposed'])
    system = FESystem(
        bodies, surface, init_temp=20.,
        matl={'insulator': Solid(conductivity=0., density=2., specific_heat=3.),
              'conductor': Solid(conductivity=1., density=1., specific_heat=2.)},
        temp_dependent=temp_dependent,
    )
    io = FFEIO(
        system, films=np.array([2.]), film_surf_idxs=np.array([0]),
        surf_net_idxs=np.array([0]), link_elem_net_idxs=np.array([1]),
        link_self_net_idxs=np.array([0]),
    )

    # Each tetrahedron contributes one quarter of its volume to each node.
    np.testing.assert_allclose(system.M_diag, np.array([6, 8, 8, 8, 2]) / 24)
    np.testing.assert_allclose(system.L.toarray()[0], 0.)
    # The exposed triangle has area 1/2, shared equally by its three vertices.
    expected = np.array([1., 1., 1., 0., 0.]) / (3 * system.M_diag)
    np.testing.assert_allclose((io.A - io.A_body).diagonal(), expected)


@pytest.mark.parametrize('property_name', ['density', 'specific_heat'])
@pytest.mark.parametrize('nonuniform', [False, True])
def test_film_terms_follow_temperature_dependent_capacity(property_name, nonuniform):
    properties = dict(density=1.0, specific_heat=1.0, conductivity=1.0)
    properties[property_name] = [[0.0, 100.0], [1.0, 2.0]]
    system = FESystem(
        mesh.extract_type('tetra'),
        mesh.extract_type('triangle'),
        init_temp=0.0,
        matl=Solid(**properties),
        temp_dependent=True,
    )
    surface_indices = np.array([0, 1])
    io = FFEIO(
        system,
        films=np.array([2.0, 3.0]),
        film_surf_idxs=surface_indices,
        surf_net_idxs=np.arange(len(system.surf_names)),
        link_elem_net_idxs=np.array([0, 1]),
        link_self_net_idxs=np.array([0, 1]),
    )
    initial_matrix = io.A.toarray().copy()
    temperatures = (
        np.linspace(20.0, 100.0, system.dof)
        if nonuniform
        else np.full(system.dof, 100.0)
    )

    # Repeat the update, changing both capacity and film coefficients.
    for scale, films in [(1.0, [2.0, 3.0]), (0.5, [0.0, 5.0])]:
        io.films[:] = films
        io.update_material_properties(temperatures * scale)
        io.update_state_matrix()

        inverse_capacity = 1.0 / system.M_diag
        film_conductance = system.Qs[:, surface_indices] @ io.films
        expected = diags(inverse_capacity) @ (system.L + diags(film_conductance))
        np.testing.assert_allclose(io.A.toarray(), expected.toarray())
        np.testing.assert_allclose(io.B, inverse_capacity[:, None] * system.Qs)

        # A body at the same temperature as its surroundings must not cool.
        input_flux = np.zeros(len(system.surf_names))
        input_flux[surface_indices] = io.films
        np.testing.assert_allclose(
            io.B @ input_flux - io.A @ np.ones(system.dof), 0.0, atol=1e-12
        )

        if not nonuniform and scale == 1.0:
            # Capacity doubled everywhere, so the complete matrix must halve.
            np.testing.assert_allclose(io.A.toarray(), initial_matrix / 2.0)
