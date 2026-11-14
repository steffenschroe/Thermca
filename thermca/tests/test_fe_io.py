"""Test full FE state-space"""

import numpy as np
import pytest
from scipy.sparse import diags

from thermca import Solid
from thermca.fem.fe_system import FESystem
from thermca.fem.ffe_io import FFEIO
from thermca.tests.test_mesh import mesh


@pytest.mark.parametrize('property_name', ['dens', 'spec_heat'])
@pytest.mark.parametrize('nonuniform', [False, True])
def test_film_terms_follow_temperature_dependent_capacity(property_name, nonuniform):
    properties = dict(dens=1.0, spec_heat=1.0, condy=1.0)
    properties[property_name] = [[0.0, 100.0], [1.0, 2.0]]
    system = FESystem(
        mesh.extract_type('tetra'),
        mesh.extract_type('triangle'),
        init_temp=0.0,
        matl=Solid(**properties),
        lump_cond_meth=None,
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
