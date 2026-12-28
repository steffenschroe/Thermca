"""Cached joint columns must agree exactly with a fresh assembly."""
import numpy as np
import pytest

from thermca import Assembly, Cube, Solid, Surface
from thermca._lpm._lp_io import LPIO, film_marg_series
from thermca._lpm._lp_system import LPSystem


@pytest.mark.parametrize('variable_material', [False, True])
def test_joint_cache_matches_fresh_assembly(variable_material):
    with Assembly() as assembly:
        block = Cube(width_divisions=2)
        # The corner contributes twice to this surface's margin: accumulation
        # must retain both contributions when a cached column is refreshed.
        Surface(name='contact', faces=[block.face.top, block.face.left])
        Surface(name='side', faces=[block.face.right])
    material = Solid(conductivity=[[0., 100.], [1., 3.]], density=1., specific_heat=1.)
    system = LPSystem(assembly, init_temp=0., matl=material,
                      temp_dependent=variable_material)
    indices = np.array([0, 1])
    io = LPIO(system, np.array([1., 2.]), indices, indices, indices, indices)
    # Unchanged columns, one changed film, a zero film, restored films, and
    # unchanged films after a material update all exercise cache invalidation.
    for temperature, films in [(0., [1., 2.]), (0., [4., 2.]),
                               (0., [0., 2.]), (0., [1., 2.]),
                               (80., [1., 2.]), (80., [1., 2.])]:
        if variable_material:
            io.update_material_properties(np.full(io.lp_sys.dof, temperature))
        io.films = np.array(films)
        expected = film_marg_series(io.lp_sys, io.films, io.film_surf_idxs)
        io.update_state_matrix()
        np.testing.assert_array_equal(io.L_film_margs, expected)
        np.testing.assert_array_equal(io.L_film_margs_sum, expected.sum(axis=0))
        expected_matrix = io.A_body.data.copy()
        expected_matrix[io.A_diag_data_idxs] += io.M_inv.data * expected.sum(axis=1)
        np.testing.assert_array_equal(io.A.data, expected_matrix)
