"""Conservative LP joints, nonlinear algebraic nodes, and recorded powers."""
from types import SimpleNamespace

import numpy as np
import pytest

from thermca import (Asm, Cube, Surf, Model, Solid, LPPart, FEPart, CondLink,
                     FilmLink, BoundNode, StatNode, HeatSource, Network, Node)
from thermca.lpm.lp_io import film_marg_series
from thermca.tests.test_mesh import mesh


def assembly():
    with Asm() as asm:
        block = Cube(width_div=2)
        Surf(name='contact', faces=[block.face.top, block.face.left])
    return asm


def material():
    return Solid(condy=[[0., 100.], [1., 3.]], dens=1.,
                 spec_heat=[[0., 100.], [1., 2.]])


@pytest.mark.parametrize('callable_joint', [False, True])
@pytest.mark.parametrize('other_material_variable', [False, True])
def test_lp_joint_is_repeatable_and_conservative(callable_joint, other_material_variable):
    with Model() as model:
        a = LPPart(asm=assembly(), matl=material(), temp_dependent=True)
        b = LPPart(asm=assembly(), matl=material(), temp_dependent=other_material_variable)
        CondLink(a.surf.contact, b.surf.contact,
                 cond=(lambda a, b, m: 1.) if callable_joint else 1.)
    net = Network(model)
    temperatures = [np.array([20., 60.]), np.array([70., 90.])]
    first = None
    for _ in range(4):
        nt = net.init_temp.copy()
        for io, temp in zip(net._lp_ios, temperatures):
            nt[io.surf_net_idxs] = io.C_marg.T @ temp
        net._set_time_dependent_properties(0., nt, temperatures, [], [])
        net._update_lp_link_temperatures(nt, temperatures)
        powers, margins, conductances = [], [], []
        for io, temp in zip(net._lp_ios, temperatures):
            margin = -io.lp_sys.L.data[io.lp_sys.surf_to_marg_data_idxs[0]].sum()
            margins.append(margin)
            conductances.append(io.L_film_margs[:, 0].sum())
            rate = io.M_inv.data * (io.L_film_margs @ io.link_temps) - io.A @ temp
            powers.append(io.lp_sys.M_diag @ rate)
        expected = 1. / (1. + 1. / margins[0] + 1. / margins[1])
        np.testing.assert_allclose(conductances, expected, rtol=1e-14)
        np.testing.assert_allclose(sum(powers), 0., atol=1e-10)
        if first is not None:
            np.testing.assert_array_equal(conductances, first)
        first = conductances


def test_lp_joint_zero_and_restored_conductance():
    control = [1.]
    with Model() as model:
        a = LPPart(asm=assembly(), matl=material(), temp_dependent=True)
        b = LPPart(asm=assembly(), matl=material())
        CondLink(a.surf.contact, b.surf.contact, cond=lambda a, b, m: control[0])
    net = Network(model)
    temperatures = [np.array([20., 60.]), np.array([70., 90.])]
    original = None
    for conductance in (1., 0., 1.):
        control[0] = conductance
        nt = net.init_temp.copy()
        for io, temp in zip(net._lp_ios, temperatures):
            nt[io.surf_net_idxs] = io.C_marg.T @ temp
        net._set_time_dependent_properties(0., nt, temperatures, [], [])
        columns = [io.L_film_margs.copy() for io in net._lp_ios]
        if original is None:
            original = columns
        elif conductance == 0.:
            for column in columns:
                np.testing.assert_array_equal(column, 0.)
        else:
            for column, expected in zip(columns, original):
                np.testing.assert_array_equal(column, expected)


@pytest.mark.parametrize('method', ['RK45', 'LSODA'])
def test_lp_joint_conserves_enthalpy_with_changing_properties(method):
    with Model() as model:
        a = LPPart(asm=assembly(), matl=material(), temp_dependent=True, init_temp=90.)
        b = LPPart(asm=assembly(), matl=material(), temp_dependent=True, init_temp=10.)
        CondLink(a.surf.contact, b.surf.contact, cond=lambda a, b, m: 1.+(a+b)/100.)
    net = Network(model)
    result = net.sim((0., 2.), method=method, rel_tol=1e-9, abs_tol=1e-11, progress_bar=False)
    states = result._data.io_temps.view(result._data.io_temp_dt).reshape(-1)['lp']
    energy = sum((states[str(i)]+.005*states[str(i)]**2) @ io.lp_sys.Mx_diag
                 for i, io in enumerate(net._lp_ios))
    np.testing.assert_allclose(energy, energy[0], rtol=1e-8)


@pytest.mark.parametrize('method', ['RK23', 'RK45', 'LSODA'])
def test_nonlinear_stationary_temperature_and_coefficient_agree(method):
    with Model() as model:
        fe = FEPart(mesh=mesh, matl=material(), temp_dependent=True,
                    init_temp=100., lump_cond_meth=None, name='fe')
        stat = StatNode()
        bound = BoundNode(temp=0.)
        joint = CondLink(fe.surf.bottom, stat, cond=lambda a, b, m: 1.+b/100.)
        CondLink(stat, bound, cond=1.)
    result = Network(model).sim((0., .1), method=method, rel_tol=1e-8, progress_bar=False)
    t_fe = result[fe.surf.bottom].temp()
    expected = (np.sqrt((200.-t_fe)**2+400.*t_fe)-(200.-t_fe))/2.
    np.testing.assert_allclose(result[stat].temp(), expected, atol=1e-9, rtol=1e-10)
    np.testing.assert_allclose(result[joint].cond(), 1.+expected/100., atol=1e-11)


def test_nonconvergent_stationary_heat_source_raises():
    with Model() as model:
        stat = StatNode()
        boundary = BoundNode(temp=0.)
        CondLink(stat, boundary, cond=1.)
        CondLink(Node(capy=1.), boundary, cond=1.)
        HeatSource(stat, heat=lambda t: t+1.)  # T = T+1 has no solution.
    with pytest.raises(RuntimeError, match='stationary temperatures did not converge'):
        Network(model).sim((0., 1.), progress_bar=False)


@pytest.mark.parametrize('reverse', [False, True])
def test_saved_heat_uses_each_states_material_and_film(reverse):
    with Model() as model:
        fe = FEPart(mesh=mesh, matl=material(), temp_dependent=True,
                    init_temp=90., lump_cond_meth=None, name='fe')
        lp = LPPart(asm=assembly(), matl=material(), temp_dependent=True)
        ends = (lp.surf.contact, fe.surf.bottom) if reverse else (fe.surf.bottom, lp.surf.contact)
        link = FilmLink(*ends, film=lambda a, b, m: 1.+(a+b)/200.)
    net = Network(model)
    result = net.sim((0., .3), method='LSODA', rel_tol=1e-9, progress_bar=False)
    data = result._data
    states = data.io_temps.view(data.io_temp_dt).reshape(-1)['lp']['0']
    io = net._lp_ios[0]
    system = io.lp_sys
    # Reassemble from saved material matrices and physical joint coefficients,
    # independently of the live cache and the new recorded-power values.
    saved = SimpleNamespace(dof=system.dof, surf_face_areas=system.surf_face_areas,
                            surf_to_marg_data_idxs=system.surf_to_marg_data_idxs,
                            marg_dof_idxs=system.marg_dof_idxs)
    expected = []
    src, dst = io.link_self_net_idxs[0], io.link_elem_net_idxs[0]
    for i, temp in enumerate(states):
        saved.L = data.lp_Lss[i][0]
        films = np.array([data.net_clean_conds[i, src, dst] / system.surf_areas[0]])
        weights = film_marg_series(saved, films, np.array([0]))[:, 0]
        power = weights @ (data.net_temps[i, dst]-temp)
        expected.append(-power if reverse else power)
    np.testing.assert_allclose(result[link].heat(), expected, rtol=1e-12, atol=1e-11)
    # The plotting matrix and API must use the same sign and saved values.
    i0, i1 = net.elem_idx[link.elem0][0], net.elem_idx[link.elem1][0]
    matrix_values = [data.net_heats[i, i0, i1] for i in range(len(data.times))]
    np.testing.assert_allclose(matrix_values, expected, rtol=1e-12, atol=1e-11)
