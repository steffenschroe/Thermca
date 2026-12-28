"""Conservative LP joints, nonlinear algebraic nodes, and recorded powers."""
from types import SimpleNamespace

import numpy as np
import pytest

from thermca import (Assembly, Cube, Surface, Model, Solid, LPPart, FEPart, ConductanceLink,
                     FilmLink, FlowLink, MaterialNode, BoundaryNode, StationaryNode, HeatSource,
                     Network, Node)
from thermca._lpm._lp_io import film_marg_series
from thermca.tests.test_mesh import mesh


def assembly():
    with Assembly() as asm:
        block = Cube(width_divisions=2)
        Surface(name='contact', faces=[block.face.top, block.face.left])
    return asm


def material():
    return Solid(conductivity=[[0., 100.], [1., 3.]], density=1.,
                 specific_heat=[[0., 100.], [1., 2.]])


@pytest.mark.parametrize('callable_joint', [False, True])
@pytest.mark.parametrize('other_material_variable', [False, True])
def test_lp_joint_is_repeatable_and_conservative(callable_joint, other_material_variable):
    with Model() as model:
        a = LPPart(assembly=assembly(), material=material(), temperature_dependent=True)
        b = LPPart(assembly=assembly(), material=material(), temperature_dependent=other_material_variable)
        ConductanceLink(a.surface.contact, b.surface.contact,
                 conductance=(lambda a, b, m: 1.) if callable_joint else 1.)
    net = Network(model)
    temperatures = [np.array([20., 60.]), np.array([70., 90.])]
    first = None
    for _ in range(4):
        nt = net.init_temp.copy()
        for io, temperature in zip(net._lp_ios, temperatures):
            nt[io.surf_net_idxs] = io.C_marg.T @ temperature
        net._set_time_dependent_properties(0., nt, temperatures, [], [])
        net._update_lp_link_temperatures(nt, temperatures)
        powers, margins, conductances = [], [], []
        for io, temperature in zip(net._lp_ios, temperatures):
            margin = -io.lp_sys.L.data[io.lp_sys.surf_to_marg_data_idxs[0]].sum()
            margins.append(margin)
            conductances.append(io.L_film_margs[:, 0].sum())
            rate = io.M_inv.data * (io.L_film_margs @ io.link_temps) - io.A @ temperature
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
        a = LPPart(assembly=assembly(), material=material(), temperature_dependent=True)
        b = LPPart(assembly=assembly(), material=material())
        ConductanceLink(a.surface.contact, b.surface.contact, conductance=lambda a, b, m: control[0])
    net = Network(model)
    temperatures = [np.array([20., 60.]), np.array([70., 90.])]
    original = None
    for conductance in (1., 0., 1.):
        control[0] = conductance
        nt = net.init_temp.copy()
        for io, temperature in zip(net._lp_ios, temperatures):
            nt[io.surf_net_idxs] = io.C_marg.T @ temperature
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
        a = LPPart(assembly=assembly(), material=material(), temperature_dependent=True, initial_temperature=90.)
        b = LPPart(assembly=assembly(), material=material(), temperature_dependent=True, initial_temperature=10.)
        ConductanceLink(a.surface.contact, b.surface.contact, conductance=lambda a, b, m: 1.+(a+b)/100.)
    net = Network(model)
    result = net.simulate((0., 2.), method=method, relative_tolerance=1e-9, absolute_tolerance=1e-11, progress_bar=False)
    states = result._data.io_temps.view(result._data.io_temp_dt).reshape(-1)['lp']
    energy = sum((states[str(i)]+.005*states[str(i)]**2) @ io.lp_sys.Mx_diag
                 for i, io in enumerate(net._lp_ios))
    np.testing.assert_allclose(energy, energy[0], rtol=1e-8)


@pytest.mark.parametrize('method', ['RK23', 'RK45', 'LSODA'])
def test_nonlinear_stationary_temperature_and_coefficient_agree(method):
    with Model() as model:
        fe = FEPart(mesh=mesh, material=material(), temperature_dependent=True,
                    initial_temperature=100., name='fe')
        stat = StationaryNode()
        bound = BoundaryNode(temperature=0.)
        joint = ConductanceLink(fe.surface.bottom, stat, conductance=lambda a, b, m: 1.+b/100.)
        ConductanceLink(stat, bound, conductance=1.)
    result = Network(model).simulate((0., .1), method=method, relative_tolerance=1e-8, progress_bar=False)
    t_fe = result[fe.surface.bottom].temperature()
    expected = (np.sqrt((200.-t_fe)**2+400.*t_fe)-(200.-t_fe))/2.
    np.testing.assert_allclose(result[stat].temperature(), expected, atol=1e-9, rtol=1e-10)
    np.testing.assert_allclose(result[joint].conductance(), 1.+expected/100., atol=1e-11)


def test_nonconvergent_stationary_heat_source_raises():
    with Model() as model:
        stat = StationaryNode()
        boundary = BoundaryNode(temperature=0.)
        ConductanceLink(stat, boundary, conductance=1.)
        ConductanceLink(Node(capacity=1.), boundary, conductance=1.)
        HeatSource(stat, heat=lambda t: t+1.)  # T = T+1 has no solution.
    with pytest.raises(RuntimeError, match='stationary temperatures did not converge'):
        Network(model).simulate((0., 1.), progress_bar=False)


@pytest.mark.parametrize('reverse', [False, True])
def test_saved_heat_uses_each_states_material_and_film(reverse):
    with Model() as model:
        fe = FEPart(mesh=mesh, material=material(), temperature_dependent=True,
                    initial_temperature=90., name='fe')
        lp = LPPart(assembly=assembly(), material=material(), temperature_dependent=True)
        ends = (lp.surface.contact, fe.surface.bottom) if reverse else (fe.surface.bottom, lp.surface.contact)
        link = FilmLink(*ends, film=lambda a, b, m: 1.+(a+b)/200.)
    net = Network(model)
    result = net.simulate((0., .3), method='LSODA', relative_tolerance=1e-9, progress_bar=False)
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
    clean_conds = data.net_clean_conds.gather([src], [dst])[:, 0]
    effective_conds = data.net_conds.gather([src], [dst])[:, 0]
    assert data.net_conds.topology is data.net_clean_conds.topology
    expected_conds = (1. + (data.net_temps[:, src] + data.net_temps[:, dst])/200.) * net.link_areas(link)
    np.testing.assert_allclose(clean_conds, expected_conds)
    np.testing.assert_array_equal(result[link].conductance(), clean_conds)
    assert data.net_clean_conds.values.shape == (len(data.times), net.clean_run_cond.nnz)
    for i, (temperature, conductance) in enumerate(zip(states, clean_conds)):
        saved.L = data.lp_Lss[i][0]
        films = np.array([conductance / system.surf_areas[0]])
        weights = film_marg_series(saved, films, np.array([0]))[:, 0]
        np.testing.assert_allclose(effective_conds[i], weights.sum())
        power = weights @ (data.net_temps[i, dst]-temperature)
        expected.append(-power if reverse else power)
    np.testing.assert_allclose(result[link].heat(), expected, rtol=1e-12, atol=1e-11)
    # The plotting matrix and API must use the same sign and saved values.
    i0, i1 = net.elem_idx[link.element0][0], net.elem_idx[link.element1][0]
    assert data.net_heats.topology is data.net_conds.topology
    matrix_values = data.net_heats.gather([i0], [i1])[:, 0]
    np.testing.assert_allclose(matrix_values, expected, rtol=1e-12, atol=1e-11)
    np.testing.assert_array_equal(data.net_heats.gather([i1], [i0])[:, 0], -matrix_values)


def test_csr_history_gathers_directed_pairs_and_missing_entries():
    from scipy.sparse import csr_matrix
    from thermca._resultdata import _CSRHistory, _CSRTopology

    topology = csr_matrix(([0., 3.], ([0, 1], [1, 0])), shape=(3, 3))
    history = _CSRHistory(_CSRTopology(topology), np.array([[0., 3.], [5., 7.]]))
    np.testing.assert_array_equal(
        history.gather([0, 1, 2, 0], [1, 0, 1, 1]),
        [[0., 3., 0., 0.], [5., 7., 0., 5.]],
    )
    assert history.gather([], []).shape == (2, 0)


def test_effective_history_preserves_directed_flow_and_plot_filter():
    from thermca.lib import fluids
    from thermca._plot._result import _get_net_para_idxs

    with Model() as model:
        dest = MaterialNode(volume=1., material=fluids.air, initial_temperature=20.)
        src = MaterialNode(volume=1., material=fluids.air, initial_temperature=30.)
        flow = FlowLink(dest, src, volume_flow=.01)
        boundary = BoundaryNode(temperature=20.)
        ConductanceLink(dest, boundary, conductance=1.)
    net = Network(model)
    result = net.simulate((0., .1), method='LSODA', progress_bar=False)
    data = result._data
    row, col = net.elem_idx[dest], net.elem_idx[src]
    conductance = .01 * np.mean(fluids.air.interpolate_volumetric_capacity([20., 30.]))
    np.testing.assert_allclose(data.net_conds.gather(row, col), conductance)
    np.testing.assert_allclose(result[flow].conductance(), conductance)
    np.testing.assert_array_equal(data.net_conds.gather(col, row), 0.)
    np.testing.assert_allclose(
        result[flow].heat(), conductance * (result[dest].temperature() - result[src].temperature())
    )
    symmetric, directed, *_ = _get_net_para_idxs(data)
    boundary_idx = net.elem_idx[boundary]
    for rows, cols in symmetric:
        np.testing.assert_array_equal(rows, np.maximum(row, boundary_idx))
        np.testing.assert_array_equal(cols, np.minimum(row, boundary_idx))
    for rows, cols in directed:
        np.testing.assert_array_equal(rows, row)
        np.testing.assert_array_equal(cols, col)


def test_time_constants_for_connected_and_isolated_nodes():
    with Model() as model:
        connected = Node(capacity=6., initial_temperature=30.)
        ConductanceLink(connected, BoundaryNode(temperature=20.), conductance=2.)
        isolated = Node(capacity=4.)
        stationary = StationaryNode()
    net = Network(model)
    result = net.simulate((0., .1), method='LSODA', progress_bar=False)
    time_consts = result._data.net_time_consts
    np.testing.assert_array_equal(time_consts[:, net.elem_idx[connected]], 3.)
    np.testing.assert_array_equal(time_consts[:, net.elem_idx[isolated]], np.inf)
    np.testing.assert_array_equal(time_consts[:, net.elem_idx[stationary]], 0.)


@pytest.mark.parametrize('reverse', [False, True])
def test_condlink_and_flowlink_cannot_share_endpoints(reverse):
    from thermca.lib import fluids

    with Model() as model:
        dest = MaterialNode(volume=1., material=fluids.air)
        src = MaterialNode(volume=1., material=fluids.air)
        FlowLink(dest, src, .01)
        first, second = (src, dest) if reverse else (dest, src)
        ConductanceLink(first, second, 2.)
    with pytest.raises(ValueError, match='ConductanceLink and a FlowLink'):
        Network(model)


@pytest.mark.parametrize('link_type', [ConductanceLink, FilmLink, FlowLink])
def test_self_links_are_rejected(link_type):
    with Model():
        target = (LPPart(assembly=assembly(), material=material()).surface.contact
                  if link_type is FilmLink else BoundaryNode(temperature=20.))
        with pytest.raises(ValueError, match='Self-links'):
            link_type(target, target, 1.)


def test_lp_joint_plot_powers_match_saved_heat_in_both_directions():
    from thermca._plot._result import get_lp_part_dat

    with Model() as model:
        hot = LPPart(assembly=assembly(), material=material(), initial_temperature=80., temperature_dependent=True)
        cold = LPPart(assembly=assembly(), material=material(), initial_temperature=20., temperature_dependent=True)
        joint = ConductanceLink(hot.surface.contact, cold.surface.contact, lambda a, b, m: 1. + a/100.)
    net = Network(model)
    result = net.simulate((0., .1), method='LSODA', progress_bar=False)
    data = result._data
    for ti in (0, len(data.times) - 1):
        heat = result[joint].heat()[ti]
        assert heat > 0.
        temperatures = data.io_temps[ti].view(data.io_temp_dt)[0]['lp']
        for i, (part, io) in enumerate(zip(net._lp_parts, net._lp_ios)):
            pairs = io.link_elem_net_idxs, io.link_self_net_idxs
            plot = get_lp_part_dat(
                part, io, data.lp_M_diagss[ti][i], data.lp_Lss[ti][i], temperatures[str(i)],
                data.net_clean_conds.gather(*pairs, time_index=ti),
                data.net_conds.gather(*pairs, time_index=ti),
                data.lp_link_temps[ti][i], data.net_heat_srcs[ti], data.net_posns[ti],
            )
            nfaces = len(io.lp_sys.surf_face_areas[0])
            np.testing.assert_allclose(plot[3][-nfaces:].sum(), -heat if part is hot else heat,
                                       rtol=1e-12, atol=1e-12)
