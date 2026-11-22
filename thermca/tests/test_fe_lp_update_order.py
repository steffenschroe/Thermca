"""Boundary input ordering and variable full/reduced FE-to-LP coupling."""
import numpy as np
import pytest

from thermca import (Model, Solid, FEPart, StatNode, BoundNode, CondLink,
                     Network, Asm, Cube, Surf, LPPart)
from thermca.tests.test_mesh import mesh


@pytest.mark.parametrize('mor_dof', [None, 2])
def test_fe_input_uses_solved_stationary_temperature(monkeypatch, mor_dof):
    with Model() as model:
        fe = FEPart(mesh=mesh, matl=Solid(condy=1., dens=1., spec_heat=1.),
                    init_temp=100., lump_cond_meth=None, name='fe', mor_dof=mor_dof)
        stat = StatNode()
        ambient = BoundNode(temp=0.)
        CondLink(fe.surf.bottom, stat, cond=1.)
        CondLink(stat, ambient, cond=1.)
    net = Network(model)
    io = net.fe_part_to_io[fe]
    update = net._update_fe_link_temperatures
    checks = []
    def check(net_temp, lp_temp):
        update(net_temp, lp_temp)
        # Equal conductances and no stationary-node heat source imply the
        # arithmetic mean, including on the very first state evaluation.
        expected = net_temp[net.elem_idx[fe.surf.bottom][0]] / 2.
        np.testing.assert_allclose(io.link_temps[0], expected, rtol=1e-12, atol=1e-12)
        checks.append(expected)
    monkeypatch.setattr(net, '_update_fe_link_temperatures', check)
    net.sim((0., .1), method='LSODA', rel_tol=1e-8, progress_bar=False)
    assert checks and checks[0] > 0.


@pytest.mark.parametrize('name', ['', 'lp'])
@pytest.mark.parametrize('temp_dependent', [False, True])
def test_lp_material_preparation_uses_flag_not_name(name, temp_dependent):
    with Asm() as asm:
        block = Cube(width_div=2)
        Surf(name='contact', faces=[block.face.top])
    with Model() as model:
        lp = LPPart(asm=asm, matl=Solid(condy=[[0., 100.], [1., 3.]], dens=1., spec_heat=1.),
                    temp_dependent=temp_dependent, name=name)
        ambient = BoundNode(temp=100.)
        CondLink(lp.surf.contact, ambient, cond=1.)
    net = Network(model)
    system = net._lp_ios[0].lp_sys
    assert system.name == name
    assert hasattr(system, 'Lx_base_coo') == temp_dependent
    net.sim((0., .1), method='LSODA', progress_bar=False)


@pytest.mark.parametrize('mor_dof', [None, 2])
def test_variable_fe_lp_interface_balances_heat(monkeypatch, mor_dof):
    with Asm() as asm:
        block = Cube(width_div=2)
        Surf(name='contact', faces=[block.face.top, block.face.left])
    with Model() as model:
        fe = FEPart(mesh=mesh, matl=Solid(condy=1., dens=1., spec_heat=1.),
                    init_temp=100., lump_cond_meth=None, name='fe', mor_dof=mor_dof)
        lp = LPPart(asm=asm, matl=Solid(condy=[[0., 100.], [1., 3.]], dens=1., spec_heat=1.),
                    temp_dependent=True)
        CondLink(fe.surf.bottom, lp.surf.contact, cond=lambda a, b, m: 1.+a/100.)
    net = Network(model)
    fe_io, lp_io = net.fe_part_to_io[fe], net._lp_ios[0]
    update = net._update_fe_link_temperatures
    conductances = []
    def check(net_temp, lp_temp):
        update(net_temp, lp_temp)
        t_fe = net_temp[fe_io.link_self_net_idxs[0]]
        g_fe = fe_io.films[0] * fe_io.fe_sys.surf_areas[fe_io.film_surf_idxs[0]]
        q_fe = g_fe * (t_fe-fe_io.link_temps[0])
        q_lp = np.sum(lp_io.L_film_margs[:, 0]*(t_fe-lp_temp[0]))
        np.testing.assert_allclose(q_fe, q_lp, rtol=1e-12, atol=1e-12)
        conductances.append(g_fe)
    monkeypatch.setattr(net, '_update_fe_link_temperatures', check)
    net.sim((0., 2.), method='LSODA', rel_tol=1e-8, progress_bar=False)
    assert np.ptp(conductances) > 1e-4


def test_fe_conductance_tracks_multiple_lp_updates():
    """A later unchanged LP update must not hide a preceding changed joint."""
    with Asm() as asm:
        block = Cube(width_div=2)
        Surf(name='contact', faces=[block.face.top, block.face.left])
    with Model() as model:
        fe = FEPart(mesh=mesh, matl=Solid(condy=1., dens=1., spec_heat=1.),
                    lump_cond_meth=None, name='fe')
        lp = LPPart(asm=asm, matl=Solid(condy=[[0., 100.], [1., 3.]],
                                       dens=1., spec_heat=1.), temp_dependent=True)
        CondLink(fe.surf.bottom, lp.surf.contact, cond=lambda a, b, m: 1.)
    net = Network(model)
    fe_io, lp_io = net.fe_part_to_io[fe], net._lp_ios[0]
    area = fe_io.fe_sys.surf_areas[fe_io.film_surf_idxs[0]]
    for temperature, film in [(0., 4.), (0., 0.), (80., 2.)]:
        lp_io.update_material_properties(np.full(lp_io.lp_sys.dof, temperature))
        lp_io.films[:] = film
        lp_io.update_state_matrix()
        lp_io.update_state_matrix()  # Nothing changes on this second update.
        net._update_fe_lp_conductances()
        np.testing.assert_allclose(fe_io.films[0]*area,
                                   lp_io.L_film_margs[:, 0].sum(), rtol=1e-15)
