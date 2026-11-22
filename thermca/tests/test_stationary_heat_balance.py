"""Stationary nodes must balance physical interface powers, even at zero film."""
import numpy as np
import pytest
from thermca import (Model, Node, BoundNode, StatNode, HeatSource, CondLink,
                     FilmLink, LPPart, Network, Asm, Cube, Surf)
from thermca.tests.test_coupling_consistency import assembly, material


@pytest.mark.parametrize('callable_link', [False, True])
@pytest.mark.parametrize('power', [1., 1e-12])
def test_isolated_stationary_heat_source_is_rejected(callable_link, power):
    with Model() as model:
        stat = StatNode()
        sink = BoundNode(temp=0.)
        CondLink(Node(capy=1.), sink, cond=1.)
        CondLink(stat, sink, cond=(lambda a, b, m: 0.) if callable_link else 0.)
        HeatSource(stat, heat=power)
    with pytest.raises(RuntimeError, match='[Ss]tationary'):
        Network(model).sim((0., .01), method='LSODA', progress_bar=False)


@pytest.mark.parametrize('method', ['RK45', 'LSODA'])
def test_joint_can_open_from_zero_initial_conductance(method):
    with Model() as model:
        stat = StatNode()
        sink = BoundNode(temp=0.)
        CondLink(Node(capy=1.), sink, cond=1.)
        link = CondLink(stat, sink, cond=lambda a, b, m: (a/100.)**2)
        HeatSource(stat, heat=1.)
    net = Network(model)
    result = net.sim((0., .01), method=method, progress_bar=False)
    # 1 W = (T/100)^2 * T, including the initial saved state.
    np.testing.assert_allclose(result[stat].temp(), 10000.**(1./3.), rtol=1e-10)
    np.testing.assert_allclose(result[link].heat(), 1., atol=1e-9)
    repeated = net.sim((0., .01), method=method, progress_bar=False)
    np.testing.assert_array_equal(result[stat].temp(), repeated[stat].temp())


@pytest.mark.parametrize('callable_link', [False, True])
@pytest.mark.parametrize('method', ['RK45', 'LSODA'])
def test_lp_stationary_node_balances_actual_interface_heat(callable_link, method):
    with Model() as model:
        lp = LPPart(asm=assembly(), matl=material(), temp_dependent=True, init_temp=90.)
        stat = StatNode()
        sink = BoundNode(temp=0.)
        incoming = CondLink(lp.surf.contact, stat,
                            cond=(lambda a, b, m: 1.+b/100.) if callable_link else 1.)
        outgoing = CondLink(stat, sink, cond=1.)
    result = Network(model).sim((0., 2.), method=method, rel_tol=1e-9, progress_bar=False)
    np.testing.assert_allclose(result[incoming].heat(), result[outgoing].heat(),
                               atol=1e-9, rtol=1e-10)


@pytest.mark.parametrize('link_type', [CondLink, FilmLink])
def test_link_within_one_lp_part_is_not_supported(link_type):
    with Asm() as asm:
        block = Cube()
        Surf(name='contact', faces=[block.face.left])
        Surf(name='right', faces=[block.face.right])
    with Model():
        lp = LPPart(asm=asm, matl=material(), temp_dependent=True)
        # Both public link constructors must reject the unsupported topology.
        with pytest.raises(ValueError, match='same LP part.*not supported'):
            link_type(lp.surf.contact, lp.surf.right, 1.)


@pytest.mark.parametrize('power', [1e-20, 1e-10, 1., 1e12])
@pytest.mark.parametrize('method', ['RK45', 'LSODA'])
def test_stationary_equilibrium_is_independent_of_power_scale(power, method):
    with Model() as model:
        stat = StatNode()
        sink = BoundNode(temp=0.)
        CondLink(Node(capy=1.), sink, cond=1.)
        link = CondLink(stat, sink, cond=lambda a, b, m: power*(1e-12+a**2))
        HeatSource(stat, heat=power)
    result = Network(model).sim((0., .01), method=method, progress_bar=False)
    # Every scale gives T^3 + 1e-12*T = 1. A watt-valued absolute
    # residual floor must not allow a wholly unbalanced small-power case.
    np.testing.assert_allclose(result[stat].temp(), 1., rtol=1e-10)
    np.testing.assert_allclose(result[link].heat()/power, 1., rtol=1e-10, atol=0.)


def test_stationary_equations_are_scaled_individually():
    with Model() as model:
        sink = BoundNode(temp=0.)
        CondLink(Node(capy=1.), sink, cond=1.)
        nodes, links = [], []
        powers = [1e-20, 1e12]
        for power in powers:
            stat = StatNode()
            nodes.append(stat)
            links.append(CondLink(stat, sink, cond=lambda a, b, m, p=power: p*(1e-12+a**2)))
            HeatSource(stat, heat=power)
    result = Network(model).sim((0., .01), progress_bar=False)
    for stat, link, power in zip(nodes, links, powers):
        np.testing.assert_allclose(result[stat].temp(), 1., rtol=1e-10)
        np.testing.assert_allclose(result[link].heat()/power, 1., rtol=1e-10, atol=0.)


@pytest.mark.parametrize('kind', ['empty', 'boundaries', 'stationary', 'zero_capacity'])
def test_network_without_thermal_capacity_is_rejected(kind):
    with Model() as model:
        if kind != 'empty':
            sink = BoundNode(temp=0.)
            if kind == 'stationary':
                stat = StatNode()
                CondLink(stat, sink, cond=lambda a, b, m: 1.+a/100.)
                HeatSource(stat, heat=1.)
            elif kind == 'zero_capacity':
                CondLink(Node(capy=0.), sink, cond=1.)
    with pytest.raises(ValueError, match='Networks without thermal capacities are not supported'):
        Network(model)
