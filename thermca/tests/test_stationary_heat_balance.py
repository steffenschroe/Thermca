"""Stationary nodes must balance physical interface powers, even at zero film."""

import numpy as np
import pytest
from thermca import (
    Model,
    Node,
    MatlNode,
    Solid,
    BoundNode,
    StatNode,
    HeatSource,
    CondLink,
    FilmLink,
    LPPart,
    Network,
    Asm,
    Cube,
    Surf,
)
from thermca.tests.test_coupling_consistency import assembly, material


@pytest.mark.parametrize('callable_link', [False, True])
@pytest.mark.parametrize('power', [1.0, 1e-12])
def test_isolated_stationary_heat_source_is_rejected(callable_link, power):
    with Model() as model:
        stat = StatNode()
        sink = BoundNode(temp=0.0)
        CondLink(Node(capy=1.0), sink, cond=1.0)
        CondLink(stat, sink, cond=(lambda a, b, m: 0.0) if callable_link else 0.0)
        HeatSource(stat, heat=power)
    with pytest.raises(RuntimeError, match='[Ss]tationary'):
        Network(model).sim((0.0, 0.01), method='LSODA', progress_bar=False)


@pytest.mark.parametrize('method', ['RK45', 'LSODA'])
def test_joint_can_open_from_zero_initial_conductance(method):
    with Model() as model:
        stat = StatNode()
        sink = BoundNode(temp=0.0)
        CondLink(Node(capy=1.0), sink, cond=1.0)
        link = CondLink(stat, sink, cond=lambda a, b, m: (a / 100.0) ** 2)
        HeatSource(stat, heat=1.0)
    net = Network(model)
    result = net.sim((0.0, 0.01), method=method, progress_bar=False)
    # 1 W = (T/100)^2 * T, including the initial saved state.
    np.testing.assert_allclose(result[stat].temp(), 10000.0 ** (1.0 / 3.0), rtol=1e-10)
    np.testing.assert_allclose(result[link].heat(), 1.0, atol=1e-9)
    repeated = net.sim((0.0, 0.01), method=method, progress_bar=False)
    np.testing.assert_array_equal(result[stat].temp(), repeated[stat].temp())


@pytest.mark.parametrize('callable_link', [False, True])
@pytest.mark.parametrize('method', ['RK45', 'LSODA'])
def test_lp_stationary_node_balances_actual_interface_heat(callable_link, method):
    with Model() as model:
        lp = LPPart(
            asm=assembly(), matl=material(), temp_dependent=True, init_temp=90.0
        )
        stat = StatNode()
        sink = BoundNode(temp=0.0)
        incoming = CondLink(
            lp.surf.contact,
            stat,
            cond=(lambda a, b, m: 1.0 + b / 100.0) if callable_link else 1.0,
        )
        outgoing = CondLink(stat, sink, cond=1.0)
    result = Network(model).sim(
        (0.0, 2.0), method=method, rel_tol=1e-9, progress_bar=False
    )
    np.testing.assert_allclose(
        result[incoming].heat(), result[outgoing].heat(), atol=1e-9, rtol=1e-10
    )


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
            link_type(lp.surf.contact, lp.surf.right, 1.0)


@pytest.mark.parametrize('power', [1e-20, 1e-10, 1.0, 1e12])
@pytest.mark.parametrize('method', ['RK45', 'LSODA'])
def test_stationary_equilibrium_is_independent_of_power_scale(power, method):
    with Model() as model:
        stat = StatNode()
        sink = BoundNode(temp=0.0)
        CondLink(Node(capy=1.0), sink, cond=1.0)
        link = CondLink(stat, sink, cond=lambda a, b, m: power * (1e-12 + a**2))
        HeatSource(stat, heat=power)
    result = Network(model).sim((0.0, 0.01), method=method, progress_bar=False)
    # Every scale gives T^3 + 1e-12*T = 1. A watt-valued absolute
    # residual floor must not allow a wholly unbalanced small-power case.
    np.testing.assert_allclose(result[stat].temp(), 1.0, rtol=1e-10)
    np.testing.assert_allclose(result[link].heat() / power, 1.0, rtol=1e-10, atol=0.0)


def test_stationary_equations_are_scaled_individually():
    with Model() as model:
        sink = BoundNode(temp=0.0)
        CondLink(Node(capy=1.0), sink, cond=1.0)
        nodes, links = [], []
        powers = [1e-20, 1e12]
        for power in powers:
            stat = StatNode()
            nodes.append(stat)
            links.append(
                CondLink(stat, sink, cond=lambda a, b, m, p=power: p * (1e-12 + a**2))
            )
            HeatSource(stat, heat=power)
    result = Network(model).sim((0.0, 0.01), progress_bar=False)
    for stat, link, power in zip(nodes, links, powers):
        np.testing.assert_allclose(result[stat].temp(), 1.0, rtol=1e-10)
        np.testing.assert_allclose(
            result[link].heat() / power, 1.0, rtol=1e-10, atol=0.0
        )


def test_initial_power_scale_cannot_hide_missing_equilibrium():
    with Model() as model:
        stat = StatNode()
        sink = BoundNode(temp=0.0)
        CondLink(Node(capy=1.0), sink, cond=1.0)
        CondLink(stat, sink, cond=1.0)
        # After subtracting conducted heat, at least 1 W always remains.
        HeatSource(stat, heat=lambda t: t + 1.0 + 1e14 * np.exp(np.clip(-t, -700, 600)))
    with pytest.raises(RuntimeError, match='physical heat balance'):
        Network(model).sim((0.0, 0.01), method='LSODA', progress_bar=False)


@pytest.mark.parametrize('boundary', [20.0, lambda: 20.0])
def test_stationary_source_starts_in_neighbor_temperature_domain(boundary):
    from math import log

    with Model() as model:
        stat = StatNode()
        sink = BoundNode(temp=boundary)
        CondLink(Node(capy=1.0), sink, cond=1.0)
        CondLink(stat, sink, cond=1.0)
        HeatSource(stat, heat=log)
    result = Network(model).sim((0.0, 0.01), method='LSODA', progress_bar=False)
    t = result[stat].temp()
    np.testing.assert_allclose(t - 20.0, np.log(t), atol=1e-11)


@pytest.mark.parametrize(
    'conductance', [1e16, lambda t, b, m: 1e16 * (1.0 + 0.001 * (t - 100.0))]
)
def test_stationary_temperature_precision_cannot_hide_entire_load(conductance):
    with Model() as model:
        stat = StatNode()
        sink = BoundNode(temp=100.0)
        CondLink(Node(capy=1.0), sink, cond=1.0)
        CondLink(stat, sink, cond=conductance)
        HeatSource(stat, heat=1.0)
    with pytest.raises(RuntimeError, match='floating-point temperature precision'):
        Network(model).sim((0.0, 0.01), method='LSODA', progress_bar=False)


def test_stationary_film_retries_with_an_admissible_neighbor():
    def film(wall, air, matl):
        if np.any(air <= 0.0):
            raise ValueError('Film requires positive air temperature.')
        return 5.0 + 0.01 * air

    with Model() as model:
        lp = LPPart(asm=assembly(), matl=material(), init_temp=20.0)
        stat = StatNode()
        joint = FilmLink(lp.surf.contact, stat, film)
        loss = CondLink(stat, BoundNode(temp=-30.0), cond=1e-6)
    result = Network(model).sim((0.0, 0.01), method='LSODA', progress_bar=False)
    assert np.all(result[stat].temp() > 19.9)
    np.testing.assert_allclose(result[joint].heat(), result[loss].heat(), atol=1e-12)


def test_isolated_temperature_dependent_source_has_representable_root_bracket():
    with Model() as model:
        stat = StatNode()
        CondLink(Node(capy=1.0), BoundNode(temp=1.0), cond=1.0)
        HeatSource(stat, heat=lambda t: 2.0 - t * t)
    result = Network(model).sim((0.0, 0.01), method='LSODA', progress_bar=False)
    np.testing.assert_allclose(abs(result[stat].temp()), np.sqrt(2.0), rtol=2e-16)


@pytest.mark.parametrize('kind', ['empty', 'boundaries', 'stationary'])
def test_network_without_thermal_capacity_is_rejected(kind):
    with Model() as model:
        if kind != 'empty':
            sink = BoundNode(temp=0.0)
            if kind == 'stationary':
                stat = StatNode()
                CondLink(stat, sink, cond=lambda a, b, m: 1.0 + a / 100.0)
                HeatSource(stat, heat=1.0)
    with pytest.raises(
        ValueError, match='Networks without thermal capacities are not supported'
    ):
        Network(model)


@pytest.mark.parametrize('bad', [0., -1., np.nan, np.inf, -np.inf])
def test_bad_capacity_rejected_before_registration_and_after_mutation(bad):
    with Model() as model:
        Node(1.)
        with pytest.raises(ValueError, match='capy'):
            Node(bad)
        other = Node(2.)
    Network(model)
    other.capy = bad
    with pytest.raises(ValueError, match='Dynamic thermal capacities'):
        Network(model)


def test_material_capacity_cannot_be_masked_by_another_node():
    with Model() as model:
        Node(1.)
        MatlNode(1., Solid(condy=1., dens=1., spec_heat=-1.))
    with pytest.raises(ValueError, match='Dynamic thermal capacities'):
        Network(model)


def test_temperature_dependent_capacity_checked_before_inversion():
    matl = Solid(condy=1., dens=1., spec_heat=[[0., 1.], [1., 0.]])
    with Model() as model:
        node = MatlNode(1., matl, temp_dependent=True)
    net = Network(model)
    temps = net.init_temp.copy()
    temps[net.elem_idx[node]] = 1.
    with pytest.raises(ValueError, match='Dynamic thermal capacities'):
        net._set_time_dependent_properties(0., temps, [], [], [])
