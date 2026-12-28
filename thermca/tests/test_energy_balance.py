import numpy as np
import pytest

from thermca import (BoundaryNode, Component, ConductanceLink, FEPart, FilmLink, FlowLink,
                     FluxSource, HeatSource, Input, LPPart, MaterialNode, Model, Node,
                     Solid, fluids)
from thermca.tests.test_coupling_consistency import assembly
from thermca.tests.test_fe_lumped_properties import two_bodies


def test_component_and_network_signs():
    class Mass(Component):
        def build(self):
            self.node = Node(2.)
            HeatSource(self.node, 3.)

    with Model() as model:
        mass = Mass()
        other = Node(1.)
        link = ConductanceLink(mass.node, other, 1.)
        ConductanceLink(other, BoundaryNode(0.), 1.)
    result = model.validate().simulate((0., 1.), output_interval=.001, relative_tolerance=1e-9,
                                  absolute_tolerance=1e-11, progress_bar=False)
    local = result.energy_balance(mass)
    whole = result.energy_balance()
    assert local.sources[-1] == pytest.approx(3.)
    np.testing.assert_allclose(local.links, -result[link].energy())
    np.testing.assert_allclose(local.stored, result[mass.node].stored_energy())
    np.testing.assert_allclose(local.residual, 0., atol=1e-6)
    np.testing.assert_allclose(whole.residual, 0., atol=1e-6)
    with pytest.raises(ValueError):
        result.energy_balance(Model())


def test_heat_pulse_and_single_sample():
    with Model() as model:
        HeatSource(Node(1.), Input([[0., 0.], [.4, 10.], [.5, 0.]]))
    net = model.validate()
    balance = net.simulate((0., 1.), progress_bar=False).energy_balance()
    assert balance.sources[-1] == pytest.approx(1.)
    np.testing.assert_allclose(balance.residual, 0., atol=1e-12)
    np.testing.assert_array_equal(net.simulate((0., 0.)).energy_balance().residual, [0.])


@pytest.mark.parametrize('kind', ['node', 'lp', 'fe'])
def test_nonuniform_capacity_integral(kind):
    solid = Solid(conductivity=1., density=1., specific_heat=[[0., 1., 10.], [1., 2., 2.]])
    with Model() as model:
        if kind == 'node':
            target = MaterialNode(1., solid, temperature_dependent=True)
            HeatSource(target, 2.)
        else:
            if kind == 'lp':
                part = LPPart(assembly(), solid, temperature_dependent=True)
                target = part.surface.contact
            else:
                part = FEPart(two_bodies(), solid, temperature_dependent=True)
                target = part.surface.top
            FilmLink(target, BoundaryNode(0.), 0.)
            FluxSource(target, 2. / target.area())
    balance = model.validate().simulate((0., 1.), output_interval=.1, relative_tolerance=1e-8,
                                   absolute_tolerance=1e-10, progress_bar=False).energy_balance()
    assert balance.sources[-1] == pytest.approx(2.)
    np.testing.assert_allclose(balance.stored, 2. * balance.time, atol=1e-5)


def test_directed_flow_heats_only_destination():
    with Model() as model:
        cold = MaterialNode(1., fluids.air, initial_temperature=20.)
        hot = MaterialNode(1., fluids.air, initial_temperature=30.)
        flow = FlowLink(cold, hot, .1)
    result = model.validate().simulate((0., 1.), output_interval=.01, progress_bar=False)
    balance = result.energy_balance()
    np.testing.assert_allclose(balance.links, -result[flow].energy())
    assert balance.stored[-1] == pytest.approx(balance.links[-1], rel=1e-5)


@pytest.mark.parametrize('order', [None, 2])
def test_constant_fe_capacity(order):
    with Model() as model:
        part = FEPart(two_bodies(), Solid(conductivity=1., density=3., specific_heat=2.), reduced_degrees_of_freedom=order)
        FilmLink(part.surface.top, BoundaryNode(1.), 1.)
    result = model.validate().simulate((0., .1), progress_bar=False)
    np.testing.assert_allclose(result[part].stored_energy(),
                               6. * part.volume() * result[part].temperature(), atol=1e-12)


@pytest.mark.parametrize('method', ['RK23', 'RK45', 'LSODA'])
def test_energy_tracks_unsampled_pulse(method):
    with Model() as model:
        node = Node(100., initial_temperature=20.)
        HeatSource(node, Input([[0., 0.], [4.1, 1000.], [4.2, 0.]]))
    net = model.validate()
    for times in [[10.], [0., 10.], [0., 4., 5., 10.]]:
        result = net.simulate((0., 10.), output_times=times, method=method, progress_bar=False)
        balance = result.energy_balance()
        assert balance.sources[-1] == pytest.approx(100.)
        assert balance.stored[-1] == pytest.approx(100.)
        np.testing.assert_allclose(balance.residual, 0., atol=1e-8)
    fallback = net.simulate((0., 10.), output_interval=1., energy_tracking=False, progress_bar=False)
    assert fallback.energy_balance().sources[-1] == 0.


@pytest.mark.parametrize('kind', ['lp', 'fe'])
def test_integrate_part_interface(kind):
    solid = Solid(conductivity=1., density=1., specific_heat=1.)
    with Model() as model:
        if kind == 'lp':
            part = LPPart(assembly(), solid)
            port = part.surface.contact
        else:
            part = FEPart(two_bodies(), solid)
            port = part.surface.top
        link = FilmLink(port, BoundaryNode(1.), 1.)
    result = model.validate().simulate((0., .1), output_times=[.1], progress_bar=False)
    assert result[link].energy()[0] < 0.
    np.testing.assert_allclose(result.energy_balance().residual, 0., atol=1e-8)


def test_adaptive_output_tracking_choice():
    with Model() as model:
        node = Node(1.)
        link = ConductanceLink(node, BoundaryNode(1.), 1.)
    net = model.validate()
    for options in [dict(energy_tracking=True), dict(result_stride=11)]:
        result = net.simulate((0., 1.), progress_bar=False, **options)
        np.testing.assert_allclose(result[link].energy(), -result[node].stored_energy(), atol=1e-12)
    baseline = net.simulate((0., 1.), progress_bar=False)
    untracked = net.simulate((0., 1.), progress_bar=False, energy_tracking=False)
    np.testing.assert_array_equal(baseline.time(), untracked.time())
