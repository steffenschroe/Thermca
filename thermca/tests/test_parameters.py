import pytest

from thermca import BoundaryNode, Component, ConductanceLink, HeatSource, Model, Node, Parameter


def test_overrides_are_isolated():
    capacity = Parameter('capacity', 2, 'J/K', (1, 4))
    power = Parameter('power', 4)
    with Model() as model:
        with Model(name='heater') as heater:
            node = Node(capacity, initial_temperature=power - 4, name='node')
            HeatSource(node, power * 2 / capacity)
    net = model.validate()
    assert model.parameters.to_frame().loc['capacity', 'minimum'] == 1.
    base = net.simulate((0., 1.), progress_bar=False)
    variant = net.simulate((0., 1.), parameters={capacity: 4, 'power': 8}, progress_bar=False)
    assert variant[node].temperature()[-1] == pytest.approx(5.)
    assert variant.energy_balance(heater).sources[-1] == pytest.approx(4.)
    assert variant.to_frame(component=heater, temperature=node).iloc[-1, 0] == pytest.approx(5.)
    assert base[node].temperature()[-1] == pytest.approx(2.)
    assert net.simulate((0., 1.), progress_bar=False)[node].temperature()[-1] == pytest.approx(2.)
    with pytest.raises(ValueError):
        net.simulate((0., 1.), parameters={capacity: 5})
    with pytest.raises(KeyError):
        net.simulate((0., 1.), parameters={Parameter('power', 1): 5})


def test_rebuild_constant_conductance():
    class Body(Component):
        def build(self, k):
            self.node = Node(1.)
            self.link = ConductanceLink(self.node, BoundaryNode(k), k * .5 / 2)
    k = Parameter('k', 2)
    with Model() as model:
        body = Body(k)
    result = model.validate().simulate((0., 1.), parameters={k: 4}, progress_bar=False)
    assert result[body.link].heat()[0] == pytest.approx(-4.)
    assert result[body.node].temperature()[-1] == pytest.approx(2.52848, rel=.001)
