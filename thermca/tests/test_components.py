import pytest

from thermca import Component, ConductanceLink, HeatSource, Input, Model, Node


class Heater(Component):
    def build(self, power):
        self.mount = Node(capacity=2.)
        self.power = Input([[0., power]])
        HeatSource(self.mount, self.power)


class Pair(Component):
    def build(self):
        self.left = Heater(2., name='left')
        self.right = Heater(power=4.)
        self.link = ConductanceLink(self.left.mount, self.right.mount, 1.)


def test_nested_components_are_independent():
    with Model() as model:
        pair = Pair()
        spare = Heater(10.)
    assert model.children == (pair, spare)
    assert pair.children == (pair.left, pair.right)
    assert pair.left.name == 'left'
    assert pair.left.mount in model and spare.mount not in pair
    assert pair.left.power is not spare.power
    result = model.validate().simulate((0., 1.), progress_bar=False)
    assert result[spare.mount].temperature()[-1] == pytest.approx(5.)
    assert result[pair.link].heat()[-1] < 0.
    assert sum(result[h.mount].temperature()[-1] for h in pair.children) == pytest.approx(3.)


def test_failed_build_restores_parent_context():
    class Broken(Component):
        def build(self):
            Heater(1.)
            raise ValueError('failed build')

    with Model() as model:
        with pytest.raises(ValueError, match='failed build'):
            Broken()
        node = Node(1.)
    assert model.children == ()
    assert node.model is model
    model.validate()
