"""Regression tests for constructing thermal models."""

import pytest

from thermca import BoundNode, CondLink, FilmLink, HeatSource, Model, Network, Node


def test_nested_models_include_descendants_once():
    with Model() as root:
        with Model() as child:
            with Model() as leaf:
                node = Node(1.)
                HeatSource(node, 2.)
        ambient = BoundNode(0.)
        CondLink(node, ambient, 1.)
    assert node in root and node in child and node in leaf
    assert node.model is leaf and ambient not in child
    for model in (root, child, leaf):
        assert len(model._get_all_elems_of_type(Node)) == 1
    result = Network(root).sim((0., 1.), progress_bar=False)
    assert result[node].temp()[-1] == pytest.approx(1.26424, rel=1e-3)


def test_batch_lengths_checked_before_registration():
    import numpy as np
    from thermca import LPPart, solids
    from thermca.tests.test_coupling_consistency import assembly

    with Model() as model:
        face = LPPart(asm=assembly(), matl=solids.steel).surf.contact
        nodes = [Node(1.), Node(2.)]
        boundary = BoundNode(20.)
        with pytest.raises(ValueError, match='conds'):
            CondLink.multi(boundary, nodes, [1])
        with pytest.raises(ValueError, match='matls'):
            CondLink.multi(boundary, nodes, 1, matls=[None])
        with pytest.raises(ValueError, match='labels'):
            HeatSource.multi(nodes, 1, labels=['a', 'b', 'c'])
        with pytest.raises(ValueError, match='heats'):
            HeatSource.multi(nodes, np.array([1]))
        with pytest.raises(ValueError, match='films'):
            FilmLink.multi(face, nodes, [1])
        with pytest.raises(ValueError, match='tuple_names'):
            FilmLink.pairs([(face, n) for n in nodes], 1, tuple_names=['one'])
        with pytest.raises(ValueError, match='names'):
            FilmLink.multi(face, nodes, 1, names=['one'])
        assert not model._get_all_elems_of_types([CondLink, HeatSource, FilmLink])
        links = FilmLink.multi(face, nodes, 1, tuple_names='first second')
        assert links.second.elem is nodes[1]
        assert len(CondLink.multi(boundary, nodes, 1)) == 2
        assert len(HeatSource.multi(nodes, 1)) == 2


def test_failed_constructors_leave_model_usable():
    from thermca import FlowLink, MatlNode, fluids

    with Model() as model:
        node = Node(1.)
        boundary = BoundNode(20.)
        with pytest.raises(TypeError):
            CondLink(node, boundary, float('nan'))
        with pytest.raises(TypeError):
            FilmLink(node, boundary, 1.)
        with pytest.raises(TypeError):
            FlowLink(node, boundary, 1.)
        with pytest.raises(TypeError):
            HeatSource(object(), 1.)
        with pytest.raises(ValueError):
            MatlNode(-1., fluids.air)
        with pytest.raises(ValueError):
            BoundNode('bad temperature')
        CondLink(node, boundary, 1.)
    Network(model)


def test_failed_part_does_not_leave_surfaces(monkeypatch):
    from thermca import LPPart, solids
    from thermca.lpm.lp_part import LPPartSurf
    from thermca.tests.test_coupling_consistency import assembly

    def fail(*args, **kwargs):
        raise ValueError('invalid geometry')

    monkeypatch.setattr('thermca.lpm.lp_part.spatial.KDTree', fail)
    with Model() as model:
        with pytest.raises(ValueError, match='invalid geometry'):
            LPPart(asm=assembly(), matl=solids.steel)
    assert not model._get_all_elems_of_types([LPPart, LPPartSurf])


@pytest.mark.parametrize('element', [BoundNode, CondLink, FilmLink])
def test_callback_examples(element):
    import doctest

    example = doctest.DocTestParser().get_doctest(
        element.__doc__, {}, element.__name__, element.__module__, 0
    )
    assert example.examples
    doctest.DebugRunner().run(example)


def test_validation_collects_foreign_references():
    from thermca import Input

    with Model():
        external = Node(1., name='external')
        power = Input([[0., 1.]], name='power')
    with Model() as model:
        local = Node(1.)
        CondLink(local, external, 1.)
        HeatSource(local, power)
    for validate in (model.validate, lambda: Network(model)):
        with pytest.raises(ValueError) as error:
            validate()
        assert 'external' in str(error.value) and 'power' in str(error.value)


def test_validate_returns_reusable_network_and_checks_topology():
    with Model() as model:
        node = Node(1.)
        HeatSource(node, 1.)
    net = model.validate()
    assert net.sim((0., 1.), progress_bar=False)[node].temp()[-1] == pytest.approx(1.)
    with model:
        HeatSource(node, 2.)
    with pytest.raises(ValueError, match='Only one source'):
        model.validate()
