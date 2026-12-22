"""Regression tests for constructing thermal models."""

import pytest

from thermca import BoundNode, CondLink, HeatSource, Model, Network, Node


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
    from thermca import FilmLink, LPPart, solids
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
