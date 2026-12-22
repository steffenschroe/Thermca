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
