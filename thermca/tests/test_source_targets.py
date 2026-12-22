"""Each target accepts one heat or flux source, regardless of evaluation order."""

import pytest

from thermca import (
    Asm, BoundNode, Cube, FilmLink, FluxSource, HeatSource, LPPart, Model,
    Network, Node, Surf, solids,
)


def test_two_sources_on_one_node():
    with Model() as model:
        node = Node(1., name='motor')
        HeatSource(node, 1.)
        HeatSource(node, lambda temp: 2.)
    with pytest.raises(ValueError, match='Only one source.*motor'):
        Network(model)


def panel():
    with Asm() as asm:
        cube = Cube(1., 1., 1.)
        Surf('top', [cube.face.top])
        Surf('bottom', [cube.face.btm])
    part = LPPart(asm=asm, matl=solids.steel)
    FilmLink(part.surf.bottom, BoundNode(20.), 1.)
    return part


@pytest.mark.parametrize('first', [HeatSource, FluxSource])
@pytest.mark.parametrize('second', [HeatSource, FluxSource])
@pytest.mark.parametrize('variable', [False, True])
def test_conflicting_surface_sources(first, second, variable):
    with Model() as model:
        top = panel().surf.top
        first(top, 2.)
        second(top, (lambda temp: 3.) if variable else 3.)
    with pytest.raises(ValueError, match='Only one source.*top'):
        Network(model)


def test_different_surfaces_can_have_separate_sources():
    with Model() as model:
        part = panel()
        HeatSource(part.surf.top, 2.)
        FluxSource(part.surf.bottom, 3.)
    result = Network(model).sim((0., 0.))
    assert result[part.surf.top].heat_src()[0] == pytest.approx(2.)
    assert result[part.surf.bottom].heat_src()[0] == pytest.approx(3.)


def test_direct_and_batch_source_names():
    with Model():
        part = panel()
        heat = HeatSource(part.surf.top, 2., name='motor losses')
        flux = FluxSource(part.surf.bottom, 3., name='radiation')
        batch = HeatSource.multi([Node(1.), Node(2.)], 1., labels=['a', 'b'])
        unnamed = HeatSource(Node(1.), 1.)
    assert heat.name == 'motor losses'
    assert flux.name == 'radiation'
    assert [source.name for source in batch] == ['a', 'b']
    assert unnamed.name is None
