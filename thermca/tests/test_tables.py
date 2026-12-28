import numpy as np
import pytest

from thermca import Model, Node, HeatSource, ConductanceLink


def test_collect():
    with Model() as model:
        with Model(name='part') as part:
            a = Node(1., name='a')
            HeatSource(a, 2.)
        b = Node(2., name='b')
        link = ConductanceLink(a, b, 1., name='bridge')
    result = model.validate().simulate((0., 1.), output_interval=.5, progress_bar=False)
    frame = result.to_frame(temperature=[a, b], heat_flow=link, heat_source=a)
    assert list(frame) == ['part.a.temperature', 'b.temperature', 'bridge.heat_flow', 'part.a.heat_source']
    np.testing.assert_allclose(frame['bridge.heat_flow'], result[link].heat())
    assert frame.attrs['units']['part.a.temperature'] == 'degC'
    sample = result.to_frame(component=part, temperature='all', time=[.25])
    assert sample.shape == (1, 1)
    assert sample.iloc[0, 0] == pytest.approx(result[a].temperature(.25))
    assert result.to_frame(component=part).shape == (3, 2)
    for options in [dict(component=part, temperature=b), dict(time=[2.]),
                    dict(temperature=[a, a]), dict(invalid=a)]:
        with pytest.raises(ValueError):
            result.to_frame(**options)


def test_paths():
    from thermca import Component

    class Motor(Component):
        def build(self):
            self.winding = Node(1.)

    with Model() as model:
        left = Motor(name='left')
        right = Motor(name='right')
        a = Node(1., name='extra')
        b = Node(1., name='extra')
    assert a.path != b.path
    assert model[b.path] is b
    assert model['left'] is left
    assert model['right.winding'] is right.winding
    result = model.validate().simulate((0., 1.), progress_bar=False)
    assert result['left.winding'].elem is left.winding
    assert 'right.winding.temperature' in result.to_frame(temperature='all')
    with pytest.raises(KeyError):
        model['missing']
