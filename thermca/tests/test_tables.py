import numpy as np
import pytest

from thermca import Model, Node, HeatSource, CondLink


def test_collect():
    with Model() as model:
        with Model() as part:
            a = Node(1., name='a')
            HeatSource(a, 2.)
        b = Node(2., name='b')
        link = CondLink(a, b, 1., name='bridge')
    result = model.validate().sim((0., 1.), output_interval=.5, progress_bar=False)
    frame = result.to_frame(temperature=[a, b], heat_flow=link, heat_source=a)
    assert list(frame) == ['a.temperature', 'b.temperature', 'bridge.heat_flow', 'a.heat_source']
    np.testing.assert_allclose(frame['bridge.heat_flow'], result[link].heat())
    assert frame.attrs['units']['a.temperature'] == 'degC'
    sample = result.to_frame(component=part, temperature='all', time=[.25])
    assert sample.shape == (1, 1)
    assert sample.iloc[0, 0] == pytest.approx(result[a].temp(.25))
    assert result.to_frame(component=part).shape == (3, 2)
    for options in [dict(component=part, temperature=b), dict(time=[2.]),
                    dict(temperature=[a, a]), dict(invalid=a)]:
        with pytest.raises(ValueError):
            result.to_frame(**options)
