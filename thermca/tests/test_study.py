import pandas as pd
import pytest

from thermca import HeatSource, Model, Node, Parameter, ParameterStudy


def test_study_and_identification():
    power = Parameter('power', 1., bounds=(0, 5))
    capacity = Parameter('capacity', 2.)
    with Model() as model:
        node = Node(capacity, name='node')
        HeatSource(node, power)
    study = ParameterStudy(model, time_span=(0., 2.), output_times=[0., 1., 2.])
    results = study.run(parameters={power: [1, 3], 'capacity': [2, 4]})
    frame = results.to_frame(temperature=node)
    assert frame.index.names == ['power', 'capacity', 'time']
    assert frame.shape == (12, 1)
    assert results.maximum(temperature=node)['node.temperature'].tolist() == pytest.approx([1, .5, 3, 1.5])
    assert len(results.plot(temperature=node)[0].lines) == 4
    data = pd.DataFrame(dict(T=[0., 1.5, 3.], P=[3., 3., 3.]))
    comparison = results.compare(data, temperature={'T': node})
    best = comparison.best()
    assert best.parameters == {'power': 3., 'capacity': 2.}
    assert best.result[node].temperature()[-1] == pytest.approx(3.)
    assert comparison.metrics().rmse.min() == pytest.approx(0.)
    mixed = results.compare(data, temperature={'T': node}, heat_source={'P': node})
    with pytest.raises(ValueError):
        mixed.best()
    assert mixed.best(sensor='T').parameters == best.parameters
    single = study.run({power: [1, 2]})
    assert single.to_frame(temperature=node).index.names == ['power', 'time']
    for grid in [{}, {power: []}, {power: [1, 1]}, {power: [1, 6]}]:
        with pytest.raises(ValueError):
            study.run(grid)
