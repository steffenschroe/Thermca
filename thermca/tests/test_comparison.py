import numpy as np
import pandas as pd
import pytest

from thermca import HeatSource, Model, Node


def test_comparison():
    with Model() as model:
        node = Node(1., name='mass')
        HeatSource(node, 2.)
    result = model.validate().simulate((0., 2.), output_interval=1., progress_bar=False)
    data = pd.DataFrame(dict(T=[1., np.nan, 2.], P=[2., 2., 3.]), index=[0., .5, 2.])
    comparison = result.compare(data, temperature={'T': 'mass'}, heat_source={'P': node})
    row = comparison.metrics().loc['T']
    assert row['count'] == 2
    assert row.rmse == pytest.approx(np.sqrt(2.5))
    assert row.bias == pytest.approx(.5)
    assert row.mae == pytest.approx(1.5)
    assert row.max_abs == pytest.approx(2.)
    assert comparison.to_frame().loc[.5, ('T', 'simulated')] == pytest.approx(1.)
    assert comparison.residuals().loc[2., 'P'] == -1.
    assert len(comparison.plot()) == len(comparison.plot_residuals()) == 2
    for invalid in [data.set_axis([0, 1, 3]), data.set_axis([0, 0, 1]),
                    data.assign(T=np.nan), data.assign(T=np.inf)]:
        with pytest.raises(ValueError):
            result.compare(invalid, temperature={'T': node})
