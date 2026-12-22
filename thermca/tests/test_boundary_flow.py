"""A prescribed inlet temperature has no material to average in."""

import numpy as np
import pytest

from thermca import BoundNode, FlowLink, MatlNode, Model, Network, fluids


@pytest.mark.parametrize('variable', [False, True])
@pytest.mark.parametrize('callback', [False, True])
def test_mixed_volume_inlet(variable, callback):
    with Model() as model:
        tank = MatlNode(1., fluids.water, init_temp=20., temp_dependent=variable)
        inlet = BoundNode(30.)
        flow = FlowLink(tank, inlet, (lambda dest, src, fluid: 1.) if callback else 1.)
    result = Network(model).sim((0., 1.), rel_tol=1e-8, progress_bar=False)
    # The same volumetric capacity multiplies storage and transport.
    np.testing.assert_allclose(result[tank].temp(), 30. - 10. * np.exp(-result.time()), rtol=1e-7)
    np.testing.assert_allclose(result[flow].cond(), result[tank].capy())


def test_shared_callback_uses_per_link_material_counts():
    with Model() as model:
        tank = MatlNode(1., fluids.water, init_temp=20.)
        other = MatlNode(1., fluids.water, init_temp=50.)
        outlet = BoundNode(30.)

        def rate(dest, src, fluid):
            return (dest - src) / 10.

        out = FlowLink(outlet, tank, rate)
        internal = FlowLink(other, tank, rate)
    result = Network(model).sim((0., 0.))
    c0, c1 = fluids.water.vol_capy_interp(np.array([20., 50.]))
    np.testing.assert_allclose(result[out].cond(), c0)
    np.testing.assert_allclose(result[internal].cond(), 3. * (c0 + c1) / 2.)


def test_flow_requires_a_material_endpoint():
    with Model() as model:
        MatlNode(1., fluids.water)
        FlowLink(BoundNode(20.), BoundNode(30.), 1.)
    with pytest.raises(ValueError, match='at least one MatlNode'):
        Network(model)


@pytest.mark.parametrize('rate', [2., lambda dest, src, fluid: 2.])
def test_duplicate_flow_rejected_but_reverse_allowed(rate):
    with Model() as model:
        a = MatlNode(1., fluids.air)
        b = MatlNode(1., fluids.air)
        FlowLink(a, b, 1.)
        FlowLink(b, a, 1.)
    Network(model)
    with model:
        FlowLink(a, b, rate)
    with pytest.raises(ValueError, match='Parallel FlowLink'):
        Network(model)
