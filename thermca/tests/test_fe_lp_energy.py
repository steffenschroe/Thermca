import numpy as np
import pytest
from thermca import Model, Solid, FEPart, LPPart, Assembly, Cube, Surface, ConductanceLink, Network, BoundaryNode, FilmLink
from thermca.tests.test_mesh import mesh


@pytest.mark.parametrize('conductance', [0., 1., 1000.])
@pytest.mark.parametrize('variable', [False, True])
@pytest.mark.parametrize('material_variable', [False, True])
def test_closed_fe_lp_system_conserves_energy(conductance, variable, material_variable):
    material = Solid(conductivity=1., density=1., specific_heat=1.)
    with Assembly() as assembly:
        block = Cube(width_divisions=2)
        Surface(name='contact', faces=[block.face.top, block.face.left])
    with Model() as model:
        fe = FEPart(mesh=mesh, material=material, initial_temperature=100., name='fe')
        lp_material = Solid(conductivity=[[0., 100.], [1., 3.]], density=1., specific_heat=1.) if material_variable else material
        lp = LPPart(assembly=assembly, material=lp_material, initial_temperature=0., name='lp', temperature_dependent=material_variable)
        value = (lambda a, b, m: conductance * (1. + a / 100.)) if variable else conductance
        ConductanceLink(fe.surface.bottom, lp.surface.contact, conductance=value)
        # A separate callable film triggers normal FE film updates. A zero
        # coefficient keeps the system closed while checking that these updates
        # preserve the other connection's effective LP margin conductance.
        ambient = BoundaryNode(temperature=0.)
        FilmLink(fe.surface.front, ambient, film=lambda a, b, m: 0.)
    net = Network(model)
    result = net.simulate((0., 2.), method='LSODA', relative_tolerance=1e-8, absolute_tolerance=1e-10, progress_bar=False)
    states = result._data.io_temps.view(result._data.io_temp_dt).reshape(-1)
    energy = (states['ffe']['0'] @ net._ffe_ios[0].fe_sys.M_diag
              + states['lp']['0'] @ net._lp_ios[0].lp_sys.M_diag)
    np.testing.assert_allclose(energy, energy[0], rtol=1e-7, atol=1e-8)
