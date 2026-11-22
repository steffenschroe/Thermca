import numpy as np
import pytest
from thermca import Model, Solid, FEPart, LPPart, Asm, Cube, Surf, CondLink, Network, BoundNode, FilmLink
from thermca.tests.test_mesh import mesh


@pytest.mark.parametrize('conductance', [0., 1., 1000.])
@pytest.mark.parametrize('variable', [False, True])
@pytest.mark.parametrize('material_variable', [False, True])
def test_closed_fe_lp_system_conserves_energy(conductance, variable, material_variable):
    material = Solid(condy=1., dens=1., spec_heat=1.)
    with Asm() as assembly:
        block = Cube(width_div=2)
        Surf(name='contact', faces=[block.face.top, block.face.left])
    with Model() as model:
        fe = FEPart(mesh=mesh, matl=material, init_temp=100., lump_cond_meth=None, name='fe')
        lp_material = Solid(condy=[[0., 100.], [1., 3.]], dens=1., spec_heat=1.) if material_variable else material
        lp = LPPart(asm=assembly, matl=lp_material, init_temp=0., name='lp', temp_dependent=material_variable)
        value = (lambda a, b, m: conductance * (1. + a / 100.)) if variable else conductance
        CondLink(fe.surf.bottom, lp.surf.contact, cond=value)
        # A separate callable film triggers normal FE film updates. A zero
        # coefficient keeps the system closed while checking that these updates
        # preserve the other connection's effective LP margin conductance.
        ambient = BoundNode(temp=0.)
        FilmLink(fe.surf.front, ambient, film=lambda a, b, m: 0.)
    net = Network(model)
    result = net.sim((0., 2.), method='LSODA', rel_tol=1e-8, abs_tol=1e-10, progress_bar=False)
    states = result._data.io_temps.view(result._data.io_temp_dt).reshape(-1)
    energy = (states['ffe']['0'] @ net._ffe_ios[0].fe_sys.M_diag
              + states['lp']['0'] @ net._lp_ios[0].lp_sys.M_diag)
    np.testing.assert_allclose(energy, energy[0], rtol=1e-7, atol=1e-8)
