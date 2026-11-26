"""Material assignment and heat transfer across LP body groups."""

from math import pi

import pytest
from numpy import array, exp
from numpy.testing import assert_allclose, assert_array_equal

from thermca import Asm, Body, BoundNode, Cube, Cyl, FilmLink, LPPart, Model, Network, Solid, Surf
from thermca.lpm.lp_system import LPSystem
from thermca.static_bcs import FilmBC, TempBC


def test_stationary_heat_through_cube_and_cylinder_groups():
    radius = 0.4
    area = pi * radius**2
    with Asm() as asm:
        first = Cube()
        middle = Cube(posn=(1., 0., 0.))
        Body('middle', [middle])
        last = Cyl(posn=(2., 0.5, 0.5), outer_rad=radius)
        Body('ends', [first, last])
        left = Surf('left', [first.face.left])
        right = Surf('right', [last.face.end])

    ends = Solid(condy=2., dens=2., spec_heat=3.)
    middle = Solid(orthotropic_condy=[4., 8., 16.], dens=1., spec_heat=5.)
    matls = {'middle': middle, 'ends': ends}
    with Model():
        part = LPPart(asm, matls)
    assert part.body.ends.matl is ends
    assert part.body.middle.matl is middle
    assert part.body.ends.vol() == pytest.approx(1. + area)
    assert part.vol() == pytest.approx(2. + area)

    system = LPSystem(asm, 0., matls, False)
    assert_allclose(system.M_diag, [6., 5., 6. * area])
    result = system.solve([TempBC(left, 0.), TempBC(right, 1.)])
    # Each one-metre section contributes L/(k A) to the series resistance.
    expected_heat = 1. / (1. / 2. + 1. / 4. + 1. / (2. * area))
    assert_allclose([result[left].heat(), result[right].heat()],
                    [-expected_heat, expected_heat])


def test_nested_assembly_rejection_preserves_outer_context():
    outer, inner = Asm(), Asm()
    with outer:
        for nested in (inner, outer):
            with pytest.raises(RuntimeError, match="Nested assembly"), nested:
                pass
        cube = Cube()
    with inner:
        cylinder = Cyl()
    assert cube in outer
    assert cylinder in inner
    assert cylinder not in outer


def test_stationary_film_and_fixed_temperature_across_insulated_interface():
    with Asm() as asm:
        left = Cube()
        right = Cube(posn=(1., 0., 0.))
        Body('left', [left])
        Body('right', [right])
        hot = Surf('hot', [left.face.left])
        exposed = Surf('exposed', [right.face.top])
    materials = [Solid(condy=1., dens=1., spec_heat=1.),
                 Solid(orthotropic_condy=[0., 1., 1.], dens=1., spec_heat=1.)]
    system = LPSystem(asm, 0., materials, False)
    # The x-interface insulates the cubes. Each reaches its own boundary temperature.
    result = system.solve([TempBC(hot, 10.), FilmBC(exposed, 1., 2.)])
    assert_allclose(result.temps, [10., 2.])


def test_temperature_dependent_interface_and_surface_margins():
    with Asm() as asm:
        left = Cube()
        right = Cube(posn=(1., 0., 0.))
        Body('left', [left])
        Body('right', [right])
        Surf('ends', [left.face.left, right.face.right])

    matls = [
        Solid(condy=[[0., 100.], [0., 4.]], dens=1., spec_heat=2.),
        Solid(condy=[[0., 100.], [2., 6.]], dens=2., spec_heat=[[0., 100.], [1., 3.]]),
    ]
    system = LPSystem(asm, 0., matls, True)
    assert system.L[0, 1] == 0.
    original_indices = system.L.indices.copy()
    original_indptr = system.L.indptr.copy()
    system.update_material_properties(array([25., 75.]))

    # The interface midpoint is 50 C, giving half-cell conductances 4 and 8 W/K.
    interface = 1. / (1. / 4. + 1. / 8.)
    assert_allclose(system.L[:2].toarray(), [[interface, -interface], [-interface, interface]])
    # Virtual surfaces use the temperature and conductivity of their own margin.
    assert_allclose(-system.L.data[system.surf_to_marg_data_idxs[0]], [2., 10.])
    assert_allclose(system.M_diag, [2., 5.])
    assert_array_equal(system.L.indices, original_indices)
    assert_array_equal(system.L.indptr, original_indptr)


def test_updates_keep_constant_terms_and_refresh_variable_properties():
    with Asm() as asm:
        left = Cube()
        middle = Cube(posn=(1., 0., 0.))
        right = Cube(posn=(2., 0., 0.))
        Body('left', [left])
        Body('middle', [middle])
        Body('right', [right])
        Surf('ends', [left.face.left, right.face.right])

    materials = [
        Solid(condy=2., dens=1., spec_heat=[[0., 100.], [1., 3.]]),
        Solid(condy=4., dens=1., spec_heat=5.),
        Solid(condy=[[0., 100.], [0., 10.]], dens=1., spec_heat=2.),
    ]
    system = LPSystem(asm, 0., materials, True)
    for temp in (20., 80., 20.):
        system.update_material_properties(array([temp, temp, temp]))
        # Unit cubes have a half-cell geometry ratio of 2 m. The first interface
        # stays at 4 and 8 W/K in series. Only the right half of the second varies.
        fixed = 1. / (1. / 4. + 1. / 8.)
        variable = 1. / (1. / 8. + 1. / (0.2 * temp))
        assert_allclose(system.L[:3].toarray(), [
            [fixed, -fixed, 0.],
            [-fixed, fixed + variable, -variable],
            [0., -variable, variable],
        ])
        assert_allclose(-system.L.data[system.surf_to_marg_data_idxs[0]], [4., 0.2 * temp])
        assert_allclose(system.M_diag, [1. + 0.02 * temp, 5., 2.])

    # Constant properties may still have a finite temperature validity range.
    materials[1].limits = (0., 50.)
    with pytest.warns(UserWarning, match="Temperatures not valid"):
        system.update_material_properties(array([20., 80., 20.]))


@pytest.mark.parametrize('temp_dependent', [False, True])
def test_transient_part_with_zero_conductivity_body(temp_dependent):
    with Asm() as asm:
        left = Cube()
        right = Cube(posn=(1., 0., 0.))
        Body('left', [left])
        Body('right', [right])
        Surf('cold', [left.face.left])
        Surf('hot', [right.face.right])

    matls = [
        Solid(condy=0., dens=1., spec_heat=2.),
        Solid(condy=2., dens=1., spec_heat=2.),
    ]
    with Model() as model:
        part = LPPart(asm, matls[1], temp_dependent=temp_dependent)
        part.matl = matls
        assert part.body.left.matl is matls[0]
        ambient = BoundNode(10.)
        FilmLink(part.surf.cold, ambient, film=0.)
        FilmLink(part.surf.hot, ambient, film=4.)

    result = Network(model).sim(
        (0., 2.), rel_tol=1e-8, abs_tol=1e-10, progress_bar=False,
    )
    # The left body stays at 0 C. The right body has C = 2 J/K and two
    # 4 W/K conductances in series, giving a one-second time constant.
    assert_allclose(
        result[part].temp(lctn=[(.5, .5, .5), (1.5, .5, .5)]),
        array([0. * result.time(), 10. * (1. - exp(-result.time()))]).T,
        atol=1e-7,
    )


def test_material_mapping_requires_every_primitive_to_have_one_body():
    material = Solid(condy=1., dens=1., spec_heat=1.)
    with Asm() as asm:
        cube = Cube()
        Cube(posn=(1., 0., 0.))
        Body('left', [cube])
    with Model():
        assert LPPart(asm, material).body.left.matl is material
        with pytest.raises(ValueError, match='Assign every Cube and Cyl'):
            LPPart(asm, {'left': material})

    with asm:
        Body('duplicate', [cube])
    with Model(), pytest.raises(ValueError, match='only one Body'):
        LPPart(asm, material)
