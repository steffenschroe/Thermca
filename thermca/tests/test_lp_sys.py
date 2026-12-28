"""Test stationary solutions of lumped parameter systems"""

from math import tau
from numpy import sum as asum, allclose, log
from scipy.sparse import isspmatrix_csr

from thermca._lpm._asm import Assembly
from thermca._lpm._cube import Cube
from thermca._lpm._cyl import Cylinder
from thermca._lpm._asm import Surface, ForcedContacts
from thermca._lpm._lp_system import LPSystem
from thermca.lib.lp_parts import block
from thermca._materials import Solid
from thermca._static_bcs import TempBC, HeatBC, FilmBC, FluxBC


def test_lp_body_heat_field_between_two_cells():
    with Assembly() as asm:
        cube = Cube(width=2., height=1., depth=1., width_divisions=2)
        left = Surface(name='left', faces=[cube.face.left])
        right = Surface(name='right', faces=[cube.face.right])
    lp = LPSystem(asm, 0., Solid(conductivity=1., density=1., specific_heat=1.), False)
    result = lp.solve([TempBC(left, 0.), TempBC(right, 1.)])

    heat = result[lp]._heat_field()
    assert isspmatrix_csr(heat)
    assert heat.shape == (2, 2)
    assert allclose(heat.toarray(), [[0., .5], [-.5, 0.]])


def test_conductance_on_two_horizontal_assembled_blocks():
    """Test stationary solution on two horizontal assembled blocks
    with temperature boundary conditions on left and right surface"""
    with Assembly() as asm:
        left_block = Cube(
            'left_block',
            position=(0.0, 0.0, 0.0),
            width=2.0,
            width_divisions=3,
            height=3.0,
            height_divisions=2,
            depth=4.0,
            depth_divisions=3,
        )
        right_block = Cube(
            'right_block',
            position=(left_block.width, 0.0, 0.0),
            width=2.0,
            width_divisions=3,
            height=3.0,
            height_divisions=2,
            depth=4.0,
            depth_divisions=3,
        )
        left = Surface(name='left', faces=[left_block.face.left])
        right = Surface(name='right', faces=[right_block.face.right])

    test_matl = Solid(conductivity=1.5, density=1.0, specific_heat=1.0)

    part = LPSystem(asm, 0.0, test_matl, False)
    result = part.solve([TempBC(left, 0.0), TempBC(right, 1.0)])
    # Conductance: L = Q / ΔT, ΔT = 1.
    measured_part_cond_left_to_right = -result[left].heat()
    part_cond_left_to_right = (
        left_block.height
        * left_block.depth
        * test_matl.interpolate_conductivity(0.0)
        / (left_block.width + right_block.width)
    )
    assert allclose(
        [part_cond_left_to_right], [measured_part_cond_left_to_right], rtol=0, atol=1e-6
    )


def test_conductance_on_two_blocks_assembled_one_behind_the_other():
    """Test stationary solution on two blocks assembled one behind the other
    with temperature boundary conditions on back and front surface"""
    with Assembly() as asm:
        back_block = Cube(
            'back_block',
            position=(0.0, 0.0, 0.0),
            width=2.0,
            width_divisions=3,
            height=3.0,
            height_divisions=2,
            depth=4.0,
            depth_divisions=3,
        )
        front_block = Cube(
            'front_block',
            position=(0.0, 0.0, back_block.depth),
            width=2.0,
            width_divisions=3,
            height=3.0,
            height_divisions=2,
            depth=4.0,
            depth_divisions=3,
        )
        back = Surface(name='back', faces=[back_block.face.back])
        front = Surface(name='front', faces=[front_block.face.front])

    test_matl = Solid(conductivity=1.5, density=1.0, specific_heat=1.0)

    part = LPSystem(asm, 0.0, test_matl, False)
    result = part.solve([TempBC(back, 0.0), TempBC(front, 1.0)])
    # Conductance: L = Q / ΔT, ΔT = 1.
    measured_part_cond_back_to_front = -result[back].heat()
    part_cond_back_to_front = (
        back_block.width
        * back_block.height
        * test_matl.interpolate_conductivity(0.0)
        / (back_block.depth + front_block.depth)
    )
    assert allclose(
        [part_cond_back_to_front], [measured_part_cond_back_to_front], rtol=0, atol=1e-6
    )


def test_conductance_on_two_blocks_assembled_on_top_of_each_other():
    """Test stationary solution on two blocks assembled on top of each other
    with temperature boundary conditions on bottom and top surface"""
    with Assembly() as asm:
        btm_block = Cube(
            'btm_block',
            position=(0.0, 0.0, 0.0),
            width=2.0,
            width_divisions=3,
            height=3.0,
            height_divisions=2,
            depth=4.0,
            depth_divisions=3,
        )
        top_block = Cube(
            'top_block',
            position=(0.0, btm_block.height, 0.0),
            width=2.0,
            width_divisions=3,
            height=3.0,
            height_divisions=2,
            depth=4.0,
            depth_divisions=3,
        )
        btm = Surface(name='bottom', faces=[btm_block.face.bottom])
        top = Surface(name='top', faces=[top_block.face.top])

    test_matl = Solid(conductivity=1.5, density=1.0, specific_heat=1.0)

    part = LPSystem(asm, 0.0, test_matl, False)
    result = part.solve([TempBC(btm, 0.0), TempBC(top, 1.0)])
    # Conductance: L = Q / ΔT, ΔT = 1.
    measured_part_cond_btm_to_top = -result[btm].heat()
    part_cond_btm_to_top = (
        btm_block.width
        * btm_block.depth
        * test_matl.interpolate_conductivity(0.0)
        / (btm_block.height + top_block.height)
    )
    assert allclose(
        [part_cond_btm_to_top], [measured_part_cond_btm_to_top], rtol=0, atol=1e-6
    )


def test_conductance_on_two_horizontal_assembled_cylinders():
    """Test stationary solution on two horizontal assembled cylinders
    with temperature boundary conditions on left and right surface"""
    with Assembly() as asm:
        left_cyl = Cylinder(
            'left_cyl',
            position=(0.0, 0.0, 0.0),
            length=2.0,
            length_divisions=3,
            inner_radius=0.5,
            outer_radius=1.0,
            radial_divisions=2,
        )
        right_cyl = Cylinder(
            'right_cyl',
            position=(left_cyl.length, 0.0, 0.0),
            length=2.0,
            length_divisions=3,
            inner_radius=0.5,
            outer_radius=1.0,
            radial_divisions=2,
        )
        left = Surface(name='left', faces=[left_cyl.face.base])
        right = Surface(name='right', faces=[right_cyl.face.end])

    test_matl = Solid(conductivity=1.5, density=1.0, specific_heat=1.0)

    part = LPSystem(asm, 0.0, test_matl, False)
    result = part.solve([TempBC(left, 0.0), TempBC(right, 1.0)])
    # Conductance: L = Q / ΔT, ΔT = 1.
    measured_part_cond_left_to_right = -result[left].heat()
    part_cond_left_to_right = (
        tau
        / 2.0
        * (left_cyl.outer_radius**2.0 - left_cyl.inner_radius**2)
        * test_matl.interpolate_conductivity(0.0)
        / (left_cyl.length + right_cyl.length)
    )
    # print(part_cond_left_to_right, measured_part_cond_left_to_right)
    assert allclose(
        [part_cond_left_to_right], [measured_part_cond_left_to_right], rtol=0, atol=1e-6
    )


def test_conductance_on_two_coaxial_assembled_cylinders():
    """Test stationary solution on two coaxial assembled cylinders
    with temperature boundary conditions on inner and outer surface"""
    with Assembly() as asm:
        inner_cyl = Cylinder(
            'inner_cyl',
            position=(0.0, 0.0, 0.0),
            length=2.0,
            length_divisions=3,
            inner_radius=0.5,
            outer_radius=1.0,
            radial_divisions=2,
        )
        outer_cyl = Cylinder(
            'outer_cyl',
            position=(0.0, 0.0, 0.0),
            length=2.0,
            length_divisions=3,
            inner_radius=1.0,
            outer_radius=1.5,
            radial_divisions=2,
        )
        inner = Surface(name='inner', faces=[inner_cyl.face.inner])
        outer = Surface(name='outer', faces=[outer_cyl.face.outer])

    test_matl = Solid(conductivity=1.5, density=1.0, specific_heat=1.0)

    part = LPSystem(asm, 0.0, test_matl, False)
    result = part.solve([TempBC(inner, 0.0), TempBC(outer, 1.0)])
    # Conductance: L = Q / ΔT, ΔT = 1.
    measured_part_cond_inner_to_outer = -result[inner].heat()
    part_cond_inner_to_outer = (
        test_matl.interpolate_conductivity(0.0)
        * tau
        * inner_cyl.length
        / log(outer_cyl.outer_radius / inner_cyl.inner_radius)
    )
    # print(part_cond_left_to_right, measured_part_cond_left_to_right)
    assert allclose(
        [part_cond_inner_to_outer],
        [measured_part_cond_inner_to_outer],
        rtol=0,
        atol=1e-6,
    )


def test_asymmetrical_heat_flow_on_two_blocks():
    """Test 2d conductance through blocks in stationary solution.

    Two merged blocks on top of each other with equal height form a square in
    the x-y-plane. Temperature boundary conditions are applied on the
    left and the right of the square. The left is full bound while the
    right is only bound on the lower block. The stationary temperature
    field is used to calculate the thermal conductance of this
    constricted heat flow. It is compared to a reference conductance
    based on a high resolution model.
    """
    spatial_div = 8
    test_matl = Solid(conductivity=1.0, density=1.0, specific_heat=1.0)
    with Assembly() as asm:
        lower = Cube(
            width=1.0,
            height=0.5,
            width_divisions=spatial_div,
            height_divisions=spatial_div // 2,
        )
        upper = Cube(
            position=(0, 0.5, 0.0),
            width=1.0,
            height=0.5,
            width_divisions=spatial_div,
            height_divisions=(spatial_div // 2),
        )
        left = Surface(name='left', faces=[lower.face.left, upper.face.left])
        right = Surface(name='right', faces=[lower.face.right])
    part = LPSystem(asm, 0.0, test_matl, False)
    result = part.solve([TempBC(left, 0.0), TempBC(right, 1.0)])
    # Conductance: L = Q / ΔT, ΔT = 1.
    measured_cond = -result[left].heat()
    ref_cond = 0.81927  # Measured at spatial resolution of 640x640
    # print(f'spatial resolution: {spatial_div}x{spatial_div}')
    # print('calculated conductance:   ', measured_cond)
    # print('reference conductance:   ', ref_cond)
    # at spatial resolution of 32x32 the deviation should be lower than 1%
    # at spatial resolution of 8x8 the deviation should be lower than 4%
    assert allclose(measured_cond, ref_cond, rtol=0.04, atol=0.0), (
        'The simulated conductance is not close enough to the ' 'expected result!'
    )


def test_asymmetrical_heat_flow_on_two_cylinders():
    """Test heat flow through hollow cylinder assembly in steady state.

    First: heat flow in axial direction starting from the entire base
    surface as 'inlet' to the inner region of the end surface as
    'outlet'

    Second: heat flow in radial direction starting from the entire outer
    surface as 'inlet' to the end region of the inner surface as
    'outlet'

    Cylinder properties: inner radius .5, outer radius 1., length 1.,
    full base surface, end surface from inner radius to .75, full outer
    surface, inner surface from .5 to end length
    """
    spatial_div = 16
    test_matl = Solid(conductivity=1.0, density=1.0, specific_heat=1.0)

    with Assembly() as asm:
        inner = Cylinder(
            length=1.0,
            inner_radius=0.5,
            outer_radius=0.75,
            radial_divisions=spatial_div // 2,
            length_divisions=spatial_div,
        )
        outer = Cylinder(
            length=1.0,
            inner_radius=0.75,
            outer_radius=1.0,
            radial_divisions=spatial_div // 2,
            length_divisions=spatial_div,
        )
        base = Surface(name='base', faces=[inner.face.base, outer.face.base])
        end = Surface(name='end', faces=[inner.face.end])
    part = LPSystem(asm, 0.0, test_matl, False)
    result = part.solve([TempBC(base, 0.0), TempBC(end, 1.0)])
    # result.plot(dpi=250, hide=()).show()
    # Conductance: L = Q / ΔT, ΔT = 1.
    measured_cond = result[end].heat()
    ref_cond = 2.0455  # at 512x512 spatial subdivision
    # print(f'spatial resolution: {spatial_div}x{spatial_div}')
    # print('calculated conductance:   ', measured_cond)
    # print('reference conductance:   ', ref_cond)
    assert allclose(measured_cond, ref_cond, rtol=0.025, atol=0.0), (
        'The simulated conductance is not close enough to the ' 'expected result!'
    )

    with Assembly() as asm:
        left = Cylinder(
            length=0.5,
            inner_radius=0.5,
            outer_radius=1.0,
            radial_divisions=spatial_div,
            length_divisions=spatial_div // 2,
        )
        right = Cylinder(
            position=(0.5, 0.0, 0.0),
            length=0.5,
            inner_radius=0.5,
            outer_radius=1.0,
            radial_divisions=spatial_div,
            length_divisions=spatial_div // 2,
        )
        outer = Surface(name='outer', faces=[left.face.outer, right.face.outer])
        half_inner = Surface(name='half_inner', faces=[right.face.inner])
    part = LPSystem(asm, 0.0, test_matl, False)
    result = part.solve([TempBC(outer, 0.0), TempBC(half_inner, 1.0)])
    # result.plot(dpi=250, hide=()).show()
    # Conductance: L = Q / ΔT, ΔT = 1.
    measured_cond = result[outer].heat()
    ref_cond = -6.0733  # at 512x512 spatial subdivision
    # print(f'spatial resolution: {spatial_div}x{spatial_div}')
    # print('calculated conductance:   ', measured_cond)
    # print('reference conductance:   ', ref_cond)
    assert allclose(measured_cond, ref_cond, rtol=0.026, atol=0.0), (
        'The simulated conductance is not close enough to the ' 'expected result!'
    )


def test_conductance_on_two_horizontal_assembled_blocks_with_heat_bc():
    """Test stationary solution on two horizontal assembled blocks
    with heat and temperature boundary conditions on left and right surface"""

    with Assembly() as asm:
        left_block = Cube(
            'left_block',
            position=(0.0, 0.0, 0.0),
            width=2.0,
            width_divisions=150,
            height=3.0,
            height_divisions=2,
            depth=4.0,
            depth_divisions=3,
        )
        right_block = Cube(
            'right_block',
            position=(left_block.width, 0.0, 0.0),
            width=2.0,
            width_divisions=150,
            height=3.0,
            height_divisions=2,
            depth=4.0,
            depth_divisions=3,
        )
        left = Surface(name='left', faces=[left_block.face.left])
        right = Surface(name='right', faces=[right_block.face.right])

    test_matl = Solid(conductivity=1.5, density=1.0, specific_heat=1.0)

    part = LPSystem(asm, 0.0, test_matl, False)
    result = part.solve([HeatBC(left, 1.0), TempBC(right, 0.0)])
    # Mean temperature. from margin nodes for conductance: Q = ΔT * L -> L = Q / ΔT
    measured_part_cond_left_to_right = 1.0 / result[left].temp()
    part_cond_left_to_right = (
        left_block.height
        * left_block.depth
        * test_matl.interpolate_conductivity(0.0)
        / (left_block.width + right_block.width)
    )
    # print(part_cond_left_to_right, measured_part_cond_left_to_right)
    # Relaxed test of accuracy because temperature gets not evaluated at the surface
    # but at the margin nodes instead.
    assert allclose(
        [part_cond_left_to_right], [measured_part_cond_left_to_right], rtol=0, atol=1e-2
    )


def test_steel_plate_with_film_and_heat_bcs():
    """Test static solution on steel plate with 3d heat flow

    The plate has the dimensions of .5 x 1. x .05 in m. The initial
    temperature is 20. °C. The heat flow is caused by 1 kW heat input
    at the bottom. The other surfaces are coupled with a HTC of
    10 W/(m²K) to environment at 20 °C.
    """

    with Assembly() as asm:
        btm_block = Cube(
            'btm_block',
            position=(0.0, 0.0, 0.0),
            width=0.5,
            width_divisions=40,
            height=0.5,
            height_divisions=40,
            depth=0.05,
            depth_divisions=4,
        )
        top_block = Cube(
            'top_block',
            position=(0.0, btm_block.height, 0.0),
            width=0.5,
            width_divisions=40,
            height=0.5,
            height_divisions=40,
            depth=0.05,
            depth_divisions=4,
        )
        btm = Surface(name='bottom', faces=[btm_block.face.bottom])
        bb = btm_block.face
        bt = top_block.face
        air = Surface(
            name='air',
            faces=[
                bb.left,
                bb.right,
                bb.back,
                bb.front,
                bt.left,
                bt.right,
                bt.back,
                bt.front,
                bt.top,
            ],
        )

    steel = Solid(
        density=8000.0,
        specific_heat=500.0,
        conductivity=50.0,
    )

    cuboid = LPSystem(asm, 20.0, steel, False)
    bcs = [HeatBC(btm, heat=1000.0), FilmBC(air, film=10.0, env_temp=20.0)]
    result = cuboid.solve(bcs)
    mean_surf_temps = [result[btm].temp(), result[air].temp()]
    # print(mean_surf_temps)
    # Relaxed accuracy because temperatures are not measured on surface but on margin nodes
    assert allclose([291.1152, 108.8888], mean_surf_temps, rtol=0.02, atol=0.0)


def test_conductance_compression_on_surfaces_over_edges():
    """Test stationary solution on block with temperature and film
    boundary conditions on surfaces spanning over edges. In this case
    nodes have two conductances from the margin node to the virtual
    surface node. This is handled as a special case for film and
    temperature boundary conditions."""
    with Assembly() as asm:
        block = Cube(
            'block',
            position=(0.0, 0.0, 0.0),
            width=3.0,
            width_divisions=1,
            height=2.0,
            height_divisions=1,
            depth=1.0,
            depth_divisions=2,
        )
        left = Surface(name='left', faces=[block.face.left, block.face.top])
        right = Surface(name='right', faces=[block.face.right, block.face.bottom])

    test_matl = Solid(conductivity=1.0, density=1.0, specific_heat=1.0)

    part = LPSystem(asm, 0.0, test_matl, False)

    # Heat from margin nodes to surface: Q = ΔT * L
    cond_left_left = block.depth * block.height / (block.width / 2.0)  # 1.33
    cond_left_up = block.width * block.depth / (block.height / 2.0)  # 3
    cond_left_surf = cond_left_left + cond_left_up  # 4.33
    cond_right_right = 1.0 / (
        1.0 / cond_left_left + 1.0 / (block.depth * block.height * 1.0)
    )  # .8
    cond_right_down = 1.0 / (
        1.0 / cond_left_up + 1.0 / (block.width * block.depth * 1.0)
    )  # 1.5
    cond_right_surf = cond_right_right + cond_right_down  # 2.3
    part_cond_left_to_right = 1 / (1 / cond_left_surf + 1 / cond_right_surf)  # 1.5
    result = part.solve([TempBC(left, 0.0), FilmBC(right, 1.0, 1.0)])
    measured_part_cond_left_to_right0 = -result[left].heat()
    measured_part_cond_left_to_right1 = result[right].heat()
    # print(f"{part_cond_left_to_right=} {measured_part_cond_left_to_right0=} {measured_part_cond_left_to_right1=}")
    assert allclose(
        [measured_part_cond_left_to_right0],
        part_cond_left_to_right,
        rtol=0.0,
        atol=1e-6,
    )
    assert allclose(
        [measured_part_cond_left_to_right1],
        part_cond_left_to_right,
        rtol=0.0,
        atol=1e-6,
    )


def test_stationary_solution_with_orthotropic_material():
    """Test stationary solution with orthotropic material

    Test by conductance (L) measurement on cuboid in x, y and z
    direction. Properties are set that conductance in all directions
    is 1.
    Measurement is done by applying a fixed temperature (T) of 1 on one
    surface and a fixed temperature of 0 on the opposite surface.
    Equation for measurement: L = Q/(T - T_opposite)
    """
    width, hgt, depth = 1.0, 0.5, 0.25
    # Set conductivity that conductance in all directions equals 1.0
    area_x, area_y, area_z = hgt * depth, width * depth, width * hgt
    condy_x, condy_y, condy_z = width / area_x, hgt / area_y, depth / area_z

    matl = Solid(
        orthotropic_conductivity=[condy_x, condy_y, condy_z],
        specific_heat=0.0,
        density=0.0,
    )
    with Assembly() as asm:
        cube = Cube(
            'block',
            position=(0.0, 0.0, 0.0),
            width=width,
            width_divisions=2,
            height=hgt,
            height_divisions=2,
            depth=depth,
            depth_divisions=2,
        )
        left = Surface(name='left', faces=[cube.face.left])
        right = Surface(name='right', faces=[cube.face.right])
        btm = Surface(name='bottom', faces=[cube.face.bottom])
        top = Surface(name='top', faces=[cube.face.top])
        back = Surface(name='back', faces=[cube.face.back])
        front = Surface(name='front', faces=[cube.face.front])

    cuboid = LPSystem(asm, 0.0, matl, False)

    # X direction left to right
    bcs = [TempBC(left, temp=1.0), TempBC(right, temp=0.0)]
    result = cuboid.solve(bcs)
    measured_part_cond = result[left].heat()
    assert allclose([1.0], [measured_part_cond], rtol=0, atol=0.0001)
    # Y direction bottom to top
    bcs = [TempBC(btm, temp=1.0), TempBC(top, temp=0.0)]
    result = cuboid.solve(bcs)
    measured_part_cond = result[btm].heat()
    assert allclose([1.0], [measured_part_cond], rtol=0, atol=0.0001)
    # Z direction front to back
    bcs = [TempBC(back, temp=1.0), TempBC(front, temp=0.0)]
    result = cuboid.solve(bcs)
    measured_part_cond = result[back].heat()
    assert allclose([1.0], [measured_part_cond], rtol=0, atol=0.0001)
