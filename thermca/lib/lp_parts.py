"""Functions to create basic lumped parameter parts"""

from thermca._lpm._asm import Assembly
from thermca._lpm._lp_part import LPPart
from thermca._lpm._cyl import Cylinder, EQUAL_VOL
from thermca._lpm._cube import Cube
from thermca._lpm._asm import Surface

__all__ = ['block', 'pipe', 'rod']


def block(
    material,
    initial_temperature: float = 0.0,
    width: float = 1.0,
    height: float = 1.0,
    depth: float = 1.0,
    width_divisions: int = 1,
    height_divisions: int = 1,
    depth_divisions: int = 1,
    position: tuple[float, float, float] = (0.0, 0.0, 0.0),
    name: str = '',
):
    """Creates a block with surfaces 'left', 'right', 'bottom', 'top', 'back, 'front'."""
    with Assembly() as asm:
        cube_rod = Cube(
            width=width,
            height=height,
            depth=depth,
            width_divisions=width_divisions,
            height_divisions=height_divisions,
            depth_divisions=depth_divisions,
            name=name,
        )
        for face in cube_rod.face:
            Surface(name=face.name, faces=[face])
    block_part = LPPart(
        assembly=asm,
        material=material,
        initial_temperature=initial_temperature,
        position=position,
        name=name,
    )
    return block_part


def pipe(
    material,
    initial_temperature: float = 0.0,
    length: float = 1.0,
    inner_radius: float = 0.2,
    outer_radius: float = 0.25,
    length_divisions: int = 1,
    radial_divisions: int = 1,
    position: tuple[float, float, float] = (0.0, 0.0, 0.0),
    radial_division_mode: str = EQUAL_VOL,
    name: str = '',
):
    """Creates a pipe with surfaces 'base', 'end', 'outer', 'inner'."""
    with Assembly() as asm:
        cyl_rod = Cylinder(
            length=length,
            inner_radius=inner_radius,
            outer_radius=outer_radius,
            length_divisions=length_divisions,
            radial_divisions=radial_divisions,
            position=position,
            radial_division_mode=radial_division_mode,
            name=name,
        )
        Surface(name='base', faces=[cyl_rod.face.base])
        Surface(name='end', faces=[cyl_rod.face.end])
        Surface(name='outer', faces=[cyl_rod.face.outer])
        if inner_radius > 0.0:
            Surface(name='inner', faces=[cyl_rod.face.inner])

    rod_part = LPPart(
        assembly=asm,
        material=material,
        initial_temperature=initial_temperature,
        name=name,
    )
    return rod_part


def rod(
    material,
    initial_temperature: float = 0.0,
    length: float = 1.0,
    outer_radius: float = 0.25,
    length_divisions: int = 1,
    radial_divisions: int = 1,
    position: tuple[float, float, float] = (0.0, 0.0, 0.0),
    radial_division_mode: str = EQUAL_VOL,
    name: str = '',
):
    """Creates a round rod with surfaces 'base', 'end', 'outer'."""
    return pipe(
        material=material,
        initial_temperature=initial_temperature,
        length=length,
        inner_radius=0.0,
        outer_radius=outer_radius,
        length_divisions=length_divisions,
        radial_divisions=radial_divisions,
        position=position,
        radial_division_mode=radial_division_mode,
        name=name,
    )
