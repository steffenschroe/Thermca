"""Cylinder geometry element with a coordinate-aligned axis"""

from __future__ import annotations
from typing import Literal, NamedTuple, Optional
from dataclasses import dataclass, field
from math import tau, isfinite


from thermca._lpm._asm import AssemblyElement, BodyFace

EQUAL_VOL = 'equal_vol'
EQUAL_RAD = 'equal_rad'


class Inner(BodyFace):
    def area(self):
        return tau * self.body.inner_radius * self.body.length


class Outer(BodyFace):
    def area(self):
        return tau * self.body.outer_radius * self.body.length


class Base(BodyFace):
    def area(self):
        return tau / 2.0 * (self.body.outer_radius**2 - self.body.inner_radius**2)


class End(BodyFace):
    def area(self):
        return tau / 2.0 * (self.body.outer_radius**2 - self.body.inner_radius**2)


class CylFaces(NamedTuple):
    inner: Optional[Inner]
    outer: Outer
    base: Base
    end: End


@dataclass
class Cylinder(AssemblyElement):
    """Open or closed cylinder

    The cylinder represents axis-symmetric cylindrical temperature fields.
    The body can be divided axially and radially into sub-cylinders.

    Args:
        length: Length along the cylinder axis
        inner_radius: Inner radius
        outer_radius: Outer radius
        length_divisions: Number of segments in length direction
        radial_divisions: Number of segments in radial direction
        position: Base center with the x, y and z coordinate; The
            x-axis points to the right, the y-axis points up, and the
            z-axis points toward the viewer.
        axis: Positive coordinate direction from base to end
        face: Faces 'inner', 'outer', 'base' and 'end' of the cylinder.
        name: Name of the cylinder.
        radial_division_mode: It sets the mode to divide the cylinder in
            radial direction. 'EQUAL_VOL' gives equal volumes.
            'EQUAL_RAD' divides in equal radii segments.
    """

    name: str = ''
    length: float = 1.0
    inner_radius: float = 0.0
    outer_radius: float = 1.0
    length_divisions: int = 1
    radial_divisions: int = 1
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    face: CylFaces = field(init=False)
    radial_division_mode: str = EQUAL_VOL
    axis: Literal['x', 'y', 'z'] = field(default='x', kw_only=True)

    def __post_init__(self):
        if self.axis not in ('x', 'y', 'z'):
            raise ValueError("Argument 'axis' must be 'x', 'y' or 'z'.")
        AssemblyElement.__init__(self)
        if self.length_divisions < 1 or self.radial_divisions < 1:
            raise ValueError("Argument 'inner_radius', 'length_divisions' should be >= 1!")
        if not (
            isfinite(self.inner_radius)
            and isfinite(self.outer_radius)
            and 0.0 <= self.inner_radius < self.outer_radius
        ):
            raise ValueError(
                "Radii must be finite and satisfy 0 <= inner_radius < outer_radius."
            )
        if self.length <= 0.0 or self.outer_radius <= 0.0:
            raise ValueError("Argument `length` and `outer_radius` should be > 0!")

        self.face = CylFaces(
            inner=(Inner('inner', self) if self.inner_radius > 0.0 else None),
            outer=Outer('outer', self),
            base=Base('base', self),
            end=End('end', self),
        )

    def volume(self):
        """Cylinder volume"""
        return self.face.base.area() * self.length
