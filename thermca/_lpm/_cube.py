"""Axis aligned rectangular cuboid geometry element"""

from __future__ import annotations
from typing import NamedTuple
from dataclasses import dataclass, field


from thermca._lpm._asm import AssemblyElement, BodyFace


class Left(BodyFace):
    def area(self):
        return self.body.height * self.body.depth


class Right(BodyFace):
    def area(self):
        return self.body.height * self.body.depth


class Btm(BodyFace):
    def area(self):
        return self.body.width * self.body.depth


class Top(BodyFace):
    def area(self):
        return self.body.width * self.body.depth


class Back(BodyFace):
    def area(self):
        return self.body.height * self.body.width


class Front(BodyFace):
    def area(self):
        return self.body.height * self.body.width


class CubeFaces(NamedTuple):
    left: Left
    right: Right
    bottom: Btm
    top: Top
    back: Back
    front: Front


@dataclass
class Cube(AssemblyElement):
    """Axis aligned rectangular cuboid.

    The cuboid can be divided in volume-equal sub-blocks.

    Args:
        width: Width in horizontal x-direction
        height: Height in vertical y-direction
        depth: Depth in z-direction
        width_divisions: Number of segments in width direction
        height_divisions: Number of segments in height direction
        depth_divisions: Number of segments in depth direction
        position: Origin position with the x, y and z coordinate; The
            x-axis points to the right, the y-axis points up, and the
            z-axis points toward the viewer.
        face: Faces 'lef', 'right', 'bottom', 'top', 'back' and 'front'
            of the block.
        name: Block name
    """

    name: str = ''
    width: float = 1.0
    height: float = 1.0
    depth: float = 1.0
    width_divisions: int = 1
    height_divisions: int = 1
    depth_divisions: int = 1
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    face: CubeFaces = field(init=False)

    def __post_init__(self):
        AssemblyElement.__init__(self)
        if self.width <= 0.0 or self.height <= 0.0 or self.depth <= 0.0:
            raise ValueError(
                "The arguments `width` and `height` and `depth` " "should be > 0."
            )
        if self.width_divisions < 1 or self.height_divisions < 1 or self.depth_divisions < 1:
            raise ValueError("The subdivision in each dimension should be >= 0.")
        self.face = CubeFaces(
            left=Left('left', self),
            right=Right('right', self),
            bottom=Btm('bottom', self),
            top=Top('top', self),
            back=Back('back', self),
            front=Front('front', self),
        )

    def volume(self):
        """Cube volume"""
        return self.width * self.height * self.depth
