from __future__ import annotations
from dataclasses import dataclass, field
from collections import namedtuple
from collections.abc import Mapping, Sequence
from typing import NamedTuple

from thermca._lpm._asm import Assembly, Body
from thermca._lpm._cube import Cube
from thermca._lpm._cyl import Cylinder
from thermca._materials import Solid  # for type hints
from thermca._baseelements import ModelElement, check_name, NetDat
from thermca._lpm._lp_construction import create_lp_elems, resolve_body_materials

from numpy import array
from scipy import spatial


@dataclass
class LPPart(ModelElement):
    """Lumped parameter model of solid part

    Args:
        assembly: An assembly defines the geometry as connected rectangular
            blocks and cylinders. Additionally, surfaces are defined as
            interfaces for heat exchange between the model elements.
        material: One Solid for the entire part, a mapping from Body names
            to Solid materials, or a sequence in Body declaration order.
            With per-body materials, every Cube and Cylinder must belong to one Body.
            Material properties are evaluated at initial_temperature unless temperature_dependent is enabled.
        initial_temperature: Initial temperature
        position: Origin position with the x, y and z coordinate; The
            x-axis points to the right, the y-axis points up, and the
            z-axis points toward the viewer.
        temperature_dependent: Switch for temperature dependent material
            behavior
        name: Name of the part.

    Attributes:
        surface: Coupling surfaces
        body: Named body groups with their assigned materials and volumes
    """

    assembly: Assembly
    material: Solid | Mapping[str, Solid] | Sequence[Solid]
    initial_temperature: float = 0.0
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    temperature_dependent: bool = False
    surface: NamedTuple[LPPartSurf] = field(init=False)
    body: NamedTuple[LPPartBody] = field(init=False)
    name: str = ''
    _net_dat: NetDat = field(init=False, repr=False)

    def __post_init__(self):
        bodies, _, elem_matls = resolve_body_materials(self.assembly, self.material)
        if self.temperature_dependent and any(m._orthotropic_condy is not None for m in elem_matls):
            raise ValueError("Temperature dependent orthotropic material is not supported!")
        BodyTuple = namedtuple('BodyTuple', bodies)
        self.body = BodyTuple(*(LPPartBody(self, body) for body in bodies.values()))
        lp_blocks, lp_cyls, lp_link_surfs, force_cont_pairs = create_lp_elems(self.assembly)
        surf = {
            link_surf.name: LPPartSurf(
                self,
                link_surf.name,
                self.initial_temperature,
                self.position,
                NetDat(
                    posn=array(self.position),
                    dock_lctn=link_surf.dock_lctn(),
                    areas=array([link_surf.area()]),
                ),
                link_surf.area,
            )
            for link_surf in lp_link_surfs
        }
        SurfTuple = namedtuple('SfcTuple', surf)
        self.surface = SurfTuple(**surf)
        # Body "center" as central node location
        node_lctns = [
            posn
            for body in lp_blocks + lp_cyls
            for posn in body.node_lctns() + body.posn
        ]
        node_lctns = array(node_lctns)
        point_cloud_center = node_lctns.mean(axis=0)
        center_point_idx = spatial.KDTree(node_lctns).query(point_cloud_center)[1]
        dock_lctn = node_lctns[center_point_idx]
        self._net_dat = NetDat(
            posn=array(self.position),
            dock_lctn=dock_lctn,
        )
        # A failed part construction must not leave orphan surfaces in the model.
        self._register()
        for surf in self.surface:
            surf._register()

    def volume(self):
        """Volume of the part"""
        # The volume is sometimes needed during model creation.
        # For this purpose calculate it using body data.
        block = self.assembly._get_all_elems_of_type(Cube)
        cyl = self.assembly._get_all_elems_of_type(Cylinder)
        return sum(body.volume() for body in block + cyl)

    def __hash__(self):
        return id(self)


@dataclass(eq=False)
class LPPartBody:
    """A named body group and its material in an LPPart."""

    part: LPPart = field(repr=False)
    _body: Body = field(repr=False)

    @property
    def name(self) -> str:
        return self._body.name

    @property
    def material(self) -> Solid:
        """Current material assigned to this body through the part."""
        _, materials, _ = resolve_body_materials(self.part.assembly, self.part.material)
        return materials[self.name]

    def volume(self):
        """Volume of the cubes and cylinders in this body."""
        return sum(elem.volume() for elem in self._body.elements)


@dataclass
class LPPartSurf(ModelElement):
    """Coupling surface as surf for links in Model"""

    part: LPPart
    name: str
    init_temp: float
    posn: tuple[float, float, float]
    _net_dat: NetDat = field(repr=False)
    area: callable  # Coupling surface area

    def __post_init__(self):
        check_name(self.name)

    def _idx(self):
        return self.part.surface._fields.index(self.name)

    def __hash__(self):
        return id(self)
