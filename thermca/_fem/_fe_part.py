from __future__ import annotations
from collections import namedtuple
from collections.abc import Mapping, Sequence
from keyword import iskeyword
from typing import Optional, NamedTuple
from dataclasses import dataclass, field
from unicodedata import normalize

from numpy import array, ones, repeat, unique, vstack
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from thermca._mesh import (
    Mesh,
    TETRA,
    TRIANGLE,
    triangles_area,
    tetras_vol,
    block_center_point,
)
from thermca._materials import Solid
from thermca._baseelements import ModelElement, NetDat, check_name

def _body_materials(body_names, matl):
    """Resolve materials in tetrahedron block order."""
    if isinstance(matl, Solid):
        return (matl,) * len(body_names)
    if isinstance(matl, Mapping):
        missing = set(body_names) - matl.keys()
        extra = matl.keys() - set(body_names)
        if missing or extra:
            raise ValueError(
                f"Material names must match body names. "
                f"Missing: {sorted(missing)!r}; extra: {sorted(extra, key=repr)!r}."
            )
        # Match the solver's block order regardless of the order of the mapping
        materials = tuple(matl[name] for name in body_names)
    elif isinstance(matl, Sequence):
        materials = tuple(matl)
    else:
        raise TypeError("Expected a Solid or a sequence or mapping of Solid materials.")
    if len(materials) != len(body_names):
        raise ValueError("Expected one material for each tetrahedron body block.")
    if not all(isinstance(material, Solid) for material in materials):
        raise TypeError("Body materials must be Solid instances.")
    return materials


def _connected_body_vertices(tetras):
    """Return the used mesh vertex indices and compact tetrahedron connectivity."""
    # used_verts maps compact vertex indices back to the original mesh indices.
    # cell_verts gives the compact index of each corner in the flattened tetrahedrons.
    used_verts, cell_verts = unique(tetras.ravel(), return_inverse=True)
    cells = cell_verts.reshape(tetras.shape)
    # Three edges from the first vertex connect each tetrahedron. Use mesh vertex
    # indices because coincident coordinates with different indices have separate DOFs.
    rows = repeat(cells[:, 0], 3)
    cols = cells[:, 1:].ravel()
    count = len(used_verts)
    graph = csr_matrix(
        (ones(rows.size, dtype=bool), (rows, cols)), shape=(count, count)
    )
    if connected_components(graph, directed=False, return_labels=False) != 1:
        raise ValueError(
            "FEPart body mesh must be connected through shared tetrahedron vertices. "
            "Remesh disconnected bodies with shared vertices at their interfaces."
        )
    return used_verts, cells


def _body_tuple_type(body_names):
    original_names = set(body_names)
    # Python normalizes identifiers when compiling the named tuple constructor.
    # Reserve the normalized spellings and give exact mesh names priority.
    normalized_names = [normalize('NFKC', name) for name in body_names]
    reserved_fields = set(normalized_names)
    used_fields = set()
    fields = []
    for idx, (name, field_name) in enumerate(zip(body_names, normalized_names)):
        if (
            field_name.startswith('_')
            or iskeyword(field_name)
            or field_name in used_fields
            or (field_name != name and field_name in original_names)
        ):
            field_name = f'body_{idx}'
            while field_name in reserved_fields or field_name in used_fields:
                field_name += '_'
        fields.append(field_name)
        used_fields.add(field_name)
    body_tuple = namedtuple('BodyTuple', fields)
    # Expose original mesh names for getattr lookups where they do not shadow tuple
    # attributes. Dot access in Python source still normalizes the name.
    for name, field_name in zip(body_names, fields):
        if name != field_name and not hasattr(body_tuple, name):
            setattr(body_tuple, name, getattr(body_tuple, field_name))
    return body_tuple


@dataclass
class FEPart(ModelElement):
    """Finite element model of solid part

    See ``lumped_conductance()`` for the steady-state body and surface
    network used in result plots.

    Args:
        mesh: Mesh with one or more tetrahedron body blocks and at
            least one triangle surface block. All tetrahedrons must form
            one connected mesh through shared vertex indices, which also
            identify shared temperature degrees of freedom. Surfaces are
            interfaces for heat exchange between model elements.
        material: One Solid for all bodies, a sequence of Solid materials
            in tetrahedron block order, or a mapping from body names
            to Solid materials. Unless temperature_dependent is enabled,
            properties are set at the initial temperature of the part.
            A new Network uses the current assignment.
        initial_temperature: Initial temperature
        position: Origin position with the x, y and z coordinate; The
            x-axis points to the right, the y-axis points up, and the
            z-axis points toward the viewer.
        reduced_degrees_of_freedom: Controls the degree of freedom (DOF) of the FE-system
            and thus influences its accuracy. If None, a full
            FE-system gets created. Otherwise, a number has to be
            given, defining the DOF of a MOR-system (reduced model
            order). For each coupling surface a MOR-system will be
            generated. Good results have been found for values in the
            range from 7 to 30 while 10 seems to be a good start.
            Each thermal component must have a conductance path to a
            linked surface at the initial temperature.
        reduction_reference_temperature: Reference temperature for MOR simulation; For
            best accuracy, the temperatures should stay near this
            temperature during the simulation. If None, 'initial_temperature' is
            chosen.
        temperature_dependent: Switch for temperature dependent material
            behavior; If the model has reduced DOF, temperature
            dependent material is not supported.
        name: Name of the part.

    Attributes:
        body: Body blocks in mesh order, with a material and volume.
            Use ``getattr(body, name)`` for exact Unicode name lookup.
            Bodies whose names collide with named tuple attributes
            are available by position or by field name in ``_fields``.
        surface: Coupling surfaces
    """

    mesh: Mesh
    material: Solid | Sequence[Solid] | Mapping[str, Solid]
    initial_temperature: float = 0.0
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    reduced_degrees_of_freedom: Optional[int] = None
    reduction_reference_temperature: Optional[float] = None
    temperature_dependent: bool = False
    body: NamedTuple[FEPartBody] = field(init=False)
    surface: NamedTuple[FEPartSurf] = field(init=False)
    name: str = ''
    _net_dat: NetDat = field(init=False, repr=False)

    def __post_init__(self):
        if self.name:
            check_name(self.name)
        self._body_mesh = self.mesh.extract_type(TETRA)
        self._surf_meshes = self.mesh.extract_type(TRIANGLE)

        names = self._body_mesh.block_names + self._surf_meshes.block_names
        for name in names:
            check_name(name)
        if len(names) != len(set(names)):
            raise ValueError(f"Names of bodies and surfaces {names} are not unique!")

        if not self._body_mesh.cell_blocks or not self._surf_meshes.cell_blocks:
            raise ValueError(
                "Expected at least one tetrahedron body and one triangle surface."
            )
        if any(
            len(cells) == 0
            for cells in self._body_mesh.cell_blocks + self._surf_meshes.cell_blocks
        ):
            raise ValueError("Body and surface cell blocks must contain cells.")
        self._resolve_body_materials()
        tetras = vstack(self._body_mesh.cell_blocks)
        self._body_connectivity = (tetras, _connected_body_vertices(tetras))

        from thermca._parameters import bind
        bind(self)
        self.initial_temperature = float(self.initial_temperature)

        if self.reduced_degrees_of_freedom is not None:
            self.reduced_degrees_of_freedom = int(self.reduced_degrees_of_freedom)
            if self.reduced_degrees_of_freedom < 1:
                raise Exception("The degree of freedom must be at least 1.")
            if self.reduction_reference_temperature is None:
                self.reduction_reference_temperature = self.initial_temperature
        if self.reduction_reference_temperature is not None:
            self.reduction_reference_temperature = float(self.reduction_reference_temperature)

        BodyTuple = _body_tuple_type(self._body_mesh.block_names)
        SfcTuple = namedtuple('SfcTuple', self._surf_meshes.block_names)
        bodies = [FEPartBody(self, name) for name in self._body_mesh.block_names]
        self.body = BodyTuple(*bodies)
        # Use all tetrahedrons to place the part's docking point for visualization
        self._net_dat = NetDat(
            posn=array(self.position),
            dock_lctn=block_center_point(self._body_mesh.points, tetras),
        )
        surfs = [
            FEPartSurf(self, name, self.initial_temperature, self.position)
            for name in self._surf_meshes.block_names
        ]
        self.surface = SfcTuple(*surfs)
        # A failed part construction must not leave orphan surfaces in the model.
        self._register()
        for surface in self.surface:
            surface._register()

    def _resolve_body_materials(self):
        # Validate again at network assembly because material can change after construction.
        materials = _body_materials(self._body_mesh.block_names, self.material)
        orthotropic = any(matl._orthotropic_condy is not None for matl in materials)
        if self.temperature_dependent and orthotropic:
            raise ValueError(
                "Temperature dependent orthotropic material is not supported."
            )
        if self.reduced_degrees_of_freedom is not None and (self.temperature_dependent or orthotropic):
            raise ValueError(
                "Order reduced part element does not support temperature dependent "
                "or orthotropic material properties."
            )
        return materials

    def volume(self):
        """Volume of the part"""
        return sum(body.volume() for body in self.body)

    def lumped_conductance(self):
        """Return the steady-state conductance matrix at initial_temperature.

        Static condensation relates volume-weighted body temperatures
        and area-weighted surface temperatures to heat inputs. Matrix
        rows and columns follow body order, then surface order. The
        matrix has units of W/K and maps temperatures to watts for
        simultaneous heating or cooling at multiple locations.

        The result plot shows effective pair conductances, with zero
        net heat input at every other node. The reduction requires a
        thermally connected mesh and independent temperature averages.
        If the reduction is unavailable, this method raises ValueError
        and the result plot warns and omits the conductance links.
        """
        from thermca._fem._fe_system import FESystem

        system = FESystem(
            self._body_mesh,
            self._surf_meshes,
            self.initial_temperature,
            self._resolve_body_materials(),
            self.temperature_dependent,
            self.name,
            body_connectivity=getattr(self, '_body_connectivity', None),
        )
        if system.lump_cond_error is not None:
            raise ValueError(system.lump_cond_error)
        return system.lump_cond_matrix

    def __hash__(self):
        return id(self)


@dataclass(eq=False)
class FEPartBody:
    """Material and geometry of a named tetrahedron block in an FEPart.

    The part owns the thermal state. Coupling surfaces are the model elements
    used for external links and heat sources.
    """

    part: FEPart = field(repr=False)
    name: str

    def _idx(self):
        return self.part._body_mesh.block_names.index(self.name)

    @property
    def material(self) -> Solid:
        """Current material assigned to this body through the part."""
        return self.part._resolve_body_materials()[self._idx()]

    def volume(self):
        """Volume of this body block."""
        mesh = self.part._body_mesh
        return tetras_vol(mesh.points, mesh.cell_blocks[self._idx()])

    def capacity(self, temperature=None):
        """Lumped heat capacity in J/K at a uniform body temperature.

        The default temperature is the part's initial temperature.
        """
        if temperature is None:
            temperature = self.part.initial_temperature
        return self.volume() * float(self.material.interpolate_volumetric_capacity(temperature))


@dataclass
class FEPartSurf(ModelElement):
    """Coupling surface as surf for links in Model"""

    part: FEPart
    name: str
    init_temp: float
    posn: tuple[float, float, float]
    _net_dat: NetDat = field(init=False, repr=False)

    def __post_init__(self):
        dock_lctn = block_center_point(
            self.part._surf_meshes.points,
            self.part._surf_meshes.cell_blocks[self._idx()],
        )
        self._net_dat = NetDat(
            posn=array(self.posn), dock_lctn=dock_lctn, areas=array([self.area()])
        )

    def _idx(self):
        return self.part._surf_meshes.block_names.index(self.name)

    def area(self):
        """Coupling surface area"""
        points = self.part._surf_meshes.points
        cells = self.part._surf_meshes.cell_blocks[self._idx()]
        return triangles_area(points, cells)

    def __hash__(self):
        return id(self)
