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

from thermca.mesh import (
    Mesh,
    TETRA,
    TRIANGLE,
    triangles_area,
    tetras_vol,
    block_center_point,
)
from thermca.materials import Solid
from thermca.baseelements import ModelElement, NetDat, check_name

# Method to calculate lumped conductance parameters for visualisation
SFC_TO_CENTER_PLANE = 'surf_to_center_plane'
SFC_TO_SFC = 'surf_to_surf'
BODY_SFC_NETWORK = 'static_condensation'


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

    Args:
        mesh: Mesh with one or more tetrahedron body blocks and at
            least one triangle surface block. All tetrahedrons must form
            one connected mesh through shared vertex indices, which also
            identify shared temperature degrees of freedom. Surfaces are
            interfaces for heat exchange between model elements.
        matl: One Solid for all bodies, a sequence of Solid materials
            in tetrahedron block order, or a mapping from body names
            to Solid materials. Unless temp_dependent is enabled,
            properties are set at the initial temperature of the part.
            A new Network uses the current assignment.
        init_temp: Initial temperature
        posn: Origin position with the x, y and z coordinate; The
            x-axis points to the right, the y-axis points up, and the
            z-axis points toward the viewer.
        mor_dof: Controls the degree of freedom (DOF) of the FE-system
            and thus influences its accuracy. If None, a full
            FE-system gets created. Otherwise, a number has to be
            given, defining the DOF of a MOR-system (reduced model
            order). For each coupling surface a MOR-system will be
            generated. Good results have been found for values in the
            range from 7 to 30 while 10 seems to be a good start.
            Each thermal component must have a conductance path to a
            linked surface at the initial temperature.
        mor_ref_temp: Reference temperature for MOR simulation; For
            best accuracy, the temperatures should stay near this
            temperature during the simulation. If None, 'init_temp' is
            chosen.
        lump_cond_meth: Selects how to calculate lumped conductances
            in W/K using material properties at ``init_temp``. These
            estimates are used for plotting. The full FE simulation
            uses its assembled conductance matrix.

            - ``BODY_SFC_NETWORK`` (default) uses static condensation to
              relate volume-weighted body and area-weighted surface
              temperatures to steady-state heat inputs. It requires a
              thermally connected mesh and independent temperature
              averages. Each plotted link shows the effective
              conductance with zero net heat input at all other nodes.
              Use ``lumped_conductance()`` for simultaneous heating or
              cooling at multiple locations.
            - ``SFC_TO_SFC`` fits a resistance star for each body
              using its coupling surfaces and shared interfaces. Each
              measurement applies equal and opposite heat loads to two
              patches and uses the difference of their area-weighted
              temperatures. The fit approximates each measured
              resistance as the sum of two star arms. For a link
              between bodies, the two interface arms are combined in
              series. An underdetermined fit omits the body's links.
              A nonpositive fitted resistance omits the affected link.
              Both cases emit a warning.
            - ``SFC_TO_CENTER_PLANE`` measures conduction between a body
              center cut and a touching coupling surface, or between the
              center cuts of two bodies sharing facets. For each link,
              the cuts follow mesh facets near planes normal to the
              line between the endpoint centers. Empty or overlapping
              cuts emit a warning and omit the link. Use this method
              when the reference is a physical center plane. Accuracy
              depends on mesh alignment.
            - ``None`` skips the lumped conductance calculation.
        temp_dependent: Switch for temperature dependent material
            behavior; If the model has reduced DOF, temperature
            dependent material is not supported.
        name: Name of the part.

    Attributes:
        body: Body blocks in mesh order, with a material and volume.
            Use ``getattr(body, name)`` for exact Unicode name lookup.
            Bodies whose names collide with named tuple attributes
            are available by position or by field name in ``_fields``.
        surf: Coupling surfaces
    """

    mesh: Mesh
    matl: Solid | Sequence[Solid] | Mapping[str, Solid]
    init_temp: float = 0.0
    posn: tuple[float, float, float] = (0.0, 0.0, 0.0)
    mor_dof: Optional[int] = None
    mor_ref_temp: Optional[float] = None
    lump_cond_meth: str | None = BODY_SFC_NETWORK
    temp_dependent: bool = False
    body: NamedTuple[FEPartBody] = field(init=False)
    surf: NamedTuple[FEPartSurf] = field(init=False)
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

        if self.lump_cond_meth not in (
            None,
            SFC_TO_SFC,
            SFC_TO_CENTER_PLANE,
            BODY_SFC_NETWORK,
        ):
            raise Exception(
                f"Given lumped_cond_meth '{self.lump_cond_meth}' is not supported!"
            )

        self.init_temp = float(self.init_temp)

        if self.mor_dof is not None:
            self.mor_dof = int(self.mor_dof)
            if self.mor_dof < 1:
                raise Exception("The degree of freedom must be at least 1.")
            if self.mor_ref_temp is None:
                self.mor_ref_temp = self.init_temp
        if self.mor_ref_temp is not None:
            self.mor_ref_temp = float(self.mor_ref_temp)

        BodyTuple = _body_tuple_type(self._body_mesh.block_names)
        SfcTuple = namedtuple('SfcTuple', self._surf_meshes.block_names)
        bodies = [FEPartBody(self, name) for name in self._body_mesh.block_names]
        self.body = BodyTuple(*bodies)
        # Use all tetrahedrons to place the part's docking point for visualization
        self._net_dat = NetDat(
            posn=array(self.posn),
            dock_lctn=block_center_point(self._body_mesh.points, tetras),
        )
        super().__init__()
        surfs = [
            FEPartSurf(self, name, self.init_temp, self.posn)
            for name in self._surf_meshes.block_names
        ]
        self.surf = SfcTuple(*surfs)

    def _resolve_body_materials(self):
        # Validate again at network assembly because matl can change after construction.
        materials = _body_materials(self._body_mesh.block_names, self.matl)
        orthotropic = any(matl._orthotropic_condy is not None for matl in materials)
        if self.temp_dependent and orthotropic:
            raise ValueError(
                "Temperature dependent orthotropic material is not supported."
            )
        if self.mor_dof is not None and (self.temp_dependent or orthotropic):
            raise ValueError(
                "Order reduced part element does not support temperature dependent "
                "or orthotropic material properties."
            )
        return materials

    def vol(self):
        """Volume of the part"""
        return sum(body.vol() for body in self.body)

    def lumped_conductance(self, *, method=BODY_SFC_NETWORK):
        """Compute the conductance matrix in W/K at init_temp.

        Rows and columns follow the order in self.body, then self.surf.
        For ``BODY_SFC_NETWORK``, the matrix maps body and surface
        mean temperatures to steady-state heat inputs in W. The plot
        shows effective two-node conductances with other nodes floating.

        For ``SFC_TO_SFC`` and ``SFC_TO_CENTER_PLANE``, negate an
        off-diagonal entry to get the fitted or measured conductance.
        Omitted links have a zero entry.
        """
        from thermca.fem.fe_system import FESystem

        if method not in (BODY_SFC_NETWORK, SFC_TO_CENTER_PLANE, SFC_TO_SFC):
            raise ValueError("A body-level conductance method is required.")
        system = FESystem(
            self._body_mesh,
            self._surf_meshes,
            self.init_temp,
            self._resolve_body_materials(),
            method,
            self.temp_dependent,
            self.name,
            body_connectivity=getattr(self, '_body_connectivity', None),
        )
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
    def matl(self) -> Solid:
        """Current material assigned to this body through the part."""
        return self.part._resolve_body_materials()[self._idx()]

    def vol(self):
        """Volume of this body block."""
        mesh = self.part._body_mesh
        return tetras_vol(mesh.points, mesh.cell_blocks[self._idx()])

    def capy(self, temp=None):
        """Lumped heat capacity in J/K at a uniform body temperature.

        The default temperature is the part's initial temperature.
        """
        if temp is None:
            temp = self.part.init_temp
        return self.vol() * float(self.matl.vol_capy_interp(temp))


@dataclass
class FEPartSurf(ModelElement):
    """Coupling surface as surf for links in Model"""

    part: FEPart
    name: str
    init_temp: float
    posn: tuple[float, float, float]
    _net_dat: NetDat = field(init=False, repr=False)

    def __post_init__(self):
        super().__init__()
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
