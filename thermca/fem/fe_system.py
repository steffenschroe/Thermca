"""Creates executable finite element systems from meshed parts"""

from warnings import warn
import os
from itertools import combinations
from typing import Iterable
from dataclasses import dataclass
import logging

# fmt: off
from numpy import (
    array, linalg, zeros, nonzero, full_like, empty_like, arange, sum as asum, empty,
    hstack, setdiff1d, vstack, full, array_equal, bincount, concatenate, repeat,
    sort, searchsorted, dtype, intp, asarray, ascontiguousarray, lexsort, abs as aabs,
    finfo, add, unique, intersect1d, isin, divide,
)
# fmt: on
from scipy.sparse import csr_matrix, diags, vstack as sparse_vstack
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu, spsolve

from thermca.mesh import (
    Mesh,
    triangles_center,
)
from thermca._utils.sparse import to_csr_data_idxs
from thermca.fem.fe_part import (
    BODY_SFC_NETWORK,
    SFC_TO_SFC,
    SFC_TO_CENTER_PLANE,
    _body_materials,
    _connected_body_vertices,
)
from thermca.static_bcs import TempBC, HeatBC, flatten_bcs

# skfem is the default FE-system for Thermca
import skfem as fe
from skfem.models.poisson import laplace, unit_load


@fe.BilinearForm
def orthotropic_laplace(u, v, w):
    return (
        w.kx * u.grad[0] * v.grad[0]
        + w.ky * u.grad[1] * v.grad[1]
        + w.kz * u.grad[2] * v.grad[2]
    )


@dataclass
class Surf:
    name: str


class FESystem:
    """Creates a FEM system from part meshes

    Body blocks form a connected mesh. Body and surface blocks use the
    same mesh point indices. Volume elements from different blocks
    contribute to the same degrees of freedom where they share vertices.

    Args:
        body_mesh: Mesh containing body tetrahedrons
        surf_meshes: Mesh containing triangle surfaces
        init_temp: Initial temperature
        matl: One material for all bodies, a sequence in body block order,
            or a mapping from body names to materials
        lump_cond_meth: Method to calculate lumped parameters
        temp_dependent: Temperature dependent material
        name: Name for debugging
        body_connectivity: Optional connectivity already validated by FEPart

    Attributes:
        C_surf: Output matrix of IO-system to get the mean coupling
            surface temperature
        C_body: Output matrix of IO-system to get the mean body temperature
        C_body_blocks: Volume-weighted mean temperatures for the body-level methods
        lump_body_capys: Initial heat capacities (J/K) in body block order
        lump_cond_matrix: Body and surface conductance matrix (W/K) for the body-level methods
        lump_link_conductances: Floating-node pair conductances (W/K) for BODY_SFC_NETWORK
        body_surf_contacts: Boolean facet contacts in body and surface block order
    """

    def __init__(
        self,
        body_mesh: Mesh,
        surf_meshes: Mesh,
        init_temp,
        matl,
        lump_cond_meth,
        temp_dependent,
        name: str = '',
        *,
        body_connectivity=None,
    ):
        self.init_temp = init_temp
        self.matl = matl
        self.surf_names = surf_meshes.block_names
        self.body_names = tuple(body_mesh.block_names)
        self.name = name
        body_matls = _body_materials(body_mesh.block_names, matl)
        if temp_dependent and any(m._orthotropic_condy is not None for m in body_matls):
            raise ValueError(
                "Temperature dependent orthotropic material is not supported!"
            )

        (
            body_basis,
            Qs,
            vert_to_dof_idx,
            dof_to_vert_idx,
            dof,
            surf_dof_idxs,
            surf_areas,
        ) = self._mesh_basis(body_mesh, surf_meshes, body_connectivity)

        self._assemble_body(
            body_basis,
            body_mesh.cell_blocks,
            body_matls,
            temp_dependent,
            lump_cond_meth in (BODY_SFC_NETWORK, SFC_TO_CENTER_PLANE, SFC_TO_SFC),
        )
        if temp_dependent:
            self.update_material_properties(full(dof, init_temp))

        self.Qs = Qs

        # Node-area weighted output matrix for surf mean temps
        C_surf = Qs.copy()
        for c in C_surf.T:
            nz_mask = c != 0.0
            num_dofs = asum(nz_mask)
            c_nz = c[nz_mask]
            c_mean = asum(c_nz) / num_dofs
            c_area_wgt = c_nz / c_mean
            c[nz_mask] = c_area_wgt * 1.0 / num_dofs
        self.C_surf = C_surf

        # Output matrix for volume weighted body mean temps
        self.C_body = self.Mx_diag / asum(self.Mx_diag)

        self.vert_to_dof_idx = vert_to_dof_idx
        self.dof_to_vert_idx = dof_to_vert_idx
        self.dof = dof
        self.surf_dof_idxs = surf_dof_idxs
        self.surf_areas = surf_areas

        self.lump_cond_matrix = None
        self.lump_link_conductances = None
        if lump_cond_meth in (BODY_SFC_NETWORK, SFC_TO_CENTER_PLANE, SFC_TO_SFC):
            volumes = self._body_node_volumes
            self.C_body_blocks = diags(1.0 / volumes.sum(axis=1).A1) @ volumes
            mesh = body_basis.mesh
            # A surface facet can touch two bodies. The exterior side has index -1.
            body_count = len(self.body_names)
            body_ends = array([len(cells) for cells in body_mesh.cell_blocks]).cumsum()
            element_bodies = repeat(arange(body_count), [len(c) for c in body_mesh.cell_blocks])
            facet_bodies = full(mesh.f2t.shape, -1, dtype=intp)
            valid = mesh.f2t >= 0
            facet_bodies[valid] = element_bodies[mesh.f2t[valid]]
            self.body_surf_contacts = zeros((body_count, len(self.surf_names)), dtype=bool)
            for surf_idx, name in enumerate(self.surf_names):
                adjacent = facet_bodies[:, mesh.boundaries[name]]
                self.body_surf_contacts[adjacent[adjacent >= 0], surf_idx] = True

        if lump_cond_meth is None:
            surf_conds = full_like(surf_areas, 1e-32)
        elif lump_cond_meth == SFC_TO_SFC:
            self.lump_cond_matrix = self._surface_to_surface_conductances(
                body_basis, body_matls, body_ends, facet_bodies
            )
            surf_conds = -self.lump_cond_matrix[body_count:, :body_count].sum(axis=1)
        elif lump_cond_meth == SFC_TO_CENTER_PLANE:
            self.lump_cond_matrix = self._center_plane_conductances(
                body_basis, body_matls, body_ends, facet_bodies
            )
            surf_conds = -self.lump_cond_matrix[body_count:, :body_count].sum(axis=1)
        elif lump_cond_meth == BODY_SFC_NETWORK:
            self.lump_cond_matrix = self._conductance_from_body_and_surface_means()
            # The existing plot shows one link per surface. Use the magnitude of
            # its heat flow when all body means are 1 K above all surface means.
            surf_conds = aabs(
                self.lump_cond_matrix[body_count:, :body_count].sum(axis=1)
            )
        self.lump_surf_conds = surf_conds
        self.lump_capy = self.M_diag.sum()

    def update_material_properties(self, body_temps):
        self.L.data.fill(0.0)
        self.M_diag.fill(0.0)
        # Interface nodes receive conductance and capacity from every adjacent body
        for matl, nodes, mx, rows, cols, data_idxs, lx in self._body_material_data:
            node_temps = body_temps[nodes]
            matl.check_limits(node_temps)
            # Evaluate conductivity at the mean temperature of the two coupled nodes
            cond_temp = (body_temps[rows] + body_temps[cols]) / 2.0
            self.L.data[data_idxs] += matl.condy_interp(cond_temp) * lx
            self.M_diag[nodes] += matl.vol_capy_interp(node_temps) * mx
        # Restore zero row sums so a uniform temperature produces no internal heat flow
        self.L.data[self.L_diag_data_idxs] = -self.L.sum(axis=1).ravel()

    def _assemble_body(
        self, basis, cell_blocks, body_matls, temp_dependent, body_means
    ):
        # Each linear tetrahedral shape function integrates to one quarter of
        # the cell volume. Scatter these integrals directly to the shared nodes.
        nodal_volumes = basis.dx.sum(axis=1) / 4.0
        cell_dofs = basis.element_dofs.T
        self.Mx_diag = bincount(
            cell_dofs.ravel(), weights=repeat(nodal_volumes, 4), minlength=basis.N
        )
        block_sizes = array([len(cells) for cells in cell_blocks], dtype=intp)
        body_starts = hstack((0, block_sizes.cumsum()[:-1]))
        body_volumes = 4.0 * add.reduceat(nodal_volumes, body_starts)
        self.lump_body_capys = body_volumes * array(
            [material.vol_capy_interp(self.init_temp) for material in body_matls]
        )
        if body_means or temp_dependent:
            # Each entry keeps only this body's contribution at a shared FE node.
            self._body_node_volumes = csr_matrix(
                (
                    repeat(nodal_volumes, 4),
                    (
                        repeat(arange(len(cell_blocks)), 4 * block_sizes),
                        cell_dofs.ravel(),
                    ),
                ),
                shape=(len(cell_blocks), basis.N),
            )
        self._body_capy_materials = body_matls if temp_dependent else None
        # The combined mesh keeps each body's elements in a contiguous range
        # in block order. Use those ranges to assign each element its material.
        elements_by_material = {}
        start = 0
        for cells, material in zip(cell_blocks, body_matls):
            stop = start + len(cells)
            _, ranges = elements_by_material.setdefault(id(material), (material, []))
            ranges.append(slice(start, stop))
            start = stop

        if not temp_dependent:
            # Assign properties per element and assemble one global stiffness
            # matrix. Capacity is weighted before scattering to interface nodes.
            if len(elements_by_material) == 1:
                material = body_matls[0]
                self.M_diag = self.Mx_diag * material.vol_capy_interp(self.init_temp)
                if material._orthotropic_condy is None:
                    self.L = fe.asm(laplace, basis) * material.condy_interp(
                        self.init_temp
                    )
                else:
                    kx, ky, kz = material._orthotropic_condy
                    self.L = fe.asm(orthotropic_laplace, basis, kx=kx, ky=ky, kz=kz)
            else:
                # The last axis broadcasts each element's conductivity over
                # its quadrature points.
                conductivities = empty((3, basis.nelems, 1))
                capacities = empty(basis.nelems)
                for material, ranges in elements_by_material.values():
                    cond = material._orthotropic_condy
                    if cond is None:
                        cond = full(3, material.condy_interp(self.init_temp))
                    cap = material.vol_capy_interp(self.init_temp)
                    for cells in ranges:
                        conductivities[:, cells, 0] = cond[:, None]
                        capacities[cells] = cap
                kx, ky, kz = conductivities
                self.L = fe.asm(orthotropic_laplace, basis, kx=kx, ky=ky, kz=kz)
                self.M_diag = bincount(
                    cell_dofs.ravel(),
                    weights=repeat(capacities * nodal_volumes, 4),
                    minlength=basis.N,
                )
        else:
            self.M_diag = zeros(basis.N)
            self.L = None
            material_data = []
            for material, ranges in elements_by_material.values():
                if len(elements_by_material) == 1:
                    group_basis = basis
                    volumes = self.Mx_diag
                else:
                    elements = concatenate(
                        [arange(cells.start, cells.stop) for cells in ranges]
                    )
                    group_basis = basis.with_elements(elements)
                    volumes = bincount(
                        cell_dofs[elements].ravel(),
                        weights=repeat(nodal_volumes[elements], 4),
                        minlength=basis.N,
                    )
                lx = fe.asm(laplace, group_basis)
                lx.eliminate_zeros()
                # Magnitudes keep entries whose contributions may cancel at a
                # particular temperature and reappear as conductivities change.
                self.L = abs(lx) if self.L is None else self.L + abs(lx)
                coo = lx.tocoo()
                off_diag = coo.row != coo.col
                nodes = volumes.nonzero()[0]
                material_data.append(
                    (
                        material,
                        nodes,
                        volumes[nodes],
                        coo.row[off_diag],
                        coo.col[off_diag],
                        coo.data[off_diag],
                    )
                )

        # Surface films add to these diagonal slots even at nodes where the
        # body has no conductance. Keep the slots in node order.
        diagonal = self.L.diagonal()
        if (diagonal == 0.0).any():
            self.L.setdiag(diagonal)
        self.L.sort_indices()
        if temp_dependent:
            # Material updates reuse offsets into L.data for both diagonal and
            # off-diagonal entries. Keep the CSR layout fixed even if values become zero.
            diag = arange(basis.N)
            self.L_diag_data_idxs = to_csr_data_idxs(self.L, (diag, diag))
            self._body_material_data = [
                (
                    material,
                    nodes,
                    volumes,
                    rows,
                    cols,
                    to_csr_data_idxs(self.L, (rows, cols)),
                    lx,
                )
                for material, nodes, volumes, rows, cols, lx in material_data
            ]

    def body_capacities(self, body_temps=None):
        """Return heat capacities (J/K) in body block order.

        With temperature-dependent properties, optional temperatures in FE
        node order are used to integrate each body's volumetric heat capacity.
        Otherwise the capacities are evaluated at the initial temperature.
        """
        if body_temps is None or self._body_capy_materials is None:
            return self.lump_body_capys.copy()
        temps = asarray(body_temps)
        if temps.shape != (self.dof,):
            raise ValueError("Expected one temperature per FE degree of freedom.")
        volumes = self._body_node_volumes
        capacities = empty(len(self.body_names))
        for idx, material in enumerate(self._body_capy_materials):
            entries = slice(volumes.indptr[idx], volumes.indptr[idx + 1])
            capacities[idx] = volumes.data[entries] @ material.vol_capy_interp(
                temps[volumes.indices[entries]]
            )
        return capacities

    def _conductance_from_body_and_surface_means(self):
        """Compute the steady-state conductance matrix between temperature averages."""
        # A normalized row measures the mean temperature. Its transpose also
        # distributes one watt over the same nodes, making the response reciprocal.
        ports = sparse_vstack(
            (self.C_body_blocks, csr_matrix(self.C_surf.T)), format='csr'
        )
        port_count = ports.shape[0]
        if port_count > self.dof:
            raise ValueError(
                "Body and surface temperature averages must be independent."
            )

        graph = self.L.copy()
        graph.eliminate_zeros()
        if connected_components(graph, directed=False, return_labels=False) != 1:
            raise ValueError("Static condensation requires a thermally connected mesh.")

        # Ground one FE node to remove the uniform-temperature null mode.
        # Each right-hand side injects 1 W over one averaging region and
        # extracts it over the reference region, so temperature differences
        # are independent of the grounded node.
        try:
            solve = splu(self.L[:-1, :-1].tocsc()).solve
        except RuntimeError as exc:
            raise ValueError(
                "Static condensation requires a nonsingular grounded stiffness matrix."
            ) from exc
        ports = ports[:, :-1]
        reference = -ports[-1].toarray().ravel()
        response = empty((port_count - 1, port_count - 1))
        for idx in range(port_count - 1):
            entries = slice(ports.indptr[idx], ports.indptr[idx + 1])
            rhs = reference.copy()
            rhs[ports.indices[entries]] += ports.data[entries]
            means = ports @ solve(rhs)
            response[:, idx] = means[:-1] - means[-1]

        # The response maps heat input to temperature differences (K/W). Invert
        # it on the independent ports, then balance the reference row and column
        # so a uniform temperature needs no heat and all port heat inputs sum to zero.
        response = (response + response.T) * 0.5
        eigenvalues, eigenvectors = linalg.eigh(response)
        tolerance = finfo(response.dtype).eps * port_count * aabs(eigenvalues).max()
        if eigenvalues[0] <= tolerance:
            raise ValueError(
                "Body and surface temperature averages must be independent."
            )
        reduced = (eigenvectors / eigenvalues) @ eigenvectors.T
        # The columns of the response are unit heat transfers to the reference.
        # Subtracting two columns transfers heat between those nodes with every
        # other node floating. R_ii + R_jj - 2 R_ij is their temperature drop per watt.
        resistance = zeros((port_count, port_count))
        resistance[:-1, :-1] = response
        diagonal = resistance.diagonal().copy()
        resistance = diagonal[:, None] + diagonal - 2.0 * resistance
        self.lump_link_conductances = divide(
            1.0, resistance, out=zeros(resistance.shape), where=resistance > 0.0,
        )
        matrix = empty((port_count, port_count))
        matrix[:-1, :-1] = reduced
        matrix[-1, :-1] = matrix[:-1, -1] = -reduced.sum(axis=1)
        matrix[-1, -1] = reduced.sum()
        return matrix

    @staticmethod
    def _mesh_basis(body_mesh: Mesh, surf_meshes: Mesh, body_connectivity):
        """Build the shared node numbering and the coupling surface load matrix."""
        # Prevent skfem console logging warnings
        logging.getLogger().setLevel(100)

        # Compact the mesh to avoid degrees of freedom with zero volume at unused points.
        # Blocks share a degree of freedom only where they use the same vertex index.
        tetras = vstack(body_mesh.cell_blocks)
        # Mesh arrays can be edited after FEPart validates them.
        if body_connectivity is not None and array_equal(tetras, body_connectivity[0]):
            used_verts, compact_tetras = body_connectivity[1]
        else:
            used_verts, compact_tetras = _connected_body_vertices(tetras)
        fe_mesh = fe.MeshTet(body_mesh.points[used_verts].T, compact_tetras.T)
        # Sort the vertices within each triangle to ignore winding. A structured
        # key compares triples lexicographically without merging coincident points.
        facet_key = dtype([(axis, intp) for axis in ('v0', 'v1', 'v2')])
        facets = sort(
            ascontiguousarray(used_verts[fe_mesh.facets.T], dtype=intp), axis=1
        )
        facet_keys = facets.view(facet_key).ravel()
        facet_order = lexsort(facets.T[::-1])
        ordered_keys = facet_keys[facet_order]
        fe_boundaries = {}
        for name, cells in zip(surf_meshes.block_names, surf_meshes.cell_blocks):
            vertices = ascontiguousarray(cells, dtype=intp)
            if (
                vertices.ndim != 2
                or vertices.shape[1] != 3
                or (vertices != cells).any()
            ):
                raise ValueError(
                    f"Surface {name!r} must contain triangles with integer vertex indices."
                )
            surface_keys = sort(vertices, axis=1).view(facet_key).ravel()
            positions = searchsorted(ordered_keys, surface_keys)
            if (positions == len(facet_order)).any() or (
                ordered_keys[positions] != surface_keys
            ).any():
                raise ValueError(
                    f"Surface {name!r} contains a triangle that is not a body facet."
                )
            # Convert positions in the sorted lookup back to scikit-fem facet indices.
            fe_boundaries[name] = facet_order[positions]
        fe_mesh = fe_mesh.with_boundaries(fe_boundaries, boundaries_only=False)

        body_basis = fe.Basis(fe_mesh, fe.ElementTetP1())
        surf_basis = [
            fe.FacetBasis(fe_mesh, fe.ElementTetP1(), facets=fe_mesh.boundaries[name])
            for name in surf_meshes.block_names
        ]  # InteriorFacetBasis

        Qs = array([fe.asm(unit_load, basis) for basis in surf_basis]).T
        surf_areas = Qs.sum(axis=0)
        # Map solver degrees of freedom back to original mesh vertices for result lookup
        nodal_dofs = body_basis.nodal_dofs.ravel()
        dof = len(nodal_dofs)
        dof_to_vert_idx = empty_like(used_verts)
        dof_to_vert_idx[nodal_dofs] = used_verts
        vert_to_dof_idx = full(len(body_mesh.points), -1, dtype=nodal_dofs.dtype)
        vert_to_dof_idx[used_verts] = nodal_dofs
        surf_dof_idxs = [
            body_basis.get_dofs(name).flatten() for name in surf_meshes.block_names
        ]
        return (
            body_basis,
            Qs,
            vert_to_dof_idx,
            dof_to_vert_idx,
            dof,
            surf_dof_idxs,
            surf_areas,
        )

    def stationary_solution(self, bound_condns: Iterable):
        """Stationary (equilibrium) solution for FE-system

        Note:
            Temperature dependent material properties and film
            coefficients are calculated with initial temperatures.

        Args:
            bound_condns: Iterable of boundary conditions on coupling
                surfaces. Boundary conditions may be of type: `TempBC`,
                `HeatBC`, `FluxBC` or `FilmBC`.

        Returns:
            Node temperatures
        """
        surf_names = self.surf_names
        surf_areas = self.surf_areas

        (
            bc_temp_idxs,
            bc_temps,
            bc_heat_idxs,
            bc_heats,
            bc_film_idxs,
            bc_films,
            bc_film_temps,
        ) = flatten_bcs(bound_condns, surf_areas, surf_names)

        # Heat sources
        surf_fluxes = zeros(len(surf_names))
        surf_fluxes[bc_heat_idxs] = bc_heats / surf_areas[bc_heat_idxs]
        # Film coefficients
        if bc_films.size > 0:
            bc_flux = array(
                [film * env_temp for film, env_temp in zip(bc_films, bc_film_temps)]
            )
            surf_fluxes[bc_film_idxs] += bc_flux
            L_films = [diags(q, format='csr') for q in self.Qs.T[bc_film_idxs]]
            L = self.L + asum(
                [film * L_film for film, L_film in zip(bc_films, L_films)]
            )
        else:
            L = self.L
        load_idxs = nonzero(surf_fluxes)[0]
        if load_idxs.size > 0:
            flows = (self.Qs[:, load_idxs] @ surf_fluxes[load_idxs]).ravel()
        else:
            flows = zeros(self.L.shape[0])
        # Bound temperatures
        temps = empty(self.L.shape[0])
        bc_temp_dofs = [self.surf_dof_idxs[i] for i in bc_temp_idxs]  # DOFs at boundary
        for dofs, bc_temp in zip(bc_temp_dofs, bc_temps):
            temps[dofs] = bc_temp
        if bc_temps.size > 0:
            # Transform the system to bind the given boundary temperatures.
            # First, split the system in known k and unknown u temperatures:
            # ⎡L_uu L_uk⎤ ⎧τ_u⎫ = ⎧q̇_u⎫
            # ⎣L_ku L_kk⎦ ⎩τ_k⎭   ⎩q̇_k⎭
            # Second, extract the equation system for the unknown temperatures:
            # L_uu⋅τ_u = q̇_u - L_uk⋅τ_k
            # lhs⋅τ_u  = rhs
            bound_dofs = hstack(bc_temp_dofs)
            solve_dofs = setdiff1d(arange(L.shape[0]), bound_dofs)
            lhs = L[solve_dofs].T[solve_dofs].T
            rhs = flows[solve_dofs] - L[solve_dofs].T[bound_dofs].T @ temps[bound_dofs]
            temps[solve_dofs] = spsolve(lhs, rhs)
        else:
            temps = spsolve(L, flows)
        return temps

    def _body_stiffnesses(self, basis, materials, body_ends):
        # Assemble separately so link measurements only use their own material domains.
        for start, stop, material in zip(hstack((0, body_ends[:-1])), body_ends, materials):
            block_basis = basis if len(materials) == 1 else basis.with_elements(arange(start, stop))
            if material._orthotropic_condy is None:
                matrix = fe.asm(laplace, block_basis) * material.condy_interp(self.init_temp)
            else:
                kx, ky, kz = material._orthotropic_condy
                matrix = fe.asm(orthotropic_laplace, block_basis, kx=kx, ky=ky, kz=kz)
            yield matrix

    def _center_plane_conductances(self, basis, materials, body_ends, facet_bodies):
        """Measure each adjacent link with its own mesh-aligned center cut."""
        mesh = basis.mesh
        points = mesh.p.T
        nodal_dofs = basis.nodal_dofs.ravel()
        centers = self.C_body_blocks @ points[nodal_dofs.argsort()]
        cell_centers = points[mesh.t.T].mean(axis=1)
        facet_dofs = nodal_dofs[mesh.facets]
        body_count = len(materials)
        count = body_count + len(self.surf_names)
        conductance = zeros((count, count))
        stiffnesses = list(self._body_stiffnesses(basis, materials, body_ends))

        interior_faces = [
            nonzero((facet_bodies == body).all(axis=0))[0] for body in range(body_count)
        ]

        def cut_nodes(body, direction):
            # Replace the ideal plane with the interior facets separating
            # tetrahedra whose centers lie on opposite sides of it.
            faces = interior_faces[body]
            neighbors = mesh.f2t[:, faces]
            on_left = (cell_centers[neighbors] - centers[body]) @ direction < 0.0
            return unique(facet_dofs[:, faces[on_left[0] != on_left[1]]])

        def measure(i, j, stiffness, hot, cold):
            if not len(hot) or not len(cold) or intersect1d(hot, cold).size:
                names = (*self.body_names, *self.surf_names)
                warn(
                    f"Center-plane link {names[i]!r} to {names[j]!r} is unresolved "
                    "because its mesh cuts are empty or share nodes."
                )
                return
            # With isothermal boundaries 1 K apart, the hot reaction in W is
            # numerically equal to the conductance in W/K.
            graph = stiffness.copy()
            graph.eliminate_zeros()
            _, components = connected_components(graph, directed=False)
            through = intersect1d(components[hot], components[cold])
            if not len(through):
                return
            active = isin(components, through)
            hot = hot[active[hot]]
            free = setdiff1d(nonzero(active)[0], hstack((hot, cold)))
            temps = zeros(stiffness.shape[0])
            temps[hot] = 1.0
            if free.size:
                temps[free] = spsolve(
                    stiffness[free][:, free], -stiffness[free][:, hot].sum(axis=1).A1
                )
            value = max(0.0, (stiffness[hot] @ temps).sum())
            conductance[i, j] = conductance[j, i] = -value

        for body, surface in zip(*nonzero(self.body_surf_contacts)):
            facets = mesh.boundaries[self.surf_names[surface]]
            facets = facets[(facet_bodies[:, facets] == body).any(axis=0)]
            direction = triangles_center(points, mesh.facets[:, facets].T) - centers[body]
            measure(body, body_count + surface, stiffnesses[body],
                    unique(facet_dofs[:, facets]), cut_nodes(body, direction))

        for first, second in combinations(range(body_count), 2):
            interface = nonzero(
                (facet_bodies == first).any(axis=0) & (facet_bodies == second).any(axis=0)
            )[0]
            if not len(interface):
                continue
            direction = centers[second] - centers[first]
            measure(first, second, stiffnesses[first] + stiffnesses[second],
                    cut_nodes(first, direction), cut_nodes(second, direction))

        # Store each link as a Laplacian coefficient in body then surface order.
        diag = arange(count)
        conductance[diag, diag] = -conductance.sum(axis=1)
        return conductance

    def _surface_to_surface_conductances(self, basis, materials, body_ends, facet_bodies):
        """Fit each body's star from its own external surfaces and interface patches."""
        mesh = basis.mesh
        body_count = len(materials)
        matrix = zeros((body_count + len(self.surf_names),) * 2)
        # Facet adjacency identifies shared interfaces, including disconnected
        # patches between the same two bodies, which form a single terminal.
        interfaces = [dict() for _ in materials]
        a, b = facet_bodies
        interface_faces = nonzero((a >= 0) & (b >= 0) & (a != b))[0]
        for face in interface_faces:
            interfaces[a[face]].setdefault(b[face], []).append(face)
            interfaces[b[face]].setdefault(a[face], []).append(face)

        fitted = []
        for body, stiffness in enumerate(self._body_stiffnesses(basis, materials, body_ends)):
            patches = dict(interfaces[body])
            for surface in self.body_surf_contacts[body].nonzero()[0]:
                faces = mesh.boundaries[self.surf_names[surface]]
                patches[body_count + surface] = faces[(facet_bodies[:, faces] == body).any(axis=0)]
            resistances = self._fit_body_star(mesh, stiffness, patches, self.body_names[body])
            fitted.append(resistances)
            for terminal, resistance in resistances.items():
                if terminal >= body_count:
                    matrix[body, terminal] = matrix[terminal, body] = -1.0 / resistance

        # At a shared interface the two fitted arms carry the same heat in
        # series. Omit the link if either body's resistance is unresolved.
        for body, neighbors in enumerate(interfaces):
            for other in neighbors:
                if body < other and other in fitted[body] and body in fitted[other]:
                    resistance = fitted[body][other] + fitted[other][body]
                    matrix[body, other] = matrix[other, body] = -1.0 / resistance
        diag = arange(len(matrix))
        matrix[diag, diag] = -matrix.sum(axis=1)
        return matrix

    @staticmethod
    def _fit_body_star(mesh, stiffness, patches, body_name):
        def underdetermined():
            warn(f"Surface-to-surface fit for body {body_name!r} is underdetermined "
                 "and its links are omitted.")

        count = len(patches)
        if count < 3:
            underdetermined()
            return {}
        weights = []
        for faces in patches.values():
            basis = fe.FacetBasis(mesh, fe.ElementTetP1(), facets=asarray(faces))
            load = fe.asm(unit_load, basis)
            weights.append(load / load.sum())

        graph = stiffness.copy()
        graph.eliminate_zeros()
        _, components = connected_components(graph, directed=False)
        # Ground one node per conducting component. Balanced pairs are
        # independent of the ground temperatures and share one factorization.
        active = nonzero(graph.getnnz(axis=1))[0]
        _, anchors = unique(components[active], return_index=True)
        free = setdiff1d(active, active[anchors])
        if not len(free):
            underdetermined()
            return {}
        try:
            solve = splu(stiffness[free][:, free].tocsc()).solve
        except RuntimeError:
            underdetermined()
            return {}

        equations, measurements = [], []
        balance_tolerance = 64 * finfo(float).eps
        for hot, cold in combinations(range(count), 2):
            # Add and remove 1 W as uniform flux on the two patches. Shared
            # edge nodes receive both contributions without being clamped.
            # Dotting the load with the solution gives the difference of the
            # area-weighted patch means (K for a 1 W input, hence K/W).
            load = weights[hot] - weights[cold]
            if (aabs(bincount(components, weights=load)) > balance_tolerance).any():
                continue
            rhs = load[free]
            resistance = rhs @ solve(rhs)
            if not 0.0 < resistance < float('inf'):
                continue
            equation = zeros(count)
            # For a star, two-terminal resistance is the sum of its arms (K/W).
            equation[[hot, cold]] = 1.0
            equations.append(equation)
            measurements.append(resistance)

        design = asarray(equations).reshape(-1, count)
        resistances, _, rank, _ = linalg.lstsq(design, measurements, rcond=None)
        if rank < count:
            underdetermined()
            return {}
        if (resistances <= 0.0).any():
            warn(f"Surface-to-surface fit for body {body_name!r} produced nonpositive "
                 "arm resistances. Those links are omitted.")
        return {terminal: value for terminal, value in zip(patches, resistances) if value > 0.0}
