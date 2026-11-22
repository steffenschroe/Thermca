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
    hstack, setdiff1d, vstack, full,
)
# fmt: on
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

from thermca.mesh import (
    Mesh, TRIANGLE, extract_intersecting_plane_faces, tetra_vols, triangles_center,
)
from thermca._utils.func_tools import disk_cache
from thermca._utils.sparse import to_csr_data_idxs
from thermca.fem.fe_part import (
    SFC_TO_SFC, SFC_TO_CENTER_PLANE, _body_materials, _connected_body_vertices,
)
from thermca.static_bcs import TempBC, HeatBC, flatten_bcs

# skfem is the default FE-system for Thermca
import skfem as fe
from skfem.models.poisson import laplace, mass, unit_load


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

    Attributes:
        C_surf: Output matrix of IO-system to get the mean coupling
            surface temperature
        C_body: Output matrix of IO-system to get the mean body temperature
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
    ):
        self.init_temp = init_temp
        self.matl = matl
        self.surf_names = surf_meshes.block_names
        self.name = name
        body_matls = _body_materials(body_mesh.block_names, matl)
        if temp_dependent and any(m._orthotropic_condy is not None for m in body_matls):
            raise ValueError("Temperature dependent orthotropic material is not supported!")

        (
            body_matrices,
            Qs,
            vert_to_dof_idx,
            dof_to_vert_idx,
            dof,
            surf_dof_idxs,
            surf_areas,
        ) = self.fem_matrices_from_skfem(body_mesh, surf_meshes, body_matls)

        # Mx_diag holds nodal volumes, including contributions from all adjacent bodies
        self.Mx_diag = sum(mx for mx, _ in body_matrices)
        if temp_dependent:
            # Use magnitudes to build the union of the block sparsity patterns:
            # contributions can cancel at one temperature and reappear at another.
            self.L = sum(abs(lx) for _, lx in body_matrices)
            self.L.sort_indices()
            diag = arange(dof)
            self.L_diag_data_idxs = to_csr_data_idxs(self.L, (diag, diag))
            self._body_material_data = []
            # Store each body's active nodes and map its off-diagonal entries to L.data.
            # Reuse those indices at each update to avoid building new sparse matrices.
            for material, (mx, lx) in zip(body_matls, body_matrices):
                nodes = mx.nonzero()[0]
                coo = lx.tocoo()
                off_diag = coo.row != coo.col
                rows, cols = coo.row[off_diag], coo.col[off_diag]
                data_idxs = to_csr_data_idxs(self.L, (rows, cols))
                self._body_material_data.append(
                    (material, nodes, mx[nodes], rows, cols, data_idxs, coo.data[off_diag])
                )
            self.M_diag = zeros(dof)
            self.update_material_properties(full(dof, init_temp))
        else:
            # Convert each body's nodal volumes to heat capacities before summing.
            # Orthotropic stiffness already includes the directional conductivities.
            self.M_diag = sum(
                material.vol_capy_interp(init_temp) * mx
                for material, (mx, _) in zip(body_matls, body_matrices)
            )
            self.L = sum(
                material.condy_interp(init_temp) * lx if material._condy is not None else lx
                for material, (_, lx) in zip(body_matls, body_matrices)
            )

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

        if lump_cond_meth is None:
            surf_conds = full_like(surf_areas, 1e-32)
        elif lump_cond_meth == SFC_TO_SFC:
            surf_conds = self.conductance_from_surface_to_surface()
        elif lump_cond_meth == SFC_TO_CENTER_PLANE:
            surf_conds = self.conductance_from_surfaces_to_center(
                body_mesh, surf_meshes, body_matls, init_temp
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

    @staticmethod
    def fem_matrices_from_skfem(body_mesh: Mesh, surf_meshes: Mesh, body_matls):
        """Discretize the heat equation in space

        Args:
            body_mesh: Mesh containing body tetrahedrons
            surf_meshes: Mesh containing coupling surfaces defined by
                triangles
            body_matls: Materials in body block order

        Returns:
            body_matrices: Lumped volume diagonal and stiffness matrix
                for each block. Orthotropic stiffness includes the three
                directional conductivities.
            Qs: Load Matrix with columns for coupling surfaces
                containing node related surface area
            vert_to_dof: Mapping from mesh vertex to FE-node index
            dof_to_vert: Mapping from FE-node to mesh vertex index
            dof: Degree of freedom of FE-system
            surf_dof_idxs: Degree of freedom indices of coupling surfaces
            surf_areas: Surface area of coupling surfaces
        """

        @fe.BilinearForm
        def orthotropic_laplace(u, v, w):
            return (
                w.kx * u.grad[0] * v.grad[0]
                + w.ky * u.grad[1] * v.grad[1]
                + w.kz * u.grad[2] * v.grad[2]
            )

        # Prevent skfem console logging warnings
        logging.getLogger().setLevel(100)

        # Compact the mesh to avoid degrees of freedom with zero volume at unused points.
        # Blocks share a degree of freedom only where they use the same vertex index.
        tetras = vstack(body_mesh.cell_blocks)
        used_verts, compact_tetras = _connected_body_vertices(tetras)
        fe_mesh = fe.MeshTet(body_mesh.points[used_verts].T, compact_tetras.T)
        # Match sorted vertex indices so winding does not matter and coincident facets
        # on separately meshed bodies stay distinct.
        facet_idxs = {
            tuple(sorted(used_verts[vertices])): idx
            for idx, vertices in enumerate(fe_mesh.facets.T)
        }
        fe_boundaries = {}
        for name, cells in zip(surf_meshes.block_names, surf_meshes.cell_blocks):
            try:
                fe_boundaries[name] = array(
                    [facet_idxs[tuple(sorted(cell))] for cell in cells]
                )
            except KeyError as exc:
                raise ValueError(
                    f"Surface {name!r} contains a triangle that is not a body facet."
                ) from exc
        fe_mesh = fe_mesh.with_boundaries(fe_boundaries, boundaries_only=False)

        body_basis = fe.Basis(fe_mesh, fe.ElementTetP1())
        surf_basis = [
            fe.FacetBasis(fe_mesh, fe.ElementTetP1(), facets=fe_mesh.boundaries[name])
            for name in surf_meshes.block_names
        ]  # InteriorFacetBasis

        # Each block occupies a contiguous element range in the combined mesh. Restrict
        # the integration to that range while keeping the common node numbering.
        body_matrices = []
        start = 0
        for cells, matl in zip(body_mesh.cell_blocks, body_matls):
            stop = start + len(cells)
            basis = body_basis.with_elements(arange(start, stop))
            if matl._orthotropic_condy is None:
                lx = fe.asm(laplace, basis)
            else:
                kx, ky, kz = matl._orthotropic_condy
                lx = fe.asm(orthotropic_laplace, basis, kx=kx, ky=ky, kz=kz)
            mx = fe.asm(mass, basis).sum(axis=1).A.ravel()  # Mass lumping for linear elements
            body_matrices.append((mx, lx))
            start = stop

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
            body_matrices,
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

    @staticmethod
    @disk_cache
    def conductance_from_surfaces_to_center(
        body_mesh: Mesh, surf_meshes: Mesh, matl, init_temp
    ):
        """Get conductance from body center cut plane to each surface

        This is needed for visualisation purposes only
        """
        meas_surf_meshes = Mesh(
            points=surf_meshes.points,
            cell_blocks=surf_meshes.cell_blocks.copy(),
            block_names=surf_meshes.block_names.copy(),
            block_types=surf_meshes.block_types.copy(),
        )
        # Position each cut at the volume-weighted center of the full part. Taking the
        # cut on the combined mesh lets it span more than one body block.
        points = body_mesh.points
        tetras = vstack(body_mesh.cell_blocks)
        volumes = abs(tetra_vols(points, tetras))
        body_center = volumes @ points[tetras].mean(axis=1) / volumes.sum()
        plane_names = {}
        for surf_name, cells in zip(surf_meshes.block_names, surf_meshes.cell_blocks):
            surf_center = triangles_center(points, cells)
            norm_vec = surf_center - body_center
            cut_plane = extract_intersecting_plane_faces(
                points, tetras, body_center, norm_vec
            )
            # A cut through a coarse mesh may have no interior facets to constrain.
            if not len(cut_plane):
                continue
            plane_name = surf_name + ':center_plane'
            plane_names[surf_name] = plane_name
            meas_surf_meshes.cell_blocks.append(cut_plane)
            meas_surf_meshes.block_names.append(plane_name)
            meas_surf_meshes.block_types.append(TRIANGLE)

        center_plane_part = FESystem(
            body_mesh=body_mesh,
            surf_meshes=meas_surf_meshes,
            init_temp=init_temp,
            matl=matl,
            lump_cond_meth=None,
            temp_dependent=False,
        )

        # Apply unit heat at each surface against its cut at zero temperature.
        # The reciprocal of the mean surface temperature gives the conductance.
        conds = full(len(surf_meshes.block_names), 1e-32)
        for i, surf_name in enumerate(surf_meshes.block_names):
            if surf_name not in plane_names:
                continue
            bcs = [
                HeatBC(Surf(surf_name), 1.0),
                TempBC(Surf(plane_names[surf_name]), temp=0.0),
            ]
            temps = center_plane_part.stationary_solution(bcs)
            mean_surf_temp = center_plane_part.C_surf[:, i] @ temps
            if mean_surf_temp > 0.0:
                conds[i] = 1.0 / mean_surf_temp

        return conds

    @disk_cache
    def conductance_from_surface_to_surface(self):
        """Get conductance from surface to body center

        First, for all possible combinations the conductance from
        surface-to-surface gets measured. Second, an equation system is
        build, where the measured surface-to-surface conductance is
        computed by a series connection of two conductances which are
        assumed to be connected at the body's center of gravity.
        Third, the conductance values of this overdetermined system of
        equations are determined by an equalization calculus.

        This is needed for visualisation purposes only
        """
        # for all unique combinations of two surface names
        idx0s = []
        idx1s = []
        conds = []
        for comb in combinations(self.surf_names, 2):
            idx0 = self.surf_names.index(comb[0])
            idx1 = self.surf_names.index(comb[1])
            idx0s.append(idx0)
            idx1s.append(idx1)
            bcs = [HeatBC(Surf(comb[0]), 1.0), TempBC(Surf(comb[1]), temp=0.0)]
            temps = self.stationary_solution(bcs)
            mean_surf_temp = self.C_surf.T[idx0] @ temps
            if mean_surf_temp == 0.0:
                # This occurs if all nodes of one surface are located on the line of
                # contact between the two current surfaces.
                warn(
                    f"The computation of the lumped conductance between surfaces {comb}"
                    f" of a part failed."
                    f"Increase the mesh density to prevent inaccurate values."
                )
                mean_surf_temp = 1e-15
            conds.append(1.0 / mean_surf_temp)  # L = Q/delta_T
        L = zeros((len(conds), len(self.surf_names)))
        for i, idxs in enumerate(zip(idx0s, idx1s)):
            L[i, idxs] = 1.0
        b = array(conds)
        l, residuals, rank, s = linalg.lstsq(L, 1 / b, rcond=None)
        return abs(1 / l)
