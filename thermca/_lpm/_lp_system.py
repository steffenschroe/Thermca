from __future__ import annotations
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Iterable, Union
from functools import wraps
from math import inf

from numpy import (
    arange, array, argsort, bincount, divide, full, zeros, hstack, ones, ndarray,
    add, split, unique, sum as asum,
)
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

from thermca._lpm._asm import Assembly
from thermca._lpm._asm import Surface
from thermca._materials import Solid
from thermca._lpm._lp_construction import assemble, resolve_body_materials
from thermca._utils._sparse import to_csr_data_idxs
from thermca._static_bcs import flatten_bcs, BCs
import thermca._plot._lp_sys as plot


def series_conductance(g0, g1):
    """Conductance of two paths in series, including two insulating paths."""
    total = g0 + g1
    return divide(g0 * g1, total, out=zeros(total.shape), where=total != 0.0)


class LPSystem:
    """Creates an LPM part system from lp assemblies

    The same approach as in 'FESystem' is used

    Args:
        asm: Lumped parameter assembly
        init_temp: Initial temperature
        matl: One Solid or materials assigned by Body name or declaration order
        name: Name for debugging
    """

    def __init__(
        self,
        asm: Assembly,
        init_temp: float,
        matl: Solid | Mapping[str, Solid] | Sequence[Solid],
        temp_dependent,
        name: str = '',
    ):
        _, _, elem_materials = resolve_body_materials(asm, matl)
        materials_by_id = {id(material): material for material in elem_materials}
        materials = tuple(materials_by_id.values())
        material_idxs = {key: idx for idx, key in enumerate(materials_by_id)}
        if temp_dependent and any(m._orthotropic_condy is not None for m in materials):
            raise ValueError("Temperature dependent orthotropic material is not supported!")
        (
            Mx_diag,
            Qs,
            Lx_x,
            Lx_y,
            Lx_z,
            posns,
            surf_names,
            surf_to_marg_idxs,
            surf_face_areas,
            dof,
            vol_sum,
            node_material_idxs,
            interface_geometry,
        ) = assemble(
            asm, elem_material_idxs=[material_idxs[id(material)] for material in elem_materials]
        )
        if dof < 1:
            raise ValueError("Assembly must have at least one sub-volume.")

        self.asm = asm
        self.init_temp = init_temp
        self.matl = matl
        self.name = name

        self.surf_names = surf_names
        self.posns = posns
        # Retain material ownership for integrating energy from nodal temperatures.
        self.energy_materials = materials
        self.energy_material_idxs = node_material_idxs
        self.Mx_diag = Mx_diag
        self.dof = dof  # Number of unknown temperatures
        self._assemble_materials(
            (Lx_x, Lx_y, Lx_z), interface_geometry, materials, node_material_idxs,
            temp_dependent,
        )

        self.surf_face_areas = surf_face_areas
        self.surf_to_marg_data_idxs = [
            to_csr_data_idxs(self.L, smidxs) for smidxs in surf_to_marg_idxs
        ]
        self.Qs = Qs  # Load vector containing surface geometry information only (s)

        # Node-area weighted output matrix for margin mean temperatures
        C_marg = Qs.copy()
        for c in C_marg.T:
            nz_mask = c != 0.0
            num_dofs = asum(nz_mask)
            c_nz = c[nz_mask]
            c_mean = asum(c_nz) / num_dofs
            c_area_wgt = c_nz / c_mean
            c[nz_mask] = c_area_wgt * 1.0 / num_dofs
        self.C_marg = C_marg

        # Output matrix for volume weighted body mean temps
        m_mean = asum(Mx_diag) / dof
        m_vol_wgt = Mx_diag / m_mean  # relative weight regarding node volume
        self.C_body = m_vol_wgt * 1.0 / dof

        # self.C_marg_T = C_marg.T  # Transpose for fast access
        # self.vert_to_dof_idx = vert_to_dof_idx
        # self.dof_to_vert_idx = dof_to_vert_idx
        self.marg_dof_idxs = [marg for surf, marg in surf_to_marg_idxs]
        self.surf_dof_idxs = [
            surf for surf, marg in surf_to_marg_idxs
        ]  # Indices of 'virtual' surface nodes
        self.surf_areas = Qs.sum(axis=0)
        self.vol = vol_sum

    def _assemble_materials(self, geometry, interfaces, materials, node_matls, temp_dependent):
        self.L = sum(geometry)
        diag = arange(self.dof)
        # State matrices and surface margins cache CSR offsets. Keep a diagonal
        # slot for every body node and retain edges even when conductivity vanishes.
        if (self.L.diagonal() == 0.0).any():
            self.L.setdiag(self.L.diagonal())
        self.L.sort_indices()
        self.L_diag_data_idxs = to_csr_data_idxs(self.L, (diag, diag))

        self._uniform_material = None
        if len(materials) == 1 and materials[0]._condy is not None:
            material = materials[0]
            if temp_dependent:
                self._uniform_material = material
                self.Lx_base = self.L.copy()
                self.Lx_base.data[self.L_diag_data_idxs] = 0.0
                self.Lx_base_coo = self.Lx_base.tocoo(copy=False)
                # Use the margin column for the temperature of each virtual surface row.
                self._uniform_temp_rows = self.Lx_base_coo.row.copy()
                virtual = self._uniform_temp_rows >= self.dof
                self._uniform_temp_rows[virtual] = self.Lx_base_coo.col[virtual]
                self.update_material_properties(full(self.dof, self.init_temp))
            else:
                self.L.data *= material.interpolate_conductivity(self.init_temp)
                self.M_diag = material.interpolate_volumetric_capacity(self.init_temp) * self.Mx_diag
            return

        interface_data = []
        for axis, contacts in enumerate(interfaces):
            if not contacts:
                continue
            rows, cols = array(list(contacts)).T
            halves = array(list(contacts.values()))
            pairs = defaultdict(list)
            for idx, pair in enumerate(zip(node_matls[rows], node_matls[cols])):
                pairs[pair].append(idx)
            # Remove the combined geometry from this directional matrix. Each
            # interface will be restored from its two material-weighted halves.
            axis_matrix = geometry[axis]
            axis_matrix.data[to_csr_data_idxs(axis_matrix, (rows, cols))] = 0.0
            axis_matrix.data[to_csr_data_idxs(axis_matrix, (cols, rows))] = 0.0
            axis_matrix.eliminate_zeros()
            for (mat0, mat1), edges in pairs.items():
                row, col = rows[edges], cols[edges]
                forward = to_csr_data_idxs(self.L, (row, col))
                reverse = to_csr_data_idxs(self.L, (col, row))
                half0, half1 = halves[edges].T
                interface_data.append((axis, mat0, mat1, row, col, forward, reverse, half0, half1))

        if temp_dependent:
            self._prepare_material_updates(geometry, interface_data, materials, node_matls)
            self.update_material_properties(full(self.dof, self.init_temp))
        else:
            capacities = array([m.interpolate_volumetric_capacity(self.init_temp) for m in materials])
            self.M_diag = capacities[node_matls] * self.Mx_diag
            conductivities = array([
                full(3, m.interpolate_conductivity(self.init_temp))
                if m._orthotropic_condy is None else m._orthotropic_condy
                for m in materials
            ]).T
            self.L.data.fill(0.0)
            for matrix, axis_condy in zip(geometry, conductivities):
                coo = matrix.tocoo()
                off_diag = coo.row != coo.col
                rows, columns = coo.row[off_diag], coo.col[off_diag]
                offsets = to_csr_data_idxs(self.L, (rows, columns))
                self.L.data[offsets] += coo.data[off_diag] * axis_condy[node_matls[columns]]
            for axis, mat0, mat1, _, _, forward, reverse, half0, half1 in interface_data:
                cond = series_conductance(
                    half0 * conductivities[axis, mat0], half1 * conductivities[axis, mat1]
                )
                self.L.data[forward] -= cond
                self.L.data[reverse] -= cond
            self._set_body_diagonal()

    def _prepare_material_updates(self, geometry, interface_data, materials, node_matls):
        def group_indices(labels):
            # Stable grouping preserves the original CSR order within each material.
            ends = bincount(labels, minlength=len(materials)).cumsum()
            return split(argsort(labels, kind='stable'), ends[:-1])

        combined = sum(geometry).tocoo()
        off_diag = combined.row != combined.col
        columns = combined.col[off_diag]
        rows = combined.row[off_diag]
        ratios = combined.data[off_diag]
        offsets = to_csr_data_idxs(self.L, (rows, columns))
        # A virtual surface row uses the temperature and material of its margin column.
        virtual = rows >= self.dof
        rows[virtual] = columns[virtual]
        nodes_by_material = group_indices(node_matls)
        edges_by_material = group_indices(node_matls[columns])

        self._material_limits = []
        self._capacity_updates = []
        self._conductivity_updates = []
        self._interface_data = []
        self.M_diag = zeros(self.dof)
        self.L.data.fill(0.0)
        # Single-sample Solid tables have no temperature dependence. Keep custom
        # interpolation methods on the update path even if their tables are scalar.
        conductivity_updates = [
            None
            if getattr(m.interpolate_conductivity, '__func__', None) is Solid.interpolate_conductivity
            and m._condy.shape[1] == 1
            else m.interpolate_conductivity
            for m in materials
        ]
        for material, nodes, edges, condy_interp in zip(
            materials, nodes_by_material, edges_by_material, conductivity_updates,
        ):
            check = material.check_limits
            self._material_limits.append(
                (material, nodes, getattr(check, '__func__', None) is not Solid.check_limits)
            )
            volumes = self.Mx_diag[nodes]
            capacity = material.interpolate_volumetric_capacity
            if (
                getattr(capacity, '__func__', None) is Solid.interpolate_volumetric_capacity
                and material._vol_capy.size == 1
            ):
                self.M_diag[nodes] = capacity(self.init_temp) * volumes
            else:
                self._capacity_updates.append((capacity, nodes, volumes))

            if condy_interp is None:
                self.L.data[offsets[edges]] = material.interpolate_conductivity(self.init_temp) * ratios[edges]
            elif edges.size:
                self._conductivity_updates.append(
                    (condy_interp, rows[edges], columns[edges], offsets[edges], ratios[edges])
                )

        interface_offsets = []
        for _, mat0, mat1, rows, cols, forward, reverse, half0, half1 in interface_data:
            interp0, interp1 = conductivity_updates[mat0], conductivity_updates[mat1]
            if interp0 is None:
                half0 = half0 * materials[mat0].interpolate_conductivity(self.init_temp)
            if interp1 is None:
                half1 = half1 * materials[mat1].interpolate_conductivity(self.init_temp)
            if interp0 is None and interp1 is None:
                cond = series_conductance(half0, half1)
                self.L.data[forward] -= cond
                self.L.data[reverse] -= cond
            else:
                self._interface_data.append((interp0, interp1, rows, cols, forward, reverse, half0, half1))
                interface_offsets.extend((forward, reverse))

        # Several directions can contribute to the same interface entry. Restore
        # its baseline once per update before accumulating the changing terms.
        offsets = unique(hstack(interface_offsets)) if interface_offsets else arange(0)
        self._interface_base = offsets, self.L.data[offsets].copy()
        self._set_body_diagonal()

    def _set_body_diagonal(self):
        # Only body-to-body edges contribute to the Laplacian diagonal.
        # Virtual margin rows follow the body rows in CSR. Each body row has
        # a stored diagonal, so all body row starts are valid for reduceat.
        self.L.data[self.L_diag_data_idxs] = 0.0
        body_end = self.L.indptr[self.dof]
        self.L.data[self.L_diag_data_idxs] = -add.reduceat(
            self.L.data[:body_end], self.L.indptr[:self.dof]
        )

    def update_material_properties(self, body_temps):
        if self._uniform_material is not None:
            material = self._uniform_material
            material.check_limits(body_temps)
            edge_temps = (body_temps[self._uniform_temp_rows]
                          + body_temps[self.Lx_base_coo.col]) / 2.0
            self.L.data[:] = material.interpolate_conductivity(edge_temps) * self.Lx_base.data
            self.M_diag = material.interpolate_volumetric_capacity(body_temps) * self.Mx_diag
            self._set_body_diagonal()
            return

        for material, nodes, custom_check in self._material_limits:
            if custom_check or material.limits[0] > -inf or material.limits[1] < inf:
                material.check_limits(body_temps[nodes])
        for capacity, nodes, volumes in self._capacity_updates:
            self.M_diag[nodes] = capacity(body_temps[nodes]) * volumes
        for conductivity, rows, cols, offsets, ratios in self._conductivity_updates:
            edge_temps = (body_temps[rows] + body_temps[cols]) / 2.0
            self.L.data[offsets] = conductivity(edge_temps) * ratios
        offsets, base = self._interface_base
        self.L.data[offsets] = base
        for interp0, interp1, rows, cols, forward, reverse, half0, half1 in self._interface_data:
            # Evaluate both halves at the mean endpoint temperature, as on an
            # internal edge, and use the same series conductance in both directions.
            edge_temps = (body_temps[rows] + body_temps[cols]) / 2.0
            cond = series_conductance(
                half0 if interp0 is None else half0 * interp0(edge_temps),
                half1 if interp1 is None else half1 * interp1(edge_temps),
            )
            self.L.data[forward] -= cond
            self.L.data[reverse] -= cond
        if self._conductivity_updates or self._interface_data:
            self._set_body_diagonal()

    def solve(self, bound_condns: Iterable[BCs]) -> StaticResult:
        """Stationary (equilibrium) solution for LP-system

            * Temperature dependent material properties and film
              coefficients are calculated with initial temperatures.
            * Heat boundary conditions are applied on margin nodes
              which are inside the part. Note that conductances from
              margin nodes to surface have no effect. This may have a
              significant negative effect on the accuracy and depends
              on the magnitude of the conductances.
            * Temperature boundary conditions are applied on virtual
              nodes directly on the surface. Therefore, conductances
              from margin nodes to surfaces effect the temperature
              field.
            * Film boundary conditions are temperature boundary
              conditions applied on virtual film nodes. These nodes lie
              outside the part and connected to the part surface by a
              film coefficient. The film nodes are connected to the
              margin nodes by a series connection of the conductance of
              the inner part-margin and the outer film-conductance.

        Args:
            bound_condns: Iterable of boundary conditions on coupling
                surfaces. Boundary conditions may be of type: `TempBC`,
                `HeatBC`, `FluxBC` or `FilmBC`.

        Returns:
            Result object
        """
        surf_names = self.surf_names
        surf_areas = self.surf_areas

        flat_bcs = flatten_bcs(bound_condns, surf_areas, surf_names)
        (
            bc_temp_idxs,
            bc_temps,
            bc_heat_idxs,
            bc_heats,
            bc_film_idxs,
            bc_films,
            bc_film_temps,
        ) = flat_bcs

        secondary_bc = set(bc_temp_idxs).intersection(bc_heat_idxs + bc_film_idxs)
        if secondary_bc:
            raise Exception(
                f"The surface(s): {[surf_names[i] for i in secondary_bc]} have secondary "
                f"boundary conditions beneath temperature boundary condition(s). This "
                f"does not make sense physically!"
            )

        # Heat sources
        flows = zeros(self.dof)
        if bc_heats.size:
            surf_fluxes = bc_heats / surf_areas[bc_heat_idxs]
            flows += (self.Qs[:, bc_heat_idxs] @ surf_fluxes).ravel()

        # Flows over margins for result output
        res_marg_flows = zeros((self.dof, len(self.surf_names)))
        for heat_idx, hdofs in zip(
            bc_heat_idxs, [self.marg_dof_idxs[hi] for hi in bc_heat_idxs]
        ):
            res_marg_flows[hdofs, heat_idx] = flows[hdofs]

        # Film coefficients
        if bc_films.size > 0:
            # Series connection of margin and film for every surface
            L_film_margs = zeros((self.dof, len(bc_films)))
            for i, (face_areas, film, smxdxs, marg_idxs) in enumerate(
                zip(
                    [self.surf_face_areas[fi] for fi in bc_film_idxs],
                    bc_films,
                    [self.surf_to_marg_data_idxs[fi] for fi in bc_film_idxs],
                    [self.marg_dof_idxs[fi] for fi in bc_film_idxs],
                )
            ):
                # Film and margin conductance for each surface face
                film_conds = face_areas * film
                marg_conds = -self.L.data[smxdxs]
                # Compute series conductance and sum it up on edges where one margin node
                # may be connected to multiple surface nodes.
                # L_film_margs[marg_idxs, i] += film_conds * marg_conds / (film_conds + marg_conds)
                add.at(
                    L_film_margs[:, i],
                    marg_idxs,
                    series_conductance(film_conds, marg_conds),
                )
            L = self.L[: self.dof] + asum(
                [diags(L_film_marg, format='csr') for L_film_marg in L_film_margs.T]
            )
            flows += (L_film_margs @ bc_film_temps).ravel()
        else:
            L = self.L[: self.dof]

        # Bound temperatures
        if bc_temps.size > 0:
            # temps = empty(self.dof)
            bc_temp_dofs = [
                self.surf_dof_idxs[i] for i in bc_temp_idxs
            ]  # DOFs at boundary
            bc_surf_temps = [
                ones(len(self.surf_dof_idxs[i])) * temp
                for i, temp in zip(bc_temp_idxs, bc_temps)
            ]
            bound_dofs = hstack(bc_temp_dofs)
            bound_temps = hstack(bc_surf_temps)
            # Transform the system to bind the given boundary temperatures.
            # First, split the system in known k and unknown u temperatures:
            # ⎡L_uu L_uk⎤ ⎧τ_u⎫ = ⎧q̇_u⎫
            # ⎣L_ku L_kk⎦ ⎩τ_k⎭   ⎩q̇_k⎭
            # Second, extract the equation system for the unknown temperatures:
            # L_uu⋅τ_u = q̇_u - L_uk⋅τ_k
            # lhs⋅τ_u  = rhs
            # Use 'virtual' surface nodes of lumped parameter models for known boundary
            # temperatures τ_k. These nodes follow the inner nodes in the conductance
            # matrix L. All inner nodes are unknown temperatures τ_u.
            # L_uu⋅τ_u = q̇_u - L_kuᵀ⋅τ_k
            # lhs⋅τ_u  = rhs
            L_ku = self.L[bound_dofs]
            # Each fixed-temperature margin adds conductance to its body node.
            # Film assembly can change the CSR layout, so update by node index.
            L.setdiag(L.diagonal() - L_ku.sum(axis=0).A1)
            rhs = flows - L_ku.T @ bound_temps
            lhs = L
        else:
            rhs = flows
            lhs = L

        # Resulting temperature field of "unknown" inner nodes
        temps = spsolve(lhs, rhs)

        # # Result data
        # Flows over margins into margin nodes
        if bc_temps.size > 0:
            L_marg = zeros((self.dof, len(bc_temp_idxs)))  # Margin conductance matrix
            for i, (midxs, smidxs) in enumerate(
                zip(
                    [self.marg_dof_idxs[ti] for ti in bc_temp_idxs],
                    [self.surf_to_marg_data_idxs[ti] for ti in bc_temp_idxs],
                )
            ):
                # add.at(a, indices, b) is equivalent to a[indices] += b,
                # except results are accumulated for indexed elements more than once.
                # self.L_marg[midxs, i] += self.L.data[smidxs]
                add.at(L_marg[:, i], midxs, -self.L.data[smidxs])

            # L_ku_coo = L_ku.tocoo()
            #  flows[L_ku_coo.row] = L_ku_coo.data * (temps[L_ku_coo.row] - temps[L_ku_coo.col])
            # for marg_idxs, bc_temp_idx in self.marg_dof_idxs, bc_temp_idxs:
            # res_marg_flows[marg_idxs, bc_temp_idx] = flows[marg_idxs]
            delta_temps = bc_temps - temps[:, None]
            res_marg_flows[:, bc_temp_idxs] = L_marg * delta_temps
        if bc_films.size > 0:
            delta_temps = bc_film_temps - temps[:, None]
            res_marg_flows[:, bc_film_idxs] = L_film_margs * delta_temps

        return StaticResult(self, temps, res_marg_flows, flat_bcs)


@dataclass
class StaticResult:
    lp_sys: LPSystem
    temps: ndarray
    marg_flows: ndarray
    flat_bcs: tuple

    def __getitem__(self, elem: Union[Surface, LPSystem]) -> ResultProcessing:
        return ResultProcessing(
            self.lp_sys,
            self.temps,
            self.marg_flows,
            elem,
        )

    @wraps(plot.static_result)
    def plot(self, *args, **kwargs):
        return plot.static_result(self, *args, **kwargs)


@dataclass
class ResultProcessing:
    """Result processing based lumped nodes"""

    # Focus on numerical results for users not visualisation
    lp_sys: LPSystem
    temps: ndarray
    res_marg_flows: ndarray
    elem: Union[Surface, LPSystem]

    def temp(self):
        """Temperature of part element

        This means the temperature of the margin nodes for surfaces
        and the temperature of the inner nodes including the margin
        nodes for the part body."""
        if self.elem == self.lp_sys:
            return self.lp_sys.C_body @ self.temps
        surf_idx = self.lp_sys.surf_names.index(self.elem.name)
        return self.lp_sys.C_marg.T[surf_idx] @ self.temps

    def heat(self):
        """Mean heat flowing over margin into part"""
        surf_idx = self.lp_sys.surf_names.index(self.elem.name)
        return asum(self.res_marg_flows.T[surf_idx])

    def _heat_field(self):
        """Return the heat flowing into each body node from other body nodes."""
        if self.elem == self.lp_sys:
            # Virtual surface nodes have separate boundary-flow results.
            dof = self.lp_sys.dof
            heat = self.lp_sys.L[:dof, :dof].tocoo()
            heat.data *= self.temps[heat.row] - self.temps[heat.col]
            heat.eliminate_zeros()
            return heat.tocsr()
