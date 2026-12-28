"""Solves the model"""

from collections import defaultdict, namedtuple
from dataclasses import dataclass
from itertools import chain
from numbers import Integral
import threading
import warnings
from typing import Union, Tuple, List
from functools import wraps

from numpy import zeros, ones, mean, array, int64, float64, hstack, arange, unique, ndarray, add, isfinite
from scipy import sparse

from thermca._baseelements import check_capacities
from thermca._pointnodes import Node, StationaryNode, MaterialNode, BoundaryNode
from thermca._fem._fe_part import FEPart, FEPartSurf
from thermca._fem._fe_system import FESystem
from thermca._fem._ffe_io import FFEIO
from thermca._fem._mor_io import MORIO
from thermca._lpm._lp_io import LPIO
from thermca._lpm._lp_part import LPPart, LPPartSurf
from thermca._lpm._lp_system import LPSystem
from thermca._links import ConductanceLink, FilmLink, FlowLink
from thermca._source import HeatSource, FluxSource
from thermca._model import Model
from thermca._progressbar import TextProgressBar
from thermca._resultdata import ResultData, Result, _ResultCollector
import thermca._solver as solver
from thermca._input import Input
from thermca._utils._sparse import to_csr_data_idxs, dense_data_from_dok
import thermca._plot._result as plot

PartSurf = FEPartSurf | LPPartSurf


@dataclass(slots=True)
class _FELPLink:
    """Prepared FE input coupled to LP film-margin conductances."""
    fe_io: FFEIO | MORIO
    lp_io: LPIO
    fe_link_idx: int
    lp_link_idx: int
    lp_solve_idx: int
    L_film_margs: ndarray
    surf_area: float
    conductance: float
    version: int = 0


@dataclass(slots=True)
class _LPLPLink:
    """Two distributed margins connected through one physical joint."""
    io0: LPIO
    io1: LPIO
    idx0: int
    idx1: int
    solve0: int
    solve1: int
    joint_conductance: float
    data_idx: object = None
    reverse_idx: object = None
    state: object = None

    def update(self, joint_conductance):
        state = (self.io0.material_version, self.io1.material_version, joint_conductance)
        if state == self.state:
            return False
        margins = []
        for io, idx in ((self.io0, self.idx0), (self.io1, self.idx1)):
            _, data_idxs, node_idxs = io._marg_surfaces[idx]
            margin = zeros(io.lp_sys.dof)
            add.at(margin, node_idxs, -io.lp_sys.L.data[data_idxs])
            margins.append(margin)
        totals = [margin.sum() for margin in margins]
        conductance = (1. / (1. / joint_conductance + 1. / totals[0] + 1. / totals[1])
                       if joint_conductance != 0. and all(t != 0. for t in totals) else 0.)
        for io, idx, margin, total in zip((self.io0, self.io1), (self.idx0, self.idx1), margins, totals):
            io.L_film_margs[:, idx] = margin * (conductance / total) if total != 0. else 0.
            io.film_marg_versions[idx] += 1
        self.state = state
        return True


_SfcSfcDocks = namedtuple('_SfcSfcDocks', ['body0', 'surf0', 'surf1', 'body1'])

_SfcNodeDocks = namedtuple('_SfcNodeDocks', ['body', 'surf', 'node'])


def _get_link_elems(model):
    return {
        ConductanceLink: model._get_all_elems_of_types(ConductanceLink),
        FilmLink: model._get_all_elems_of_types(FilmLink),
        FlowLink: model._get_all_elems_of_types(FlowLink),
    }


def _get_boundary_elems(model):
    """Get elements with boundary conditions. Boundary conditions are
    bound temperatures as well as heat and flux sources."""
    return {
        HeatSource: model._get_all_elems_of_types(HeatSource),
        FluxSource: model._get_all_elems_of_types(FluxSource),
        BoundaryNode: model._get_all_elems_of_types(BoundaryNode),
    }


def _get_sorted_node_elems(model, all_temp_bound_elems):
    """Returns a list of all node elements of a Net sorted by element
    types.

    The elements are ordered to enable time optimisations e.g. in
    solution process.

    Args:
        model (Model)
    Returns:
        dict[List[NodeElements]]: dict of node element lists, keys
        are element types
    """
    # The network object builds an equation system to simulate the
    # temperature field over time.
    # ⎡C_uu C_uk⎤ ⎧Ṫ_u⎫ + ⎡L_uu L_uk⎤ ⎧T_u⎫ = ⎧Q̇_u⎫
    # ⎣C_ku C_kk⎦ ⎩Ṫ_k⎭   ⎣L_ku L_kk⎦ ⎩T_k⎭   ⎩Q̇_k⎭
    # Nodes with free (Unknown) temperatures T_u have to be on the
    # first rows. Afterward nodes with bound temperatures (Known) T_k
    # are inserted. All stationary nodes with zero capacities like
    # surfaces and stationary nodes are treated like bound
    # temperatures. Their temperatures are calculated in a preceding
    # pass. Surface nodes on adiabatic surfaces are called unbound
    # surfaces. They are placed on the very end because they are not
    # needed to solve the temperature field, only for visualisation.

    node_elems = {}
    temp_unbound_node_elems = {}
    temp_bound_node_elems = {}
    for elem_type in (MaterialNode, Node, StationaryNode, BoundaryNode, FEPartSurf, LPPartSurf):
        elems = model._get_all_elems_of_types(elem_type)
        # Bound and unbound in sense of solution process
        bound = []
        unbound = []
        for elem in elems:
            # Stationary nodes and part surfaces are also temperature bound because they get
            # precalculated
            if elem in all_temp_bound_elems or isinstance(elem, (StationaryNode, PartSurf)):
                bound.append(elem)
            else:
                unbound.append(elem)
        node_elems[elem_type] = elems
        temp_unbound_node_elems[elem_type] = unbound
        temp_bound_node_elems[elem_type] = bound
    return node_elems, temp_unbound_node_elems, temp_bound_node_elems


class Network:
    """Creates a runnable node network out of the model.

    Args:
        model (Model): Net of elements
    """

    def __init__(self, model):
        if not isinstance(model, Model):
            raise TypeError('"model" argument must be of type Model')
        model._validate_references()
        self.model = model
        self.time = None  # Only used during simulation, start value not known now

        self._boundary_elems = _get_boundary_elems(model)
        all_temp_bound_elems = set(self._boundary_elems[BoundaryNode])
        (
            self._node_elems,
            temp_unbound_node_elems,
            temp_bound_node_elems,
        ) = _get_sorted_node_elems(model, all_temp_bound_elems)
        self._link_elems = _get_link_elems(model)
        # Both source types write to the same power array. A target must
        # have a single owner, including when a source is a callback.
        source_targets = set()
        for source in chain(self._boundary_elems[HeatSource], self._boundary_elems[FluxSource]):
            target = source.network_element if isinstance(source, HeatSource) else source.surface
            if target in source_targets:
                raise ValueError(
                    f"Only one source (HeatSource or FluxSource) is allowed on "
                    f"{type(target).__name__} {target.path!r}."
                )
            source_targets.add(target)
        link_pairs = [frozenset((link.element0, link.element1)) for link in
                      self._link_elems[ConductanceLink] + self._link_elems[FilmLink]]
        if len(set(link_pairs)) != len(link_pairs):
            raise ValueError('Parallel ConductanceLink or FilmLink objects between the same endpoints are not supported.')
        # Opposite flows are distinct, but parallel flows share one matrix entry.
        flows = self._link_elems[FlowLink]
        directions = {(link.destination_node, link.source_node) for link in flows}
        if len(directions) != len(flows):
            raise ValueError('Parallel FlowLink objects in the same direction are not supported.')
        flow_pairs = {frozenset(pair) for pair in directions}
        if any(frozenset((link.element0, link.element1)) in flow_pairs
               for link in self._link_elems[ConductanceLink]):
            raise ValueError('A ConductanceLink and a FlowLink cannot connect the same pair of nodes.')
        (
            self.elem_idx,
            self._node_count,
            self.elem_slice,
            self._free_temp_lgth,
            self.body_marg_idxs,
        ) = self._count_and_assign_elem_nodes(
            temp_unbound_node_elems, temp_bound_node_elems
        )
        self._inputs = model._get_all_elems_of_type(Input)
        self.input_set_methods = [signal._set_time for signal in self._inputs]
        self.posn = zeros((self._node_count, 3))
        self.init_temp = zeros((self._node_count,))
        self._vol_capy = zeros((self._node_count,))
        self._vol = zeros((self._node_count,))
        self.capy = ones((self._node_count,)) * float("-inf")
        self.condy = zeros(self._node_count)
        self.cond = sparse.dok_matrix((self._node_count, self._node_count))
        self.heat_src = zeros((self._node_count,))
        # fe_parts
        fe_parts = model._get_all_elems_of_types(FEPart)
        self._fe_parts = fe_parts
        fe_syss = [
            FESystem(
                part._body_mesh,
                part._surf_meshes,
                part.initial_temperature,
                part._resolve_body_materials(),
                part.temperature_dependent,
                part.name,
                body_connectivity=getattr(part, '_body_connectivity', None),
            )
            for part in fe_parts
        ]
        # lp_parts
        lp_parts = model._get_all_elems_of_types(LPPart)
        self._lp_parts = lp_parts
        lp_syss = [
            LPSystem(
                part.assembly, part.initial_temperature, part.material,
                temp_dependent=part.temperature_dependent, name=part.name
            )
            for part in lp_parts
        ]

        self._sim_timer = None
        self._solve_speed = 0.0

        # Material elements
        matl_idxs = defaultdict(list)  # Node indices for every material
        # Node indices for temperature dependent material
        self._all_temp_dependent_matl_idxs = defaultdict(list)
        for matl_elem in self._node_elems[MaterialNode]:
            matl_idxs[matl_elem.material].extend(self.elem_idx[matl_elem])
            if matl_elem.temperature_dependent:
                self._all_temp_dependent_matl_idxs[matl_elem.material].extend(
                    self.elem_idx[matl_elem]
                )

        # All indices of temperature dependent material elements
        self._all_temp_dependent_matl_idx_values = array(
            list(chain.from_iterable(self._all_temp_dependent_matl_idxs.values())),
            dtype=int64,
        )

        # Node elements: names, positions, initial temperatures, volumes
        for node_elem_list in self._node_elems.values():
            for node_elem in node_elem_list:
                self.posn[self.elem_idx[node_elem], :] = (
                    node_elem._net_dat.posn + node_elem._net_dat.dock_lctn
                )
                if isinstance(node_elem, PartSurf):
                    self.init_temp[self.elem_idx[node_elem]] = node_elem.init_temp
                elif not isinstance(node_elem, BoundaryNode):
                    self.init_temp[self.elem_idx[node_elem]] = node_elem.initial_temperature
                if isinstance(node_elem, MaterialNode):
                    self._vol[self.elem_idx[node_elem]] = node_elem.volume

        # Set material properties of MatlKnots, temperature field must be initialized
        for matl, idx in matl_idxs.items():
            temp = self.init_temp[idx]
            matl.check_limits(temp)
            self._vol_capy[idx] = matl.interpolate_volumetric_capacity(temp)
            # self.condy[idx] = material.interpolate_conductivity(temperature)

        # Capacity of MatlNodes
        self.capy[:] = self._vol[:] * self._vol_capy[:]

        # Capacity of "ordinary" point node elements
        for ord_node_cls in (Node, BoundaryNode, StationaryNode):
            for node_elem in self._node_elems[ord_node_cls]:
                self.capy[self.elem_idx[node_elem]] = node_elem.capacity

        free_capacities = self.capy[:self._free_temp_lgth]
        capacity_arrays = [free_capacities] + [system.M_diag for system in fe_syss + lp_syss]
        # Stationary nodes and boundary temperatures have no dynamic equation.
        if not any(values.size for values in capacity_arrays):
            raise ValueError('Networks without thermal capacities are not supported; '
                             'at least one free node or part must have a positive finite capacity.')

        for values in capacity_arrays:
            check_capacities(values)

        run_cond_idxs0 = []
        run_cond_idxs1 = []

        # FlowLink
        # Each group shares a callback and material. Keep the physical
        # endpoints for temperature arguments even when one is a boundary.
        flow_groups = defaultdict(list)
        variable_flows = []
        for link in self._link_elems[FlowLink]:
            idx0, idx1 = self.link_idx_pairs(link)
            run_cond_idxs0.extend(idx0)
            run_cond_idxs1.extend(idx1)
            nodes = (link.destination_node, link.source_node)
            material_nodes = [node for node in nodes if isinstance(node, MaterialNode)]
            if not material_nodes:
                raise ValueError("A FlowLink requires at least one MaterialNode.")
            # G [W/K] = volume flow [m^3/s] times mean volumetric heat
            # capacity [J/(m^3 K)]. BoundaryNode contributes no material sample.
            weight = 1. / len(material_nodes)
            if callable(link.volume_flow):
                if link.material is not None and any(node.material != link.material for node in material_nodes):
                    warnings.warn("FlowLink material does not match the material of the linked node!")
                flow_groups[link.volume_flow, link.material].append((idx0[0], idx1[0], weight))
            elif any(node.temperature_dependent for node in material_nodes):
                variable_flows.append((idx0[0], idx1[0], link.volume_flow * weight))
            else:
                self.cond[idx0, idx1] = (
                    link.volume_flow * weight * (self._vol_capy[idx0] + self._vol_capy[idx1])
                )

        def flow_arrays(rows):
            return (array([row[0] for row in rows], dtype=int64),
                    array([row[1] for row in rows], dtype=int64),
                    array([row[2] for row in rows], dtype=float64))

        self._flow_link_data = flow_arrays(variable_flows)
        self._flow_link_func_data = {key: flow_arrays(rows) for key, rows in flow_groups.items()}

        # FilmLink and ConductanceLink
        # Treat ConductanceLink like FilmLink; for physical compatibility its
        # conductance is stored in 'film' and the 'area' is set to 1.
        # Collect film indices and node areas for every film function
        film_link_func_idxs = (defaultdict(list), defaultdict(list))
        film_link_func_areas = defaultdict(list)
        film_link_func_fluid_info = defaultdict(list)
        # Get all linked PartSfc needed for part creation
        linked_part_surf_idxs = defaultdict(list)  # Index to surface field of part
        linked_part_cond_idxs0 = defaultdict(list)
        linked_part_cond_idxs1 = defaultdict(list)
        # Links of LPPart to LPPart have a three-part series conductance of
        # margin, conductance or film and margin. This needs special handling.
        lp_to_lp_link_elems: list[tuple] = []  # Pairs of two connected LPParts
        lp_to_lp_link_idxs_idxs: list[tuple] = (
            []
        )  # Pairs of indices into part surface index array
        # Because film coefficients get included in parts,
        # parts have to change if films during simulation
        var_film_parts = set()
        for link in self._link_elems[FilmLink] + self._link_elems[ConductanceLink]:
            elem0, elem1 = link.element0, link.element1
            idxs0, idxs1 = self.link_idx_pairs(link)
            if isinstance(link, FilmLink):
                film = link.film
                areas = self.link_areas(link)
            elif isinstance(link, ConductanceLink):
                film = link.conductance
                areas = ones(len(idxs0))
            run_cond_idxs0.extend(idxs0)
            run_cond_idxs1.extend(idxs1)
            film_is_func = True if callable(film) else False
            if isinstance(elem0, PartSurf):
                part0 = elem0.part
                linked_part_surf_idxs[part0].append(elem0._idx())
                linked_part_cond_idxs0[part0].extend(idxs0)
                linked_part_cond_idxs1[part0].extend(idxs1)
                if film_is_func:
                    var_film_parts.add(part0)
            if isinstance(elem1, PartSurf):
                part1 = elem1.part
                linked_part_surf_idxs[part1].append(elem1._idx())
                linked_part_cond_idxs0[part1].extend(idxs1)
                linked_part_cond_idxs1[part1].extend(idxs0)
                if film_is_func:
                    var_film_parts.add(part1)
            if isinstance(elem0, LPPartSurf) and isinstance(elem1, LPPartSurf):
                lp_to_lp_link_elems.append((part0, part1))
                lp_to_lp_link_idxs_idxs.append(
                    (
                        len(linked_part_surf_idxs[part0]) - 1,
                        len(linked_part_surf_idxs[part1]) - 1,
                    )
                )
            if film_is_func:
                matl = link.material
                film_link_func_idxs[0][film].extend(idxs0)
                film_link_func_idxs[1][film].extend(idxs1)
                film_link_func_areas[film].extend(areas)
                # Store slice of sub links with the same fluid,
                # for sorting of indices with the same fluids in the next step
                l = len(film_link_func_areas[film])
                film_link_func_fluid_info[film].append((matl, slice(l - len(areas), l)))
            else:
                self.cond[idxs0, idxs1] = self.cond[idxs1, idxs0] = film * areas

        # Prepare efficient Part simulation: sort indices
        fe_link_surf_idxs = []
        self._fe_cond_idxs0 = []
        self._fe_cond_idxs1 = []
        for part in fe_parts:
            fe_link_surf_idxs.append(array(linked_part_surf_idxs[part]))
            self._fe_cond_idxs0.append(array(linked_part_cond_idxs0[part]))
            self._fe_cond_idxs1.append(array(linked_part_cond_idxs1[part]))
        lp_link_surf_idxs = []
        self._lp_cond_idxs0 = []
        self._lp_cond_idxs1 = []
        for part in lp_parts:
            lp_link_surf_idxs.append(array(linked_part_surf_idxs[part]))
            self._lp_cond_idxs0.append(array(linked_part_cond_idxs0[part]))
            self._lp_cond_idxs1.append(array(linked_part_cond_idxs1[part]))

        # Prepare efficient FilmLink and ConductanceLink function calls during simulation
        # Combine indices with the same function and material
        film_link_func_matl_idxs = ({}, {})
        film_link_func_matl_areas = {}
        # Sort fluids
        for link_func in film_link_func_idxs[0]:
            idxs0 = film_link_func_matl_idxs[0][link_func] = defaultdict(list)
            idxs1 = film_link_func_matl_idxs[1][link_func] = defaultdict(list)
            areas = film_link_func_matl_areas[link_func] = defaultdict(list)
            for matl, slice_ in film_link_func_fluid_info[link_func]:
                idxs0[matl].extend(film_link_func_idxs[0][link_func][slice_])
                idxs1[matl].extend(film_link_func_idxs[1][link_func][slice_])
                areas[matl].extend(film_link_func_areas[link_func][slice_])
        self._film_link_func_data = {}
        for (link_func, idxs0), idxs1, areas in zip(
            film_link_func_matl_idxs[0].items(),
            film_link_func_matl_idxs[1].values(),
            film_link_func_matl_areas.values(),
        ):
            self._film_link_func_data[link_func] = {}
            for matl in idxs0:
                self._film_link_func_data[link_func][matl] = (
                    array(idxs0[matl], dtype=int64),
                    array(idxs1[matl], dtype=int64),
                    array(areas[matl], dtype=float64),
                )

        # HeatSource
        # Collect the heat indices for every function in a list
        heat_srce_func_idxs = defaultdict(list)
        heat_srce_func_count = defaultdict(list)
        for heat_srce in self._boundary_elems[HeatSource]:
            heat = heat_srce.heat
            idxs = self.elem_idx[heat_srce.network_element]
            if callable(heat):
                heat_srce_func_idxs[heat].append(idxs)
                heat_srce_func_count[heat].append(len(idxs))
            else:
                self.heat_src[idxs] = heat / len(idxs)
        # Prepare for efficient function calls during simulation
        self._heat_srce_func_data = {}
        for heat_func in heat_srce_func_idxs:
            self._heat_srce_func_data[heat_func] = (
                array(heat_srce_func_idxs[heat_func], dtype=int64),
                array(heat_srce_func_count[heat_func], dtype=float64),
            )

        # FluxSource
        # Collect the flux indices for every function in a list
        flux_srce_func_idxs = defaultdict(list)
        flux_srce_func_area = defaultdict(list)
        for flux_srce in self._boundary_elems[FluxSource]:
            flux = flux_srce.flux
            idxs = self.elem_idx[flux_srce.surface]
            areas = flux_srce.surface._net_dat.areas
            if callable(flux):
                flux_srce_func_idxs[flux].extend(idxs)
                flux_srce_func_area[flux].extend(areas)
            else:
                self.heat_src[idxs] = flux * areas
        # Prepare for efficient function calls during simulation
        self._flux_srce_func_data = {}
        for flux_func in flux_srce_func_idxs:
            self._flux_srce_func_data[flux_func] = (
                array(flux_srce_func_idxs[flux_func], dtype=int64),
                array(flux_srce_func_area[flux_func], dtype=float64),
            )

        # BoundaryNode
        # Collect the bound temperature indices for every function in a list
        self._bound_temp_func_idxs = defaultdict(list)
        bound_temp_indxs = []
        for bound_node in self._boundary_elems[BoundaryNode]:
            temp = bound_node.temperature
            idxs = self.elem_idx[bound_node]
            if callable(temp):
                self._bound_temp_func_idxs[temp].extend(idxs)
            else:
                self.init_temp[idxs] = temp
            self.capy[idxs] = float('inf')
            bound_temp_indxs.extend(idxs)
        # prepare for efficient function calls and data access during simulation
        for temp_func, idxs in self._bound_temp_func_idxs.items():
            self._bound_temp_func_idxs[temp_func] = array(idxs, dtype=int64)
        # 'inf' capacities are not allowed to be recalculated during simulation
        self._all_temp_dependent_capy_idxs = array(
            list(set(self._all_temp_dependent_matl_idx_values) - set(bound_temp_indxs)),
            dtype=int64,
        )

        # StationaryNode
        # Nodes for stationary solution
        stationary_elems = set(self._node_elems[StationaryNode]).difference(
            all_temp_bound_elems
        )
        self.stationary_elem_idxs = hstack(
            [self.elem_idx[elem] for elem in stationary_elems]
            + [array([], dtype=int64)]
        )

        # LPIO
        for part_surf in self._node_elems[LPPartSurf]:
            self.capy[self.elem_idx[part_surf]] = 0.0  # float('inf')
        self._lp_ios = []
        for part, lp_sys, cond_idxs0, cond_idxs1, surf_idxs in zip(
            lp_parts,
            lp_syss,
            self._lp_cond_idxs0,
            self._lp_cond_idxs1,
            lp_link_surf_idxs,
        ):
            if cond_idxs0.size == 0:
                raise Exception(
                    f'Cannot create Network without connecting link to LPPart "{part.name}".'
                )
            lp_io = LPIO(
                lp_sys,
                film_surf_idxs=surf_idxs,
                films=dense_data_from_dok(self.cond, cond_idxs1, cond_idxs0)
                / lp_sys.surf_areas[surf_idxs],
                surf_net_idxs=array(
                    [self.elem_idx[surf] for surf in part.surface]
                ).ravel(),
                link_elem_net_idxs=cond_idxs1,
                link_self_net_idxs=cond_idxs0,
            )
            self._lp_ios.append(lp_io)

        # LP-to-LP interfaces use one shared series conductance. The weights
        # distribute it over both margins and define their input temperatures.
        self._lp_lp_links = []
        self._lp_lp_input_ios = set()
        for parts, idxs in zip(lp_to_lp_link_elems, lp_to_lp_link_idxs_idxs):
            i0, i1 = (self._lp_parts.index(part) for part in parts)
            io0, io1 = self._lp_ios[i0], self._lp_ios[i1]
            k0, k1 = idxs
            joint = float(self.cond[io0.link_self_net_idxs[k0], io1.link_self_net_idxs[k1]])
            link = _LPLPLink(io0, io1, k0, k1, i0, i1, joint)
            io0.external_film_idxs[k0] = io1.external_film_idxs[k1] = True
            link.update(joint)
            self._lp_lp_links.append(link)
            self._lp_lp_input_ios.update((io0, io1))
        for io in self._lp_lp_input_ios:
            io.link_temps = zeros(len(io.films))
            io.update_state_matrix()

        self.clean_cond = self.cond.copy()  # Without leak of LPParts
        # LPPart margins leak into conductance matrix:
        # rewrite with series connection of body margin and film coefficient
        for lp_io, cond_idxs0, cond_idxs1 in zip(
            self._lp_ios,
            self._lp_cond_idxs0,
            self._lp_cond_idxs1,
        ):
            film_marg = lp_io.L_film_margs_sum
            self.cond[cond_idxs1, cond_idxs0] = film_marg
            self.cond[cond_idxs0, cond_idxs1] = film_marg

        # FEIO and MORIO
        for part_surf in self._node_elems[FEPartSurf]:
            self.capy[self.elem_idx[part_surf]] = 0.0  # float('inf')
        self._ffe_ios = []
        self._mor_ios = []
        self.fe_part_to_io = {}
        for part, fe_sys, cond_idxs0, cond_idxs1, surf_idxs in zip(
            fe_parts,
            fe_syss,
            self._fe_cond_idxs0,
            self._fe_cond_idxs1,
            fe_link_surf_idxs,
        ):
            if cond_idxs0.size == 0:
                raise Exception(
                    f'Cannot create Network without connecting link to FEPart "{part.name}".'
                )
            if part.reduced_degrees_of_freedom is None:
                ffe_io = FFEIO(
                    fe_sys,
                    films=dense_data_from_dok(self.cond, cond_idxs0, cond_idxs1)
                    / fe_sys.surf_areas[surf_idxs],
                    film_surf_idxs=surf_idxs,
                    surf_net_idxs=array(
                        [self.elem_idx[surf] for surf in part.surface]
                    ).ravel(),
                    link_elem_net_idxs=cond_idxs1,
                    link_self_net_idxs=cond_idxs0,
                )
                self.fe_part_to_io[part] = ffe_io
                self._ffe_ios.append(ffe_io)
            else:
                mor_io = MORIO(
                    fe_sys,
                    mor_dof=part.reduced_degrees_of_freedom,
                    ref_temp=part.reduction_reference_temperature,
                    films=(
                        dense_data_from_dok(self.cond, cond_idxs0, cond_idxs1)
                        / fe_sys.surf_areas[surf_idxs]
                    ),
                    film_surf_idxs=surf_idxs,
                    surf_net_idxs=array(
                        [self.elem_idx[surf] for surf in part.surface]
                    ).ravel(),
                    link_elem_net_idxs=cond_idxs1,
                    link_self_net_idxs=cond_idxs0,
                )
                self.fe_part_to_io[part] = mor_io
                self._mor_ios.append(mor_io)

        self.run_cond, self.clean_run_cond = self._make_sparse_run_cond(
            run_cond_idxs0, run_cond_idxs1
        )

        # Prepare for time changing LPParts
        self._var_film_lp_ios = []
        self._var_lp_run_cond_film_idxs = []
        self._var_body_lp_ios = []
        self._var_lp_run_cond_fwd_idxs = []
        self._var_lp_run_cond_bwd_idxs = []
        self._var_lp_ios = []
        for part, lp_io, lp_sys, cond_idxs0, cond_idxs1, surf_idxs in zip(
            lp_parts,
            self._lp_ios,
            lp_syss,
            self._lp_cond_idxs0,
            self._lp_cond_idxs1,
            lp_link_surf_idxs,
        ):
            if part in var_film_parts:
                self._var_film_lp_ios.append(lp_io)
                self._var_lp_run_cond_film_idxs.append(
                    to_csr_data_idxs(self.run_cond, dense_idx=(cond_idxs1, cond_idxs0))
                )
            if part.temperature_dependent:
                self._var_body_lp_ios.append(lp_io)
            if part in var_film_parts or part.temperature_dependent:
                self._var_lp_run_cond_fwd_idxs.append(
                    to_csr_data_idxs(self.run_cond, dense_idx=(cond_idxs0, cond_idxs1))
                )
                self._var_lp_run_cond_bwd_idxs.append(
                    to_csr_data_idxs(self.run_cond, dense_idx=(cond_idxs1, cond_idxs0))
                )
                self._var_lp_ios.append(lp_io)

        # Prepare for time changing FEParts
        self._var_film_ffe_io = []
        self._var_body_ffe_ios = []
        # Network indices of variable conductance to parts
        self._var_ffe_run_cond_idxs = []
        self._var_film_mor_ios = []
        # self._var_body_ffe_io = []
        # Network indices of variable conductance to parts
        self._var_mor_run_cond_idxs = []
        for part, fe_sys, cond_idxs0, cond_idxs1, surf_idxs in zip(
            fe_parts,
            fe_syss,
            self._fe_cond_idxs0,
            self._fe_cond_idxs1,
            fe_link_surf_idxs,
        ):
            if part.reduced_degrees_of_freedom is None:
                ffe_io = self.fe_part_to_io[part]
                if part in var_film_parts:
                    self._var_film_ffe_io.append(ffe_io)
                    self._var_ffe_run_cond_idxs.append(
                        to_csr_data_idxs(
                            self.run_cond, dense_idx=(cond_idxs0, cond_idxs1)
                        )
                    )
                if part.temperature_dependent:
                    self._var_body_ffe_ios.append(ffe_io)
            else:
                mor_io = self.fe_part_to_io[part]
                if part in var_film_parts:
                    self._var_film_mor_ios.append(mor_io)
                    self._var_mor_run_cond_idxs.append(
                        to_csr_data_idxs(
                            self.run_cond, dense_idx=(cond_idxs0, cond_idxs1)
                        )
                    )
        self._var_ffe_ios = set(self._var_film_ffe_io + self._var_body_ffe_ios)
        self._prepare_fe_lp_coupling()

    def _prepare_fe_lp_coupling(self):
        """Cache interface topology and constant series-conductance weights."""
        variable_pairs = set()
        for link in self._link_elems[FilmLink] + self._link_elems[ConductanceLink]:
            value = link.film if isinstance(link, FilmLink) else link.conductance
            if callable(value):
                a, b = self.link_idx_pairs(link)
                variable_pairs.update(zip(a, b))
                variable_pairs.update(zip(b, a))
        self._fe_input_ios = tuple(self._ffe_ios + self._mor_ios)
        self._fe_lp_links = []
        self._var_fe_lp_links = []
        # One full-layout snapshot per LP system; preserve strided reductions.
        constant_margins = {}
        film_indices = list(zip(self._var_film_ffe_io, self._var_ffe_run_cond_idxs))
        film_indices += list(zip(self._var_film_mor_ios, self._var_mor_run_cond_idxs))
        coupled_inputs = {io: set() for io in self._fe_input_ios}
        for fe_io in self._fe_input_ios:
            for j, (self_idx, other_idx) in enumerate(zip(
                fe_io.link_self_net_idxs, fe_io.link_elem_net_idxs
            )):
                for lp_index, lp_io in enumerate(self._lp_ios):
                    matches = ((lp_io.link_self_net_idxs == other_idx)
                               & (lp_io.link_elem_net_idxs == self_idx)).nonzero()[0]
                    for k in matches:
                        variable = (lp_io in self._var_body_lp_ios
                                   or (self_idx, other_idx) in variable_pairs)
                        # Preserve the full strided column: compacting it changes
                        # floating-point reduction order and LSODA step selection.
                        if variable:
                            weights = lp_io.L_film_margs[:, k]
                        else:
                            if lp_io not in constant_margins:
                                constant_margins[lp_io] = lp_io.L_film_margs.copy()
                            weights = constant_margins[lp_io][:, k]
                        area = fe_io.fe_sys.surf_areas[fe_io.film_surf_idxs[j]]
                        conductance = weights.sum()
                        coupled_inputs[fe_io].add(j)
                        fe_io.films[j] = conductance / area
                        link = _FELPLink(fe_io, lp_io, j, k, lp_index,
                                         weights, area, conductance,
                                         int(lp_io.film_marg_versions[k]))
                        if variable or conductance != 0.:
                            self._fe_lp_links.append(link)
                        if variable:
                            self._var_fe_lp_links.append(link)
                        # A changing LP material/joint also makes the FE matrix variable.
                        if variable:
                            if fe_io in self._ffe_ios:
                                self._var_ffe_ios.add(fe_io)
                            elif fe_io not in self._var_film_mor_ios:
                                self._var_film_mor_ios.append(fe_io)

        # Normal film updates own only non-LP inputs. LP inputs are initialized
        # with effective conductances and updated only when their source changes.
        self._fe_film_updates = []
        for io, data_idxs in film_indices:
            positions = array([j for j in range(len(io.films))
                               if j not in coupled_inputs[io]], dtype=int64)
            if positions.size:
                areas = io.fe_sys.surf_areas[io.film_surf_idxs[positions]]
                self._fe_film_updates.append((io, positions, data_idxs[positions], areas))
        for io, positions in coupled_inputs.items():
            if positions:
                io.update_state_matrix()

        self._lp_film_updates = tuple(
            (io, idxs, io.lp_sys.surf_areas[io.film_surf_idxs])
            for io, idxs in zip(self._var_film_lp_ios, self._var_lp_run_cond_film_idxs))
        self._lp_material_updates = tuple((io, self._lp_ios.index(io)) for io in self._var_body_lp_ios)
        self._fe_material_updates = tuple((io, self._ffe_ios.index(io)) for io in self._var_body_ffe_ios)
        for link in self._lp_lp_links:
            pair = ([link.io0.link_self_net_idxs[link.idx0]], [link.io1.link_self_net_idxs[link.idx1]])
            link.data_idx = int(to_csr_data_idxs(self.clean_run_cond, dense_idx=pair)[0])
            link.reverse_idx = int(to_csr_data_idxs(self.run_cond, dense_idx=pair[::-1])[0])
        stationary = set(self.stationary_elem_idxs)
        self._nonlinear_stationary = any(
            stationary.intersection(idxs0) or stationary.intersection(idxs1)
            for data in self._film_link_func_data.values()
            for _, _, idxs0, idxs1, _ in data.values()
        ) or any(stationary.intersection(idxs.ravel())
                 for idxs, _ in self._heat_srce_func_data.values())

        # Prepare each algebraic heat balance. LP ports contribute their actual
        # distributed power, rather than an area-mean temperature approximation.
        self._stationary_balances = []
        self._stationary_neighbors = []
        for node_idx in self.stationary_elem_idxs:
            ports = []
            lp_neighbors = set()
            for solve_idx, io in enumerate(self._lp_ios):
                for k in (io.link_elem_net_idxs == node_idx).nonzero()[0]:
                    ports.append((io, k, solve_idx))
                    lp_neighbors.add(io.link_self_net_idxs[k])
            start, stop = self.run_cond.indptr[node_idx:node_idx+2]
            neighbors = self.run_cond.indices[start:stop]
            self._stationary_neighbors.append(neighbors[neighbors != node_idx])
            data_idxs = array([i for i in range(start, stop)
                               if self.run_cond.indices[i] != node_idx
                               and self.run_cond.indices[i] not in lp_neighbors], dtype=int64)
            self._stationary_balances.append(
                (node_idx, self.run_cond.indices[data_idxs].copy(), data_idxs, tuple(ports)))

    def _stationary_heat_balance(self, net_temp, lp_solve_temp, *, power_only=False):
        """Return net powers and, unless skipped, power scales and conductances."""
        power, scale, conductance = [], [], []
        for idx, neighbors, data_idxs, ports in self._stationary_balances:
            values = self.run_cond.data[data_idxs]
            flows = values * (net_temp[neighbors] - net_temp[idx])
            q = self.heat_src[idx] + flows.sum()
            if not power_only:
                magnitude = abs(self.heat_src[idx]) + abs(flows).sum()
                total = values.sum()
            for io, k, solve_idx in ports:
                weights = io.L_film_margs[:, k]
                flows = weights * (lp_solve_temp[solve_idx] - net_temp[idx])
                q += flows.sum()
                if not power_only:
                    magnitude += abs(flows).sum()
                    total += weights.sum()
            power.append(q)
            if not power_only:
                scale.append(magnitude)
                conductance.append(total)
        if power_only:
            return array(power)
        return array(power), array(scale), array(conductance)

    def _update_lp_link_temperatures(self, net_temp, lp_solve_temp):
        for io in self._lp_lp_input_ios:
            io.link_temps[:] = net_temp[io.link_elem_net_idxs]
        for link in self._lp_lp_links:
            w0 = link.io0.L_film_margs[:, link.idx0]
            w1 = link.io1.L_film_margs[:, link.idx1]
            g0 = link.io0.L_film_margs_sum[link.idx0]
            g1 = link.io1.L_film_margs_sum[link.idx1]
            if g0 != 0. and g1 != 0.:
                link.io0.link_temps[link.idx0] = w1 @ lp_solve_temp[link.solve1] / g1
                link.io1.link_temps[link.idx1] = w0 @ lp_solve_temp[link.solve0] / g0

    def _update_fe_lp_conductances(self):
        """Transfer only LP columns changed since the previous FE update."""
        for link in self._var_fe_lp_links:
            version = link.lp_io.film_marg_versions[link.lp_link_idx]
            if version != link.version:
                link.conductance = link.L_film_margs.sum()
                link.fe_io.films[link.fe_link_idx] = link.conductance / link.surf_area
                link.version = int(version)

    def _update_fe_link_temperatures(self, net_temp, lp_solve_temp):
        """Fill FE inputs after all network temperatures have been updated."""
        for fe_io in self._fe_input_ios:
            fe_io.link_temps[:] = net_temp[fe_io.link_elem_net_idxs]
        for link in self._fe_lp_links:
            if link.conductance != 0.:
                link.fe_io.link_temps[link.fe_link_idx] = (
                    link.L_film_margs @ lp_solve_temp[link.lp_solve_idx] / link.conductance)

    def link_idx_pairs(self, link: Union[ConductanceLink, FilmLink]):
        return self.elem_idx[link.element0], self.elem_idx[link.element1]

    def link_areas(self, link):
        """Get link areas of the connection surface.

        Returns mean areas if the areas of connected surfaces have
        different sizes.
        """
        if isinstance(link.element0, (FEPartSurf, LPPartSurf)):
            areas = link.element0._net_dat.areas
            if isinstance(link.element1, (FEPartSurf, LPPartSurf)):
                areas = (areas + link.element1._net_dat.areas) / 2.0  # Mean areas
        elif isinstance(link.element1, (FEPartSurf, LPPartSurf)):
            areas = link.element1._net_dat.areas
        else:
            raise ValueError("Non of the elements has a surface!")
        return areas

    def _make_sparse_run_cond(self, run_cond_idxs0, run_cond_idxs1):
        """Make a sparse conductance matrix for use in time iteration."""
        # Use indices to create the matrix, because some conductances may be zero at this time
        diag_idxs = list(range(self._node_count))
        run_cond_idxs = (
            array(run_cond_idxs0 + run_cond_idxs1 + diag_idxs, dtype=int64).ravel(),
            array(run_cond_idxs1 + run_cond_idxs0 + diag_idxs, dtype=int64).ravel(),
        )

        run_cond_idxs = unique(
            run_cond_idxs, axis=1
        )  # remove double entries because they get summed up during csr_matrix creation
        run_cond_idxs = (run_cond_idxs[0], run_cond_idxs[1])
        run_cond = sparse.csr_matrix(
            (dense_data_from_dok(self.cond, run_cond_idxs), run_cond_idxs)
        )
        clean_run_cond = sparse.csr_matrix(
            (dense_data_from_dok(self.clean_cond, run_cond_idxs), run_cond_idxs)
        )

        # Generate indices for sparse conductance matrix access for time dependent behaviour during simulation time
        idxs0, idxs1, weighted_flow = self._flow_link_data
        sparse_idxs = to_csr_data_idxs(run_cond, (idxs0, idxs1))
        self._flow_link_data = sparse_idxs, idxs0, idxs1, weighted_flow
        for key, (idxs0, idxs1, weights) in self._flow_link_func_data.items():
            data_idxs = to_csr_data_idxs(run_cond, (idxs0, idxs1))
            self._flow_link_func_data[key] = (data_idxs, idxs0, idxs1, weights)
        # Film coefficient functions
        for film_func, fluid_data in self._film_link_func_data.items():
            for fluid, (idxs0, idxs1, areas) in fluid_data.items():
                fluid_data[fluid] = (
                    to_csr_data_idxs(run_cond, (idxs0, idxs1)),
                    to_csr_data_idxs(run_cond, (idxs1, idxs0)),
                    idxs0,
                    idxs1,
                    areas,
                )

        return run_cond, clean_run_cond

    def _update_boundary_temperatures(self, time, net_temp):
        for input_set_method in self.input_set_methods:
            input_set_method(time)

        # Boundary temperatures must be current before evaluating material,
        # link and source functions that depend on them.
        for temp_func, idxs in self._bound_temp_func_idxs.items():
            net_temp[idxs] = temp_func()

    def _set_time_dependent_properties(
        self, time, net_temp, lp_solve_temp, fe_solve_temp, mor_solve_temp,
        *, assemble_state_matrices=True,
    ):
        """Update properties for a complete state or a stationary trial."""
        cond_data = self.run_cond.data
        clean_cond_data = self.clean_run_cond.data
        condy = self.condy
        vol_capy = self._vol_capy
        if assemble_state_matrices:
            self._update_boundary_temperatures(time, net_temp)

        # Set time dependent material properties
        for matl, idx in self._all_temp_dependent_matl_idxs.items():
            matl_temp = net_temp[idx]
            matl.check_limits(matl_temp)
            vol_capy[idx] = matl.interpolate_volumetric_capacity(matl_temp)
            condy[idx] = matl.interpolate_conductivity(matl_temp)
        # Capacity of solid elements and MatlNodes
        capy_idxs = self._all_temp_dependent_capy_idxs
        if capy_idxs.size:
            capacities = self._vol[capy_idxs] * vol_capy[capy_idxs]
            check_capacities(capacities)
            self.capy[capy_idxs] = capacities
        # Weights average only the material endpoints of each flow.
        data_idxs, idxs0, idxs1, weighted_flow = self._flow_link_data
        cond_data[data_idxs] = weighted_flow * (vol_capy[idxs0] + vol_capy[idxs1])
        for (flow_func, fluid), data in self._flow_link_func_data.items():
            data_idxs, idxs0, idxs1, weights = data
            flow = flow_func(net_temp[idxs0], net_temp[idxs1], fluid)
            cond_data[data_idxs] = flow * weights * (vol_capy[idxs0] + vol_capy[idxs1])
        # Film coefficient functions
        for film_func, fluid_data in self._film_link_func_data.items():
            for matl, (fwd_didxs, bwd_didxs, idxs0, idxs1, areas) in fluid_data.items():
                cond = film_func(net_temp[idxs0], net_temp[idxs1], matl) * areas
                clean_cond_data[fwd_didxs] = clean_cond_data[bwd_didxs] = cond
                cond_data[fwd_didxs] = cond_data[bwd_didxs] = cond

        # Heat source functions
        for hsrc_func, (idxs_arr, node_count_arr) in self._heat_srce_func_data.items():
            for idxs, node_count in zip(idxs_arr, node_count_arr):
                self.heat_src[idxs] = hsrc_func(mean(net_temp[idxs])) / node_count
        # Flux source functions
        for flux_func, (idxs, areas) in self._flux_srce_func_data.items():
            self.heat_src[idxs] = flux_func(net_temp[idxs]) * areas
        # # Part IOs
        # For now all film coefficients of time variable parts are computed.
        # This could be sped up if only changing film coefficients are considered

        # Update changing films of parts; get film from updated network conductance
        for lp_io, run_cond_idxs, dock_areas in self._lp_film_updates:
            lp_io.films = clean_cond_data[run_cond_idxs] / dock_areas
        for io, positions, data_idxs, areas in self._fe_film_updates:
            io.films[positions] = clean_cond_data[data_idxs] / areas

        # Update changing body material properties of parts
        for lp_io, solve_idx in self._lp_material_updates:
            body_temps = lp_solve_temp[solve_idx]
            lp_io.update_material_properties(body_temps)
        for ffe_io, solve_idx in self._fe_material_updates:
            body_temps = fe_solve_temp[solve_idx]
            ffe_io.update_material_properties(body_temps)

        # The algebraic balance uses the distributed LP columns directly.
        for lp_io in self._var_lp_ios:
            lp_io.update_film_margins()

        if assemble_state_matrices:
            self._assemble_part_state_matrices()

    def _assemble_part_state_matrices(self):
        """Finish the part updates after the network temperatures are known."""
        cond_data = self.run_cond.data
        clean_cond_data = self.clean_run_cond.data
        changed_lp_ios = set()
        for link in self._lp_lp_links:
            if link.update(float(clean_cond_data[link.data_idx])):
                changed_lp_ios.update((link.io0, link.io1))
        for io in self._var_lp_ios:
            io.assemble_state_matrix()
        for io in changed_lp_ios.difference(self._var_lp_ios):
            io.assemble_state_matrix()

        for lp_io, fwd_idxs, bwd_idxs in zip(
            self._var_lp_ios,
            self._var_lp_run_cond_fwd_idxs,
            self._var_lp_run_cond_bwd_idxs,
        ):
            # Margin conductances from LP parts leak into the network system to get the
            # proper conductance from the connected network node to margin nodes of the
            # LP parts.
            cond_data[fwd_idxs] = cond_data[bwd_idxs] = lp_io.L_film_margs_sum

        for link in self._lp_lp_links:
            cond_data[link.data_idx] = link.io0.L_film_margs_sum[link.idx0]
            cond_data[link.reverse_idx] = link.io0.L_film_margs_sum[link.idx0]

        self._update_fe_lp_conductances()

        for ffe_io in self._var_ffe_ios:
            ffe_io.update_state_matrix()

        for mor_io in self._var_film_mor_ios:
            mor_io.update_state_matrix()

    def _count_and_assign_elem_nodes(
        self, temp_unbound_node_elems, temp_bound_node_elems
    ):
        """Counts the number of nodes needed for the node net and
        assigns the nodes of each element to its place in the parameter
        arrays of the node net."""
        elem_node_idxs = {}
        # make index arrays for every node element; at first locale indices
        for node_elem_lists in self._node_elems.values():
            for node_elem in node_elem_lists:
                elem_node_idxs[node_elem] = arange(1)

        def process_node_elems(node_elems, elem_slice, net_node_count):
            for node_elem in node_elems:
                elem_node_count = 1
                elem_node_idxs[node_elem] += net_node_count
                elem_slice[node_elem] = slice(
                    net_node_count, net_node_count + elem_node_count
                )  # For result access
                net_node_count += elem_node_count
            return net_node_count

        temp_unbound_elems = [
            item for sublist in temp_unbound_node_elems.values() for item in sublist
        ]
        temp_bound_elems = [
            item for sublist in temp_bound_node_elems.values() for item in sublist
        ]
        net_node_count = 0
        elem_slice = {}
        net_node_count = process_node_elems(
            temp_unbound_elems, elem_slice, net_node_count
        )
        free_temp_lgth = net_node_count
        net_node_count = process_node_elems(
            temp_bound_elems, elem_slice, net_node_count
        )
        # Indices of the margin body nodes connected to the specified surface
        body_marg_idxs = {}
        return (
            elem_node_idxs,
            net_node_count,
            elem_slice,
            free_temp_lgth,
            body_marg_idxs,
        )

    def __len__(self):
        """Number of nodes"""
        return self._node_count

    def _show_progress_bar(self, result_times):
        def show_progress():
            self._sim_timer = threading.Timer(2.0, show_progress)  # Restart timer
            self._sim_timer.daemon = (
                True  # Kill timer thread at shut down of main process
            )
            self._sim_timer.start()
            # if hasattr(self.nodes, 'time'):
            self._progress_bar.speed = self._solve_step_speed
            self._progress_bar.value = self._solve_step_time
            if self._progress_bar.value >= self._progress_bar.max:
                self._progress_bar.finish()
                self._sim_timer.cancel()

        self._solve_step_speed = 0.0
        self._solve_step_time = 0.0
        self._progress_bar = TextProgressBar(
            min=self.time,
            max=result_times[-1],
            description="Simulation run progress, speed as simulate. time vs. real time:",
        )
        show_progress()

    def simulate(
        self,
        time_span: Union[Tuple[float, float], List[float]],
        relative_tolerance: float = 1e-3,
        absolute_tolerance: float = 1e-6,
        method='RK45',
        progress_bar: bool = True,
        result_stride: int = 1,
        *,
        energy_tracking=None,
        parameters=None,
        output_times=None,
        output_interval: float = None,
        **options,
    ) -> Result:
        """Runs the model simulation over time.

        Args:
            time_span: Finite start and end times in ascending order.
                Equal times return the initial state only.
            relative_tolerance: Relative term in the solver error limit, multiplied
                by the magnitude of the current temperature.
            absolute_tolerance: Absolute term in the solver error limit, added
                to the relative term.
            method: Integration method, use ‘RK45’ (default) for
                the explicit Runge-Kutta method of order 5(4),
                use ‘RK23’ for the explicit Runge-Kutta method of
                order 3(2), use 'LSODA' for Fortran solver from ODEPACK
                with automatic stiffness detection and switching
            progress_bar: Shows a progress_bar to indicate the
                solution progress.
            result_stride: Save every Nth accepted solver step. Input events and
                the final state are also saved.
            energy_tracking: True integrates joules alongside temperatures.
                False estimates energy from saved powers. The default enables
                tracking for explicit sampling or skipped solver steps.
            parameters: Run-specific scalar overrides keyed by name or Parameter.
            output_times: Strictly increasing sample times within time_span.
                Only these times are saved. Later result queries interpolate
                between saved samples, so include any important input jumps.
            output_interval: Positive sampling interval in seconds. Includes
                both endpoints, with a shorter last interval if necessary.
                Choose one sampling option and leave result_stride at 1.
            options: Solver constructor options such as max_step and first_step.

        Returns:
            Simulation results over time
        """
        if (
            isinstance(result_stride, bool)
            or not isinstance(result_stride, Integral)
            or result_stride < 1
        ):
            raise ValueError("result_stride must be a positive integer.")
        if energy_tracking is None:
            # Keep the original adaptive step sequence when all steps are
            # saved. Extra ODE states change error control, especially in LSODA.
            energy_tracking = (
                output_times is not None
                or output_interval is not None
                or result_stride > 1
            )
        if parameters is not None:
            from thermca._parameters import variant

            model, aliases = variant(self.model, parameters)
            result = Network(model).simulate(
                time_span,
                relative_tolerance,
                absolute_tolerance,
                method,
                progress_bar,
                result_stride,
                energy_tracking=energy_tracking,
                output_times=output_times,
                output_interval=output_interval,
                **options,
            )
            result._aliases = aliases
            result._original_model = self.model
            return result
        if len(time_span) != 2:
            raise ValueError("time_span must be a sequence of length 2")
        time_span = float(time_span[0]), float(time_span[1])
        if not all(isfinite(time_span)) or time_span[1] < time_span[0]:
            raise ValueError("time_span requires finite times with start <= end.")
        if 't_eval' in options:
            raise ValueError("Use output_times instead of t_eval.")
        if output_interval is not None:
            if output_times is not None:
                raise ValueError("Choose either output_times or output_interval.")
            interval = float(output_interval)
            if not isfinite(interval) or interval <= 0.0:
                raise ValueError("output_interval must be finite and positive.")
            start, end = time_span
            # Multiply integer offsets to avoid cumulative step rounding.
            grid = start + arange((end - start) / interval) * interval
            output_times = hstack((grid[grid < end], end))
        if output_times is not None:
            output_times = array(output_times, dtype=float64)
            if (
                output_times.ndim != 1
                or not output_times.size
                or not isfinite(output_times).all()
                or output_times[0] < time_span[0]
                or output_times[-1] > time_span[1]
                or (output_times[1:] <= output_times[:-1]).any()
            ):
                raise ValueError(
                    "output_times must be finite, increasing and within time_span."
                )
            if result_stride != 1:
                raise ValueError(
                    "Explicit sampling cannot be combined with result_stride."
                )
        self.time = time_span[0]
        if time_span[1] > time_span[0]:
            if progress_bar:
                self._show_progress_bar(time_span)
        else:
            progress_bar = False
        try:
            # The solver counts skipped steps between saved states.
            result_collector = solver.transient_solution(
                time_span,
                self,
                relative_tolerance,
                absolute_tolerance,
                method,
                result_stride - 1,
                energy_tracking=energy_tracking,
                output_times=output_times,
                **options,
            )
        finally:
            if progress_bar:
                if not self._progress_bar.finished:
                    self._sim_timer.cancel()
                    self._progress_bar.finish()
        return Result(ResultData.from_collector(self, result_collector))

    @wraps(plot.params)
    def plot(self, *args, **kwargs):
        time = kwargs.get('time')
        if time is not None:
            warnings.warn("Plotting initial state of network with given time only!")
            sim_time = time
        else:
            sim_time = 0.0
        result = self.simulate(time_span=(sim_time, sim_time))
        return plot.params(result._data, sim_time, *args, **kwargs)
