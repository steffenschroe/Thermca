"""Energy accounting from recorded temperatures and signed powers."""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import cumulative_trapezoid

from thermca._pointnodes import Node, MaterialNode, StationaryNode
from thermca._links import FlowLink
from thermca._fem._fe_part import FEPart
from thermca._lpm._lp_part import LPPart


@dataclass(frozen=True)
class EnergyBalance:
    """Cumulative joules at each saved time, relative to the integration start.

    sources includes prescribed power and flux. links is positive into the
    selected system. stored is the change in thermal energy. A positive
    residual means the recorded net input exceeds the stored change.
    """

    time: np.ndarray
    sources: np.ndarray
    links: np.ndarray
    stored: np.ndarray

    @property
    def residual(self):
        return self.sources + self.links - self.stored


def integrate(times, power):
    """Trapezoidal integral consistent with linear interpolation of results."""
    return cumulative_trapezoid(power, times, initial=0.)


def _energy_density(material, temperatures):
    # Integrate the same piecewise linear volumetric capacity as the solver.
    # Extend it with constant endpoint values outside the material table.
    knots = material._vol_capy_temp
    capacity = material._vol_capy
    if len(capacity) == 1:
        return capacity[0] * (temperatures - temperatures[0])
    areas = integrate(knots, capacity)
    index = np.maximum(0, np.searchsorted(knots, temperatures, side='right') - 1)
    delta = temperatures - knots[index]
    energy = areas[index] + .5 * delta * (
        capacity[index] + material.interpolate_volumetric_capacity(temperatures)
    )
    return energy - energy[0]


class EnergyTracker:
    """One extra ODE state per applied source and directed link power."""

    def __init__(self, net):
        from thermca._resultdata import _CSRTopology
        from thermca._source import HeatSource, FluxSource

        targets = [src.network_element for src in net._boundary_elems[HeatSource]]
        targets.extend(src.surface for src in net._boundary_elems[FluxSource])
        links = [link for group in net._link_elems.values() for link in group]
        self.columns = {id(obj): i for i, obj in enumerate(targets + links)}
        self.sources = np.array([net.elem_idx[t][0] for t in targets], dtype=int)
        # Match the CSR orientation of Result[link].heat(), including flows.
        rows = [net.elem_idx[link.element0][0] for link in links]
        cols = [net.elem_idx[link.element1][0] for link in links]
        self.rows = np.array(rows, dtype=int)
        self.cols = np.array(cols, dtype=int)
        self.offsets = _CSRTopology(net.run_cond).offsets(rows, cols) - 1
        if (self.offsets < 0).any():
            raise ValueError("Missing link in energy tracking topology.")
        self.pairs = {(r, c): i for i, (r, c) in enumerate(zip(rows, cols))}
        self.samples = []

    def powers(self, net, temperatures, lp_states):
        conductance = net.run_cond.data[self.offsets]
        flows = np.where(np.isfinite(conductance), conductance, 0.) * (
            temperatures[self.rows] - temperatures[self.cols]
        )
        # LP surface averages lose the distribution across wall cells.
        # Integrate the same distributed powers used for result histories.
        for (src, dst), power in lp_powers(net, temperatures, lp_states).items():
            if (src, dst) in self.pairs:
                flows[self.pairs[src, dst]] = power
            else:
                flows[self.pairs[dst, src]] = -power
        return np.concatenate((net.heat_src[self.sources], flows))


def lp_powers(net, temperatures, lp_states):
    powers = {}
    for io, body in zip(net._lp_ios, lp_states):
        inputs = io.link_temps if io.link_temps is not None else temperatures[io.link_elem_net_idxs]
        for j, (src, dst) in enumerate(zip(io.link_self_net_idxs, io.link_elem_net_idxs)):
            if (dst, src) not in powers:
                powers[src, dst] = float(io.L_film_margs[:, j] @ (body - inputs[j]))
    return powers


def stored_energy(data, elem):
    tracker = data.tracker
    if tracker is None or tracker.start == data.times[0]:
        return _stored(data, elem)
    # Explicit measurement timestamps may omit the initial state. Include
    # it in the capacity integral without adding a sample to public results.
    from copy import copy
    extended = copy(data)
    extended.times = np.r_[tracker.start, data.times]
    if isinstance(elem, (Node, MaterialNode)):
        index = data.network.elem_idx[elem][0]
        temperatures = np.r_[tracker.initial_nodes[index], data.net_temps[:, index]]
        return _node_energy(data, elem, index, temperatures)[1:]
    extended.io_temps = np.vstack((tracker.initial_parts, data.io_temps))
    return _stored(extended, elem)[1:]


def _node_energy(data, elem, index, temperatures):
    if isinstance(elem, MaterialNode) and elem.temperature_dependent:
        return data.network._vol[index] * _energy_density(elem.material, temperatures)
    return data.net_capys[0, index] * (temperatures - temperatures[0])


def _stored(data, elem):
    net = data.network
    if isinstance(elem, (Node, MaterialNode)):
        index = net.elem_idx[elem][0]
        temperatures = data.net_temps[:, index]
        return _node_energy(data, elem, index, temperatures)
    if not isinstance(elem, (LPPart, FEPart)):
        raise TypeError("Stored energy requires a dynamic point node or a part.")

    states = data.io_temps.ravel().view(data.io_temp_dt)
    if isinstance(elem, LPPart):
        index = net._lp_parts.index(elem)
        system = net._lp_ios[index].lp_sys
        temperatures = states['lp'][str(index)]
        if elem.temperature_dependent:
            energy = np.zeros_like(data.times)
            for i, material in enumerate(system.energy_materials):
                nodes = system.energy_material_idxs == i
                energy += _energy_density(material, temperatures[:, nodes]) @ system.Mx_diag[nodes]
            return energy
    else:
        io = net.fe_part_to_io[elem]
        system = io.fe_sys
        if elem.reduced_degrees_of_freedom is not None:
            # Project physical capacities into the reduced basis once.
            reduced = states['mor'][str(net._mor_ios.index(io))].reshape(len(data.times), -1)
            return (reduced - reduced[0]) @ (system.M_diag @ np.hstack(io.VT1))
        temperatures = states['ffe'][str(net._ffe_ios.index(io))]
        if elem.temperature_dependent:
            energy = np.zeros_like(data.times)
            # Shared vertices contribute a partial volume from each material.
            for material, nodes, volumes, *_ in system._body_material_data:
                energy += _energy_density(material, temperatures[:, nodes]) @ volumes
            return energy
    return (temperatures - temperatures[0]) @ system.M_diag


def balance(result, model):
    data = result._data
    net = data.network
    root = net.model
    if model is None:
        model = root
    pending = [root]
    while pending:
        current = pending.pop()
        if current is model:
            break
        pending.extend(current.children)
    else:
        raise ValueError("Select the simulated model or one of its submodels.")

    # Prescribed temperatures are external reservoirs, even inside a component.
    members = set(model._get_all_elems_of_types((Node, MaterialNode, StationaryNode, LPPart, FEPart)))
    ports = set(model._get_all_elems_of_types((Node, MaterialNode, StationaryNode)))
    stored = np.zeros_like(data.times)
    for elem in members:
        if isinstance(elem, (LPPart, FEPart)):
            ports.update(elem.surface)
        if not isinstance(elem, StationaryNode):
            stored += stored_energy(data, elem)

    sources = np.zeros_like(data.times)
    for port in ports:
        if data.tracker is None:
            sources += result[port].heat_source()
        elif id(port) in data.tracker.columns:
            sources += data.tracker.samples[:, data.tracker.columns[id(port)]]
    incoming = np.zeros_like(data.times)
    for links in net._link_elems.values():
        for link in links:
            # heat() is positive out of elem0. FlowLink only updates its
            # destination (elem0), so even an internal flow can supply power.
            first = link.element0 in ports
            second = link.element1 in ports and not isinstance(link, FlowLink)
            if first != second:
                incoming += result[link].energy() * (1 if second else -1)
    if data.tracker is None:
        sources = integrate(data.times, sources)
    return EnergyBalance(data.times, sources, incoming, stored)
