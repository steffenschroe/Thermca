"""Energy accounting from recorded temperatures and signed powers."""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import cumulative_trapezoid

from thermca.pointnodes import Node, MatlNode, StatNode
from thermca.links import FlowLink
from thermca.fem.fe_part import FEPart
from thermca.lpm.lp_part import LPPart


@dataclass(frozen=True)
class EnergyBalance:
    """Cumulative joules at each saved time, relative to the first sample.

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
        capacity[index] + material.vol_capy_interp(temperatures)
    )
    return energy - energy[0]


def stored_energy(data, elem):
    net = data.network
    if isinstance(elem, (Node, MatlNode)):
        index = net.elem_idx[elem][0]
        temperatures = data.net_temps[:, index]
        if isinstance(elem, MatlNode) and elem.temp_dependent:
            return net._vol[index] * _energy_density(elem.matl, temperatures)
        return data.net_capys[0, index] * (temperatures - temperatures[0])
    if not isinstance(elem, (LPPart, FEPart)):
        raise TypeError("Stored energy requires a dynamic point node or a part.")

    states = data.io_temps.ravel().view(data.io_temp_dt)
    if isinstance(elem, LPPart):
        index = net._lp_parts.index(elem)
        system = net._lp_ios[index].lp_sys
        temperatures = states['lp'][str(index)]
        if elem.temp_dependent:
            energy = np.zeros_like(data.times)
            for i, material in enumerate(system.energy_materials):
                nodes = system.energy_material_idxs == i
                energy += _energy_density(material, temperatures[:, nodes]) @ system.Mx_diag[nodes]
            return energy
    else:
        io = net.fe_part_to_io[elem]
        system = io.fe_sys
        if elem.mor_dof is not None:
            # Project physical capacities into the reduced basis once.
            reduced = states['mor'][str(net._mor_ios.index(io))].reshape(len(data.times), -1)
            return (reduced - reduced[0]) @ (system.M_diag @ np.hstack(io.VT1))
        temperatures = states['ffe'][str(net._ffe_ios.index(io))]
        if elem.temp_dependent:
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
    members = set(model._get_all_elems_of_types((Node, MatlNode, StatNode, LPPart, FEPart)))
    ports = set(model._get_all_elems_of_types((Node, MatlNode, StatNode)))
    stored = np.zeros_like(data.times)
    for elem in members:
        if isinstance(elem, (LPPart, FEPart)):
            ports.update(elem.surf)
        if not isinstance(elem, StatNode):
            stored += stored_energy(data, elem)

    sources = np.zeros_like(data.times)
    for port in ports:
        sources += result[port].heat_src()
    incoming = np.zeros_like(data.times)
    for links in net._link_elems.values():
        for link in links:
            # heat() is positive out of elem0. FlowLink only updates its
            # destination (elem0), so even an internal flow can supply power.
            first = link.elem0 in ports
            second = link.elem1 in ports and not isinstance(link, FlowLink)
            if first != second:
                incoming += result[link].heat() * (1 if second else -1)
    return EnergyBalance(data.times, integrate(data.times, sources),
                         integrate(data.times, incoming), stored)
