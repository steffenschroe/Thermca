"""3D plotting functions to visualise the model elements and the node net."""

from __future__ import annotations
from math import tau
from warnings import warn
from typing import TYPE_CHECKING, Optional, NamedTuple

# fmt: off
from numpy import (
    zeros, nonzero, where, pi, inf, add, repeat, diff,
    abs as aabs, int64, array, vstack, hstack, column_stack, sqrt, arange,
    full, errstate, isinf, isfinite, minimum, maximum, triu,
    finfo, ndarray,
)
# fmt: on

import pyvista as pv

from thermca.plot import primitives as pp
# fmt: off
from thermca.plot.primitives import (
    AXES, DEFAULT, color_themes, CAPACITY, HEAT, CONDUCTANCE, CONNECTION, TEMPERATURE, LUMPED_NODE_INDEX, COLOR_BAR,
    HEAT_SOURCE, VOLUME, AREA, EDGE, NAME
)
# fmt: on
from thermca.plot.model import elements

if TYPE_CHECKING:
    from thermca.model import Model
    from thermca.mesh import Mesh
    from thermca.resultdata import ResultData

# Plot entities
# Element specific
LINK = 'link'
HEAT_SOURCE_ELEMENT = 'heat src elem'

# time scales
SIMULATION_SPAN = 'sim span'
POINT_IN_TIME = 'point in time'


class _LPGeometry:
    """Fixed LP link indices shared by all saved CSR matrices of a part."""

    def __init__(self, part, io, matrix):
        system = io.lp_sys
        # The solver copies L without changing its CSR pattern. Keep only the
        # lower triangle of internal links, followed by margin and film pairs.
        rows = repeat(arange(system.dof), diff(matrix.indptr[:system.dof + 1]))
        self.inner = nonzero(rows > matrix.indices[:len(rows)])[0]
        self.inner_rows = rows[self.inner]
        self.inner_cols = matrix.indices[self.inner]
        row, col = [self.inner_rows], [self.inner_cols]
        self.fractions = [areas / areas.sum() for areas in system.surf_face_areas]
        self.posns = system.posns + part._net_dat.posn
        for i, surf in enumerate(io.film_surf_idxs):
            faces = system.surf_dof_idxs[surf]
            # One external endpoint per film follows all internal and surface nodes.
            row.extend((faces, full(len(faces), len(self.posns) + i)))
            col.extend((system.marg_dof_idxs[surf], faces))
        self.row, self.col = hstack(row), hstack(col)


class _LPFrame(NamedTuple):
    """The first two arrays index positions, source indices index capacities."""

    rows: ndarray
    cols: ndarray
    conductances: ndarray
    heats: ndarray
    capacities: ndarray
    positions: ndarray
    source_heats: ndarray
    source_idxs: ndarray
    source_net_idxs: ndarray


def get_lp_part_dat(
    lp_part, lp_io, M_diag, L, temps, film_conductances, effective_conductances,
    link_temps, net_heat_src, net_posn, geometry=None,
):
    """Get flat arrays of lumped parameters from one saved LPPart state."""
    from thermca.lpm.lp_system import series_conductance

    system = lp_io.lp_sys
    if geometry is None:
        geometry = _LPGeometry(lp_part, lp_io, L)
    inner = -L.data[geometry.inner]
    plot_cond = [inner]
    plot_heat = [inner * (temps[geometry.inner_rows] - temps[geometry.inner_cols])]
    for i, surf in enumerate(lp_io.film_surf_idxs):
        margins = -L.data[system.surf_to_marg_data_idxs[surf]]
        films = film_conductances[i] * geometry.fractions[surf]
        plot_cond.extend((margins, films))
        if lp_io.external_film_idxs[i]:
            # The solver distributes a two-sided joint conductance in
            # proportion to this side's margin conductances.
            total = margins.sum()
            combined = margins * (effective_conductances[i] / total if total else 0.)
        else:
            combined = series_conductance(films, margins)
        # Both segments carry the same heat (W), positive towards the body.
        heat = combined * (link_temps[i] - temps[system.marg_dof_idxs[surf]])
        plot_heat.extend((heat, heat))

    # A margin node can receive power from several surface faces.
    sources = nonzero(net_heat_src[lp_io.surf_net_idxs])[0]
    if len(sources):
        powers = zeros(len(M_diag))
        for surf in sources:
            power = net_heat_src[lp_io.surf_net_idxs[surf]]
            add.at(powers, system.marg_dof_idxs[surf], power * geometry.fractions[surf])
        idxs = nonzero(powers)[0]
        powers = powers[idxs]
    else:
        idxs, powers = array([], dtype=int64), array([])
    return _LPFrame(
        geometry.row, geometry.col, hstack(plot_cond), hstack(plot_heat), M_diag,
        vstack((geometry.posns, net_posn[lp_io.link_elem_net_idxs])),
        powers, idxs, lp_io.surf_net_idxs[sources],
    )


def _net_frames(res, times, lp_offsets=(), lp_surfaces=()):
    """Yield visible network indices and link magnitudes for each requested time."""
    topology = res.net_conds.topology
    rows, cols = topology.rows, topology.cols
    # Topology offsets are one-based, with zero denoting a missing reverse link.
    reverse = topology.offsets(cols, rows) - 1
    paired = reverse >= 0
    visible = full(len(rows), True)
    for offsets in lp_offsets:
        # LP films and margins replace both directions of the network link.
        visible[offsets] = False
        visible[reverse[offsets]] = False
    lower = rows >= cols
    reverse_values = zeros(len(rows))
    for ti in times:
        values = res.net_conds.values[ti]
        reverse_values[paired] = values[reverse[paired]]
        symmetric = values == reverse_values
        active = visible & (values != 0.)
        ordinary = active & symmetric & lower
        directed = active & ~symmetric
        capy = res.net_capys[ti]
        sources = res.net_heat_srcs[ti] != 0.
        for surfaces in lp_surfaces:
            sources[surfaces] = False
        indices = (
            (rows[ordinary], cols[ordinary]), (rows[directed], cols[directed]),
            nonzero(capy == inf)[0], nonzero(capy == 0.)[0],
            nonzero(isfinite(capy) & (capy != 0.))[0], nonzero(sources)[0],
        )
        # Infinite merge links and forced heat transport have no heat cone.
        finite = isfinite(values)
        yield indices, values[(ordinary | directed) & finite].sum(), aabs(
            res.net_heats.values[ti, ordinary & finite]
        ).sum()


def _get_net_para_idxs(res):
    """Indices for network parameter types over all saved times."""
    frames = _net_frames(res, range(len(res)))
    return tuple(zip(*(idxs for idxs, _, _ in frames)))


def _get_fe_part_dat(fe_parts, fe_syss):
    """Collect capacity spheres and conductance links for the result plot."""
    capys, capy_posns, capy_names = [], [], []
    link_posns, link_conns, conds, surface_idxs = [], [], [], []
    node_offset = surface_offset = 0
    for part, system in zip(fe_parts, fe_syss):
        surf_posns = array([s._net_dat.posn + s._net_dat.dock_lctn for s in part.surface])
        points = part._body_mesh.points
        # The mean weights use FE node order. Pick the tetrahedron center
        # nearest each volume centroid to keep spheres inside their bodies,
        # including shells whose volume centroid can lie in another body.
        centroids = system.C_body_blocks @ points[system.dof_to_vert_idx]
        body_posns = []
        for centroid, cells in zip(centroids, part._body_mesh.cell_blocks):
            cell_centers = points[cells].mean(axis=1)
            distances_sq = ((cell_centers - centroid)**2).sum(axis=1)
            body_posns.append(cell_centers[distances_sq.argmin()])
        body_posns = array(body_posns) + part._net_dat.posn
        capys.append(system.lump_body_capys)
        capy_names.extend(system.body_names)
        values = system.lump_link_conductances
        if values is None:
            warn(f"FEPart {part.name!r} conductance links omitted. {system.lump_cond_error}")
            rows = cols = array([], dtype=int64)
            conds.append(array([]))
        else:
            # Visit each body pair once. Draw body-to-surface links only
            # where the surface has a facet on the body.
            body_count = len(body_posns)
            tolerance = finfo(values.dtype).eps * len(values) * aabs(values).max()
            links = triu(values, 1)[:body_count] > tolerance
            links[:, body_count:] &= system.body_surf_contacts
            rows, cols = nonzero(links)
            conds.append(values[rows, cols])

        body_count = len(body_posns)
        capy_posns.append(body_posns)
        link_posns.append(vstack((body_posns, surf_posns)))
        link_conns.append(column_stack((rows, cols)) + node_offset)
        surface_idxs.append(where(cols >= body_count, cols - body_count + surface_offset, -1))
        node_offset += body_count + len(surf_posns)
        surface_offset += len(surf_posns)

    return (
        hstack(capys), vstack(capy_posns), capy_names, vstack(link_posns),
        vstack(link_conns), hstack(conds), hstack(surface_idxs),
    )


def _part_bounds(net):
    """World-coordinate bounds of all stationary parts."""
    from thermca.lpm.lp_construction import create_lp_elems

    low, high = full(3, inf), full(3, -inf)
    for part in net._lp_parts:
        blocks, cylinders, _, _ = create_lp_elems(part.assembly)
        for body in blocks + cylinders:
            start, end = body.bounding_box()
            low = minimum(low, start + part._net_dat.posn)
            high = maximum(high, end + part._net_dat.posn)
    for part in net._fe_parts:
        start, end = part._body_mesh.bounding_box()
        low = minimum(low, start + part._net_dat.posn)
        high = maximum(high, end + part._net_dat.posn)
    return low, high


def _symbol_budget(bounds, positions, symbol_size, geo_scale_type):
    """Allocate one third of the available area or volume to each symbol family."""
    low, high = bounds
    dims = maximum(high, positions.max(axis=0)) - minimum(low, positions.min(axis=0))
    # Keep symbols visible for planar, linear and coincident nodes.
    dims = maximum(dims, .1 * (dims.max() or 1.))
    if geo_scale_type == AREA:
        dims = dims[:2]
    elif geo_scale_type != VOL:
        raise ValueError(f"'geometry_scale_type' argument {geo_scale_type} is not supported!")
    return dims.prod() * symbol_size / 3.


def _body_temperatures(res, fe_ios, times):
    """Evaluate the same volume averages as the FE capacity spheres."""
    from thermca.fem.ffe_io import FFEIO

    if not fe_ios:
        return
    view = res.io_temps.view(res.io_temp_dt).reshape(-1)
    for io in fe_ios:
        weights = io.fe_sys.C_body_blocks
        if isinstance(io, FFEIO):
            states = view['ffe'][str(res.network._ffe_ios.index(io))][times]
            yield states @ weights.T
        else:
            states = view['mor'][str(res.network._mor_ios.index(io))][times]
            # Project body averages into the reduced basis once, avoiding
            # reconstruction of a full nodal temperature field at each time.
            projection = weights @ hstack(io.VT1)
            yield states.reshape(len(states), -1) @ projection.T + io.ref_temp


def _plot_data(res, ti, time_scale_type, symbol_size, geo_scale_type,
               fe_ios, fe_capys, fe_conds):
    """Accumulate scale totals while retaining geometry only for the plotted frame."""
    if time_scale_type == POINT_IN_TIME:
        times = range(ti, ti + 1)
    elif time_scale_type == SIMULATION_SPAN:
        times = range(len(res))
    else:
        raise ValueError(f"'time_scale_type' argument {time_scale_type} is not supported!")
    span = slice(times.start, times.stop)
    temp_min, temp_max = res.net_temps[span].min(), res.net_temps[span].max()
    body_temps = []
    for temps in _body_temperatures(res, fe_ios, span):
        temp_min = min(temp_min, temps.min())
        temp_max = max(temp_max, temps.max())
        body_temps.append(temps[ti - times.start].copy())

    net = res.network
    bounds = _part_bounds(net)
    geometries, offsets, surfaces = [], [], []
    for i, (part, io) in enumerate(zip(net._lp_parts, net._lp_ios)):
        geometries.append(_LPGeometry(part, io, res.lp_Lss[ti][i]))
        # Both directions of every LP link exist in the shared result topology.
        offsets.append(res.net_conds.topology.offsets(
            io.link_elem_net_idxs, io.link_self_net_idxs
        ) - 1)
        surfaces.append(io.surf_net_idxs)

    fe_capy, fe_cond = fe_capys.sum(), fe_conds.sum()
    budget = capy_total = cond_total = heat_total = clamp_total = 0.
    frames = _net_frames(res, times, offsets, surfaces)
    for t, (idxs, cond, heat) in zip(times, frames):
        _, _, clamps, _, ordinary, sources = idxs
        positions = res.net_posns[t]
        budget += _symbol_budget(bounds, positions, symbol_size, geo_scale_type)
        capy = res.net_capys[t, ordinary].sum() + fe_capy
        count = len(ordinary) + len(fe_capys)
        cond += fe_cond
        # Sources and sinks both occupy space, even at zero net input.
        heat += aabs(res.net_heat_srcs[t, sources]).sum()
        if t == ti:
            selected = idxs
            lp_data, lp_temps = [], []
        if geometries:
            states = res.io_temps[t].view(res.io_temp_dt)[0]['lp']
            for i, (part, io, geom, links) in enumerate(zip(
                net._lp_parts, net._lp_ios, geometries, offsets
            )):
                temps = states[str(i)]
                temp_min = min(temp_min, temps.min())
                temp_max = max(temp_max, temps.max())
                data = get_lp_part_dat(
                    part, io, res.lp_M_diagss[t][i], res.lp_Lss[t][i], temps,
                    res.net_clean_conds.values[t, links], res.net_conds.values[t, links],
                    res.lp_link_temps[t][i], res.net_heat_srcs[t], positions, geom,
                )
                capy += data.capacities.sum()
                count += len(data.capacities)
                cond += data.conductances.sum()
                heat += aabs(data.heats).sum() + aabs(data.source_heats).sum()
                if t == ti:
                    lp_data.append(data)
                    lp_temps.append(temps)
        # Infinite capacity nodes get the mean finite sphere size.
        clamp = capy / count if count else 1.
        clamp_total += clamp
        capy_total += capy + clamp * len(clamps)
        cond_total += cond
        heat_total += heat

    # For SIMULATION_SPAN the ratio of sums equals the ratio of per-frame means.
    scales = tuple(budget / total if total else 0. for total in (
        capy_total, cond_total, heat_total
    ))
    return (selected, temp_min, temp_max, clamp_total / len(times), scales,
            body_temps, lp_data, lp_temps)


def params(
    res_data: ResultData,
    time: Optional[float] = None,
    symbol_size: float = 0.05,
    time_scale_type: str = SIMULATION_SPAN,
    geometry_scale_type: str = AREA,
    hide: tuple[str, ...] = (LUMPED_NODE_INDEX, AXES, LINK, HEAT_SOURCE_ELEMENT, EDGE),
    dpi: float = 95,
    draw_2d: bool = False,
    draw_elements: bool = True,
    color_theme: str = DEFAULT,
    colored_surfaces: bool = False,
    plotter: Optional[pv.Plotter] = None,
):
    """
    Plots the parameters of the node net

    Symbol sizes represent parameter magnitudes. Each family of symbols
    (capacities, conductances and heat flows) gets one third of the
    requested area or volume. Heat sources and sinks both contribute
    their absolute power.

    Args:
        res_data: result data
        time: Time; if None, last time from results are taken
        symbol_size: Fraction of the bounding area or volume for symbols
        time_scale_type: SIMULATION_SPAN uses all saved states for scaling.
            POINT_IN_TIME uses only the nearest saved state.
        geometry_scale_type: set to VOLUME, if the value of the properties
            correspond to the volume of the symbols, set to AREA,
            if the value of the properties should correspond to the
            cross-sectional area of the symbols
        hide: plot objects to hide, the following are valid:
            CAPACITY, HEAT, CONDUCTANCE, CONNECTION, LUMPED_NODE_INDEX,
            COLOR_BAR, HEAT_SOURCE, TEMPERATURE and NAME. EDGE and AXES apply
            if the elements are drawn. NAME also hides FE body labels.
        dpi: Screen resolution in dots per inch
        draw_2d: View of x-y-plane with parallel projection
        draw_elements: Specifies, if the surfaces of the elements are
            drawn
        color_theme: DEFAULT with grey background,
            BRIGHT with white background
        colored_surfaces: Draws lumped Part conductances in colors that
            match the colors of the element surfaces.
            Body and surface network cylinders show pair conductances
            with all other nodes thermally floating.
        plotter: PyVista plotter to draw in; if None a new plotter will
            be created
    Returns:
         PyVista Plotter
    """
    time = res_data.times[-1] if time is None else time
    if time < res_data.times[0] or time > res_data.times[-1]:
        raise ValueError("'time' argument out of result time range!")

    net = res_data.network

    # # Drawing stuff
    clr_theme = color_themes[color_theme]
    if plotter is None:
        plotter = pv.Plotter()
    plotter.set_background(clr_theme['bg'])
    if draw_elements:
        elements(net.model, hide, dpi, draw_2d, color_theme, colored_surfaces, plotter)
    font_size, small_line, thick_line = pp._adjust_drawings_to_screen_dpi(dpi)

    ti = aabs(res_data.times - time).argmin()  # nearest result index for given time
    net_capy = res_data.net_capys[ti]
    net_temp = res_data.net_temps[ti]
    net_hsrc = res_data.net_heat_srcs[ti]
    net_posn = res_data.net_posns[ti]
    # FE conductances and capacities use the initial material properties.
    fe_parts = net._fe_parts
    fe_ios = [net.fe_part_to_io[part] for part in fe_parts]
    if fe_parts:
        (fe_capys, part_capy_posns, part_capy_names, part_link_posns, part_link_conns,
         part_conds, part_surface_idxs) = _get_fe_part_dat(
            fe_parts, [io.fe_sys for io in fe_ios]
        )
        part_cond_magnitudes = aabs(part_conds)
    else:
        fe_capys = part_cond_magnitudes = array([])

    (indices, temp_min, temp_max, capy_inf_scale, scales, body_temps,
     lp_data, lp_temps) = _plot_data(
        res_data, ti, time_scale_type, symbol_size, geometry_scale_type,
        fe_ios, fe_capys, part_cond_magnitudes,
    )
    capy_scale, cond_scale, heat_scale = scales
    (cond_sym_idx, cond_asym_idx, capy_inf_idx, capy_zero_idx,
     capy_ord_idx, heat_src_idx) = indices

    if lp_data:
        # Link endpoints include surface and external nodes. Source indices
        # address only capacity nodes, so the two offsets advance separately.
        rows, cols, sources = [], [], []
        node_offset = capy_offset = 0
        for row, col, _, _, capys, posns, _, src_idxs, _ in lp_data:
            rows.append(row + node_offset)
            cols.append(col + node_offset)
            sources.append(src_idxs + capy_offset)
            node_offset += len(posns)
            capy_offset += len(capys)
        lp_row, lp_col, lp_src_idxs = hstack(rows), hstack(cols), hstack(sources)
        lp_conds = hstack([data.conductances for data in lp_data])
        lp_heats = hstack([data.heats for data in lp_data])
        lp_capys = hstack([data.capacities for data in lp_data])
        lp_posn = vstack([data.positions for data in lp_data])
        lp_capy_posn = vstack([data.positions[:len(data.capacities)] for data in lp_data])
        lp_src_heats = hstack([data.source_heats for data in lp_data])

    if geometry_scale_type == VOLUME:
        calc_capy_rad = lambda volus: (volus * 3 / (2 * tau)) ** 0.3333
        calc_heat_rad = (
            lambda volus: (6 * aabs(volus) / (1.732 * tau)) ** 0.3333
        )  # 3**.5 = 1.732
        calc_cond_rad = lambda volus: (0.6666 * volus / tau) ** 0.3333
    elif geometry_scale_type == AREA:
        calc_capy_rad = lambda areas: 0.5 * (4.0 * areas / pi) ** 0.5
        calc_heat_rad = lambda areas: 0.5 * (4.0 * aabs(areas) / 1.732) ** 0.5
        calc_cond_rad = lambda areas: (0.1666 * areas) ** 0.5
    else:
        raise ValueError(
            f"'geometry_scale_type' argument {geometry_scale_type} is not supported!"
        )

    # Colored capacity spheres
    capy_rad = zeros(len(res_data.net_capys[0]))
    capy_rad[capy_ord_idx] = calc_capy_rad(net_capy[capy_ord_idx] * capy_scale)
    capy_rad[capy_inf_idx] = calc_capy_rad(capy_scale * capy_inf_scale)
    capy_rad[capy_zero_idx] = 1e-16

    if CAPACITY not in hide:
        capy_sphere_posn = []
        capy_sphere_rad = []
        capy_sphere_temp = []

        # Network
        sphere_idxs = capy_ord_idx  # hstack((capy_ord_idx, capy_inf_idx))
        capy_sphere_posn.append(net_posn[sphere_idxs])
        capy_sphere_rad.append(capy_rad[sphere_idxs])
        capy_sphere_temp.append(net_temp[sphere_idxs])

        # FEParts
        if fe_parts:
            part_capy_rad = calc_capy_rad(fe_capys * capy_scale)
            capy_sphere_posn.append(part_capy_posns)
            capy_sphere_rad.append(part_capy_rad)
            capy_sphere_temp.append(hstack(body_temps))

        # LPParts
        if lp_data:
            capy_sphere_posn.append(lp_capy_posn)
            lp_capy_rad = calc_capy_rad(lp_capys * capy_scale)
            capy_sphere_rad.append(lp_capy_rad)
            capy_sphere_temp.append(hstack(lp_temps))

        capy_sphere_posn = vstack(capy_sphere_posn)
        capy_sphere_rad = hstack(capy_sphere_rad)
        capy_sphere_temp = hstack(capy_sphere_temp)

        # Capacity spheres and temperature as colored intensity
        if TEMPERATURE not in hide:
            pp.glowing_scaled_spheres(
                capy_sphere_posn,
                capy_sphere_rad,
                capy_sphere_temp,
                clim=(temp_min, temp_max),
                show_color_bar=False,
                plotter=plotter,
            )
            # Capacity points
            pp.colored_points(
                net_posn[capy_zero_idx],
                net_temp[capy_zero_idx],
                thick_line * 5,
                clim=(temp_min, temp_max),
                show_color_bar=False,
                plotter=plotter,
            )
            if COLOR_BAR not in hide:
                pp.color_bar(
                    "Temperature", font_size, clim=(temp_min, temp_max), plotter=plotter
                )
        else:
            pp.scaled_spheres(
                capy_sphere_posn,
                capy_sphere_rad,
                color=clr_theme['temp_clamp'],
                plotter=plotter,
            )
            # Capacity points
            pp.points(
                net_posn[capy_zero_idx],
                clr_theme['temp_clamp'],
                thick_line * 3,
                plotter=plotter,
            )
        if fe_parts and NAME not in hide:
            body_idxs = [i for i, name in enumerate(part_capy_names) if name is not None]
            label_posns = part_capy_posns[body_idxs]
            # Y points up in the default view. Allow a gap below each sphere's rim.
            label_posns[:, 1] -= 1.2 * part_capy_rad[body_idxs]
            pp.labels(
                label_posns,
                [part_capy_names[i] for i in body_idxs],
                clr_theme['body_text'],
                clr_theme['text_bg'],
                font_size,
                plotter,
            )
        # Temperature clamping
        if TEMPERATURE in hide:
            pp.temp_clamping(
                net_posn[capy_inf_idx], capy_rad[capy_inf_idx],
                clr_theme['temp_clamp'], plotter,
            )
        else:
            pp.glowing_temp_clamping(
                net_posn[capy_inf_idx],
                capy_rad[capy_inf_idx],
                net_temp[capy_inf_idx],
                clim=(temp_min, temp_max),
                plotter=plotter,
            )

    # Network
    # conductance lines from capacity to capacity
    # draw asymmetric conductances in both directions
    if len(cond_sym_idx[0]) or len(cond_asym_idx[0]) or len(heat_src_idx):
        link_idxs0 = hstack((cond_sym_idx[0], cond_asym_idx[0]))
        link_idxs1 = hstack((cond_sym_idx[1], cond_asym_idx[1]))
        cond_is_sym = arange(len(link_idxs0)) < len(cond_sym_idx[0])
        draw_link_idxs = column_stack((link_idxs0, link_idxs1))

        # heat flow cones:
        # Don't show forced heat flow because the heat flow is dependent on
        # the absolute temperature. In contrast, the heat flow over 'real'
        # conductances is dependent on temperature differences. So it makes no
        # sense to plot the heat flow value of forced flows in the current
        # visualisation context. Additionally, the forced heat flows are
        # typically much bigger than the 'normal' ones.
        # The conductance of forced heat flows is a capacity flow:
        # mass flow * spec. heat capacity.
        # This value is plotted as a directed conductance.
        heat_flow = res_data.net_heats.gather(link_idxs0, link_idxs1, time_index=ti)
        sym_heat_flow = where(cond_is_sym, heat_flow, 0.0)
        # also don't draw inf heat flow at inf conductance
        sym_heat_flow = where(isfinite(sym_heat_flow), sym_heat_flow, 0.0)
        forward_flow = (sym_heat_flow > 0)[:, None]
        posn0 = where(forward_flow, net_posn[link_idxs0], net_posn[link_idxs1])
        posn1 = where(forward_flow, net_posn[link_idxs1], net_posn[link_idxs0])
        dirn = posn1 - posn0
        lgth = sqrt((dirn * dirn).sum(axis=1))[:, None]  # node-node direction
        xdir = array([1, 0, 0])
        with errstate(invalid='ignore'):
            heat_dirn = where(lgth == 0.0, xdir, dirn / lgth)
        heat_rad = calc_heat_rad(sym_heat_flow * heat_scale)
        heat_lgth = 1.732 * heat_rad
        # to prevent lut manager errors in case of small lengths in mlab.plot3d, length should be at least 1e-16
        heat_lgth = where(heat_lgth == 0.0, 1e-16, heat_lgth)

        # conductance cylinders
        c = res_data.net_conds.gather(link_idxs0, link_idxs1, time_index=ti)
        c[isinf(c)] = 0.0  # don't draw infinity conductance of MergeLink
        cond_dirn = -heat_dirn
        cond_rad = calc_cond_rad(c * cond_scale)
        cond_lgth = 3 * cond_rad
        heat_posn = cond_posn = (
            posn0
            + 0.5 * dirn
            - heat_dirn * (0.5 * (cond_lgth + heat_lgth) - cond_lgth)[:, None]
        )

        if CONNECTION not in hide:  # conductance lines
            pp.lines(
                net_posn,
                draw_link_idxs,
                small_line,
                clr_theme['cond_line'],
                opacity=1,
                plotter=plotter,
            )
        # Conductance cylinders and heat cones
        if CONDUCTANCE not in hide:
            pp.cond_cylinders(
                cond_posn,
                cond_rad,
                cond_lgth,
                cond_dirn,
                color=clr_theme['cond_cyl'],
                opacity=0.85,
                plotter=plotter,
            )
        if HEAT not in hide:
            # Heat cones
            pp.tube_cones(
                heat_posn,
                heat_rad,
                heat_lgth,
                heat_dirn,
                color=clr_theme['heat_cone'],
                opacity=0.85,
                plotter=plotter,
            )
            # Heat sources
            heat_src_rad = calc_heat_rad(net_hsrc[heat_src_idx] * heat_scale)
            heat_src_posn = array([]) if HEAT_SOURCE in hide else net_posn[heat_src_idx]
            heat_src_dirn = (
                array([0.7071, 0.7071, 0]) if draw_2d else array([0.577, 0.577, -0.577])
            )
            pp.heat_sources(
                heat_src_posn,
                capy_rad[heat_src_idx],
                heat_src_rad,
                heat_src_dirn,
                thick_line,
                heat_color=clr_theme['heat_cone'],
                line_color=clr_theme['heat_cone'],
                stripe_color=clr_theme['heat_cone_stripe'],
                opacity=0.85,
                plotter=plotter,
            )
            # Arrows for forced heat flow
            asym_start = len(cond_sym_idx[0])
            pp.forced_flow_arrows(
                cond_posn[asym_start:],
                cond_rad[asym_start:],
                cond_lgth[asym_start:],
                cond_dirn[asym_start:],
                color=clr_theme['forced_heat'],
                opacity=0.85,
                plotter=plotter,
            )

    if lp_data:
        if CONNECTION not in hide:  # conductance lines
            pp.lines(
                lp_posn,
                column_stack((lp_row, lp_col)),
                small_line,
                clr_theme['cond_line'],
                opacity=1,
                plotter=plotter,
            )

        # Heat flow cones
        # Indices of inner conductances
        forward_flow = (lp_heats > 0)[:, None]
        posn0 = where(forward_flow, lp_posn[lp_row], lp_posn[lp_col])
        posn1 = where(forward_flow, lp_posn[lp_col], lp_posn[lp_row])
        dirn = posn1 - posn0
        lgth = sqrt((dirn * dirn).sum(axis=1))[:, None]  # node-node direction
        xdir = array([1, 0, 0])
        with errstate(invalid='ignore'):
            heat_dirn = where(lgth == 0.0, xdir, dirn / lgth)
        heat_rad = calc_heat_rad(lp_heats * heat_scale)
        heat_lgth = 1.732 * heat_rad
        # To prevent lut manager errors, length should be at least 1e-16
        heat_lgth = where(heat_lgth < 1e-16, 1e-16, heat_lgth)

        # Conductance cylinders
        cond_dirn = -heat_dirn
        cond_rad = calc_cond_rad(lp_conds * cond_scale)
        cond_lgth = 3 * cond_rad
        heat_posn = cond_posn = (
            posn0
            + 0.5 * dirn
            - heat_dirn * (0.5 * (cond_lgth + heat_lgth) - cond_lgth)[:, None]
        )

        # Draw heat and conductance
        if CONDUCTANCE not in hide:
            pp.cond_cylinders(
                cond_posn,
                cond_rad,
                cond_lgth,
                cond_dirn,
                color=clr_theme['cond_cyl'],
                opacity=0.85,
                plotter=plotter,
            )

        if HEAT not in hide:
            pp.tube_cones(
                heat_posn,
                heat_rad,
                heat_lgth,
                heat_dirn,
                color=clr_theme['heat_cone'],
                opacity=0.85,
                plotter=plotter,
            )

            heat_src_dirn = (
                array([0.7071, 0.7071, 0]) if draw_2d else array([0.577, 0.577, -0.577])
            )
            pp.heat_sources(
                array([]) if HEAT_SOURCE in hide else lp_capy_posn[lp_src_idxs],
                zeros(len(lp_src_idxs)) if CAPACITY in hide else lp_capy_rad[lp_src_idxs],
                calc_heat_rad(lp_src_heats * heat_scale),
                heat_src_dirn,
                thick_line,
                heat_color=clr_theme['heat_cone'],
                line_color=clr_theme['heat_cone'],
                stripe_color=clr_theme['heat_cone_stripe'],
                opacity=0.85,
                plotter=plotter,
            )

    if fe_parts and len(part_link_conns):
        conn_pts = part_link_posns[part_link_conns]
        pcond_dirn = conn_pts[:, 1] - conn_pts[:, 0]
        # When points overlay each other --> dirn. == [0, 0, 0]
        # To give a direction and prevent division by zero set dirn. to [1e-15, 0, 0]
        pcond_dirn[(pcond_dirn == 0.0).all(axis=1), :] = array([1e-15, 0.0, 0.0])
        conn_lgth = sqrt((pcond_dirn * pcond_dirn).sum(axis=1))  # node-node direction
        part_cond_dirn = pcond_dirn / conn_lgth[:, None]
        part_cond_rad = calc_cond_rad(part_cond_magnitudes * cond_scale)
        part_cond_lgth = 3 * part_cond_rad
        part_cond_posn = (
            conn_pts[:, 0]
            + 0.5 * pcond_dirn
            - part_cond_dirn * (part_cond_lgth * 0.5)[:, None]
        )
        # Draw
        if CONNECTION not in hide:
            pp.lines(
                part_link_posns,
                part_link_conns,
                small_line,
                clr_theme['cond_line'],
                opacity=1,
                plotter=plotter,
            )
        if CONDUCTANCE not in hide:
            if colored_surfaces:
                colors = full((len(part_conds), 3), clr_theme['cond_cyl'])
                surface_links = part_surface_idxs >= 0
                colors[surface_links] = array(pp.tab10_colors)[
                    part_surface_idxs[surface_links] % len(pp.tab10_colors)
                ]
                pp.colored_cond_cylinders(
                    part_cond_posn,
                    part_cond_rad,
                    part_cond_lgth,
                    part_cond_dirn,
                    colors,
                    opacity=1.0,
                    plotter=plotter,
                )
            else:
                pp.cond_cylinders(
                    part_cond_posn,
                    part_cond_rad,
                    part_cond_lgth,
                    part_cond_dirn,
                    color=clr_theme['cond_cyl'],
                    opacity=0.85,
                    plotter=plotter,
                )

    if LUMPED_NODE_INDEX not in hide:
        pp.labels(
            net_posn,
            arange(len(net_posn)),
            clr_theme['fg'],
            clr_theme['text_bg'],
            font_size,
            plotter,
        )

    pp._set_initial_view(plotter, draw_2d)
    return plotter


if __name__ == '__main__':
    from thermca import *
    import pyvista as pv

    simple_block = Mesh(
        points=array(
            [
                [0.8, 0.8, 0.8, 0.8, 0.0, 0.0, 0.0, 0.0, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4],
                [0.6, 0.6, 0.0, 0.0, 0.6, 0.6, 0.0, 0.0, 0.6, 0.0, 0.6, 0.0, 0.3, 0.3],
                [0.0, 0.4, 0.0, 0.4, 0.0, 0.4, 0.0, 0.4, 0.4, 0.4, 0.0, 0.0, 0.4, 0.0],
            ]
        ).T,
        cell_blocks=[
            array(
                [
                    [2, 13, 2, 8, 12, 13, 2, 8, 8, 13, 12, 8, 13, 12, 12, 13, 12, 8],
                    [12, 5, 12, 13, 11, 7, 12, 13, 1, 7, 11, 13, 7, 1, 11, 5, 11, 13],
                    [13, 4, 0, 0, 13, 5, 3, 5, 0, 11, 7, 10, 6, 0, 9, 6, 2, 12],
                    [0, 10, 3, 10, 7, 12, 9, 12, 12, 6, 9, 5, 5, 3, 2, 4, 13, 0],
                ]
            ).T,
            array([[6, 3, 9, 11], [11, 9, 7, 2], [7, 2, 11, 9]]).T,
            array(
                [[6, 11, 4, 10, 2, 13], [4, 6, 10, 0, 11, 0], [13, 13, 13, 13, 13, 2]]
            ).T,
            array([[3, 1], [2, 3], [0, 0]]).T,
            array([[10, 10, 5, 1], [4, 8, 8, 0], [5, 0, 10, 8]]).T,
            array([[6, 5], [7, 4], [5, 6]]).T,
            array([[5, 8, 7, 1, 9, 3], [7, 5, 9, 8, 3, 1], [12, 12, 12, 12, 12, 12]]).T,
        ],
        block_types=[
            'tetra',
            'triangle',
            'triangle',
            'triangle',
            'triangle',
            'triangle',
            'triangle',
        ],
        block_names=['noname1', 'bottom', 'back', 'right', 'top', 'left', 'front'],
    )
    mesh = Mesh.read("tests/flat_cuboid_fine.cgns")  # surfaces: 'boden', 'luft'

    with Model() as model:
        cuboid = FEPart(mesh, solids.al_alloy, initial_temperature=20.0, name='cuboid')
        env = BoundaryNode(temperature=20.0, name='environment', position=(-0.3, 0.5, 0.025))
        HeatSource(cuboid.surface.boden, 1000.0)
        FilmLink(
            cuboid.surface.luft,  # cuboid.sfc.front, cuboid.sfc.back, cuboid.sfc.left, cuboid.sfc.right, cuboid.sfc.top],
            env,
            10.0,
        )
        '''
        body0 = Node(
            capy=1.,
            posn=(1., 1.),
            name='body0')
        body1 = LinkNode(
            #capy=.5,
            posn=(.0,),
            name='body1')
        ConductanceLink(
            body0,
            body1,
            cond=.5)

        HeatSource(
            body1,
            heat=.5)
        body2 = Node(
            capy=.75,
            posn=(0., 1.),
            name='body2')
        HeatSource(
            body2,
            heat=1.)

        env0 = Node.bound(
            temp=1.,
            posn=(2., 2.),
            name='bound_temp0')

        env1 = Node.bound(
            temp=1.,
            posn=(0., 2.),
            name='bound_temp1')        

        ConductanceLink(
            body0,
            body2,
            cond=.75)
        ConductanceLink(
            body1,
            env0,
            cond=.1)
        ConductanceLink(
            body2,
            env1,
            cond=.1)
        Block(
            posn=(0., 0.),
            matl=solids.steel,
            width=.5,
            hgt=.5,
            depth=.5
        )
        Block(
            posn=(.5, 0.),
            matl=solids.steel,
            width=.5,
            hgt=.5,
            depth=.5,
        )
        Block(
            posn=(-.5, 0.),
            matl=solids.steel,
            width=.5,
            hgt=.5,
            depth=.5,
        )
        Block(
            posn=(0., .5),
            matl=solids.steel,
            width=.5,
            hgt=.5,
            depth=.5,
        )
        Block(
            posn=(0., -.5),
            matl=solids.steel,
            width=.5,
            hgt=.5,
            depth=.5,
        )
        b0 = Block(
            posn=(0., 0., .5),
            matl=solids.steel,
            width=.5,
            hgt=.5,
            depth=.5,
        )
        b1 = Block(
            posn=(0., 0, -.5),
            matl=solids.steel,
            width=.5,
            hgt=.5,
            depth=.5,
        )
        HeatSource(
            b0, 1,
        )
        HeatSource(
            b1, 2,
        )
        
        Cylinder(
            posn=(1.5, .5),
            matl=solids.steel,
            inner_rad=.2,
            outer_rad=1.,
            lgth=1.,
            rad_div=2,
            lgth_div=2,
            name='Cyl0'
        )
        Cylinder(
            posn=(-1.5, .5),
            matl=solids.steel,
            #inner_rad=.2,
            outer_rad=1.,
            lgth=1.,
            rad_div=1,
            lgth_div=1,
            name='Cyl1'
        )  
        # Water with source and sink
        MaterialNode.material = fluids.water
        cs_area = .05
        vol = cs_area*.5
        MaterialNode.initial_temperature = 20
        source = MaterialNode.bound(
            temp=20.,
            posn=(.0,),
            name='Source')
        MaterialNode.is_temp_dependent = True
        water0 = MaterialNode(
            posn=(.125, ),
            vol=vol,
            name='Water0')
        water1 = MaterialNode(
            posn=(.25 + .125, ),
            vol=vol,
            name='Water1')
        FlowLink(
            water0, source, .0001)
        FlowLink(
            source, water0, .00001)
        FlowLink(
            water1, water0, .0001)
        FlowLink(
            water0, water1, .00001)
    '''
    network = Network(model)
    result = network.simulate((0.0, 1.0))

    pl = pv.Plotter()
    # elements(model, figure=fig, dpi=230)
    params(
        time=1,
        res_data=result.condensed().data,
        # symbol_size=.05,
        time_scale_type=SIMULATION_SPAN,
        hide=(CAPACITY, AXES),
        geometry_scale_type=AREA,
        # dpi=160,
        draw_2d=True,
        # color_theme=BRIGHT,
        plotter=pl,
    )
    # pl.show()
    Mesh.read("../../sandbox/test_block_tilted.med").plot(
        plotter=pl,
        # dpi=160,
        # color_theme=BRIGHT,
    ).show()
