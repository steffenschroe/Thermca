"""Spatial temperature fields for transient simulation results."""

import numpy as np
import pyvista as pv

from thermca._fem._fe_part import FEPart, FEPartSurf
from thermca._links import ConductanceLink, FilmLink, FlowLink
from thermca._lpm._lp_construction import ABS_TOL, create_lp_elems, find_body_contacts
from thermca._lpm._lp_cube import LPCube
from thermca._lpm._lp_part import LPPart, LPPartSurf
from thermca._mesh import extract_surface
from thermca._plot import _primitives as pp
from thermca._plot._result import LINK, POINT_IN_TIME, SIMULATION_SPAN
from thermca._pointnodes import BoundaryNode, MaterialNode, Node, StationaryNode


def _fe_surface(part, surf, system):
    if surf is None:
        # Extract all blocks together so shared material interfaces cancel.
        triangles =  extract_surface(np.vstack(part._body_mesh.cell_blocks))
    else:
        triangles = part._surf_meshes.cell_blocks[surf._idx()]
    # Only referenced vertices participate in the displayed temperature range.
    vertices, local = np.unique(triangles.ravel(), return_inverse=True)
    points = part._body_mesh.points[vertices] + part._net_dat.posn
    mesh = pv.PolyData.from_regular_faces(points, local.reshape(-1, 3))
    return mesh, system.vert_to_dof_idx[vertices]


def _cube_face(face):
    body = face.body
    borders = [body.x_borders(), body.y_borders(), body.z_borders()]
    axis = np.flatnonzero(face.dock_dirn())[0]
    borders[axis] = [face.center()[axis]]
    # LP cube indices run fastest along x, then y, then z. The remaining
    # two axes have the same ordering as body_marg_node_idxs on this face.
    z, y, x = np.meshgrid(*borders[::-1], indexing='ij')
    points = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    grid = np.arange(len(points)).reshape(x.shape).squeeze()
    cells = np.stack((grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]), -1)
    return pv.PolyData.from_regular_faces(points, cells.reshape(-1, 4)), face.body_marg_node_idxs()


def _cylinder_face(face):
    body = face.body
    # Each ring or axial strip represents one axisymmetric volume node.
    segments = 48
    angles = np.arange(segments) * (2 * np.pi / segments)
    if face.name in ('base', 'end'):
        radii = body.rad_borders()
        axial = np.full(len(radii), face.center()[0])
    else:
        axial = body.axial_borders()
        radii = np.full(len(axial), face.rad())
    points = np.column_stack((
        np.repeat(axial, segments),
        np.outer(radii, np.cos(angles)).ravel(),
        np.outer(radii, np.sin(angles)).ravel(),
    ))
    rings = np.arange(len(points)).reshape(-1, segments)
    following = np.roll(rings, -1, axis=1)
    cells = np.stack((rings[:-1], following[:-1], following[1:], rings[1:]), -1)
    if radii[0] == 0.:
        # Collapse the first ring to one center vertex. VTK prefixes each
        # polygon with its vertex count, triangles first then annular quads.
        points = points[segments - 1:]
        cells -= segments - 1
        triangles = np.full((segments, 4), 3, dtype=int)
        triangles[:, 1] = 0
        triangles[:, 2:] = cells[0, :, 2:]
        quads = np.full(((len(radii) - 2) * segments, 5), 4, dtype=int)
        quads[:, 1:] = cells[1:].reshape(-1, 4)
        mesh = pv.PolyData(points, np.concatenate((triangles.ravel(), quads.ravel())))
    else:
        mesh = pv.PolyData.from_regular_faces(points, cells.reshape(-1, 4))
    return mesh, np.repeat(face.body_marg_node_idxs(), segments)


def _face_extent(face):
    """Geometric limits in assembly coordinates for matching contact faces."""
    body = face.body
    if isinstance(body, LPCube):
        vertices = face.verts() + body.posn
        return np.array([vertices.min(axis=0), vertices.max(axis=0)])
    if face.name in ('base', 'end'):
        return np.r_[body.posn + face.center(), body.inner_rad, body.outer_rad]
    return np.r_[body.posn, body.lgth, face.rad()]


def _lp_surface(part, surf):
    blocks, cylinders, surfaces, _ = create_lp_elems(part.assembly)
    # Solver volume indices are contiguous in cube then cylinder order,
    # regardless of material assignment or declaration order in the assembly.
    offsets = {}
    offset = 0
    for body in blocks + cylinders:
        offsets[body] = offset
        offset += body.node_count()

    if surf is None:
        # Omit fully coincident contacts. Keep partially exposed faces and
        # spatially separated faces connected by forced thermal contacts.
        hidden = set()
        cube_pairs, cyl_pairs, _ = find_body_contacts(blocks, cylinders)
        for a, b in cube_pairs + cyl_pairs:
            if np.allclose(_face_extent(a), _face_extent(b), rtol=0., atol=ABS_TOL):
                hidden.update((a, b))
        faces = [face for body in offsets for face in body.face
                 if face is not None and face not in hidden]
    else:
        faces = surfaces[surf._idx()].faces

    meshes = []
    for face in faces:
        if isinstance(face.body, LPCube):
            mesh, indices = _cube_face(face)
        else:
            mesh, indices = _cylinder_face(face)
        mesh.points += face.body.posn + part._net_dat.posn
        # Carry indices through the append operation in VTK cell order.
        mesh.cell_data['node'] = indices + offsets[face.body]
        meshes.append(mesh)
    mesh = meshes[0].append_polydata(*meshes[1:]) if len(meshes) > 1 else meshes[0]
    return mesh, mesh.cell_data.pop('node')


def _sample(times, states, time):
    """Interpolate only the two bracketing states, including single-state runs."""
    i = np.searchsorted(times, time)
    if times[i] == time:
        return states[i]
    weight = (time - times[i - 1]) / (times[i] - times[i - 1])
    return (1. - weight) * states[i - 1] + weight * states[i]


def _part_field(net, view, part, surf):
    """Return geometry, solver states and their mapping to visible temperatures."""
    if isinstance(part, LPPart):
        mesh, nodes = _lp_surface(part, surf)
        states = view['lp'][str(net._lp_parts.index(part))]
        return mesh, states, lambda values: values[..., nodes]

    io = net.fe_part_to_io[part]
    mesh, dofs = _fe_surface(part, surf, io.fe_sys)
    if part.reduced_degrees_of_freedom is None:
        states = view['ffe'][str(net._ffe_ios.index(io))]
        return mesh, states, lambda values: values[..., dofs]

    states = view['mor'][str(net._mor_ios.index(io))]
    # Each input has its own reduced basis. Concatenate in solver order
    # and reconstruct only surface rows after interpolating reduced states.
    projection = np.hstack([basis[dofs] for basis in io.VT1])
    return mesh, states.reshape(len(states), -1), lambda values: values @ projection.T + io.ref_temp


def _draw_nodes(plotter, nodes, positions, temps, limits, size, line_width):
    for types in ((Node, MaterialNode), (StationaryNode,), (BoundaryNode,)):
        idxs = [i for i, node in enumerate(nodes) if isinstance(node, types)]
        if not idxs:
            continue
        points, values = positions[idxs], temps[idxs]
        radii = np.full(len(idxs), size)
        if types == (StationaryNode,):
            pp.colored_points(points, values, line_width * 5, limits, False, plotter)
        elif types == (BoundaryNode,):
            pp.glowing_temp_clamping(points, radii, values, limits, plotter)
        else:
            pp.glowing_scaled_spheres(points, radii, values, limits, False, plotter)


def plot_temperature(data, elem, time, clim, time_scale_type, hide, dpi,
                     draw_2d, color_theme, plotter):
    net = data.network
    times = data.times
    time = times[-1] if time is None else time
    if not times[0] <= time <= times[-1]:
        raise ValueError("Temperature plot time outside the simulation time span.")
    if time_scale_type not in (POINT_IN_TIME, SIMULATION_SPAN):
        raise ValueError("Invalid time_scale_type.")
    if clim is not None:
        clim = np.asarray(clim, dtype=float)
        if clim.shape != (2,) or not np.isfinite(clim).all() or clim[0] >= clim[1]:
            raise ValueError("color_limits must contain two increasing finite temperatures.")

    surf = elem if isinstance(elem, (FEPartSurf, LPPartSurf)) else None
    if elem is None:
        parts = net._fe_parts + net._lp_parts
        nodes = [node for node in net.elem_idx if isinstance(node, (Node, MaterialNode, StationaryNode, BoundaryNode))]
    elif isinstance(elem, (FEPart, LPPart)) or surf is not None:
        parts = [surf.part if surf is not None else elem]
        nodes = []
    else:
        parts, nodes = [], [elem]

    limits = []

    def temperatures(states, project):
        values = project(_sample(times, states, time))
        if clim is not None:
            return values
        low, high = values.min(), values.max()
        if time_scale_type == SIMULATION_SPAN:
            # Linear interpolation cannot exceed the saved extrema. Limit
            # temporary arrays to about 8 MiB or one frame, whichever is larger.
            batch = max(1, 1_000_000 // values.size)
            for start in range(0, len(times), batch):
                block = project(states[start:start + batch])
                low, high = min(low, block.min()), max(high, block.max())
        limits.append((low, high))
        return values

    meshes = []
    if parts:
        view = data.io_temps.view(data.io_temp_dt).reshape(-1)
        for part in parts:
            mesh, states, project = _part_field(net, view, part, surf)
            scalars = mesh.point_data if isinstance(part, FEPart) else mesh.cell_data
            scalars['Temperature'] = temperatures(states, project)
            meshes.append(mesh)

    if nodes or (elem is None and LINK not in hide):
        positions = _sample(times, data.net_posns, time)
    if nodes:
        indices = np.array([net.elem_idx[node][0] for node in nodes])
        node_temps = temperatures(data.net_temps, lambda values: values[..., indices])
    if clim is None:
        low, high = np.min(limits), np.max(limits)
        # A nonzero range maps an isothermal field to the middle of the palette.
        clim = (low, high) if low < high else (low - .5, high + .5)
    clim = tuple(clim)

    colors = pp.color_themes[color_theme]
    font, thin, thick = pp._adjust_drawings_to_screen_dpi(dpi)
    if plotter is None:
        plotter = pv.Plotter()
    plotter.set_background(colors['bg'])
    for mesh in meshes:
        plotter.add_mesh(
            mesh, scalars='Temperature', cmap='plasma', clim=clim,
            show_scalar_bar=False, lighting=False, show_edges=pp.EDGE not in hide,
            edge_color=colors['edge'], line_width=thin,
        )
    if nodes:
        # Keep point-node symbols proportional to the displayed model extent.
        extent = max([np.ptp(positions[indices], axis=0).max()] + [m.length for m in meshes])
        _draw_nodes(plotter, nodes, positions[indices], node_temps, clim,
                    .02 * (extent or 1.), thick)
    if pp.COLOR_BAR not in hide:
        plotter.add_scalar_bar(title='Temperature', vertical=True, title_font_size=font,
                               label_font_size=font, color=colors['fg'])
    if elem is None and LINK not in hide:
        links = net.model._get_all_elems_of_types([ConductanceLink, FilmLink, FlowLink])
        pairs = [[net.elem_idx[link.element0][0], net.elem_idx[link.element1][0]] for link in links]
        pp.lines(positions, np.asarray(pairs), thin, colors['link'], 1., plotter)
    if pp.NAME not in hide:
        labels = [surf] if surf is not None else parts + nodes
        named = [item for item in labels if item.name]
        if named:
            points = [item._net_dat.posn + item._net_dat.dock_lctn for item in named]
            pp.labels(np.array(points), [item.name for item in named],
                      colors['fg'], colors['text_bg'], font, plotter)
    if pp.AXES not in hide:
        pp.axes(colors['fg'], font, draw_2d, plotter)
    pp._set_initial_view(plotter, draw_2d)
    return plotter
