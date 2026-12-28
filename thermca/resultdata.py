from __future__ import annotations
import warnings
from functools import wraps
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from numpy import (
    array,
    atleast_2d,
    bincount,
    inf,
    divide,
    float64,
    ndarray,
    asarray,
    hstack,
    dtype,
    arange,
    diff,
    repeat,
    zeros,
    zeros_like,
)
from scipy import spatial
from scipy.interpolate import interp1d
from scipy.sparse import csr_matrix

try:
    import pandas as pd

    pandas_installed = True
    from pandas import DataFrame
except ImportError:
    pandas_installed = False

import thermca.plot.result as plot
from thermca.links import BaseLink, FlowLink

if TYPE_CHECKING:
    from thermca.network import Network

from thermca.pointnodes import StationaryNode, MaterialNode, BoundaryNode, Node
from thermca.fem.fe_part import FEPart, FEPartSurf
from thermca.lpm.lp_part import LPPart, LPPartSurf

PointNode = Node | MaterialNode | StationaryNode | BoundaryNode
PartSurf = FEPartSurf | LPPartSurf
NetElement = PointNode | PartSurf  # Linkable network nodes
Part = FEPart | LPPart


@dataclass
class _ResultCollector:
    """Temporary container for collecting results during simulation.

    Values are stored as time series collections
    """

    io_temp_dt: dtype
    tracker: object = None
    times: list[float] = field(default_factory=list)
    net_temps: list[ndarray] = field(default_factory=list)
    net_capys: list[ndarray] = field(default_factory=list)
    net_heat_srcs: list[ndarray] = field(default_factory=list)
    net_posns: list[ndarray] = field(default_factory=list)
    net_cond_values: list[ndarray] = field(default_factory=list)
    net_clean_cond_values: list[ndarray] = field(default_factory=list)
    io_temps: list[ndarray] = field(default_factory=list)
    fe_capacities: list[list[float]] = field(default_factory=list)
    lp_M_diagss: list[ndarray] = field(default_factory=list)
    lp_Lss: list[csr_matrix] = field(default_factory=list)
    lp_link_heats: list[dict] = field(default_factory=list)
    lp_link_temps: list[list[ndarray]] = field(default_factory=list)


class _CSRTopology:
    """Shared network entries in CSR data order."""

    def __init__(self, topology: csr_matrix):
        self.shape = topology.shape
        self.rows = repeat(arange(topology.shape[0]), diff(topology.indptr))
        # Store one-based column offsets so absent pairs map to zero.
        self._columns = csr_matrix(
            (arange(1, topology.nnz + 1), topology.indices.copy(), topology.indptr.copy()),
            shape=topology.shape,
        )
        self.cols = self._columns.indices

    def offsets(self, rows, cols):
        """Get the one-based offsets of paired entries, or zero for missing pairs."""
        if len(rows) == 0:
            return arange(0)
        return asarray(self._columns[rows, cols]).ravel()


class _CSRHistory:
    """Values at saved times on a shared, fixed CSR topology."""

    def __init__(self, topology: _CSRTopology, values: ndarray):
        self.topology = topology
        self.values = values

    def gather(self, rows, cols, time_index=None):
        """Gather directed pairs for all saved times or one saved time."""
        values = self.values if time_index is None else self.values[time_index]
        columns = self.topology.offsets(rows, cols)
        present = columns != 0
        gathered = zeros((*values.shape[:-1], len(columns)), dtype=values.dtype)
        gathered[..., present] = values[..., columns[present] - 1]
        return gathered


class _TemperaturePlot:
    def plot_temperature(
        self, time=None, color_limits=None, time_scale_type=plot.POINT_IN_TIME,
        hide=(plot.AXES, plot.EDGE, plot.LINK), dpi=95, draw_2d=False,
        color_theme=plot.DEFAULT, plotter=None,
    ):
        """Plot temperatures on the model, a part or a coupling surface.

        Use result.plot_temperature(), result[part].plot_temperature() or
        result[part.surface.top].plot_temperature(). FE triangles interpolate
        vertex temperatures. LP faces show adjacent volume temperatures.

        Args:
            time: Simulation time in seconds, linearly interpolated
                between saved states. Defaults to the final state.
            color_limits: Fixed (minimum, maximum) temperature limits.
            time_scale_type: Automatic limits from the displayed
                temperatures at POINT_IN_TIME or across SIMULATION_SPAN.
            hide: Items to hide, chosen from AXES, EDGE, LINK,
                NAME and COLOR_BAR.
            dpi: Screen resolution in dots per inch.
            draw_2d: Use parallel projection onto the x-y plane.
            color_theme: DEFAULT or BRIGHT.
            plotter: Existing PyVista plotter to draw into.

        Returns:
            PyVista plotter with a shared temperature scale.
        """
        from thermca.plot.temperature import plot_temperature

        if isinstance(self, Result):
            data, elem = self._data, None
        else:
            data, elem = self.data, self.elem
        return plot_temperature(
            data, elem, time, color_limits, time_scale_type, hide, dpi,
            draw_2d, color_theme, plotter,
        )


class Result(_TemperaturePlot):
    """Contains the result data and provides convenient access

    Results are selected regarding model elements or regarding the
    links between the elements:

    * Regarding model elements, temperatures capacities, and heat
      inputs are available, see: :class:`ElementProcessing`
    * Regarding links, conductances, film coefficients, heat flows
      and heat fluxes are available, see: :class:`LinkProcessing`

    Data is accessed by specifying the associated model elements or
    links as keys. This is followed by a method for the desired
    physical quantity.

    Example:

        >>> from numpy import geomspace
        >>> import matplotlib.pyplot as plt
        >>> from thermca import *
        >>>
        >>> steel = Solid(density=8000., specific_heat=500., conductivity=50.)
        >>>
        >>> # Create a sheet geometry with two coupling surfaces
        >>> with Assembly() as cuboid:
        ...     block = Cube(width=.5, height=1., depth=.05, height_divisions=10)
        ...     face = block.face
        ...     Surface(
        ...         name='upper',
        ...         faces=[face.left, face.right, face.front, face.back, face.top],
        ...     )
        ...     Surface(name='bottom', faces=[face.bottom])
        ...
        >>> # Create a steel sheet with a link from the upper surface to the
        >>> # environment via a film BC and a forced heat flow into the bottom
        >>> # surface.
        >>> with Model() as model:
        ...     sheet = LPPart(assembly=cuboid, material=steel, name='sheet')
        ...     env = BoundaryNode(temperature=20., position=(-.3, .5, .025), name='env')
        ...     upper_to_env = FilmLink(sheet.surface.upper, env, film=10.)
        ...     HeatSource(sheet.surface.bottom, heat=1000., name='src')
        ...
        >>> # Simulate over 36000 seconds
        >>> sim_time = 36000.
        >>> result = Network(model).simulate((0., sim_time))
        Simulation run progress, speed as simulate. time vs. real time:
         0% 100% done.
        >>> # Get the temperatures on the bottom and top corner and plot it.
        >>> temperatures = result[sheet].temperature(location=[(0., 0., 0.), (0., 1., 0.)])
        >>> plt.plot(result.time(), temperatures)
        [<matplotlib.lines.Line2D object at 0x1337b6050>, <matplotlib.lines.Line2D object at 0x1337b6ec0>]
        >>> plt.show()
        >>> # Get a data frame of the temperatures at certain points in time.
        >>> frame = result[sheet].temperature_frame(
        ...     time=geomspace(.1, sim_time, num=5),
        ...     location=[(0., 0., 0.), (0., 1., 0.)])
        >>> print(frame)
        Temperature   sheet location=(0., 0., 0.)  sheet location=(0., 1., 0.)
        Time
        0.100000                     0.010217                 0.000268
        2.449490                     0.249103                 0.006545
        60.000000                    5.769231                 0.157884
        1469.693846                 83.300245                 3.310066
        36000.000000               253.019457                45.451702
    """

    def __init__(self, result_data):
        self._data = result_data
        self._aliases = {}

    def _resolve(self, element):
        return self._aliases.get(id(element), element)

    def __getitem__(self, element_or_link):
        """Returns interpolation objects for convenient result access.

        Args:
            element_or_link:
                Data is accessed by specifying the associated model
                elements or links as keys.
        """

        element_or_link = self._resolve(element_or_link)
        if isinstance(element_or_link, str):
            element_or_link = self._data.network.model[element_or_link]
        if isinstance(element_or_link, (NetElement, Part)):
            return ElementProcessing(self._data, element_or_link)
        elif isinstance(element_or_link, BaseLink):
            return LinkProcessing(self._data, element_or_link)
        else:
            raise TypeError('Allowed types are elements or links!')

    def compare(self, measurements, **quantities):
        """Map sensor columns to elements by quantity at measured times."""
        from thermca.comparison import MeasurementComparison
        return MeasurementComparison(self, measurements, **quantities)

    def to_frame(self, *, component=None, time=None, **quantities):
        """Collect scalar histories in a time-indexed pandas DataFrame.

        Select elements by quantity or use 'all'. Without selectors, include
        temperatures, applied heat and link powers. Units are in frame.attrs.
        """
        from thermca.tables import collect
        return collect(self, component, time, quantities)

    def energy_balance(self, model=None):
        """Return cumulative energies in joules for the network or a submodel.

        The residual is source plus incoming link energy minus stored energy.
        With energy_tracking enabled, integration starts at simulation start.
        Otherwise the trapezoidal estimate starts at the first saved time.
        """
        from thermca.energy import balance
        return balance(self, self._resolve(model))

    def time(self):
        """Time stamps for result values"""
        return self._data.times

    @wraps(plot.params)
    def plot(self, *args, **kwargs):
        return plot.params(self._data, *args, **kwargs)


class ElementProcessing(_TemperaturePlot):
    def __init__(self, result_data, elem):
        self.data = result_data
        self.elem = elem
        self.elem_name = elem.path

    def temperature(
        self,
        time: ndarray | list[float] = None,
        location: ndarray | list[tuple[float, float, float]] = None,
    ) -> ndarray:
        """Returns the simulation temperatures of the element

        Args:
            time: Time values for which the temperatures are returned.
                The values need ascending order. For given time
                points between simulation time steps, the resulting
                temperatures are linearly interpolated.
                If _no_ times are given, the solver times are used.
            location: Locations within geometric defined elements to
                get the temperature for. The temperatures of the
                nearest nodes to the given locations are used. The
                locations are locale coordinates. Multiple points may
                be given: e.g. [(0., 1., .0), (2., 4., 0.)].
                The default value is None. In this case the caloric
                mean temperature of the element is returned.

        Returns:
            Temperatures on given times and locale coordinates;
            If _no_ locale coordinates are given a one dimensional
            array will be returned with one value for each given time.
            Otherwise, the array is two-dimensional. The first dimension
            represents the given times, the second dimension the
            given body locations (time in row, location in column).
        """
        if location is not None:
            location = asarray(location)
            if location.shape[1] != 3:
                raise Exception(
                    "'lctns' argument must be a sequence of vectors of length 3!"
                )
        if time is not None:
            time = asarray(time)

        elem = self.elem
        net = self.data.network

        if isinstance(elem, NetElement):
            if location is not None:
                warnings.warn(
                    "'location' argument gets ignored because nodes have lumped properties!"
                )
            lctn_temps = self.data.net_temps[:, net.elem_idx[elem]].ravel()
        elif isinstance(elem, LPPart):
            part_idx = net._lp_parts.index(elem)
            view = self.data.io_temps.ravel().view(dtype=self.data.io_temp_dt)
            temps = view[:]['lp'][str(part_idx)]
            lp_sys = net._lp_ios[part_idx].lp_sys
            node_lctns = lp_sys.posns[: lp_sys.dof]
            if location is None:
                lctn_temps = lp_sys.C_body @ temps.T
            else:
                near_dists, nearest_point_idxs = spatial.KDTree(node_lctns).query(location)
                lctn_temps = temps[:, nearest_point_idxs]
        elif isinstance(elem, FEPart):
            view = self.data.io_temps.ravel().view(dtype=self.data.io_temp_dt)
            if elem.reduced_degrees_of_freedom is None:
                ffe_io = net.fe_part_to_io[elem]
                fe_sys = ffe_io.fe_sys
                temps = view['ffe'][str(net._ffe_ios.index(ffe_io))]
            else:
                mor_io = net.fe_part_to_io[elem]
                fe_sys = mor_io.fe_sys
                temps = view[:]['mor'][str(net._mor_ios.index(mor_io))]
                s = temps.shape
                temps = temps.reshape(s[0], s[1] * s[2])
                temps = hstack(mor_io.VT1) @ temps.T + mor_io.ref_temp
                temps = temps.T
            if location is None:
                lctn_temps = fe_sys.C_body @ temps.T
            else:
                # Search only vertices with a temperature degree of freedom, in solver order
                near_dists, nearest_point_idxs = spatial.KDTree(
                    elem._body_mesh.points[fe_sys.dof_to_vert_idx]
                ).query(location)
                lctn_temps = temps[:, nearest_point_idxs]

        if time is None:
            result = lctn_temps
        else:
            result = interp1d_time(self.data.times, time, lctn_temps)
        return result

    def temperature_frame(
        self,
        time: ndarray | list[float] = None,
        location: ndarray | list[tuple[float, float, float]] = None,
    ) -> DataFrame:
        """Returns a data frame of the simulation temperatures of the
        element

        Args:
            time: Time values for which the temperatures are returned.
                The values need ascending order. For given time
                points between simulation time steps, the resulting
                temperatures are linearly interpolated.
                If _no_ times are given, the solver times are used.
            location: Locations within geometric defined elements to
                get the temperature for. The temperatures of the
                nearest nodes to the given locations are used. The
                locations are locale coordinates. Multiple points may
                be given: e.g. [(0., 1., .0), (2., 4., 0.)].
                The default value is None. In this case the caloric
                mean temperature of the element is returned.

        Returns:
            Dataframe with times and temperatures
        """
        return _create_data_frame(
            self.temperature, time, location, 'Temperature', self.elem_name, self.data
        )

    def stored_energy(self):
        """Return energy change in joules since the energy integration start."""
        from thermca.energy import stored_energy
        return stored_energy(self.data, self.elem)

    def capacity(self, time: ndarray | list[float] = None) -> ndarray:
        """Returns the simulation capacities of the element

        Args:
            time: Time values for which the capacities are returned.
                The values need ascending order. For given time
                points between simulation time steps, the resulting
                capacities are linearly interpolated.
                If _no_ times are given, the solver times are used.
        """
        if time is not None:
            time = asarray(time)

        elem = self.elem
        net = self.data.network

        if isinstance(elem, PointNode):
            capy = self.data.net_capys[:, net.elem_idx[elem]].sum(axis=1)
        elif isinstance(elem, LPPart):
            part_idx = net._lp_parts.index(elem)
            capy = array([diag[part_idx].sum() for diag in self.data.lp_M_diagss])
        elif isinstance(elem, FEPart):
            capy = self.data.fe_capacities[:, net._fe_parts.index(elem)]
        else:
            raise TypeError("Capacity is available for point nodes and parts!")

        if time is None:
            result = capy
        else:
            result = interp1d_time(self.data.times, time, capy)
        return result

    def capacity_frame(self, time: ndarray | list[float] = None) -> DataFrame:
        """Returns a data frame of simulation capacities of the element

        Args:
            time: Time values for which the capacities are returned.
                The values need ascending order. For given time
                points between simulation time steps, the resulting
                capacities are linearly interpolated.
                If _no_ times are given, the solver times are used.
        Returns:
            Dataframe with times and capacities
        """
        return _create_data_frame(
            self.capacity, time, None, 'Capacity', self.elem_name, self.data
        )

    def heat_source(self, time: ndarray | list[float] = None) -> ndarray:
        """Returns the heat flow from heat sources into the element

        Args:
            time: Time values for which the heat flow values are
                returned. The values need ascending order. For given
                time points between simulation time steps, the
                heat flow values are linearly interpolated.
                If _no_ times are given, the solver times are used.
        """
        if time is not None:
            time = asarray(time)

        elem = self.elem
        net = self.data.network

        if not isinstance(elem, NetElement):
            raise TypeError("Heat can only be fed into point nodes and surfaces!")

        heat_flow = self.data.net_heat_srcs[:, net.elem_idx[elem]].ravel()
        if time is None:
            result = heat_flow
        else:
            result = interp1d_time(self.data.times, time, heat_flow)
        return result

    def heat_source_frame(self, time: ndarray | list[float] = None) -> DataFrame:
        """Returns a data frame of heat flow from heat sources into the
        element

        Args:
            time: Time values for which the heat flow values are
                returned. The values need ascending order. For given
                time points between simulation time steps, the
                resulting heat flow values are linearly interpolated.
                If _no_ times are given, the solver times are used.
        Returns:
            Dataframe with times and heat flow from heat sources
        """
        return _create_data_frame(
            self.heat_source, time, None, 'Heat from source', self.elem_name, self.data
        )


class LinkProcessing:
    def __init__(self, result_data, link):
        self.data = result_data
        self.link = link
        self.idxs0, self.idxs1 = self._get_node_link_idxs(link.element0, link.element1)
        self.link_name = link.path

    def conductance(self, time: ndarray | list[float] = None) -> ndarray:
        """Returns the simulation conductance values of the link

        Args:
            time: Time values for which the conductances are
                returned. The values need ascending order. For given
                time points between simulation time steps, the
                resulting conductance values are linearly interpolated.
                If _no_ times are given, the solver times are used.

        Returns:
            Conductances on given times
        """

        if isinstance(self.link.element0, LPPartSurf) or isinstance(
            self.link.element1, LPPartSurf
        ):
            cond = self.data.net_clean_conds.gather(self.idxs1, self.idxs0).sum(axis=1)
        elif isinstance(self.link, FlowLink):
            cond = self.data.net_conds.gather(self.idxs0, self.idxs1).sum(axis=1)
        else:
            cond = self.data.net_conds.gather(self.idxs1, self.idxs0).sum(axis=1)
        if time is None:
            result = cond
        else:
            result = interp1d_time(self.data.times, time, cond)
        return result

    def conductance_frame(self, time: ndarray | list[float] = None) -> DataFrame:
        """Returns a data frame of the conductance values of the links

        Args:
            time: Time values for which the conductances are
                returned. The values need ascending order. For given
                time points between simulation time steps, the
                resulting conductance values are linearly interpolated.
                If _no_ times are given, the solver times are used.

        Returns:
            Data frame of times and conductances
        """
        return _create_data_frame(
            self.conductance, time, None, 'Conductance', self.link_name, self.data
        )

    def film(self, time: ndarray | list[float] = None) -> ndarray:
        """Returns the simulation film coefficient values of the link

        Note:
            If unequal surfaces are connected, the film coefficients
            refer to the mean area.

        Args:
            time: Time values for which the film coefficients are
                returned. The values need ascending order. For given
                time points between simulation time steps, the
                resulting film coefficient values are linearly
                interpolated.
                If _no_ times are given, the solver times are used.

        Returns:
            Film coefficients on given times
        """
        area = self.data.network.link_areas(self.link)
        return self.conductance(time) / area

    def film_frame(self, time: ndarray | list[float] = None) -> DataFrame:
        """Returns a data frame of the film coefficient values of the
        links

        Note:
            If unequal surfaces are connected, the film coefficients
            refer to the mean area.

        Args:
            time: Time values for which the film coefficients are
                returned. The values need ascending order. For given
                time points between simulation time steps, the
                resulting film coefficient values are linearly
                interpolated.
                If _no_ times are given, the solver times are used.

        Returns:
            Data frame of times and film coefficients
        """
        return _create_data_frame(
            self.film, time, None, 'Film coefficient', self.link_name, self.data
        )

    def heat(self, time: ndarray | list[float] = None) -> ndarray:
        """Returns the simulation heat flow values across the
        link

        Args:
            time: Time values for which the heat flow values are
                returned. The values need ascending order. For given
                time points between simulation time steps, the
                resulting heat flow values are linearly interpolated.
                If _no_ times are given, the solver times are used.

        Returns:
            Heat flow on given times
        """
        heat = self.data.net_heats.gather(self.idxs0, self.idxs1).sum(axis=1)
        if time is None:
            result = heat
        else:
            result = interp1d_time(self.data.times, time, heat)
        return result

    def energy(self):
        """Integrate heat() in joules, preserving its sign at each saved time."""
        from thermca.energy import integrate
        tracker = self.data.tracker
        if tracker is not None:
            return tracker.samples[:, tracker.columns[id(self.link)]]
        return integrate(self.data.times, self.heat())

    def heat_frame(self, time: ndarray | list[float] = None) -> DataFrame:
        """Returns a data frame of the heat flow values across the
        links

        Args:
            time: Time values for which the heat flow values are
                returned. The values need ascending order. For given
                time points between simulation time steps, the
                resulting heat flow values are linearly interpolated.
                If _no_ times are given, the solver times are used.

        Returns:
            Data frame of times and heat flow values
        """
        return _create_data_frame(
            self.heat, time, None, 'Heat flow', self.link_name, self.data
        )

    def flux(self, time: ndarray | list[float] = None) -> ndarray:
        """Returns the simulation heat flux densities on the part surface

        Note:
            If unequal surfaces are connected, the heat flux
            densities refer to the mean area.

        Args:
            time: Time values for which the heat flux densities are
                returned. The values need ascending order. For given
                time points between simulation time steps, the
                resulting heat flux densities are linearly
                interpolated.
                If _no_ times are given, the solver times are used.

        Returns:
            Heat flux densities on given times
        """
        area = self.data.network.link_areas(self.link)
        return self.heat(time) / area

    def flux_frame(self, time: ndarray | list[float] = None) -> DataFrame:
        """Returns a data frame of the heat flux densities on the part
        surface

        Note:
            If unequal surfaces are connected, the heat flux
            densities refer to the mean area.

        Args:
            time: Time values for which the heat flux densities are
                returned. The values need ascending order. For given
                time points between simulation time steps, the
                resulting heat flux densities are linearly
                interpolated.
                If _no_ times are given, the solver times are used.

        Returns:
            Data frame of times and heat flux densities
        """
        return _create_data_frame(
            self.flux, time, None, 'Heat flux density', self.link_name, self.data
        )

    def _get_node_link_idxs(self, elem0, elem1):
        return (
            self.data.network.elem_idx[elem0],
            self.data.network.elem_idx[elem1],
        )


def interp1d_time(grid_time, time, grid_values):
    interp_func = interp1d(grid_time, grid_values, axis=0, bounds_error=True)
    try:
        result = interp_func(time)
    except ValueError:
        interp_func = interp1d(
            grid_time,
            grid_values,
            axis=0,
            bounds_error=False,
            fill_value='extrapolate',
        )
        result = interp_func(time)
        warnings.warn(
            "Some temperatures are extrapolated because the given time is outside"
            " the simulation time span! Because of finite float precision, this "
            "may occur during interpolation at the bounds of the time span."
        )
    return result


def _create_data_frame(res_func, time, lctn, phys_quantity_str, name, data):
    if not pandas_installed:
        raise Exception('Install pandas to get data frames!')

    if time is None:
        time = data.times
    series = []
    if lctn is not None:  # temp is 2d array shape(time, lctn)
        res = res_func(time, lctn)
        for temp, lctn in zip(res.T, atleast_2d(lctn)):
            s = pd.Series(temp, index=time)
            s.index.name = 'Time'
            col_name_lctn = name
            col_name_lctn += ' lctn=(' + float_to_compact_str(lctn[0])
            col_name_lctn += ', ' + float_to_compact_str(lctn[1])
            col_name_lctn += ', ' + float_to_compact_str(lctn[2]) + ')'
            s = s.rename(col_name_lctn)
            series.append(s)
        frame = pd.concat(series, axis=1)
    else:  # temp is 1d array
        res = res_func(time)
        s = pd.Series(res, index=time)
        s.index.name = 'Time'
        s = s.rename(name)
        frame = s.to_frame()
    frame.columns.name = phys_quantity_str
    return frame


class ResultData:
    """Data container for the results of a simulation run

    The purpose of the container is internal data storage.
    Prepared for access across result time steps.
    Convenient access to result data is given by the :class:`Result`
    class.

    Args:
        network: The network the results belong to
        times: Time stamps for each result time step
        net_temps: Network node temperatures
        net_capys: Network capacities
        net_heat_srcs: Network heat sources
        net_posns: Network node positions
        net_time_consts: Capacity divided by the row sum of effective conductances.
            With zero row conductance, a positive capacity gives an infinite
            time constant and a zero capacity gives zero.
        net_conds: Network conductance matrices
        net_clean_conds: Network conductances before including LP margin conductances
        net_heats: Network heat flows
        io_temps: Part temperatures
        io_temp_dt: Recarray datatype for 'io_temps' access
        fe_capacities: Total capacities in network FE part order
        lp_M_diagss: LPPart capacities
        lp_Lss: LPPart conductance matrices
        lp_link_temps: Accepted input temperatures for LP links at each saved time
    """

    def __init__(
        self,
        network: Network,
        times: ndarray,
        net_temps: ndarray,
        net_capys: ndarray,
        net_heat_srcs: ndarray,
        net_posns: ndarray,
        net_time_consts: ndarray,
        net_conds: _CSRHistory,
        net_clean_conds: _CSRHistory,
        net_heats: _CSRHistory,
        io_temps: ndarray,
        io_temp_dt,
        fe_capacities: ndarray,
        lp_M_diagss: list,
        lp_Lss: list[csr_matrix],
        lp_link_temps: list[list[ndarray]],
    ):
        self.network = network
        self.net_posns = asarray(net_posns)  # shape=(time_slot_count, node_count, 3)
        self.times = asarray(times)  # shape=(time_slot_count,)
        self.net_temps = asarray(net_temps)  # shape=(time_slot_count, node_count)
        self.io_temps = asarray(io_temps)
        self.net_capys = asarray(net_capys)  # shape=(time_slot_count, node_count)
        self.net_heat_srcs = asarray(
            net_heat_srcs
        )  # shape=(time_slot_count, node_count))
        self.net_time_consts = asarray(net_time_consts)
        self.net_conds = net_conds
        self.net_clean_conds = net_clean_conds
        self.net_heats = net_heats
        self.time_slot_count = len(times)
        self.num_net_nodes = len(net_temps[0])
        self.io_temp_dt = io_temp_dt
        self.fe_capacities = fe_capacities
        self.lp_M_diagss = lp_M_diagss
        self.lp_Lss = lp_Lss
        self.lp_link_temps = lp_link_temps

    @classmethod
    def from_collector(cls, network, collector):
        # TODO: think about to evaluate heats (and time_consts) lazy because of memory usage
        temps = array(collector.net_temps)
        capys = array(collector.net_capys)
        topology = _CSRTopology(network.run_cond)
        conds = _CSRHistory(topology, array(collector.net_cond_values))
        heat_values, time_consts = cls._calc_heat_and_time_const(conds, temps, capys)
        # LP powers use the distributed wall temperatures and the accepted
        # film-margin conductances. Reuse the same offsets for every saved state.
        lp_pairs = tuple(collector.lp_link_heats[0])
        if lp_pairs:
            src, dst = zip(*lp_pairs)
            forward = topology.offsets(src, dst) - 1
            reverse = topology.offsets(dst, src) - 1
            if (forward < 0).any() or (reverse < 0).any():
                raise ValueError('An LP interface is missing from the result topology.')
            for heat, lp_heats in zip(heat_values, collector.lp_link_heats):
                powers = array([lp_heats[pair] for pair in lp_pairs])
                heat[forward] = powers
                heat[reverse] = -powers
        result_data = ResultData(
            network=network,
            times=array(collector.times),  # shape=(time_slot_count,)
            net_temps=temps,  # shape=(time_slot_count, node_count),
            net_capys=capys,  # shape=(time_slot_count, node_count),
            net_heat_srcs=array(
                collector.net_heat_srcs
            ),  # shape=(time_slot_count, node_count)),
            net_posns=array(
                collector.net_posns
            ),  # shape=(time_slot_count, node_count, 3),
            net_time_consts=time_consts,
            net_conds=conds,
            net_clean_conds=_CSRHistory(
                topology, array(collector.net_clean_cond_values)
            ),
            net_heats=_CSRHistory(topology, heat_values),
            io_temps=array(collector.io_temps),
            io_temp_dt=collector.io_temp_dt,
            fe_capacities=array(collector.fe_capacities),
            lp_M_diagss=collector.lp_M_diagss,
            lp_Lss=collector.lp_Lss,
            lp_link_temps=collector.lp_link_temps,
        )
        result_data.tracker = collector.tracker
        if collector.tracker is not None:
            collector.tracker.samples = array(collector.tracker.samples)
        return result_data

    @staticmethod
    def _calc_heat_and_time_const(conds, temps, capys):
        """Calculate link powers and node time constants from saved conductances."""
        topology = conds.topology
        rows, cols = topology.rows, topology.cols
        time_consts = zeros(temps.shape)
        time_consts[capys > 0.] = inf
        heats = zeros_like(conds.values)
        for temp, capy, values, heat, time_const in zip(
            temps, capys, conds.values, heats, time_consts
        ):
            active = (values != 0.) & (values != inf)
            src, dst = rows[active], cols[active]
            heat[active] = values[active] * (temp[src] - temp[dst])
            csum = bincount(rows, weights=values, minlength=topology.shape[0])
            divide(capy, csum, out=time_const, where=csum != 0)
        return heats, time_consts

    def __len__(self):
        return self.time_slot_count


def float_to_compact_str(number):
    """Float to compact string without leading and trailing zeros"""
    str = ('%f' % number).rstrip('0')
    if number != 0:
        str.lstrip('0')
    return str
