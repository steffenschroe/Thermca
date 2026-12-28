"""Shared scalar result selectors for tabular evaluation."""

import numpy as np

from thermca._pointnodes import Node, MaterialNode, StationaryNode, BoundaryNode
from thermca._links import ConductanceLink, FilmLink, FlowLink
from thermca._fem._fe_part import FEPart, FEPartSurf
from thermca._lpm._lp_part import LPPart, LPPartSurf

_DYNAMIC = (Node, MaterialNode, LPPart, FEPart)
_PORTS = (Node, MaterialNode, StationaryNode, BoundaryNode, LPPartSurf, FEPartSurf)
_LINKS = (ConductanceLink, FilmLink, FlowLink)
QUANTITIES = {
    'temperature': ('temperature', 'degC', _PORTS + (LPPart, FEPart)),
    'capacity': ('capacity', 'J/K', _DYNAMIC),
    'heat_source': ('heat_source', 'W', _PORTS),
    'heat_flow': ('heat', 'W', _LINKS),
    'conductance': ('conductance', 'W/K', _LINKS),
    'film_coefficient': ('film', 'W/(m^2 K)', (FilmLink,)),
    'heat_flux': ('flux', 'W/m^2', (FilmLink,)),
}


def selections(model, quantities, resolve):
    for quantity, selection in quantities.items():
        if quantity not in QUANTITIES:
            raise ValueError(f"Unknown result quantity {quantity!r}.")
        method, unit, types = QUANTITIES[quantity]
        pool = model._get_all_elems_of_types(types)
        if isinstance(selection, str) and selection == 'all':
            selection = pool
        elif isinstance(selection, str):
            selection = [model[selection]]
        elif isinstance(selection, types):
            selection = [selection]
        indices = {id(element): i for i, element in enumerate(pool)}
        for element in selection:
            element = resolve(element)
            if isinstance(element, str):
                element = model[element]
            if id(element) not in indices:
                raise ValueError(f"Invalid element for {quantity} in this model.")
            name = element.path
            yield f'{name}.{quantity}', element, method, unit


def collect(result, component, time, quantities):
    import pandas as pd

    root = result._data.network.model
    model = root if component is None else result._resolve(component)
    if not root._includes_model(model):
        raise ValueError("Select the simulated model or a descendant.")
    times = result.time() if time is None else np.atleast_1d(np.asarray(time, dtype=float))
    if (times.ndim != 1 or not times.size or not np.isfinite(times).all()
            or np.any(np.diff(times) < 0) or times[0] < result.time()[0]
            or times[-1] > result.time()[-1]):
        raise ValueError("Use ascending times within the saved interval.")
    if not quantities:
        quantities = dict(temperature='all', heat_source='all', heat_flow='all')
    values, units = {}, {}
    for key, element, method, unit in selections(model, quantities, result._resolve):
        if key in values:
            raise ValueError(f"Duplicate result column {key!r}.")
        series = getattr(result[element], method)()
        values[key] = series if time is None else np.interp(times, result.time(), series)
        units[key] = unit
    frame = pd.DataFrame(values, index=pd.Index(times, name='time'))
    frame.attrs.update(units=units, time_unit='s')
    return frame
