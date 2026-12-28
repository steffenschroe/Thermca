from thermca._comparison import MeasurementComparison
from thermca._energy import EnergyBalance
from thermca._fem._fe_part import FEPart, FEPartBody
from thermca._input import Input
from thermca._links import ConductanceLink, FilmLink, FlowLink, sum_films
from thermca._lpm._asm import Assembly, Body, ForcedContacts, Surface
from thermca._lpm._cube import Cube
from thermca._lpm._cyl import Cylinder
from thermca._lpm._lp_part import LPPart, LPPartBody
from thermca._materials import Fluid, Solid, function_to_table
from thermca._mesh import Mesh
from thermca._model import Component, Model
from thermca._network import Network
from thermca._parameters import Parameter
from thermca._plot._mesh import BODY_POINT_INDEX, POINT_INDEX

# fmt: off
from thermca._plot._model import (
    AREA,
    CAPACITY,
    COLOR_BAR,
    CONDUCTANCE,
    CONNECTION,
    HEAT,
    HEAT_SOURCE,
    HEAT_SOURCE_ELEMENT,
    LINK,
    LUMPED_NODE_INDEX,
    POINT_IN_TIME,
    SIMULATION_SPAN,
    TEMPERATURE,
    VOLUME,
)
from thermca._plot._primitives import AXES, BRIGHT, DEFAULT, NAME
from thermca._plot._result import EDGE
from thermca._pointnodes import BoundaryNode, MaterialNode, Node, StationaryNode
from thermca._resultdata import Result
from thermca._solver import LSODA, RK23, RK45
from thermca._source import FluxSource, HeatSource, sum_heat
from thermca._study import ParameterStudy, StudyResult
from thermca._utils._func_tools import curry
from thermca.lib import (
    ball_screw,
    bearing,
    combined_film,
    contact,
    evaporation,
    fluids,
    forced_convection,
    free_convection,
    lp_parts,
    radiation,
    solids,
)
from thermca.lib.ball_screw import DOUBLE_NUT, SINGLE_NUT

# fmt: on
from thermca.lib.combined_film import ASSISTING, OPPOSING, TRANSVERSE

# https://stackoverflow.com/questions/15115514/how-do-i-document-classes-without-the-module-name/31594545#31594545
__all__ = [
    'Model',
    'Parameter',
    'ParameterStudy',
    'StudyResult',
    'Component',
    'Network',
    'Node',
    'StationaryNode',
    'MaterialNode',
    'ConductanceLink',
    'FilmLink',
    'sum_films',
    'FlowLink',
    'Input',
    'BoundaryNode',
    'HeatSource',
    'sum_heat',
    'FluxSource',
    'Result',
    'MeasurementComparison',
    'EnergyBalance',
    'Solid',
    'Fluid',
    'function_to_table',
    'solids',
    'fluids',
    'bearing',
    'contact',
    'free_convection',
    'forced_convection',
    'radiation',
    'evaporation',
    'combined_film',
    'curry',
    'ball_screw',
    'Cube',
    'Cylinder',
    'Assembly',
    'Body',
    'Surface',
    'ForcedContacts',
    'LPPart',
    'LPPartBody',
    'lp_parts',
    'FEPart',
    'FEPartBody',
    'Mesh',
    'CAPACITY',
    'HEAT',
    'CONDUCTANCE',
    'LINK',
    'TEMPERATURE',
    'LUMPED_NODE_INDEX',
    'POINT_INDEX',
    'BODY_POINT_INDEX',
    'COLOR_BAR',
    'HEAT_SOURCE',
    'EDGE',
    'HEAT_SOURCE_ELEMENT',
    'NAME',
    'AXES',
    'CONNECTION',
    'VOLUME',
    'AREA',
    'DEFAULT',
    'BRIGHT',
    'SIMULATION_SPAN',
    'POINT_IN_TIME',
    'ASSISTING',
    'OPPOSING',
    'TRANSVERSE',
    'SINGLE_NUT',
    'DOUBLE_NUT',
    'RK23',
    'RK45',
    'LSODA',
]
