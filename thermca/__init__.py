from thermca.model import Model, Component
from thermca.network import Network
from thermca.parameters import Parameter
from thermca.study import ParameterStudy, StudyResult
from thermca.pointnodes import Node, StationaryNode, MaterialNode, BoundaryNode
from thermca.links import ConductanceLink, FilmLink, sum_films, FlowLink
from thermca.input import Input
from thermca.source import HeatSource, sum_heat, FluxSource
from thermca.resultdata import Result
from thermca.energy import EnergyBalance
from thermca.comparison import MeasurementComparison
from thermca.materials import Solid, Fluid, function_to_table
from thermca.plot.primitives import NAME, AXES, DEFAULT, BRIGHT
from thermca.plot.mesh import BODY_POINT_INDEX, POINT_INDEX
from thermca.plot.result import EDGE
# fmt: off
from thermca.plot.model import (
    LINK, HEAT_SOURCE_ELEMENT, CAPACITY, HEAT, CONDUCTANCE, CONNECTION, TEMPERATURE, LUMPED_NODE_INDEX, COLOR_BAR,
    HEAT_SOURCE, VOLUME, AREA, SIMULATION_SPAN, POINT_IN_TIME)
from thermca.lib import (
    free_convection, forced_convection, radiation, evaporation, combined_film, solids, fluids, bearing,
    contact, ball_screw, lp_parts
)
# fmt: on
from thermca.lib.combined_film import ASSISTING, OPPOSING, TRANSVERSE
from thermca.lib.ball_screw import SINGLE_NUT, DOUBLE_NUT
from thermca._utils.func_tools import curry
from thermca.lpm.cube import Cube
from thermca.lpm.cyl import Cylinder
from thermca.lpm.asm import Assembly, Body, Surface, ForcedContacts
from thermca.lpm.lp_part import LPPart, LPPartBody
from thermca.fem.fe_part import FEPart, FEPartBody
from thermca.mesh import Mesh, TRIANGLE, TETRA
from thermca.solver import RK23, RK45, LSODA


# https://stackoverflow.com/questions/15115514/how-do-i-document-classes-without-the-module-name/31594545#31594545
# fmt: off
__all__ = [
    'Model', 'Parameter', 'ParameterStudy', 'StudyResult', 'Component', 'Network', 'Node', 'StationaryNode', 'MaterialNode', 'ConductanceLink',
    'FilmLink', 'sum_films', 'FlowLink', 'Input', 'BoundaryNode', 'HeatSource', 'sum_heat',
    'FluxSource', 'Result', 'MeasurementComparison', 'EnergyBalance', 'Solid', 'Fluid', 'function_to_table', 'solids',
    'fluids', 'bearing', 'contact', 'free_convection', 'forced_convection', 'radiation',
    'evaporation', 'combined_film', 'curry', 'ball_screw',
    'Cube', 'Cylinder', 'Assembly', 'Body', 'Surface', 'ForcedContacts', 'LPPart', 'LPPartBody',
    'lp_parts', 'FEPart', 'FEPartBody', 'Mesh',
    'CAPACITY', 'HEAT', 'CONDUCTANCE', 'LINK', 'TEMPERATURE',
    'LUMPED_NODE_INDEX', 'POINT_INDEX', 'BODY_POINT_INDEX', 'COLOR_BAR', 'HEAT_SOURCE', 'EDGE',
    'HEAT_SOURCE_ELEMENT', 'NAME', 'AXES', 'CONNECTION', 'VOLUME', 'AREA', 'DEFAULT', 'BRIGHT',
    'SIMULATION_SPAN', 'POINT_IN_TIME', 'ASSISTING', 'OPPOSING', 'TRANSVERSE', 'SINGLE_NUT',
    'DOUBLE_NUT', 'RK23', 'RK45', 'LSODA',
]
# fmt: on
