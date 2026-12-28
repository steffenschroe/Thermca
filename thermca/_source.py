"""Heat and flux sources"""

from __future__ import annotations

from typing import Sequence, Union, Callable, Tuple

from numpy import ndarray

from thermca._baseelements import ModelElement, batch_values

from thermca._pointnodes import StationaryNode, MaterialNode, BoundaryNode, Node
from thermca._fem._fe_part import FEPartSurf
from thermca._lpm._lp_part import LPPartSurf

PointNode = Node | MaterialNode | StationaryNode | BoundaryNode
PartSurf = FEPartSurf | LPPartSurf
NetElement = PointNode | PartSurf  # Linkable network nodes


HeatFunc = Callable[[float], float]


def sum_heat(heat_func, heat):
    """Sums heat of function and a scalar or of two heat functions"""

    def heat_sum_func_func(temp):
        return heat_func(temp) + heat(temp)

    def heat_sum_func_scalar(temp):
        return heat_func(temp) + heat

    if callable(heat):
        return heat_sum_func_func
    else:
        return heat_sum_func_scalar


class HeatSource(ModelElement):
    """Supply power to a point node or part surface.

    A target accepts one source in total. Combine contributions into a
    single power value or function before building the network.

    Args:
        network_element: Point node or part surface
        heat: Heat (power) that will be fed in to the element. If given
            as a function, it receives the mean element temperature as
            a scalar and returns total power in watts.
        name: Label

    The signature of the heat source function::

        HeatFunc = Callable[[
                float  #  Mean nodes temperature
            ],
            float  # Heat fed into the element
        ]
    """

    def __init__(
        self, network_element: NetElement, heat: Union[float, HeatFunc], name: str = None
    ):
        if not isinstance(network_element, NetElement):
            raise TypeError("Heat can only be fed into point nodes and surfaces!")
        self.network_element = network_element
        self.heat = heat
        self.name = name
        self._register()

    @classmethod
    def multiple(
        cls,
        net_elems: Sequence[NetElement],
        heats: Union[float, HeatFunc, Sequence[float]],
        labels: Union[str, Sequence[str]] = None,
    ) -> Tuple['HeatSource', ...]:
        """Factory that creates multiple heat sources at once.

        Args:
            net_elems: Node elements
            heats: Heat (power) that will be fed in to the elements.
                See ``HeatSource`` argument
            labels: Labels

        Returns:
            Heat sources
        """
        heats = batch_values(heats, len(net_elems), 'heats')
        labels = batch_values(labels, len(net_elems), 'labels')
        return tuple(
            HeatSource(elem, heat, name=label)
            for (elem, heat, label) in zip(net_elems, heats, labels)
        )


FluxFunc = Callable[[ndarray], ndarray]


class FluxSource(ModelElement):
    """Supply heat flux to a part surface.

    The surface cannot also have another FluxSource or a HeatSource.

    Args:
        surface: Body surface
        flux: Heat flux density on the surface. It is a heat rate
            (power) per unit area. It can be given as a function that
            calculates the heat flux density dependent on the function
            argument containing the surface node temperatures.
        name: Name

    The signature of the heat source function::

        FluxFunc = Callable[[
                ndarray  #  Surface nodes temperatures
            ],
            ndarray  # Heat flux density in W/m^2 at the surface nodes
        ]
    """

    def __init__(
        self, surface: LPPartSurf | FEPartSurf, flux: float | FluxFunc, name: str = None
    ):
        if not isinstance(surface, (LPPartSurf, FEPartSurf)):
            raise TypeError("Heat flux can only be fed into surfaces of parts!")
        self.surface = surface
        self.flux = flux
        self.name = name
        self._register()
