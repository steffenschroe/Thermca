"""One node elements with lumped parameters"""

from __future__ import annotations
from typing import TYPE_CHECKING, Callable
from dataclasses import dataclass, field

from numpy import array, isfinite

from thermca._baseelements import ModelElement, NetDat

if TYPE_CHECKING:
    from thermca._materials import Material

BoundTempFunc = Callable[[], float]


@dataclass
class Node(ModelElement):
    """Node element with a spatially concentrated capacity

    Args:
        capacity: The thermal capacity of the node
        position: Origin position with the x, y and z coordinate; The
            x-axis points to the right, the y-axis points up, and the
            z-axis points toward the viewer.
        initial_temperature: Initial temperature of the node
        name: Name of the node
    """

    capacity: float
    initial_temperature: float = 0.0
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    name: str = ''
    _net_dat: NetDat = field(init=False, repr=False)

    def __post_init__(self):
        from thermca._parameters import bind
        bind(self)
        self.initial_temperature = float(self.initial_temperature)
        if not (isfinite(self.capacity) and self.capacity > 0.0):
            raise ValueError("'capacity' must be finite and greater than zero!")
        self._net_dat = NetDat(
            posn=array(self.position),
            dock_lctn=array([0.0, 0.0, 0.0]),
        )
        self._register()

    def __hash__(self):
        return id(self)


@dataclass
class BoundaryNode(ModelElement):
    """Node element with bound temperature.

    Args:
        temperature: A temperature or a zero-argument callback returning the
            current temperature, such as Input.get_value.
        position: Origin position with the x, y and z coordinate; The
            x-axis points to the right, the y-axis points up, and the
            z-axis points toward the viewer.
        name: Name of the node

    Example:
        The prescribed temperature changes after 20 seconds.

        >>> from thermca import *
        >>> with Model() as model:
        ...     point_body = Node(capacity=1.)
        ...     temperature = Input([[0, 1], [20, 25]])
        ...     ambient = BoundaryNode(temperature=temperature.get_value)
        ...     link = ConductanceLink(point_body, ambient, conductance=1.)
    """

    temperature: float | BoundTempFunc
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    name: str = ''
    initial_temperature: float = field(init=False, repr=False)
    capacity: float = field(init=False, repr=False)
    _net_dat: NetDat = field(init=False, repr=False)

    def __post_init__(self):
        if not callable(self.temperature):
            self.initial_temperature = float(self.temperature)
        self.capacity = 0.0
        self._net_dat = NetDat(
            posn=array(self.position),
            dock_lctn=array([0.0, 0.0, 0.0]),
        )
        self._register()

    def __hash__(self):
        return id(self)


@dataclass
class StationaryNode(ModelElement):
    """Stationary node element

    Its time constant is zero, and it stays always in steady state.

    This node can be used, for example, for model parts with very small
    time constants. As normal nodes they could decrease the solver time
    step size and thus increase simulation time.

    Args:
        position: Origin position with the x, y and z coordinate; The
            x-axis points to the right, the y-axis points up, and the
            z-axis points toward the viewer.
        name: Name of the node
    """

    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    name: str = ''
    initial_temperature: float = field(init=False, repr=False)
    capacity: float = field(init=False, repr=False)
    _net_dat: NetDat = field(init=False, repr=False)

    def __post_init__(self):
        self.capacity = 0.0
        self.initial_temperature = 0.0
        self._net_dat = NetDat(
            posn=array(self.position),
            dock_lctn=array([0.0, 0.0, 0.0]),
        )
        self._register()

    def __hash__(self):
        return id(self)


@dataclass
class MaterialNode(ModelElement):
    """Node element with material based capacity

    It can be used to define a thermal capacity with material and
    volume. The temperature dependent thermal capacity of the node
    material is implicit considered if 'is_temp_dependent' is True.
    Alternatively the node can represent a fluid for modeling
    convective heat exchange between solid bodies and fluids. In this
    case the temperature dependent material properties in the
    convection boundary layer ca be calculated in the film
    functions for film coefficients.

    Args:
        volume: Volume of the node
        material: Material of the node
        position: Origin position with the x, y and z coordinate; The
            x-axis points to the right, the y-axis points up, and the
            z-axis points toward the viewer.
        initial_temperature: Initial temperature of the node
        temperature_dependent: Switch for temperature dependent material behavior
        name: Name of the node
    """

    volume: float
    material: Material
    initial_temperature: float = 0.0
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    temperature_dependent: bool = field(default=False, kw_only=True)
    name: str = ''
    _net_dat: NetDat = field(init=False, repr=False)

    def __post_init__(self):
        if not (isfinite(float(self.volume)) and float(self.volume) > 0.0):
            raise ValueError("'volume' must be finite and greater than zero!")
        self._net_dat = NetDat(
            posn=array(self.position),
            dock_lctn=array([0.0, 0.0, 0.0]),
        )
        self._register()

    def __hash__(self):
        return id(self)
