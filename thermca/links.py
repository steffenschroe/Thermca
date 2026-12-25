"""Links to connect node elements"""

from __future__ import annotations
from collections.abc import Sequence as CSequence
from collections import namedtuple
from dataclasses import dataclass
from typing import Union, Callable, Sequence, Optional

from numpy import ndarray  # for type hints
from numpy import isfinite

from thermca.materials import Material
from thermca.baseelements import ModelElement, batch_values
from thermca.pointnodes import StatNode, MatlNode, BoundNode, Node
from thermca.fem.fe_part import FEPartSurf
from thermca.lpm.lp_part import LPPartSurf

PointNode = Node | MatlNode | StatNode | BoundNode
PartSurf = FEPartSurf | LPPartSurf
NetElement = PointNode | PartSurf  # Linkable network nodes


class BaseLink(ModelElement):
    """Base class for Links.

    Linkable elements are surfaces of parts or point node elements.

    Args:
        elem0: First linkable element
        elem1: Second linkable element to connect to
    """

    def __init__(self, elem0: NetElement, elem1: NetElement):
        if elem0 is elem1:
            raise ValueError('Self-links are not supported.')
        if (isinstance(elem0, LPPartSurf) and isinstance(elem1, LPPartSurf)
                and elem0.part is elem1.part):
            raise ValueError('Links between two surfaces of the same LP part are not supported.')
        self.elem0 = elem0
        self.elem1 = elem1
        self._register()


LinkFunc = Callable[[ndarray, ndarray, Optional[Material]], Union[float, ndarray]]


@dataclass
class CondLink(BaseLink):
    """Connects two network elements with a thermal conductance

    Thermal conductance is heat flow per temperature difference (W/K).

    Args:
        elem0: Part surface or point node
        elem1: Part surface or point node
        cond: Conductance in W/K or a callback returning a scalar or
            one conductance per link. The solver groups links sharing
            the same callback and material. It passes arrays of endpoint
            temperatures and the material, including when it is None.
        matl: Optional material passed to the callback
        name: Label of the link

    Example:

        >>> from thermca import Model, Node, BoundNode, CondLink, Network
        >>> def cond_func(temp0, temp1, matl):
        ...     return 4. + (temp0 + temp1) / 2. * .001
        >>> with Model() as model:
        ...     link = CondLink(Node(1., init_temp=20.), BoundNode(40.), cond_func)
        >>> result = Network(model).sim((0., 0.))
        >>> float(result[link].cond()[0])
        4.03
    """

    elem0: NetElement
    elem1: NetElement
    cond: float | LinkFunc
    matl: Optional[Material] = None
    name: str = ''

    def __post_init__(self):
        if not (
            isinstance(self.elem0, NetElement) and isinstance(self.elem1, NetElement)
        ):
            raise TypeError("Only part surfaces and point node elements can be linked.")
        if isinstance(self.elem0, StatNode) and isinstance(self.elem1, StatNode):
            raise TypeError("Two 'StatNodes' can't be linked.")
        if not (callable(self.cond) or isfinite(float(self.cond))):
            raise TypeError(
                "The third argument conductance must be a function "
                "or a finite float."
            )
        super().__init__(elem0=self.elem0, elem1=self.elem1)

    @classmethod
    def multi(
        cls,
        elem: NetElement,
        elems: Sequence[NetElement],
        conds: Sequence[float | LinkFunc] | (float | LinkFunc),
        matls: Optional[Material | Sequence[Material]] = None,
        names: Optional[str | Sequence[str]] = '',
    ) -> tuple[CondLink, ...]:
        """Creates multiple 'CondLink' elements at once

        Docks is a sequence to make multiple links at once.

        Args:
            elem: Surface or point node element
            elems: Multiple surface or point node elements
            conds: Conductances that are set between the elements. If
                only a scalar value is given, it is set for each link
                created.
            matls: Material; If only one is given, it is set for each
                link created.
            names: Label or labels for the conductance links

        Returns:
            Created ``CondLinks``
        """
        conds = batch_values(conds, len(elems), 'conds')
        matls = batch_values(matls, len(elems), 'matls')
        names = batch_values(names, len(elems), 'names')
        return tuple(
            CondLink(elem, other_dock, cond, matl, name)
            for other_dock, cond, matl, name in zip(elems, conds, matls, names)
        )


def sum_films(link_func, film):
    """Sums film coefficients together

    The arguments can be either a link function and a scalar
    or two link functions.
    """

    def film_sum_func_func(surf_temp, fluid_temp, matl):
        return link_func(surf_temp, fluid_temp, matl) + film(
            surf_temp, fluid_temp, matl
        )

    def film_sum_func_scalar(surf_temp, fluid_temp, fluid):
        return link_func(surf_temp, fluid_temp, fluid) + film

    if callable(film):
        return film_sum_func_func
    else:
        return film_sum_func_scalar


@dataclass
class FilmLink(BaseLink):
    """Connects a part surface to any network element with a boundary
    film

    The boundary film models the heat transfer through a layer formed
    on top of a solid surface. The layer may consist of a fluid or
    solid. A 'film coefficient' or 'heat' transfer coefficient' is used
    as a simplified model of the heat transfer. The film coefficient is
    measured in heat flow per surface area and temperature unit,
    e.g. W/(m²K).

    For typical heat transfer phenomena like convection and heat
    radiation, the coefficients can be determined with the help of
    tables and functions found in the literature. Thermca provides
    functions in libraries to compute those coefficents.

    If surfaces with different surface areas are connected, the mean
    area is used to calculate the resulting conductance.

    Args:
        surf: Coupling surface of a part
        elem: Network element to connect to
        film: Film coefficient in W/(m^2 K) or a callback receiving
            arrays of surface and surroundings temperatures followed
            by the supplied material. Return a scalar or one coefficient
            per link. For time dependence, read an Input value inside
            the callback.
        matl: Material provided to the link function
        name: Name of the link

    The signature of the film function::

        LinkFunc = Callable[[
                ndarray,  # Temperatures of the surface
                ndarray,  # Temperatures of second surface or point node
                Optional[Material],  # Material or None
            ],
            Union[float, ndarray]  # Resulting film coefficient(s)
        ]

    Example:

        >>> from thermca import Model, BoundNode, FilmLink, lp_parts, solids
        >>> def film_func(solid_temp, fluid_temp, matl):
        ...     return 4. + (solid_temp + fluid_temp) / 2. * .001
        >>> with Model() as model:
        ...     block = lp_parts.block(matl=solids.glass)
        ...     air = BoundNode(temp=20.)
        ...     link = FilmLink(block.surf.right, air, film_func)

    Library functions can also create callbacks with customized parameters.
    Here the surface emission coefficient is set to 0.5.

        >>> from thermca import combd_film
        >>> with model:
        ...     film = combd_film.conv_radn_room(emis_coef=.5)
        ...     other = FilmLink(block.surf.left, air, film)
    """

    surf: PartSurf
    elem: NetElement
    film: float | LinkFunc
    matl: Optional[Material] = None
    name: str = ''

    def __post_init__(self):
        if not isinstance(self.surf, PartSurf):
            raise TypeError("The first argument must be a surface of a part!")
        if not isinstance(self.elem, (PartSurf, PointNode)):
            raise TypeError(
                "The second argument must be a surface or a point node element!"
            )
        if not (callable(self.film) or isfinite(float(self.film))):
            raise TypeError("The 'film' argument must be a function or a finite float!")
        super().__init__(elem0=self.surf, elem1=self.elem)

    @classmethod
    def multi(
        cls,
        surfs: PartSurf | Sequence[PartSurf],
        elems: NetElement | Sequence[NetElement],
        films: Sequence[float | LinkFunc] | (float | LinkFunc),
        matls: Optional[Material | Sequence[Material]] = None,
        tuple_names: Optional[str | Sequence[str]] = None,
        names: Optional[str | Sequence[str]] = '',
    ) -> tuple[FilmLink, ...]:
        """Factory that creates multiple ``FilmLinks`` at once.

        One of the arguments surfs and elems can be a sequence to make
        multiple links at once.

        Args:
            surfs: Surface(s) of a part
            elems: Surface(s) or point node element(s)
            films: Film (heat transfer) coefficients; If only one
                value is given, it is set for each link created.
            matls: Material; If only one is given, it is set for each
                link created.
            tuple_names: Names of the links for access over names of the
                returned namedtuple.
            names: Name or names for the conductance links

        Returns:
            The created 'FilmLink's
        """
        if isinstance(surfs, CSequence) == isinstance(elems, CSequence):
            raise TypeError("Exactly one of surfs and elems must be a sequence.")
        if isinstance(surfs, CSequence):
            pairs = [(surf, elems) for surf in surfs]
        else:
            pairs = [(surfs, elem) for elem in elems]
        return cls._from_pairs(pairs, films, matls, tuple_names, names, 'MultiLinks')

    @classmethod
    def pairs(
        cls,
        elem_pairs: Sequence,
        films: Sequence[float | LinkFunc] | (float | LinkFunc),
        matls: Optional[Material | Sequence[Material]] = None,
        tuple_names: Optional[str | Sequence[str]] = None,
        names: Optional[str | Sequence[str]] = '',
    ) -> tuple[FilmLink, ...]:
        """Creates multiple 'FilmLinks' at once.

        Args:
            elem_pairs: Sequence of element pairs that are to be linked
            films: Film (heat transfer) coefficients; If only one
                value is given, it is set for each link created.
            matls: Material; If only one is given, it is set for each
                link created.
            tuple_names: Names of the links for access over names of the
                returned namedtuple.
            names: Name or names for the conductance links

        Returns:
            Created 'FilmLinks'
        """
        pairs = [(surf, elem) for surf, elem in elem_pairs]
        return cls._from_pairs(pairs, films, matls, tuple_names, names, 'PairLinks')

    @classmethod
    def _from_pairs(cls, pairs, films, matls, tuple_names, names, typename):
        count = len(pairs)
        films = batch_values(films, count, 'films')
        matls = batch_values(matls, count, 'matls')
        names = batch_values(names, count, 'names')
        if tuple_names is None:
            tuple_names = [f'link{i}' for i in range(count)]
        # Validate field names and arity before registering the first link.
        result = namedtuple(typename, tuple_names)
        if len(result._fields) != count:
            raise ValueError(f"tuple_names must contain {count} entries.")
        links = [
            cls(surf, elem, film, matl, name)
            for (surf, elem), film, matl, name in zip(pairs, films, matls, names)
        ]
        return result(*links)


VolFlowFunc = Callable[
    [
        ndarray,
        ndarray,
        Optional[Material],
    ],  # Destination temperatures, source temperatures, link material
    Union[float, ndarray],  # Resulting volume flow(s)
]


@dataclass
class FlowLink(BaseLink):
    """Transport heat from src_node to dest_node.

    Conductance is volume flow times the mean volumetric heat capacity
    of the material nodes. When one endpoint is a BoundNode, the other
    endpoint supplies the full volumetric heat capacity. Each pair of
    nodes accepts at most one FlowLink in each direction.

    Args:
        dest_node: Destination node element
        src_node: Source node element
        vol_flow: Volume flow that is set between the two elements.
            Volume flow = cross-sectional area * flow velocity;
            It can be set as a positive finite float or a function
            returning such a value.
            The callback receives destination and source temperature
            arrays and the supplied material (None by default).
        matl: Material provided to the link function
        name: Name of the link

    The signature of the volume flow function::

        VolFlowFunc = Callable[[
                ndarray,  # Temperatures of the destination nodes
                ndarray,  # Temperatures of the source nodes
                Optional[Material]  # Material passed to the link
            ],
            Union[float, ndarray]  # Resulting volume flow(s)
        ]
    """

    dest_node: MatlNode | BoundNode
    src_node: MatlNode | BoundNode
    vol_flow: float | VolFlowFunc
    matl: Optional[Material] = None
    name: str = ''

    def __post_init__(self):
        if not (
            isinstance(self.dest_node, (MatlNode, BoundNode))
            and isinstance(self.src_node, (MatlNode, BoundNode))
        ):
            raise TypeError("Only 'MatlNodes' and 'BoundNode' can be linked with 'FlowLink'!")

        if not (
            callable(self.vol_flow)
            or (isfinite(float(self.vol_flow)) and float(self.vol_flow) > 0)
        ):
            raise TypeError(
                "The 'vol_flow' argument must be a "
                "positive finite float or a function."
            )
        super().__init__(elem0=self.dest_node, elem1=self.src_node)
