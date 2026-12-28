"""Assembly of block and cylinder geometry elements"""

from __future__ import annotations
from dataclasses import dataclass
from collections import deque
from typing import Union, TYPE_CHECKING
from functools import wraps

if TYPE_CHECKING:
    from thermca.lpm.cube import Cube
    from thermca.lpm.cyl import Cylinder

from thermca.baseelements import check_name
from thermca.plot.asm import asm_elem as plot_asm


class AssemblyElement:
    """Base for body geometry elements."""

    def __init__(self):
        Assembly._append(self)


@dataclass
class BodyFace:
    name: str
    body: Union[Cube, Cylinder]


@dataclass
class Body(AssemblyElement):
    """Named volume of a collection of cubes and cylinders

    A volume shares a material within an LPPart.

    Args:
        name: Name used to assign the material in LPPart.
        elements: Cube and Cylinder elements in the assembly.
    """

    name: str
    elements: tuple[Cube | Cylinder, ...] | list[Cube | Cylinder]

    def __post_init__(self):
        from thermca.lpm.cube import Cube
        from thermca.lpm.cyl import Cylinder

        check_name(self.name)
        if not self.name:
            raise ValueError("A Body must have a name.")
        self.elements = tuple(self.elements)
        if not self.elements or not all(
            isinstance(elem, (Cube, Cylinder)) for elem in self.elements
        ):
            raise ValueError("A Body must contain one or more Cube or Cylinder elements.")
        super().__init__()


@dataclass
class Surface(AssemblyElement):
    """Coupling surface

    Group of body surfaces used as a coupling interface for body
    assemblies in the thermal model.

    Args:
        faces: Body surfaces
        name: Name of the coupling surface.
    """

    name: str
    faces: list | tuple

    def __post_init__(self):
        AssemblyElement.__init__(self)
        check_name(self.name)

    def area(self):
        return sum(face.area() for face in self.faces)


@dataclass
class ForcedContacts(AssemblyElement):
    """Collection of enforced body face contacts

    Allows the fusion of bodies whose surfaces are not in contact.

    Args:
        face_pairs: Pairs of body faces to be merged.
        name: Name of contact collection
    """

    face_pairs: list[tuple[BodyFace, BodyFace]]
    name: str = ''

    def __post_init__(self):
        AssemblyElement.__init__(self)


class Assembly:
    """Assembly of cuboid and cylinder elements

    The 'Assembly' is used to build part geometries by adding and
    parameterizing elements. Available elements are:

    +---------------------+------------------+
    | Bodies for basic    | 'Cube' and 'Cylinder' |
    | solid geometries    |                  |
    |                     |                  |
    | Body Groups for     | 'Body'           |
    | material assignment |                  |
    |                     |                  |
    | Surfaces to define  | 'Surface'           |
    | coupling interfaces |                  |
    |                     |                  |
    | Glue for bodies not | 'ForcedContacts'     |
    | in contact          |                  |
    +---------------------+------------------+

    The body assembly is implemented as a context manager. Add body
    assembly elements by creating them inside a with block. Only one
    assembly context can be active at a time.

    Once two faces are in contact, their sub-face counts determine the
    coupling. Two undivided faces form one pair. An undivided face pairs
    with every sub-face on the other side. Two subdivided faces pair in
    index order when their counts match. Unequal counts greater than one
    produce no coupling.

    Each pair combines its two margin conductances in series. In a
    one-to-many contact, every pair uses the full margin conductance of
    the undivided face. Pairing does not weight or distribute that
    conductance according to geometric overlap between sub-faces.

    If two bodies are supposed to be thermally coupled,
    but not touching each other: merge them with 'ForcedContacts'.


    Example:
        >>> from thermca import *
        >>> with Assembly() as hammer:
        ...     handle = Cylinder(
        ...         length=.3,
        ...         length_divisions=4,
        ...         outer_radius=.01,
        ...     )
        ...     head = Cube(
        ...         position=(.3, -.03, -.0125),
        ...         width=.025,
        ...         height=.06,
        ...         depth=.025,
        ...     )
        ...     Body('handle', [handle])
        ...     Body('head', [head])
        ...     Surface('handle', [handle.face.base, handle.face.outer])
        ...     Surface('head', head.face)  # All cube faces
    """

    reference_stack = deque()  # Body assemblies instances during model creation

    def __init__(self, name: str = None):
        from thermca.lpm.cube import Cube
        from thermca.lpm.cyl import Cylinder

        self.name = name
        self._elems = {
            Cube: [],
            Cylinder: [],
            Body: [],
            Surface: [],
            ForcedContacts: [],
        }

    @staticmethod
    def _append(elem):
        """Adds an element to the body assembly"""
        if not Assembly.reference_stack:
            raise RuntimeError(
                f"{type(elem)} '{elem.name}' should be used in a 'with' "
                f"code block using a 'BodyASM' instance as the context."
            )
        current_asm = Assembly.reference_stack[-1]
        for cls in elem.__class__.__mro__:
            if cls in current_asm._elems:
                current_asm._elems[cls].append(elem)
                break
        else:
            raise RuntimeError(
                f"{type(elem)} '{elem.name}' could not be added to the assembly."
            )

    def __enter__(self):
        if Assembly.reference_stack:
            raise RuntimeError("Nested assembly contexts are not supported.")
        self._elems.setdefault(Body, [])
        Assembly.reference_stack.append(self)
        return self

    def __exit__(self, _0, _1, _2):
        if Assembly.reference_stack.pop() is not self:
            raise RuntimeError(
                "Got the wrong model context during exit of the " "with code block."
            )

    def __contains__(self, elem):
        """Returns true, if an element is inside the assembly"""
        return type(elem) in self._elems and (elem in self._elems[type(elem)])

    def _get_all_elems_of_type(self, elem_type):
        """Return the elements of the specified type in this assembly."""
        return list(self._elems.get(elem_type, ()))

    @wraps(plot_asm)
    def plot(self, *args, **kwargs):
        return plot_asm(self, *args, **kwargs)
