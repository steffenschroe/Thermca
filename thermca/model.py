"""Container for model elements"""

from collections import deque, OrderedDict
from functools import wraps

from thermca.source import HeatSource, FluxSource
from thermca.pointnodes import Node, StationaryNode, MaterialNode, BoundaryNode
from thermca.fem.fe_part import FEPart, FEPartSurf
from thermca.lpm.lp_part import LPPart, LPPartSurf
from thermca.links import ConductanceLink, FilmLink, FlowLink
from thermca.input import Input
import thermca.plot.model as plot

# After having nearly the same idea to use a context manager to define
# the active model for model elements, some implementation ideas were
# borrowed from the nengo project.
# https://github.com/nengo/nengo/blob/master/nengo/network.py (17.08.2015)

# As a roughness guide, a separate element class should be created,
# if a symbol is necessary to express its individual behaviour.


class Model:
    """Assembly of model elements

    The 'Model' is used to build the thermal model by adding and
    parameterizing elements. Available elements are:

    +---------------------------+-------------------------------------+
    | Point nodes for various   | 'Node', 'MaterialNode', 'StationaryNode' and  |
    | purposes                  | 'BoundaryNode'                         |
    |                           |                                     |
    | Parts for describing      | 'LPPart' and 'FEPart'               |
    | solids                    |                                     |
    |                           |                                     |
    | Links to couple point     | 'ConductanceLink', 'FilmLink' and          |
    | nodes and parts           | 'FlowLink'                          |
    |                           |                                     |
    | Sources to feed heat into | 'HeatSource' and 'FluxSource'       |
    | parts and point nodes     |                                     |
    |                           |                                     |
    | Time-varying model inputs | 'Input'                             |
    +---------------------------+-------------------------------------+

    'Model' is implemented as a context manager. Add elements by
    creating them inside a with block. Models constructed inside that
    block become submodels. Their elements are included recursively.

    Args:
        name: Name of the model
    """

    # Rule: expose element lists and use the dict logic only inside Network

    reference_stack = deque()  # model instances during model creation

    def __init__(self, name: str = None):
        self.name = name
        # objects to connect the elements with the model
        self._models = []
        # fmt: off
        self._elems = OrderedDict((
            (Node, []), (MaterialNode, []), (StationaryNode, []), (BoundaryNode, []),
            (LPPart, []), (LPPartSurf, []),
            (FEPart, []), (FEPartSurf, []),
            (ConductanceLink, []), (FilmLink, []), (FlowLink, []),
            (HeatSource, []), (FluxSource, []),
            (Input, []),
        ))
        # fmt: on

        self._parent = Model.reference_stack[-1] if Model.reference_stack else None
        if Model.reference_stack:  # If sub-model
            Model.reference_stack[-1]._models.append(self)

    @staticmethod
    def _append(elem):
        """Adds an element to the model"""
        if not Model.reference_stack:
            raise RuntimeError(
                f"{elem} should be used in a 'with' code block using "
                "a 'Model' instance as the context."
            )
        current_model = Model.reference_stack[-1]
        for cls in elem.__class__.__mro__:
            if cls in current_model._elems:
                current_model._elems[cls].append(elem)
                break
        else:
            raise RuntimeError(f"{elem} could not be added to the model.")

    def __enter__(self):
        Model.reference_stack.append(self)
        return self

    def __exit__(self, _0, _1, _2):
        if Model.reference_stack.pop() is not self:
            raise RuntimeError(
                "Got the wrong model context during exit of the with code block."
            )

    @property
    def children(self):
        """Direct submodels and components in construction order."""
        return tuple(self._models)

    @property
    def path(self):
        """Qualified model name. An anonymous root adds no prefix."""
        if self._parent is None:
            return self.name or ''
        return self._parent._element_path(self)

    def _element_path(self, element):
        if isinstance(element, (FEPartSurf, LPPartSurf)):
            return f'{element.part.path}.{element.name}'
        # Attribute names become available only after construction. Resolve
        # lazily so self.winding = Node(...) needs no duplicate name string.
        attrs = {id(v): k for k, v in vars(self).items() if not k.startswith('_')}
        counts = {}
        for item in [*self.children, *self._get_elems_of_types(self._elems)]:
            if isinstance(item, (FEPartSurf, LPPartSurf)):
                continue
            label = item.name or attrs.get(id(item), type(item).__name__)
            # Escape separators in user labels, reserving brackets for collisions.
            label = str(label).replace('%', '%25').replace('.', '%2E').replace('[', '%5B')
            counts[label] = counts.get(label, 0) + 1
            if item is element:
                if counts[label] > 1:
                    label += f'[{counts[label]}]'
                prefix = self.path
                return f'{prefix}.{label}' if prefix else label
        raise KeyError("Element is outside this model.")

    def __getitem__(self, path):
        """Find a descendant model or element by its full path."""
        for child in self.children:
            if child.path == path:
                return child
            if path.startswith(child.path + '.'):
                return child[path]
        for element in self._get_elems_of_types(self._elems):
            if element.path == path:
                return element
        raise KeyError(path)

    def _includes_model(self, model):
        return self is model or any(child._includes_model(model) for child in self.children)

    def __contains__(self, elem):
        """Returns true, if an element is inside the model"""
        return any(elem is item for items in self._elems.values() for item in items) or any(
            elem in child for child in self._models
        )

    def _get_elems_of_types(self, elem_types):
        """Returns a list of all elements of the specified types from
        this model only
        """
        elems = []
        try:  # Try if iterable of element types
            for elem_type in elem_types:
                elems.extend(self._elems[elem_type])
        except TypeError:  # Assume only one type given
            elems = self._elems[elem_types]
        return elems

    def _get_all_elems_of_type(self, elem_type):
        """Returns a list of all elements of the specified type from
        this model and its sub-models
        """
        elems = list(self._elems[elem_type])
        for submodel in self._models:
            elems.extend(submodel._get_all_elems_of_type(elem_type))
        return elems

    def _get_all_elems_of_types(self, elem_types):
        """Returns a list of all elements of the specified types in this
        model and its sub-models
        """
        elems = []
        try:  # Try if iterable of element types
            for elem_type in elem_types:
                elems.extend(self._get_all_elems_of_type(elem_type))
        except TypeError:  # Assume only one type given
            elems = self._get_all_elems_of_type(elem_types)
        return elems

    def _validate_references(self):
        """Check object identity across this model and all its descendants."""
        elements = self._get_all_elems_of_types(self._elems)
        members = {id(element) for element in elements}
        errors = []
        for element in elements:
            for field in ('element0', 'element1', 'network_element', 'surface', 'temperature', 'heat',
                          'flux', 'conductance', 'film', 'volume_flow'):
                value = getattr(element, field, None)
                if isinstance(value, (Node, MaterialNode, StationaryNode, BoundaryNode,
                                      LPPartSurf, FEPartSurf, Input)) and id(value) not in members:
                    errors.append(
                        f"{type(element).__name__} {element.path!r} field {field} "
                        f"references {type(value).__name__} {value.name!r} outside the model"
                    )
        if errors:
            raise ValueError("Invalid model references\n" + "\n".join(errors))

    @property
    def parameters(self):
        """Scalar parameters used by this model, indexed by unique name."""
        from thermca.parameters import Parameters
        return Parameters(self)

    def validate(self):
        """Check model references and compile the network without integrating.

        Returns the checked Network for reuse. Raises ValueError for foreign
        references and propagates network construction errors. Callback
        behavior and convergence are evaluated only during simulation.
        """
        from thermca.network import Network

        return Network(self)

    def __str__(self):
        return f"{self.__class__.__name__} '{self.name or ''}'"

    def __repr__(self):
        return f"<{self.__class__.__name__} '{self.name or ''}'" f" at 0x{id(self)}>"

    @wraps(plot.elements)
    def plot(self, *args, **kwargs):
        return plot.elements(self, *args, **kwargs)


class Component(Model):
    """Reusable submodel with its own elements and child components.

    Override build and assign connection points or result handles to instance
    attributes. Construction runs build inside this component's model context.
    The optional name labels the instance. Other arguments go to build.
    """

    def __init__(self, *args, name=None, **kwargs):
        parent = Model.reference_stack[-1] if Model.reference_stack else None
        super().__init__(name=name)
        try:
            with self:
                self.build(*args, **kwargs)
        except BaseException:
            # Model registers on construction, before the component is complete.
            if parent is not None:
                parent._models.remove(self)
            raise

    def build(self, *args, **kwargs):
        """Create this instance's elements, connections and nested components."""
        raise NotImplementedError("Implement Component.build in a subclass.")
