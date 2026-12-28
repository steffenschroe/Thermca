"""Explicit scalar parameter expressions evaluated before network assembly."""

from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
import operator


class Expression:
    """Scalar arithmetic retains the operands until network construction."""

    def __init__(self, operation, left, right):
        self.operation, self.left, self.right = operation, left, right

    def evaluate(self, values):
        def resolve(arg):
            return arg.evaluate(values) if isinstance(arg, Expression) else float(arg)
        return self.operation(resolve(self.left), resolve(self.right))

    def dependencies(self):
        for arg in (self.left, self.right):
            if isinstance(arg, Expression):
                yield from arg.dependencies()

    def __float__(self):
        return float(self.evaluate({}))

    def __add__(self, other):
        return Expression(operator.add, self, other)

    __radd__ = __add__

    def __sub__(self, other):
        return Expression(operator.sub, self, other)

    def __rsub__(self, other):
        return Expression(operator.sub, other, self)

    def __neg__(self):
        return self * -1

    def __mul__(self, other):
        return Expression(operator.mul, self, other)

    __rmul__ = __mul__

    def __truediv__(self, other):
        return Expression(operator.truediv, self, other)

    def __rtruediv__(self, other):
        return Expression(operator.truediv, other, self)

    def __pow__(self, other):
        return Expression(operator.pow, self, other)


@dataclass(frozen=True, eq=False)
class Parameter(Expression):
    """Named scalar with optional inclusive bounds and a descriptive unit."""

    name: str
    value: float
    unit: str = ''
    bounds: tuple | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Provide a nonempty parameter name.")
        if self.bounds is not None:
            low, high = map(float, self.bounds)
            if not low <= high:
                raise ValueError("Use ascending bounds.")
            object.__setattr__(self, 'bounds', (low, high))
        object.__setattr__(self, 'value', self.checked(self.value))

    def checked(self, value):
        value = float(value)
        if not isfinite(value) or (self.bounds is not None
                                  and not self.bounds[0] <= value <= self.bounds[1]):
            raise ValueError(f"Invalid value {value} for {self.name!r} with bounds {self.bounds}.")
        return value

    def evaluate(self, values):
        return values.get(self, self.value)

    def dependencies(self):
        yield self


def bind(element):
    # Store a numeric baseline for existing validators and compiled kernels.
    # Retain expressions separately so repeated solves never compound changes.
    for field, value in list(vars(element).items()):
        if isinstance(value, Expression):
            if field not in ('initial_temperature', 'capacity', 'volume', 'temperature', 'heat', 'flux',
                             'conductance', 'film', 'volume_flow', 'reduction_reference_temperature'):
                raise ValueError(f"Unsupported parameter field {field}.")
            element.__dict__.setdefault('_bindings', {})[field] = value
            setattr(element, field, evaluate(value, {}, field))


def evaluate(expression, overrides, field):
    value = float(expression.evaluate(overrides))
    if not isfinite(value) or (field in ('capacity', 'volume', 'volume_flow') and value <= 0):
        raise ValueError(f"Invalid parameter expression for {field}.")
    return value


class Parameters(dict):
    """Parameters referenced by this model and its descendants."""

    def __init__(self, model):
        super().__init__()
        for element in model._get_all_elems_of_types(model._elems):
            for expression in getattr(element, '_bindings', {}).values():
                for param in expression.dependencies():
                    if self.setdefault(param.name, param) is not param:
                        raise ValueError(f"Distinct parameters share name {param.name!r}.")

    def resolve(self, key):
        if isinstance(key, str):
            return self[key]
        if isinstance(key, Parameter) and self.get(key.name) is key:
            return key
        raise KeyError("Unknown model parameter.")

    def to_frame(self):
        import pandas as pd
        rows = [(p.name, p.value, p.unit, *(p.bounds or (None, None))) for p in self.values()]
        return pd.DataFrame(rows, columns=['name', 'value', 'unit', 'minimum', 'maximum']).set_index('name')


def variant(model, parameters):
    from thermca._input import Input
    from thermca._pointnodes import BoundaryNode

    available = model.parameters
    overrides = {}
    for key, value in parameters.items():
        param = available.resolve(key)
        if param in overrides:
            raise ValueError(f"Repeated parameter {param.name!r}.")
        overrides[param] = param.checked(value)

    # Captured input.value arrays must still be updated by the solver even
    # when a callback closes over the original array. Runs are sequential.
    memo = {id(p): p for p in available.values()}
    for signal in model._get_all_elems_of_type(Input):
        memo[id(signal.value)] = signal.value
    copy = deepcopy(model, memo)
    for element in copy._get_all_elems_of_types(copy._elems):
        for field, expression in getattr(element, '_bindings', {}).items():
            value = evaluate(expression, overrides, field)
            setattr(element, field, value)
            if isinstance(element, BoundaryNode) and field == 'temperature':
                element.initial_temperature = value

    # Keep only model and element aliases, never the entire deepcopy memo.
    aliases = {}
    def register(original):
        aliases[id(original)] = memo[id(original)]
        for element in original._get_elems_of_types(original._elems):
            aliases[id(element)] = memo[id(element)]
        for child in original.children:
            register(child)
    register(model)
    return copy, aliases
