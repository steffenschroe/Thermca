"""Base model elements"""

from __future__ import annotations
from collections.abc import Sequence
from dataclasses import dataclass

from numpy import ndarray, isfinite


class ModelElement:
    """Base for all simulation model elements."""

    @property
    def path(self):
        """Qualified name within the enclosing model hierarchy."""
        return self.model._element_path(self)

    def _register(self):
        """Register only after the element has been fully initialized."""
        from thermca._model import Model  # Avoid circular dependency

        from thermca._parameters import bind
        bind(self)
        Model._append(self)
        self.model = Model.reference_stack[-1]


@dataclass
class NetDat:
    """Element network data"""

    posn: ndarray
    dock_lctn: ndarray
    areas: ndarray | None = None


def batch_values(value, count, name):
    """Broadcast scalars and validate sequence lengths before registration."""
    if isinstance(value, str) or not isinstance(value, (Sequence, ndarray)):
        return (value,) * count
    if isinstance(value, ndarray) and value.ndim == 0:
        return (value,) * count
    if len(value) != count:
        raise ValueError(f"{name} must contain {count} entries, got {len(value)}.")
    return value


def check_capacities(values):
    """Only dynamic degrees of freedom have an invertible heat capacity."""
    if not (isfinite(values) & (values > 0.)).all():
        raise ValueError("Dynamic thermal capacities must be finite and greater than zero.")


def check_name(name):
    if name is not None and not name.isidentifier():
        raise Exception(
            "Names must only contain the alphanumeric letters"
            ' "a" to "z", "A" to "Z", "0" to "9" and "_". '
            "The name cannot start with a number."
        )
