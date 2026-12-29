from bisect import bisect_right
from dataclasses import dataclass, field

from numpy import array, float64, isfinite, nan, ndarray

from thermca._baseelements import ModelElement


@dataclass(eq=False)
class Input(ModelElement):
    """Time changing input variables

    The input variables are boundary conditions for the simulation. They
    can take any course over time. The course is specified by a series
    of timestamps and corresponding values.

    Pass an Input directly to a boundary temperature, source or link.
    The solver updates its value before evaluating callbacks. Library
    functions that capture a mutable scalar can still use input.value.

    Args:
        time_table: The table contains time values in the first column
            and corresponding values of the input variable in the second
            column. Times and values must be finite.
            Timestamps must be strictly increasing.
        name: Display name
        interpolation: 'previous' holds each value until the next timestamp.
            'linear' interpolates between samples. 'nearest' changes at the
            midpoint, with ties going to the later sample. Outside the table,
            the nearest endpoint value is used. Integration restarts at
            value changes so that short pulses cannot be skipped.

    Attributes:
        value: Contains the last measured value for the current
            simulation time.

    Examples:

        Input for boundary temperatures:

        >>> from math import tau
        >>> from thermca import *
        >>> with Model() as model:
        ...     # Table of time steps and corresponding temperatures
        ...     # First column time, second column temperatures
        ...     env_temp = Input(
        ...         [[0, 19],
        ...          [20, 23],
        ...          [40, 27]],
        ...         name='environment temperatures'
        ...     )
        ...     environment = BoundaryNode(
        ...         temperature=env_temp,
        ...         name='environment',
        ...     )

        Input for convection film coefficient on a rotating disc:

        >>> with Assembly() as disc_asm:
        ...     cyl = Cylinder(
        ...         inner_radius=.011,
        ...         outer_radius=.075,
        ...         length=.0015,
        ...         radial_divisions=16,
        ...     )
        ...     _ = Surface(
        ...         name='circ_faces',
        ...         faces=[cyl.face.base, cyl.face.end],
        ...     )
        ...     _ = Surface(
        ...         name='outer',
        ...         faces=[cyl.face.outer],
        ...     )
        >>> with model:
        ...     disc = LPPart(
        ...         assembly=disc_asm,
        ...         material=solids.steel,
        ...         initial_temperature=20.,
        ...         name='disc',
        ...     )
        ...     radians_per_second_per_rpm = tau / 60
        ...     # Table of time steps and corresponding speeds
        ...     rotation_frequency = Input(
        ...         [[0, 6000 * radians_per_second_per_rpm],
        ...          [20, 3000 * radians_per_second_per_rpm]]
        ...     )
        ...     _ = FilmLink(
        ...         disc.surface.circ_faces,
        ...         environment,
        ...         film=forced_convection.rotating_disc_in_air(  # Function from included library
        ...             rotation_frequency=rotation_frequency.value,  # Given as time dependent mutable value
        ...             radius=cyl.outer_radius,
        ...         )
        ...     )

        Input for heat source:

        >>> with model:
        ...     # Table of time steps and corresponding heat
        ...     cutting_heat = Input(
        ...         [[0, 40],
        ...          [20, 80]]
        ...     )
        ...     _ = HeatSource(
        ...         disc.surface.outer,
        ...         heat=cutting_heat,
        ...     )

        Further information in the cutting_disc example
    """

    time_table: ndarray | list
    name: str = ""
    interpolation: str = 'previous'
    _old_time: float = field(repr=False, default=float("-inf"))
    _old_idx: int = field(repr=False, default=0)
    _value: ndarray = field(repr=False, init=False)
    _time_table: ndarray = field(repr=False, init=False)

    def __post_init__(self):
        if self.interpolation not in ('previous', 'linear', 'nearest'):
            raise ValueError("interpolation must be previous, linear or nearest.")
        self._value = array(nan)
        self._time_table = array(self.time_table, dtype=float64)
        table = self._time_table
        if table.ndim != 2 or table.shape[1] != 2 or len(table) == 0:
            raise ValueError(
                "time_table must have at least one row and exactly two columns."
            )
        if not isfinite(table).all():
            raise ValueError("time_table must contain only finite times and values.")
        if (table[1:, 0] <= table[:-1, 0]).any():
            raise ValueError("time_table timestamps must be strictly increasing.")
        self._times = table[:, 0]
        if self.interpolation == 'nearest':
            # Use the same switch times for evaluation and solver restarts.
            self._times = self._times.copy()
            self._times[1:] = table[:-1, 0] / 2 + table[1:, 0] / 2
        self._register()

    def __call__(self, *args):
        """Accept the argument list of any thermal element callback."""
        return self._value.item()

    @property
    def value(self):
        return self._value

    def get_value(self):
        """Method for use with temperature boundary conditions"""
        return self._value

    def _change_times(self):
        """Include linear knots so even a short triangular pulse is resolved."""
        if self.interpolation == 'linear':
            return self._times
        values = self._time_table[:, 1]
        return self._times[1:][values[1:] != values[:-1]]

    def _set_time(self, time):
        """Called by the simulation routine to set the time dependent
        value
        """
        if time > self._old_time:
            # Search rest of array only
            lo = self._old_idx
        else:
            lo = 0
        self._old_time = time
        self._old_idx = max(0, bisect_right(self._times, time, lo=lo) - 1)
        i = self._old_idx
        value = self._time_table[i, 1]
        if (
            self.interpolation == 'linear'
            and i + 1 < len(self._times)
            and time > self._times[i]
        ):
            fraction = (time - self._times[i]) / (self._times[i + 1] - self._times[i])
            value += fraction * (self._time_table[i + 1, 1] - value)
        self.value.real = value
