"""Sequential Cartesian parameter studies with labelled results."""

from dataclasses import dataclass
from itertools import product

import numpy as np


class ParameterStudy:
    """Run a model on every combination of specified parameter values."""

    def __init__(self, model, time_span, **options):
        self.model = model
        self.time_span = time_span
        self.options = {'progress_bar': False, **options}

    def run(self, parameters):
        """Validate all axes before starting any simulation."""
        available = self.model.parameters
        grid = {}
        for key, values in parameters.items():
            parameter = available.resolve(key)
            axis = tuple(parameter.checked(v) for v in values)
            if (parameter.name in grid or not axis or len(set(axis)) != len(axis)):
                raise ValueError(f"Use one nonempty axis of unique values for {parameter.name}.")
            grid[parameter.name] = axis
        if not grid:
            raise ValueError("Provide at least one parameter axis.")
        network = self.model.validate()
        runs = []
        for point in product(*grid.values()):
            overrides = dict(zip(grid, point))
            result = network.simulate(self.time_span, parameters=overrides, **self.options)
            runs.append((overrides, result))
        return StudyResult(runs)


class StudyResult:
    """Run histories and reductions in Cartesian product order."""

    def __init__(self, runs):
        self.runs = runs

    def to_frame(self, **selectors):
        """Index all histories by parameter values and time in seconds."""
        import pandas as pd
        frames = [result.to_frame(**selectors) for _, result in self.runs]
        keys = [tuple(point.values()) for point, _ in self.runs]
        return pd.concat(frames, keys=keys, names=list(self.runs[0][0]))

    def _reduce(self, operation, selectors):
        import pandas as pd
        rows = []
        for point, result in self.runs:
            frame = result.to_frame(**selectors)
            if set(point).intersection(frame.columns):
                raise ValueError("A parameter name conflicts with a result column.")
            rows.append({**point, **getattr(frame, operation)().to_dict()})
        return pd.DataFrame(rows)

    def maximum(self, **selectors):
        """Maximum at saved samples for each run and quantity."""
        return self._reduce('max', selectors)

    def minimum(self, **selectors):
        return self._reduce('min', selectors)

    def plot(self, **selectors):
        """Overlay run histories, using a separate axis for each quantity column."""
        import matplotlib.pyplot as plt
        axes = None
        for point, result in self.runs:
            frame = result.to_frame(**selectors)
            if axes is None:
                _, grid = plt.subplots(len(frame.columns), 1, squeeze=False, sharex=True)
                axes = grid[:, 0]
            label = ', '.join(f'{name}={value:g}' for name, value in point.items())
            for axis, column in zip(axes, frame):
                axis.plot(frame.index, frame[column], label=label)
                axis.set_ylabel(f"{column} [{frame.attrs['units'][column]}]")
        axes[0].legend()
        axes[-1].set_xlabel('Time [s]')
        return axes

    def compare(self, measurements, **quantities):
        """Apply one measurement mapping to every run."""
        return StudyComparison([
            StudyMatch(point, result, result.compare(measurements, **quantities))
            for point, result in self.runs
        ])


@dataclass
class StudyMatch:
    """A candidate run with its parameter values and sensor comparison."""

    parameters: dict
    result: object
    comparison: object

    def plot(self):
        return self.comparison.plot()


class StudyComparison:
    """Rank runs using equal sensor weights within one physical unit."""

    def __init__(self, matches):
        self.matches = matches

    def metrics(self, sensor=None):
        """Return aggregate errors or errors for a specific sensor."""
        import pandas as pd
        rows = []
        for match in self.matches:
            metrics = match.comparison.metrics()
            if sensor is not None:
                metrics = metrics.loc[[sensor]]
            if metrics.unit.nunique() != 1:
                raise ValueError("Select one sensor when comparing different units.")
            # Give sensors equal weight even when some have missing samples.
            errors = dict(rmse=np.sqrt(metrics.rmse.pow(2).mean()),
                          mae=metrics.mae.mean(), max_abs=metrics.max_abs.max())
            if set(errors).intersection(match.parameters):
                raise ValueError("A parameter name conflicts with an error metric.")
            rows.append({**match.parameters, **errors})
        return pd.DataFrame(rows)

    def best(self, metric='rmse', sensor=None):
        """Return the first minimum in grid order."""
        if metric not in ('rmse', 'mae', 'max_abs'):
            raise ValueError("Use rmse, mae or max_abs.")
        return self.matches[self.metrics(sensor)[metric].idxmin()]
