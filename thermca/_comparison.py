"""Compare measurements with scalar result histories."""

import numpy as np


class MeasurementComparison:
    """Compare simulation and measurement columns indexed by seconds.

    Each keyword maps sensor names to element objects or paths. Missing
    readings are excluded independently per sensor. No extrapolation.
    """

    def __init__(self, result, measurements, **quantities):
        import pandas as pd

        if not isinstance(measurements, pd.DataFrame) or not measurements.columns.is_unique:
            raise ValueError("Provide a DataFrame with unique sensor columns.")
        index = measurements.index
        if not pd.api.types.is_numeric_dtype(index.dtype) or not index.is_unique:
            raise ValueError("Use unique numeric timestamps in seconds.")
        self.result = result
        simulated = {}
        self.units = {}
        for quantity, mapping in quantities.items():
            for sensor, element in mapping.items():
                if sensor in simulated:
                    raise ValueError(f"Repeated sensor {sensor!r}.")
                if sensor not in measurements:
                    raise KeyError(sensor)
                frame = result.to_frame(time=index, **{quantity: [element]})
                simulated[sensor] = frame.iloc[:, 0].to_numpy()
                self.units[sensor] = frame.attrs['units'][frame.columns[0]]
        if not simulated:
            raise ValueError("Map at least one sensor.")
        self.simulated = pd.DataFrame(simulated, index=index)
        self.measured = measurements[list(simulated)].astype(float)
        if np.isinf(self.measured.to_numpy()).any() or self.measured.isna().all().any():
            raise ValueError("Each sensor needs finite readings. Use NaN for missing values.")

    def residuals(self):
        """Simulated minus measured values, preserving missing readings."""
        return self.simulated - self.measured

    def rmse(self):
        return np.sqrt(self.residuals().pow(2).mean())

    def mae(self):
        return self.residuals().abs().mean()

    def bias(self):
        return self.residuals().mean()

    def metrics(self):
        """Return one row per sensor with errors in the quantity's units."""
        import pandas as pd
        return pd.DataFrame(dict(count=self.measured.count(), rmse=self.rmse(),
                                 mae=self.mae(), bias=self.bias(),
                                 max_abs=self.residuals().abs().max(), unit=self.units))

    def to_frame(self):
        """Return columns grouped by sensor and data source."""
        import pandas as pd
        frame = pd.concat(dict(measured=self.measured, simulated=self.simulated,
                               residual=self.residuals()), axis=1)
        return frame.swaplevel(axis=1).reindex(self.measured.columns, axis=1, level=0)

    def plot(self):
        """Plot each sensor on a separate axis with its own unit."""
        import matplotlib.pyplot as plt
        _, axes = plt.subplots(len(self.measured.columns), 1, squeeze=False, sharex=True)
        for ax, sensor in zip(axes[:, 0], self.measured):
            ax.plot(self.simulated.index, self.simulated[sensor], label='Simulated')
            ax.plot(self.measured.index, self.measured[sensor], '.', label='Measured')
            ax.set_ylabel(f'{sensor} [{self.units[sensor]}]')
            ax.legend()
        axes[-1, 0].set_xlabel('Time [s]')
        return axes[:, 0]

    def plot_residuals(self):
        """Plot the signed errors over time."""
        return self.residuals().plot(subplots=True, xlabel='Time [s]')
