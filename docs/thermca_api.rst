***********
Thermca API
***********

Model building
**************

Model
=====
.. autoclass:: thermca.Model
    :members:

Reusable components
===================

.. autoclass:: thermca.Component
    :members:

Each instance builds a fresh set of elements. Expose a node or part surface
as an attribute to connect it in the parent model. Use the same attributes
to retrieve results.

.. code-block:: python

    from thermca import Component, Model, Node, HeatSource, ConductanceLink

    class Heater(Component):
        def build(self, power):
            self.mount = Node(capacity=10.)
            HeatSource(self.mount, heat=power)

    class Pair(Component):
        def build(self):
            self.left = Heater(5.)
            self.right = Heater(10.)
            ConductanceLink(self.left.mount, self.right.mount, conductance=2.)

    with Model() as model:
        pair = Pair(name="pair")
    result = model.validate().simulate((0., 10.))
    temperatures = result[pair.left.mount].temperature()

Energy balance
==============

Use the model above to compare the energy stored in one heater with its
net input. All energy arrays start at zero and give cumulative joules at
each saved time in seconds.

.. code-block:: python

    whole = result.energy_balance()
    left = result.energy_balance(pair.left)
    print(left.sources[-1], left.links[-1], left.stored[-1])
    print(whole.residual[-1])
    stored = result[pair.left.mount].stored_energy()

The left heater supplies 50 J over 10 seconds. Heat from the hotter right
heater adds to its stored energy. For the pair, this internal transfer
cancels and the total stored energy increases by 150 J.

The residual is ``sources + links - stored``. Sources include applied heat
and surface flux. Link energy is positive into the selected model and its
children. Prescribed temperatures act as external reservoirs. A directed
``FlowLink`` contributes only at its destination, even for an internal flow.
For an individual link, ``result[link].energy()`` follows the sign of
``result[link].heat()``.

With ``energy_tracking=True`` the solver integrates source and link powers
alongside temperatures. This is automatic with ``output_times``,
``output_interval`` or a ``result_stride`` greater than 1.
Energy starts at the beginning of the simulation, including
when the first saved sample is later. A 1000 W input from 4.1 to 4.2 s
contributes 100 J even with ``output_times=[10.]`` in a 0 to 10 s run.
Tracking adds a state per source and link. The solver tolerances also
apply to these states in joules and can change the adaptive step sequence.

Runs saving every adaptive step default to ``energy_tracking=False`` to
preserve the original step sequence. In this mode
the energy reference is the first saved sample and the trapezoidal rule
integrates saved powers. Coarse output can miss short pulses.

.. autoclass:: thermca.EnergyBalance

Point nodes
===========
.. autoclass:: thermca.Node
.. autoclass:: thermca.BoundaryNode
.. autoclass:: thermca.MaterialNode
.. autoclass:: thermca.StationaryNode

Lumped parameter parts
======================
.. autoclass:: thermca.LPPart
    :members:
.. autoclass:: thermca.Assembly
    :members:
.. autoclass:: thermca.Body
    :members:
.. autoclass:: thermca.LPPartBody
    :members:
.. autoclass:: thermca.Surface
    :members:
.. autoclass:: thermca.Cube
    :members:
.. autoclass:: thermca.Cylinder
    :members:
.. autoclass:: thermca.ForcedContacts
    :members:


FEM-based parts
===============
.. autoclass:: thermca.FEPart
    :members:
.. autoclass:: thermca.FEPartBody
    :members:
.. autoclass:: thermca.Mesh
    :members:

Heat sources
============
.. autoclass:: thermca.HeatSource
.. autofunction:: thermca.sum_heat
.. autoclass:: thermca.FluxSource

Materials
=========
.. autoclass:: thermca.Solid
.. autoclass:: thermca.Fluid
.. autofunction:: thermca.function_to_table

Input variables
===============
.. autoclass:: thermca.Input
    :members:

Links
=====
.. autoclass:: thermca.ConductanceLink
    :members:
.. autoclass:: thermca.FilmLink
    :members:
.. autofunction:: thermca.sum_films
.. autoclass:: thermca.FlowLink
    :members:
.. autofunction:: thermca.curry

Simulation
**********

Network
=======
.. autoclass:: thermca.Network
    :members:

Result Access
*************
A simulation returns a ``Result`` with methods for accessing saved data.

.. autoclass:: thermca.Result()
    :members:
    :inherited-members:

Pass a model element or link to the result as a key. For example,
``result[node].temperature()`` returns the node's temperature history,
and ``result[link].heat()`` returns the heat flow history across the link.
History methods use the saved times by default. Pass ascending times in
seconds to interpolate between saved samples. Methods ending in
``_frame`` return a pandas DataFrame.

.. _result-element-methods:

Element result methods
======================

Use ``result[node]`` for a point node or substitute a part or surface where
the quantity applies.

.. list-table::
   :header-rows: 1

   * - Methods on ``result[node]``
     - Quantity or action
   * - ``temperature(time=None, location=None)``,
       ``temperature_frame(time=None, location=None)``
     - Temperature. For a part, pass points in local coordinates to sample
       the nearest nodes, or omit ``location`` to get the mean temperature.
   * - ``capacity(time=None)``, ``capacity_frame(time=None)``
     - Thermal capacity.
   * - ``heat_source(time=None)``, ``heat_source_frame(time=None)``
     - Applied heat flow into a point node or coupling surface.
   * - ``stored_energy()``
     - Change in stored energy since integration started, in joules.
   * - ``plot_temperature(...)``
     - Plot temperatures for the selected element. See
       :meth:`thermca.Result.plot_temperature` for plotting options.

.. _result-link-methods:

Link result methods
===================

.. list-table::
   :header-rows: 1

   * - Methods on ``result[link]``
     - Quantity
   * - ``conductance(time=None)``, ``conductance_frame(time=None)``
     - Thermal conductance.
   * - ``film(time=None)``, ``film_frame(time=None)``
     - Film coefficient for a link with a defined surface area.
   * - ``heat(time=None)``, ``heat_frame(time=None)``
     - Signed heat flow across the link.
   * - ``flux(time=None)``, ``flux_frame(time=None)``
     - Heat flow per unit area. For two unequal surfaces, use their mean area.
   * - ``energy()``
     - Cumulative signed heat transfer in joules at the saved times.

Collecting histories
====================

Use ``result.to_frame(temperature=[a, b], heat_flow=link)`` for a pandas
table indexed by seconds. Select ``temperature="all"`` or restrict the table
with ``component=part``. Other selectors are ``heat_source``, ``capacity``,
``conductance``, ``film_coefficient`` and ``heat_flux``. Column units are in
``frame.attrs["units"]``. Pass ``time=[0, 1, 2]`` to interpolate saved data.

Hierarchical names
==================

Use ``model["left.winding"]``, ``result["left.winding"].temperature()`` or
``result.to_frame(temperature=["left.winding", "right.winding"])``.
The full ``.path`` includes named ancestors. Local names default to public
component attributes, then class names. Repeated labels gain suffixes
such as ``[2]``. Give elements explicit unique names for stable exports.

Comparing sensor readings
=========================

Use a pandas DataFrame indexed by increasing seconds. Simulate with
``output_times=measurements.index`` for direct samples. Otherwise Thermca
linearly interpolates saved histories within their recorded interval.

.. code-block:: python

    comparison = result.compare(
        measurements, temperature={"T1": motor.winding, "T2": motor.housing},
        heat_flow={"P": motor.cooling},
    )
    print(comparison.metrics())
    comparison.plot()
    comparison.plot_residuals()

Residuals are simulated minus measured values. NaN readings are skipped
per sensor. Use ``comparison.to_frame()`` to export aligned observations,
predictions and residuals.

.. autoclass:: thermca.MeasurementComparison
    :members:

Model parameters
================

Pass ``k = Parameter("conductivity", 45, unit="W/(m K)", bounds=(1, 100))``
to scalar expressions such as ``ConductanceLink(a, b, conductance=k * area / thickness)``.
Inspect ``model.parameters.to_frame()`` and run
``network.simulate((0, 60), parameters={k: 35})``. Names are also accepted.
Use the same parameter object to tie several fields together. Units are
metadata. Bounds are inclusive.

Overrides rebuild a separate network for each run. Keep runs sequential
when sharing mutable inputs or callbacks. Supported fields include node
capacity, volume, initial and boundary temperatures, source power and flux,
conductance, film coefficient and volume flow. Use ordinary scalar arithmetic
directly in these fields. Explicit float conversion, callback internals,
material tables and geometry do not retain parameter dependencies.

.. autoclass:: thermca.Parameter

Parameter studies
=================

.. code-block:: python

    study = ParameterStudy(model, time_span=(0, 1200), output_times=measurements.index)
    runs = study.run(parameters={contact: [3, 5, 7], cooling: [1, 2]})
    print(runs.maximum(temperature=motor.winding))
    runs.plot(temperature=motor.winding)
    fits = runs.compare(measurements, temperature={"T1": motor.winding})
    best = fits.best(metric="rmse")
    print(best.parameters)
    best.plot()

The study retains every run in memory. Extrema use the selected samples.
For multiple sensors with the same unit, aggregate RMSE is the square root
of the mean of their squared RMSEs. Use ``fits.best(sensor="T1")`` to rank by
one sensor. Ties use grid order. The best run is limited to the tested grid.

.. autoclass:: thermca.ParameterStudy
    :members:

.. autoclass:: thermca.StudyResult
    :members:
