***************
Getting Started
***************

Installation
************

Thermca requires Python 3.10 or newer. Install it from PyPI.

.. code-block:: console

    python -m pip install thermca

Run your first simulation
*************************

Save the code below as ``cooling.py`` and run it with ``python cooling.py``.
A warm body cools toward room temperature. A point node represents the
body with a uniform temperature, a boundary node holds the room at
20 °C, and a conductance link transfers heat between them.

.. code-block:: python

    from thermca import BoundaryNode, ConductanceLink, Model, Node

    with Model() as model:
        body = Node(capacity=10.0, initial_temperature=40.0)  # J/K, °C
        room = BoundaryNode(temperature=20.0)  # °C
        cooling = ConductanceLink(body, room, conductance=2.0)  # W/K

    network = model.validate()
    result = network.simulate(
        (0.0, 10.0), output_times=[0.0, 5.0, 10.0], progress_bar=False,
    )

    times = result.time()
    temperatures = result[body].temperature()
    powers = result[cooling].heat()
    for time, temperature, power in zip(times, temperatures, powers):
        print(f"{time:4.1f} s  {temperature:5.1f} °C  {power:5.1f} W")

Expected output, rounded to one decimal place.

.. code-block:: text

     0.0 s   40.0 °C   40.0 W
     5.0 s   27.4 °C   14.7 W
    10.0 s   22.7 °C    5.4 W

Define the elements inside ``with Model()`` so they belong to that model.
``model.validate()`` checks the model and builds the network that
``simulate()`` runs. Positive link power here means heat flows from
``body`` to ``room``, in the order they were passed to ``ConductanceLink``.
The three output times tell Thermca when to save results. The solver
chooses its own integration steps. See :ref:`result-sampling` and
:ref:`result-link-methods` for details.

Development environment
***********************

You can also build models and analyse results in
`Jupyter Notebook <https://jupyter.org/>`_. To install Thermca with the
dependencies for running the example notebooks, use
``python -m pip install "thermca[notebook]"``.

Starter notebook
****************

.. toctree::
    :maxdepth: 1

    examples/getting_started

Further examples
****************

.. toctree::
    :maxdepth: 1

    examples/egg_boiling
    examples/teacup_fem
    examples/basic_butter
    examples/coffeecup
    examples/cutting_disc
    examples/bearing
    examples/flow_heater
    examples/thermal_network_of_circuit_board
    examples/heat_transfer_on_skin


