Thermca
*******

Thermca is a Python framework for simulating how heat moves and temperatures
change over time. You can use it to estimate how long a cup of coffee takes
to cool, see where hot spots develop on a circuit board, or predict how
quickly a room warms up after the heating comes on.

**Documentation**

- `Quickstart <https://steffenschroe.github.io/Thermca/quickstart.html>`_ — install Thermca and run your first simulation.
- `API Reference <https://steffenschroe.github.io/Thermca/thermca_api.html>`_ — look up model elements, simulation options, and result methods.

What can it do?
===============

- **Build a model.** Use point nodes for parts with a single temperature,
  assemble blocks and cylinders to track temperature differences within
  a solid, or import a finite-element mesh for complex shapes.
  Material properties can vary with temperature, and model reduction can
  speed up finite-element simulations.
- **Set up heat transfer.** Connect parts through conduction, convection,
  radiation, or fluid flow. Conductances and film coefficients can change
  during the simulation. Add heat sources or fix temperatures at boundaries.
- **Explore the results.** Run the simulation, plot temperatures on the
  geometry, export temperature and heat-flow histories, or compare them
  with measurements.

Installation
============

Thermca requires Python 3.10 or newer. To install the latest release
from PyPI, run the following command.

.. code-block:: console

    python -m pip install thermca

Optional tools
--------------

For interactive plots in notebooks, install the ``notebook`` extra. It adds
JupyterLab, ipywidgets, and PyVista's Jupyter backend for Trame plots.

.. code-block:: console

    python -m pip install "thermca[notebook]"

The ``sparse_dot_mkl`` package provides access to Intel MKL sparse routines.

If small geometric features make a part difficult to mesh, you can try
fTetWild. Build fTetWild from source for your platform, then use
``thermca/tetwild.py`` to generate the mesh. The script uses ``trimesh``
and ``rtree`` to map the connection surfaces. See the
`mesh creation guide <https://steffenschroe.github.io/Thermca/create_part_meshes.html>`_.

Author
======

I'm Steffen Schroeder. I created Thermca to help people understand how
heat moves through everyday objects and engineering systems, and to give
other projects building blocks they can reuse.

I wrote Thermca partly during my work at the Chair of Machine Tools
Development and Adaptive Controls at TU Dresden and partly in my spare
time. I drew on existing open-source software and research in heat
transfer. Sharing the code helps researchers and practitioners reproduce
the results and apply the methods in their own work.

Contributors
============

Alexander Galant developed the method for reducing thermal
finite-element systems with time-varying parameters.

Michael Bauer translated Alexander Galant's MATLAB code into Python.
He evaluated the robustness of fTetWild and developed a way to integrate
it into the finite-element workflow. He also wrote the initial routines
for importing and exporting meshes.

Günter Jungnickel inspired me to build a tool around thermal
lumped-parameter models. Thermca's libraries for heat transfer and heat
loss draw heavily on his work.

Maintenance
===========

I consider Thermca a feature-complete beta. Its main features have
been tested, and bugs or performance and stability issues may still
come up. Bug reports are welcome. I work on the project as time allows.

Acknowledgements
================

Thank you to Professor Steffen Ihlenfeldt and my colleagues at the
Chair of Machine Tools Development and Adaptive Controls for supporting
this work. The German Research Foundation (DFG) partly funded the software
through project T05 of CRC 96, “Thermo-energetic design of machine tools.”

Developer information
=====================

Install Thermca in editable mode from the repository root so changes to
the source are available without reinstalling. Keep the source directory
in place while using that installation.

.. code-block:: console

    python -m pip install -e .

To build the documentation locally, install Pandoc and use the
``docs`` dependency group. The build runs every example notebook.
PyVista needs a display to render the 3D plots. On headless Linux,
run the build under ``xvfb-run -a`` as the publishing workflow does.

.. code-block:: console

    python -m pip install -e . --group docs
    sphinx-build -W -b html docs docs/_build/html

Recommended style
-----------------

- Use Google-style docstrings.
- Follow PEP 8 with a limit of 88 characters per line and 72 characters
  per line in docstrings.
- Use double quotes for strings people will read and single quotes for
  other strings. Black is the recommended formatter.
- Favor readable code. Use meaningful names, and introduce intermediate
  variables or functions where they clarify the calculation.
- Use tau in angular calculations and specify circular dimensions by
  radius.
