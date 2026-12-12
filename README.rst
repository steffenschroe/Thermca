Thermca
*******

A Python framework to analyse the thermal behaviour of a wide range of
applications, including technical devices, buildings and nature.

What can it do?
===============

It supports analyses of transient thermal behaviour.
Here are some examples:

- `How long does it take to get spreadable butter after taking it from refrigerator? <docs/examples/basic_butter.ipynb>`_
- `How long will it take for freshly brewed coffee to cool to drinking temperature? <docs/examples/coffeecup.ipynb>`_
- `How is a circuit board warming up? <docs/examples/thermal_network_of_circuit_board.ipynb>`_

You can build models as a network of the following model elements:

- Solid state bodies with geometries of rectangular cuboids and
  cylinders as lumped parameter models with temperature dependent
  material properties;
- Solid state bodies based on the finite element method (FEM); The
  models can be reduced in their degree of freedom using Model Order
  Reduction methods (MOR) for small models and therefore fast
  simulations.
- Simple lumped parameter nodes

Elements can be linked by constant as well as time-varying conductances
and film coefficients. Therefore a comprehensive library of empirical
models for convection, radiation and heat transfer by mass transport
is available. Additional model elements are provided to incorporate
heat loss processes.

The analysis is supported by:

- A domain specific script language for intuitive model definitions and
  result access,
- Automated building of runnable models,
- Simulation with adaptive step size control,
- Domain specific spatial visualisation of model and result data,
- Ability to import FE-meshes.

Installation
============

Thermca is a python based application and requires at least python
3.10. This project does not make package releases. If you want to
install it, you'll need to download it from GitHub. Run pip with
its github address::

    $ pip install git+https://github.com/steffenschroe/Thermca.git --no-dependencies

Using SSH.::

    $ pip install git+ssh://git@github.com/steffenschroe/Thermca --no-dependencies

Package information
-------------------

The following python packages are required:

* numpy: Array calculations
* scipy: Sparse matrix, interpolation and equation solver
* scikit-fem: Finite element routines
* pyvista: 3D-plotting
* numba: Speed up algorithms written in python
* pandas: Plotting and analysing result data
* meshio: Convert mesh files
* joblib: Cache costly computed numerical objects
* matplotlib: Plotting result data

Optional JupyterLab notebook support is provided by the ``notebook``
extra. Install the current GitHub version with::

    $ pip install "thermca[notebook] @ git+https://github.com/steffenschroe/Thermca.git"

The extra installs JupyterLab, ipywidgets, and PyVista's Jupyter backend
for interactive Trame plots.

To get access to the MKL sparse routines on Intel processors the
following package has to be installed:

* sparse_dot_mkl

Meshing real world geometries with small features using the common free
mesh tools Gmsh, Netgen, Cgal and Tetgen oftentimes get stuck or
produce a unnecessary high number of cells. Here the robust fTetWild
mesher is recommended. fTetWild is programmed in C++ and has to be
build manually. Supported targets are Linux x86, MacOS x86 and Windows
x86. Meshes for Thermca can be generated using the tetwild.py script
included in the "thermca" source directory. It needs the following
additional Python packages to map the connection surfaces:

* trimesh
* rtree

To build the documentation the following packages have to be installed:

* sphinx
* sphinx_rtd_theme
* nbsphinx

Author
======

My name is Steffen Schroeder and I've created this software as a tool
to help you explore and understand the complex thermal processes that
occur around us. Further, I hope this software will also provide
building blocks other projects can build on.

I wrote this software partly during my work at the Chair of Machine
Tools Development and Adaptive Controls at the TU Dresden and in my
spare time. I built as much as possible on existing Open Source
Software and prior knowledge in the thermal domain. In my opinion,
scientific results should be reproducible, not only for other
researchers, but also for those who later try to apply this knowledge.
In today's world of software-driven science, Open Source is an essential
component for achieving this goal.

Contributors
============
Alexander Galant developed the method to generate thermal FE-systems of
reduced degree of freedom with time varying parameters.

Michael Bauer translated Alexander Galants Matlab-code it into efficient
Python code. He investigated the robustness of the Tetwild mesher and
and developed a method to integrate it into the FEM workflow. Further,
he contributed the initial routines for mesh import and export as well
as functionality to create FE-system matrices with Fenics.

Günter Jungnickel inspired me to write a tool based on thermal lumped
parameter models. The included libraries providing heat transfer and
heat loss models are heavily based on his foundational work.

Maintenance
============
I consider this software to be in feature-complete alpha state. It has
been tested for its main features, but may contain bugs, performance
and stability issues.
Feel free to submit bug reports. I may continue to work on it if I can
find the time to do so. But this project is no longer on the top of my
personal priority list. It would be nice if someone would maintain and
further develop this project.

Acknowledgements
================
I would like to thank professor Steffen Ihlenfeldt and my
colleagues at the Chair of Machine Tools Development and Adaptive
Controls for supporting this work.
The German Science Foundation (DFG) partly funded this software within
the CRC 96 “Thermo-energetic design of machine tools” project T05.

Developer Information
=====================

To install Thermca in development mode, specify the path to the local
source directory::

    $ pip install -e <path/url to Thermca> --no-dependencies

This just links to the given directory. If the sources are moved or 
deleted, importing the package will fail.


Recommended style guidelines:
-----------------------------

- Google style docstrings
- PEP8 compliance, exception: line length up to 88, doc strings up to
  72
- Double quoted strings if meant to be read by humans, single quoted
  otherwise
- Black code formatter is recommended
- Prefer readability over speed: use temporary names and well named
  functions to document functionality
- Use tau not pi
- Use radius not diameter
- Prefer fully written and meaningful words: "readability counts".
