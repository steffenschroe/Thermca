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

    from thermca import Component, Model, Node, HeatSource, CondLink

    class Heater(Component):
        def build(self, power):
            self.mount = Node(capy=10.)
            HeatSource(self.mount, heat=power)

    class Pair(Component):
        def build(self):
            self.left = Heater(5.)
            self.right = Heater(10.)
            CondLink(self.left.mount, self.right.mount, cond=2.)

    with Model() as model:
        pair = Pair(name="pair")
    result = model.validate().sim((0., 10.))
    temperatures = result[pair.left.mount].temp()

Point nodes
===========
.. autoclass:: thermca.Node
.. autoclass:: thermca.BoundNode
.. autoclass:: thermca.MatlNode
.. autoclass:: thermca.StatNode

Lumped parameter parts
======================
.. autoclass:: thermca.LPPart
    :members:
.. autoclass:: thermca.Asm
    :members:
.. autoclass:: thermca.Body
    :members:
.. autoclass:: thermca.LPPartBody
    :members:
.. autoclass:: thermca.Surf
    :members:
.. autoclass:: thermca.Cube
    :members:
.. autoclass:: thermca.Cyl
    :members:
.. autoclass:: thermca.ForceConts
    :members:


FEM-based parts
===============
.. autoclass:: thermca.FEPart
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
.. autofunction:: thermca.func_to_table

Input variables
===============
.. autoclass:: thermca.Input
    :members:

Links
=====
.. autoclass:: thermca.CondLink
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
.. autoclass:: thermca.Result
    :members:
    :inherited-members:
.. autoclass:: thermca.resultdata.ElementProcessing
    :members:
    :inherited-members:
.. autoclass:: thermca.resultdata.LinkProcessing
    :members:
