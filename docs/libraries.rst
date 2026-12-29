*********
Libraries
*********

Each library module's ``__all__`` lists its supported names.

Materials
*********

Solids
======

.. automodule:: thermca.lib.solids
    :members:
    :noindex:

Fluids
======

.. automodule:: thermca.lib.fluids
    :members:
    :noindex:

Film coefficients
*****************

Free convection
===============
.. automodule:: thermca.lib.free_convection
    :members:

Horizontal cylindrical gaps
---------------------------

Use :func:`~thermca.lib.free_convection.horizontal_cylinder_gap` for the
Kuehn–Goldstein model. The opt-in
:func:`~thermca.lib.free_convection.horizontal_cylinder_gap_fast` uses the
area-corrected Itoh-style power law with a radial conduction floor. Both
return coefficients referenced to the cylinder area at the geometric mean
radius. Both use the heated-inner coefficient at the same absolute wall
temperature difference as an approximation for a heated outer cylinder.

Timings below are medians of seven runs of 500 calls to each preconfigured
function on arm64 macOS with Python 3.14.10 and NumPy 2.5.5. They measure
coefficient evaluation in air for radii 0.05 m and 0.13 m. The scalar call
used walls at 40 and 20 °C. Array calls used inner temperatures evenly spaced
from 30 to 50 °C and outer temperatures of 60 °C minus the inner temperature.

.. list-table::
   :header-rows: 1

   * - Wall temperature pairs per call
     - Kuehn–Goldstein (µs)
     - Fast (µs)
     - Speedup
   * - 1 (scalars)
     - 69.8
     - 2.51
     - 28×
   * - 32 (arrays)
     - 342
     - 6.21
     - 55×
   * - 1024 (arrays)
     - 2478
     - 21.9
     - 113×

These are coefficient timings. Simulation speedup depends on the fraction of
runtime spent evaluating the coefficient.

The deviations below are signed percentages relative to Kuehn–Goldstein,
computed as ``100 * (fast / default - 1)``. Both models used walls at 40 and
20 °C. The radii were scaled at each radius ratio to obtain the listed
Rayleigh numbers based on radial gap width. Air has Prandtl number 0.71 and
water 5.42 at the mean wall temperature of 30 °C. The sampled deviations
compare the two models and do not give bounds on experimental error.

.. list-table::
   :header-rows: 1

   * - Fluid
     - Outer / inner radius
     - Ra = 220
     - 1,000
     - 10,000
     - 100,000
     - 1,000,000
     - 10,000,000
     - 77,000,000
   * - Air
     - 1.5
     - −0.1
     - +6.7
     - +19.7
     - +23.3
     - +18.2
     - +5.9
     - −4.7
   * - Air
     - 2.6
     - −4.4
     - −15.1
     - −2.8
     - +5.2
     - +9.8
     - +9.2
     - +0.6
   * - Air
     - 4.0
     - −11.2
     - −24.3
     - −10.1
     - +0.3
     - +7.1
     - +10.8
     - +9.0
   * - Water
     - 1.5
     - −0.1
     - +5.6
     - +19.5
     - +24.8
     - +26.3
     - +20.0
     - +8.9
   * - Water
     - 2.6
     - −8.0
     - −19.4
     - −6.3
     - +2.3
     - +7.2
     - +9.4
     - +7.8
   * - Water
     - 4.0
     - −16.5
     - −28.8
     - −14.6
     - −4.2
     - +2.3
     - +6.0
     - +7.5

Forced convection
=================
.. automodule:: thermca.lib.forced_convection
    :members:
    :noindex:

Thermal radiation
=================
.. automodule:: thermca.lib.radiation
    :members:
    :noindex:

Combined heat transfer
=======================
Use ``ASSISTING``, ``OPPOSING`` or ``TRANSVERSE`` from ``thermca`` as the
``flow`` argument to ``combined_film.mix_convection()`` to describe the
relative directions of the combined flows.

.. automodule:: thermca.lib.combined_film
    :members:
    :noindex:

Evaporation
===========
.. automodule:: thermca.lib.evaporation
    :members:
    :noindex:

Contact
===========
.. automodule:: thermca.lib.contact
    :members:
    :noindex:

Bearings
********

.. automodule:: thermca.lib.bearing
    :members:
    :noindex:

Ball screws
***********

Use ``SINGLE_NUT`` or ``DOUBLE_NUT`` from ``thermca`` as the
``ball_screw_type`` argument to ``ball_screw.contact_loss()`` or
``ball_screw.contact_conductance()``.

.. automodule:: thermca.lib.ball_screw
    :members:
    :noindex:

Linear guidance
***************

.. automodule:: thermca.lib.linear_guiding
    :members:
    :noindex:

Basic lumped parameter parts
****************************

.. automodule:: thermca.lib.lp_parts
    :members:
    :noindex:


References
**********
..  [Ada90] Adams E. et al.: Evaporation from heated water bodies
    Predicting combined forced plus free convection. WATER
    RESOURCES RESEARCH, 1990
..  [Buc78] Buchman, K. Jungnickel, G., 1978. Wärmeübertragung an Be-
    und Verarbeitungsmaschinen
..  [Chu75] Churchill, S.W., Chu, H.H.S., 1975. Correlating equations
    for laminar and turbulent free convection from a horizontal
    cylinder. International Journal of Heat and Mass Transfer, 18(9)
..  [Jun00] Jungnickel, G., 2000. Simulation des thermischen Verhaltens
    von Werkzeugmaschinen. Schriftenreihe des Lehrstuhls für
    Werkzeugmaschinen, TU Dresden
..  [Jun10] Jungnickel, G., 2010. Simulation des thermischen Verhaltens
    von Werkzeugmaschinen. Modellierung und Parametrierung,
    Schriftenreihe des Lehrstuhls für Werkzeugmaschinen, TU Dresden,
    p. 147
..  [Sch13] Schaeffler Technologies AG & Co. KG: Schmierung von
    Wälzlagern, 2013
..  [Sch93] Schäfer, G.: Wärmedurchgangszahl für Kugellager.
    Firmenschrift 10012 3D FAG Kugelfischer 1993
..  [Sim01] Simons, R. E., 2001. Simplified Formula for Estimating
    Natural Convection Heat Transfer Coefficient on a Flat Plate,
    https://www.electronics-cooling.com/2001/08/simplified-formula-for-estimating-natural-convection-heat-transfer-coefficient-on-a-flat-plate/
..  [SKF06] SKF rolling bearing catalogue 2006
..  [VDI10] VDI Heat Atlas 2010. 2nd edn, Springer
..  [VDI13] VDI Wärmeatlas 2013. 11. Auflage, Springer
..  [KG76] T. H. Kuehn and R. J. Goldstein, 1976. Correlating equations
    for natural convection heat transfer between horizontal circular cylinders.
    https://doi.org/10.1016/0017-9310(76)90145-9
..  [KG78] T. H. Kuehn and R. J. Goldstein, 1978. An experimental study
    of natural convection heat transfer in concentric and eccentric horizontal
    cylindrical annuli. https://doi.org/10.1115/1.3450869
..  [Ito70] M. Itoh, T. Fujita, N. Nishiwaki, and M. Hirata, 1970.
    A new method of correlating heat-transfer coefficients for natural
    convection in horizontal cylindrical annuli.
    https://doi.org/10.1016/0017-9310(70)90077-3
