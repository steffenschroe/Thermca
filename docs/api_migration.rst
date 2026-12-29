Migrating to descriptive names
==============================

Since version 0.14 Thermca uses more descriptive names in its public API. For example,
``CondLink`` is now ``ConductanceLink``. Use the table below to update
your scripts and imports.

The integration methods and the LP and FE part types keep their acronyms.

.. code-block:: python

    from thermca import Model, Node, BoundaryNode, ConductanceLink, Input, HeatSource

    with Model() as model:
        motor = Node(capacity=500., initial_temperature=20.)
        room = BoundaryNode(temperature=Input([[0., 20.], [60., 22.]]))
        ConductanceLink(motor, room, conductance=5.)
        HeatSource(motor, heat=Input([[0., 100.], [90., 0.]]))

    network = model.validate()
    result = network.simulate((0., 120.), output_interval=1.)
    temperatures = result[motor].temperature()

Use result_stride = num_res_skip + 1 when migrating step-based output.
The default stride of 1 saves every accepted step. Alternatively, supply
output_times or output_interval to sample the continuous solver solution.
For direct inputs, interpolation can be "previous", "linear" or "nearest".
Validation checks model references and builds a network without integrating.

Module imports
--------------

Import public names directly from ``thermca``. Implementation modules
now have leading underscores. For example, replace imports from
``thermca.model`` or ``thermca.lpm.asm`` with
``from thermca import Model, Assembly``. Documented submodule paths,
such as ``thermca.lib.free_convection``, also work.

For a horizontal cylinder, choose ``free_convection.horizontal_cylinder_in_air``
for the air-only correlation or ``free_convection.horizontal_cylinder``
with an explicit fluid and ``surface_radius``.

Name changes
------------

.. list-table::
   :header-rows: 1

   * - Previous name
     - New name
   * - ``Asm``
     - ``Assembly``
   * - ``BODY_POINT_IDX``
     - ``BODY_POINT_INDEX``
   * - ``BoundNode``
     - ``BoundaryNode``
   * - ``CAPY``
     - ``CAPACITY``
   * - ``COND``
     - ``CONDUCTANCE``
   * - ``CONN``
     - ``CONNECTION``
   * - ``CondLink``
     - ``ConductanceLink``
   * - ``Cyl``
     - ``Cylinder``
   * - ``DBLE_NUT``
     - ``DOUBLE_NUT``
   * - ``ForceConts``
     - ``ForcedContacts``
   * - ``HEAT_SRC``
     - ``HEAT_SOURCE``
   * - ``HEAT_SRC_ELEM``
     - ``HEAT_SOURCE_ELEMENT``
   * - ``LUMP_NODE_IDX``
     - ``LUMPED_NODE_INDEX``
   * - ``MatlNode``
     - ``MaterialNode``
   * - ``POINT_IDX``
     - ``POINT_INDEX``
   * - ``SIM_SPAN``
     - ``SIMULATION_SPAN``
   * - ``SNGL_NUT``
     - ``SINGLE_NUT``
   * - ``StatNode``
     - ``StationaryNode``
   * - ``Surf``
     - ``Surface``
   * - ``TEMP``
     - ``TEMPERATURE``
   * - ``VOL``
     - ``VOLUME``
   * - ``abs_tol``
     - ``absolute_tolerance``
   * - ``air_temp``
     - ``air_temperature``
   * - ``asm``
     - ``assembly``
   * - ``ball_rad``
     - ``ball_radius``
   * - ``bear_type``
     - ``bearing_type``
   * - ``bounding_box_diag_lgth``
     - ``bounding_box_diagonal_length``
   * - ``btm``
     - ``bottom``
   * - ``capy``
     - ``capacity``
   * - ``capy_frame``
     - ``capacity_frame``
   * - ``cir_count``
     - ``circulation_count``
   * - ``clim``
     - ``color_limits``
   * - ``colored_sfcs``
     - ``colored_surfaces``
   * - ``combd_film``
     - ``combined_film``
   * - ``cond``
     - ``conductance``
   * - ``cond_frame``
     - ``conductance_frame``
   * - ``condy``
     - ``conductivity``
   * - ``condy2``
     - ``conductivity2``
   * - ``condy_interp``
     - ``interpolate_conductivity``
   * - ``cont_ang``
     - ``contact_angle``
   * - ``cont_cond``
     - ``contact_conductance``
   * - ``cont_heat_loss``
     - ``contact_heat_loss``
   * - ``cont_loss``
     - ``contact_loss``
   * - ``cont_temp``
     - ``contact_temperature``
   * - ``conv_radn_room``
     - ``convection_radiation_room``
   * - ``conv_radn_room_at_room_temps``
     - ``convection_radiation_room_at_room_temperatures``
   * - ``cyl_cross_flow``
     - ``cylinder_cross_flow``
   * - ``dens``
     - ``density``
   * - ``dens_interp``
     - ``interpolate_density``
   * - ``depth_div``
     - ``depth_divisions``
   * - ``dest_node``
     - ``destination_node``
   * - ``elem0``
     - ``element0``
   * - ``elem1``
     - ``element1``
   * - ``elem_or_link``
     - ``element_or_link``
   * - ``elems``
     - ``elements``
   * - ``emis0``
     - ``emissivity0``
   * - ``emis1``
     - ``emissivity1``
   * - ``emis_coef``
     - ``emission_coefficient``
   * - ``fluid_temp``
     - ``fluid_temperature``
   * - ``forced_conv``
     - ``forced_convection``
   * - ``free_conv``
     - ``free_convection``
   * - ``free_conv_radn_plate_in_air``
     - ``free_convection_radiation_plate_in_air``
   * - ``free_forc_water_to_air``
     - ``free_forced_water_to_air``
   * - ``func``
     - ``function``
   * - ``func_to_table``
     - ``function_to_table``
   * - ``gap_condy``
     - ``gap_conductivity``
   * - ``geo_scale_type``
     - ``geometry_scale_type``
   * - ``hardn``
     - ``hardness``
   * - ``heat_src``
     - ``heat_source``
   * - ``heat_src_frame``
     - ``heat_source_frame``
   * - ``hgt``
     - ``height``
   * - ``hgt_div``
     - ``height_divisions``
   * - ``horiz_cyl``
     - ``horizontal_cylinder``
   * - ``horiz_cyl_gap``
     - ``horizontal_cylinder_gap``
   * - ``horiz_gap``
     - ``horizontal_gap``
   * - ``horiz_top_surf``
     - ``horizontal_top_surface``
   * - ``hydr_rad``
     - ``hydraulic_radius``
   * - ``init_temp``
     - ``initial_temperature``
   * - ``inner_rad``
     - ``inner_radius``
   * - ``inr_rad``
     - ``inner_radius``
   * - ``lctn``
     - ``location``
   * - ``lgth``
     - ``length``
   * - ``lgth_div``
     - ``length_divisions``
   * - ``lube``
     - ``lubricant``
   * - ``lube_type``
     - ``lubricant_type``
   * - ``matl``
     - ``material``
   * - ``matls``
     - ``materials``
   * - ``mean_rad``
     - ``mean_radius``
   * - ``mix_conv``
     - ``mix_convection``
   * - ``mor_dof``
     - ``reduced_degrees_of_freedom``
   * - ``mor_ref_temp``
     - ``reduction_reference_temperature``
   * - ``multi``
     - ``multiple``
   * - ``net_elem``
     - ``network_element``
   * - ``nom_rad``
     - ``nominal_radius``
   * - ``num_res_skip``
     - ``result_stride``
   * - ``orthotropic_condy``
     - ``orthotropic_conductivity``
   * - ``out_rad``
     - ``outer_radius``
   * - ``outer_rad``
     - ``outer_radius``
   * - ``plot_temp``
     - ``plot_temperature``
   * - ``posn``
     - ``position``
   * - ``pres``
     - ``pressure``
   * - ``rad``
     - ``radius``
   * - ``rad_div``
     - ``radial_divisions``
   * - ``rad_div_mode``
     - ``radial_division_mode``
   * - ``rel_hum``
     - ``relative_humidity``
   * - ``rel_tol``
     - ``relative_tolerance``
   * - ``res_emis``
     - ``resulting_emissivity``
   * - ``rlr_count``
     - ``roller_count``
   * - ``rlr_len``
     - ``roller_length``
   * - ``rlr_lgth``
     - ``roller_length``
   * - ``rlr_rad``
     - ``roller_radius``
   * - ``rot_cone_in_air``
     - ``rotating_cone_in_air``
   * - ``rot_cyl_air_gap``
     - ``rotating_cylinder_air_gap``
   * - ``rot_cyl_in_air``
     - ``rotating_cylinder_in_air``
   * - ``rot_disc_in_air``
     - ``rotating_disc_in_air``
   * - ``rot_freq``
     - ``rotation_frequency``
   * - ``rough``
     - ``roughness``
   * - ``rough2``
     - ``roughness2``
   * - ``seal_rad``
     - ``seal_radius``
   * - ``sim``
     - ``simulate``
   * - ``spec_heat``
     - ``specific_heat``
   * - ``spec_heat_interp``
     - ``interpolate_specific_heat``
   * - ``src_node``
     - ``source_node``
   * - ``surf``
     - ``surface``
   * - ``surf0_temp``
     - ``surface0_temperature``
   * - ``surf1_temp``
     - ``surface1_temperature``
   * - ``surf_hgt``
     - ``surface_height``
   * - ``surf_rad``
     - ``surface_radius``
   * - ``surf_temp``
     - ``surface_temperature``
   * - ``surf_width``
     - ``surface_width``
   * - ``surroundings_temp``
     - ``surroundings_temperature``
   * - ``temp``
     - ``temperature``
   * - ``temp_dependent``
     - ``temperature_dependent``
   * - ``temp_frame``
     - ``temperature_frame``
   * - ``ten_str``
     - ``tensile_strength``
   * - ``therm_radn``
     - ``thermal_radiation``
   * - ``therm_radn_room``
     - ``thermal_radiation_room``
   * - ``vel``
     - ``velocity``
   * - ``vert_cyl``
     - ``vertical_cylinder``
   * - ``vert_cyl_gap``
     - ``vertical_cylinder_gap``
   * - ``vert_gap``
     - ``vertical_gap``
   * - ``vert_surf``
     - ``vertical_surface``
   * - ``visc``
     - ``viscosity``
   * - ``visc_interp``
     - ``interpolate_viscosity``
   * - ``vol``
     - ``volume``
   * - ``vol_capy_interp``
     - ``interpolate_volumetric_capacity``
   * - ``vol_flow``
     - ``volume_flow``
   * - ``water_temp``
     - ``water_temperature``
   * - ``width_div``
     - ``width_divisions``
   * - ``wireframe_sfcs``
     - ``wireframe_surfaces``
