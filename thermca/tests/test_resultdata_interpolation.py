from numpy import array, exp, allclose, set_printoptions, column_stack
from thermca import *

set_printoptions(formatter={'float': '{: 0.4f}'.format})  # , linewidth=300)


def test_result_conductance_interpolation():

    print('\nTest result conductance interpolation:')

    times = array([0, 0.5, 1, 1.5, 2, 2.5, 3.0])
    conds = array([0, 0.5, 1, 1.5, 2, 2.5, 3.0])
    with Model() as model:
        cond_inp = Input(column_stack([times, conds]))
        bound_temp = BoundaryNode(
            temperature=1.0, position=(0.0, 0.0, 0.0), name='environment_temperature'
        )
        point_capy = Node(position=(1.0, 0.0, 0.0), capacity=1.0, name='point_body')

        def cond_func(temp0, temp1, matl):
            return cond_inp.value

        cond_link = ConductanceLink(point_capy, bound_temp, conductance=cond_func)

    # simulation
    # simtime = 3.  # duration of the simulation
    net = Network(model)
    # create a Result instance
    result = net.simulate((0.0, 3.0), relative_tolerance=1e-6, absolute_tolerance=1e-6, method='RK23')
    # interpolate node element temperature results over time
    result_times = times[:-1]
    point_capy_temps = result[point_capy].temperature(result_times)
    reference_conds = conds[:-1]
    sim_conds = result[cond_link].conductance(
        result_times + 0.1
    )  # test just slightly after step
    print('times: ', result._data.times)
    # print('temperatures: ', result[point_capy].data.temperatures[:, 0].T)
    # print('conds: ', result[point_capy, bound_temp].conductance(result.data.times))
    # print('Times:            ', times)
    print('Temps.:           ', point_capy_temps)
    print('reference conds.: ', reference_conds)
    print('Sim. res. conds.: ', sim_conds)

    assert allclose(sim_conds, reference_conds, rtol=0, atol=2e-03), (
        "The simulated conductances are not close enough to the " "expected result!"
    )


def test_result_heat_flow_interpolation():
    print('\nTest result heat flow interpolation:')
    # first build the model
    conductance = 1.0
    with Model() as model:
        body = Node(capacity=1.0, position=(1.0, 0.0, 0.0), name='body')
        bnode = BoundaryNode(1.0, position=(0.0, 0.0, 0.0), name='bound_temperature')
        cond_link = ConductanceLink(body, bnode, conductance=conductance)
    # simulation
    result_times = array([0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0])
    net = Network(model)
    result = net.simulate((0.0, 1.0), relative_tolerance=1e-6, absolute_tolerance=1e-6, method='RK23')

    # verification of the temperature with the pde-solution
    def pde_solution_heat(time):
        delta_temp = (1.0 - exp(-time)) - 1.0
        return conductance * delta_temp

    reference_heats = pde_solution_heat(result_times)
    sim_heats = result[cond_link].heat(result_times)
    print('Times:           ', result_times)
    print('Temperatures:    ', result[body].temperature(result_times))
    print('Reference flows: ', reference_heats)
    print('Sim. res. flows: ', sim_heats)
    assert allclose(sim_heats, reference_heats, rtol=0, atol=2e-03), (
        "The simulated heat flows are not close enough to the " "expected result!"
    )


def test_result_film_coefficient_and_heat_flux_interpolation():
    print('\nTest result film coefficient and heat flux interpolation:')
    height = 2.0

    test_matl = Solid(conductivity=1.0, density=1.0, specific_heat=2.0)

    times = array([0, 0.5, 1, 1.5, 2, 2.5, 3])
    films = array([0, 0.5, 1, 1.5, 2, 2.5, 3])

    with Assembly() as cuboid:
        block = Cube(height=height, height_divisions=2)
        Surface(name='surface', faces=block.face)

    with Model() as model:
        film_inp = Input(column_stack([times, films]))
        bound_temp = BoundaryNode(temperature=1.0, name='environment_temperature')
        block = LPPart(assembly=cuboid, material=test_matl, name='Block_body')
        film_link = FilmLink(
            block.surface.surface,
            bound_temp,
            film=lambda temperature0, temperature1, fluid: film_inp.value,
        )

    # simulation
    net = Network(model)
    # create a Result instance
    result = net.simulate(time_span=[0.0, 3.0], relative_tolerance=1e-6, absolute_tolerance=1e-6, method='RK23')
    # result.data.plot2d(1.)  # .condensed()  , hide=('label', 'node num')
    res_times = times[:-1]
    reference_films = films[:-1]
    sim_films = result[film_link].film(res_times + 0.1)  # test just slightly after step
    print('Times:            ', times)
    print('Temps.:           ', result[block].temperature(times))
    print('Reference films.: ', reference_films)
    print('Sim. res. films.: ', sim_films)
    assert allclose(sim_films, reference_films, rtol=0, atol=2e-03), (
        "The simulated film coefficients are not close enough to the "
        "expected result!"
    )
    reference_fluxs = result[film_link].heat(times) / block.surface.surface.area()
    sim_fluxs = result[film_link].flux(times)
    print('Reference fluxs.: ', reference_fluxs)
    print('Sim. res. fluxs.: ', sim_fluxs)
    assert allclose(sim_fluxs, reference_fluxs, rtol=0, atol=2e-03), (
        "The simulated heat fluxes are not close enough to the " "expected result!"
    )
