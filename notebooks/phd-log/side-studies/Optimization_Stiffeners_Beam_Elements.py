import os
import numpy as np
from resources import box_beam_utils, pynastran_utils, optimization_utils
from scipy.optimize import fsolve  # import fsolve from scipy library
import matplotlib.pyplot as plt
import openmdao.api as om  # make available the most common OpenMDAO classes and functions


# Set the path to the directory containing the analysis files
ANALYSIS_DIRECTORY_PATH = os.path.join(os.getcwd(), "notebooks", "analyses", "SciTech_2025")

# Set the environment variable for the directory containing the report files
report_directory_path = os.path.relpath(ANALYSIS_DIRECTORY_PATH, os.getcwd())
os.environ['OPENMDAO_REPORTS_DIR'] = report_directory_path

# Define subcase ids
FIRST_SUBCASE_ID = 1  # first subcase id
SECOND_SUBCASE_ID = 2  # second subcase id

# CRM-like box beam parameters
L = 29.38e3  # [mm] box beam length
W = 3.41e3  # [mm] box beam width
H = 0.77e3  # [mm] box beam height
t0 = H/100  # [mm] initial box beam thickness
h_a = H/15
stiffeners_height = H/10  # [mm] stiffeners height
no_stiffeners = 2  # number of stiffeners
stiffeners_x_locations = np.linspace(0, W, no_stiffeners + 2)[1:-1]  # [mm] stiffeners x-coordinates
stiffeners_spacing = W/(no_stiffeners + 1)  # [mm] stiffeners spacing
ribs_spacing = stiffeners_spacing*1.4 # [mm] ribs spacing
no_ribs = round(L/ribs_spacing) + 1  # number of ribs
ribs_y_locations = np.linspace(0, L, no_ribs)  # [mm] ribs y-coordinates
rho = 2780e-12  # density [tons/mm^3]
E = 73.1e3  # Young's modulus [MPa]
nu = 0.3  # Poisson's ratio
SIGMA_Y = 420.  # yield strength [MPa]

# Generate mesh without explicit stiffeners
target_element_length = 112.6  # [mm] target element length
crm_like_box_beam_mesh = box_beam_utils.mesh_reinforced_box_beam_with_curved_skins(
    width=W, height=H, arc_height=h_a, ribs_y_coordinates=ribs_y_locations, stiffeners_x_coordinates=stiffeners_x_locations,
    stiffeners_height=stiffeners_height, element_length=target_element_length, explicit_stiffeners=False)

# Generate base BDF input
nodes_xyz_array = crm_like_box_beam_mesh.points
nodes_connectivity_matrix = crm_like_box_beam_mesh.faces.reshape(-1, 5)[:, 1:]
crm_like_box_beam_bdf = box_beam_utils.create_base_bdf_input(
    young_modulus=E, poisson_ratio=nu, density=rho, shell_thickness=t0, nodes_xyz_array=nodes_xyz_array,
    nodes_connectivity_matrix=nodes_connectivity_matrix, parallel=True)

# Add implicit stiffeners to the BDF input
box_beam_utils.add_cbar_stiffeners(crm_like_box_beam_bdf, crm_like_box_beam_mesh, stiffeners_x_locations, stiffeners_height, t0)

# Define function to apply distributed bending load
NODE_TOLERANCE = 1e-3  # [mm] tolerance for node coordinates
FORCE_SET_ID = 11  # force set id
def apply_distributed_bending_load(bdf, mesh):
    # Create array of nodes' coordinates and ids
    nodes_xyz_array = mesh.points
    nodes_ids = np.arange(1, len(nodes_xyz_array) + 1)
    
    # Create array with unique y-coordinates within tolerance
    y_coordinates = np.unique(nodes_xyz_array[:, 1].round(decimals=int(np.abs(np.log10(NODE_TOLERANCE)))))
    
    # Find the scaling factor that makes the total applied load equal to 1
    f = lambda x: np.sum(x * np.sqrt(1 - (y_coordinates / L)**2)) - 1  # function to be solved to find the correct scaling factor
    scaling_factor_guess = 4 / (np.pi * L)  # initial guess for the solver
    scaling_factor = fsolve(f, scaling_factor_guess)[0]  # find the root of the function to find the scaling factor
    
    # Apply distributed load over top and bottom skin
    local_forces = scaling_factor/2 * np.sqrt(1 - (y_coordinates / L)**2)  # compute local forces at each y-coordinate (scaling factor is divided by 2 because the force is applied over both top and bottom skin)
    top_skin_nodes_indices = np.flatnonzero(np.char.find(mesh.point_data['tags'], "top skin")!=-1)  # find indices of top skin nodes
    top_skin_nodes_ids = nodes_ids[top_skin_nodes_indices]  # find ids of top skin nodes
    top_skin_nodes_xyz_array = nodes_xyz_array[top_skin_nodes_indices]  # find coordinates of top skin nodes
    bottom_skin_nodes_indices = np.flatnonzero(np.char.find(mesh.point_data['tags'], "bottom skin")!=-1)  # find indices of bottom skin nodes
    bottom_skin_nodes_ids = nodes_ids[bottom_skin_nodes_indices]  # find ids of bottom skin nodes
    bottom_skin_nodes_xyz_array = nodes_xyz_array[bottom_skin_nodes_indices]  # find coordinates of bottom skin nodes
    for i, y in enumerate(y_coordinates):  # loop over unique y-coordinates
        force_magnitude = local_forces[i]  # find local force at current y-coordinate
        current_y_nodes_ids = top_skin_nodes_ids[(np.abs(top_skin_nodes_xyz_array[:, 1] - y) < NODE_TOLERANCE)]  # find id of top skin nodes at current y-coordinate
        pynastran_utils.add_uniform_force(
            bdf=bdf, nodes_ids=current_y_nodes_ids, set_id=FORCE_SET_ID, direction_vector=[0, 0, 1], force_magnitude=force_magnitude)  # distribute local force over top skin nodes at current y-coordinate
        current_y_nodes_ids = bottom_skin_nodes_ids[(np.abs(bottom_skin_nodes_xyz_array[:, 1] - y) < NODE_TOLERANCE)]  # find id of bottom skin nodes at current y-coordinate
        pynastran_utils.add_uniform_force(
            bdf=bdf, nodes_ids=current_y_nodes_ids, set_id=FORCE_SET_ID, direction_vector=[0, 0, 1], force_magnitude=force_magnitude)  # distribute local force over bottom skin nodes at current y-coordinate

# Apply distributed bending load
apply_distributed_bending_load(crm_like_box_beam_bdf, crm_like_box_beam_mesh)

# Define design load and scale applied load to it#
LOAD_SET_ID = FORCE_SET_ID + 1  # load set id
DESIGN_LOAD = 39148.  # [N] design load
crm_like_box_beam_bdf.add_load(sid=LOAD_SET_ID, scale=1., scale_factors=[DESIGN_LOAD], load_ids=[FORCE_SET_ID])

# Run SOL 105
sol_105_bdf = crm_like_box_beam_bdf.__deepcopy__({})
input_name = "sol_105_linear_opt_start"
sol_105_op2 = pynastran_utils.run_sol_105(
    bdf=sol_105_bdf, static_load_set_id=LOAD_SET_ID,
    analysis_directory_path=ANALYSIS_DIRECTORY_PATH, input_name=input_name, run_flag=False)

# Print buckling load factor
buckling_load_factor = sol_105_op2.eigenvectors[SECOND_SUBCASE_ID].eigrs[0]
print(f"P_SOL 105/P_design = {buckling_load_factor:.2f}")

# # Plot critical buckling mode
# amplification_factor = 2
# print(f"Critical buckling mode:")
# _, ax, cbar = plot_utils.plot_buckling_mode(op2=sol_105_op2, subcase_id=SECOND_SUBCASE_ID,
#                                                  displacement_component='tz', colormap='sunset', length_unit='m',
#                                                  displacement_amplification_factor=amplification_factor,
#                                                  unit_scale_factor=1e-3)  # plot buckling mode converting from mm to m

# # Plot node where max displacement occurs and add legend
# root_node_id = plot_utils.plot_max_displacement_node(
#     axes=ax, op2=sol_105_op2, unit_scale_factor=1e-3, displacement_amplification_factor=amplification_factor)
# ax.legend()
    
# # Define function to adjust axes ticks and labels' position
# def adjust_3d_plot(axes, colorbar=None):
#     axes.locator_params(axis="x", nbins=3)  # set number of ticks of x-axis
#     axes.locator_params(axis="z", nbins=2)  # set number of ticks of z-axis
#     axes.tick_params(axis="y", which="major", pad=20)  # adjust position of ticks' label of y-axis
#     axes.tick_params(axis="z", which="major", pad=6)  # adjust position of ticks' label of z-axis
#     axes.yaxis.labelpad = 80  # adjust position of y-axis's label
#     axes.zaxis.labelpad = 10  # adjust position of z-axis's label
#     if colorbar is not None:
#         colorbar.ax.set_position(colorbar.ax.get_position().shrunk(1.0, .66))  # decrease colorbar size
#         colorbar.ax.set_position(colorbar.ax.get_position().translated(-.05, .14))  # move colorbar upwards

# # Adjust plot and show it
# adjust_3d_plot(ax, cbar)
# plt.show()

# Add stress output request
sol_105_bdf.case_control_deck.subcases[0].add_result_type('STRESS', 'ALL', ['PLOT'])

# Define design segments
box_beam_utils.define_property_segments(bdf=sol_105_bdf, ribs_y_locations=ribs_y_locations)

# Set up SOL 105
NO_EIGENVALUES = 20
pynastran_utils.set_up_sol_105(bdf=sol_105_bdf, static_load_set_id=LOAD_SET_ID, no_eigenvalues = NO_EIGENVALUES)  # set up SOL 105

# Define NastranGroup
input_name = "sol_105_curved_linear_opt_start"  # default name of input file
sol_105_group = optimization_utils.NastranGroup(
    bdf=sol_105_bdf, sigma_y=SIGMA_Y, analysis_directory_path=ANALYSIS_DIRECTORY_PATH, input_name=input_name, run_flag=False)  # create NastranGroup object

# Define spline component and connect it to the NastranSolver component
stiffened_box_segments_y_centroids = ribs_y_locations[:-1] + np.diff(ribs_y_locations)/2  # compute y-coordinates of the centroids of the stiffened box segments
design_segments_y_centroids = np.sort(np.concatenate((ribs_y_locations, stiffened_box_segments_y_centroids, stiffened_box_segments_y_centroids)))  # combine and sort the y-coordinates of the centroids of the ribs and stiffened box segments (repeat the latter twice to include the property cards of the stiffeners)
interp_comp = om.SplineComp(method='slinear', x_cp_val=np.array([0, L]), x_interp_val=design_segments_y_centroids)  # create linear spline component
interp_comp.add_spline(y_cp_name='t_cp', y_interp_name='t_val')  # add spline variables to the component
sol_105_group.add_subsystem('interp', interp_comp)  # add spline component to the group
sol_105_group.connect('interp.t_val', 'nastran_solver.t_val')  # connect spline component output to the NastranSolver component input

# Set up optimization problem
linear_problem = om.Problem(model=sol_105_group, name="sol_105_implicit_stiffeners")
linear_problem.setup()

# Assign initial thickness and run model
initial_thickness_vector = t0*np.ones(2)  # constant initial thickness
linear_problem.set_val('interp.t_cp', initial_thickness_vector)  # assign initial thickness vector to input of spline component
linear_problem.run_model()  # run the model

# Store and print initial mass and KS values
mass_0 = linear_problem['nastran_solver.mass'][0]
ks_buckling_0 = linear_problem['nastran_solver.ks_buckling'][0]
ks_stress_0 = linear_problem['nastran_solver.ks_stress'][0]
print(f"""Initial mass: {mass_0*1e3:.0f} kg
Initial thickness vector [mm]:""")
print(initial_thickness_vector)
print(f"""Initial KS value for buckling load factor: {ks_buckling_0:.2f}
Initial KS value for stress: {ks_stress_0:.0f} MPa""")

# Set default initial thickness vector and name of input file
linear_problem.model.set_input_defaults('interp.t_cp', initial_thickness_vector)
input_name = "sol_105_curved_linear_opt"  # default name of input file
linear_problem.model.options['input_name'] = input_name

# Choose optimizer
linear_problem.driver = om.ScipyOptimizeDriver()
linear_problem.driver.options['optimizer'] = 'COBYLA'
linear_problem.driver.options['tol'] = 1e-3

# Add design variable, objective and constraints
thickness_bounds = [1., 20.]  # [mm]
linear_problem.model.add_design_var(
    'interp.t_cp', lower=thickness_bounds[0], upper=thickness_bounds[1], ref0=thickness_bounds[0], ref=t0)  # scale thickness so that the lower bound is 0 and initial value is 1
linear_problem.model.add_objective('nastran_solver.mass', ref0=mass_0/2, ref=mass_0)  # scale mass so that half of the initial mass is 0 and the initial mass is 1
linear_problem.model.add_constraint('nastran_solver.ks_buckling', upper=0.)  # KS function for buckling load factor is not scaled because buckling load factor is already a ratio
linear_problem.model.add_constraint('nastran_solver.ks_stress', upper=0., ref=np.abs(ks_stress_0))  # scale KS function for stresses so that the initial value is 1

# Add recorder to the driver
recorder_filepath = os.path.join(ANALYSIS_DIRECTORY_PATH, input_name + '.sql')
recorder = om.SqliteRecorder(recorder_filepath)  # create recorder
linear_problem.driver.add_recorder(recorder)  # attach recorder to the driver

# Run optimization
linear_problem.setup()  # re-setup problem before running optimization
linear_problem.set_solver_print(0)  # disable solver output
linear_problem.driver.options['debug_print'] = ['desvars','nl_cons','objs']  # print design variables, constraints and objectives
if False:  # set True or False to run optimization or not
    linear_problem.run_driver()  # run optimization
linear_problem.cleanup()  # clean up problem

# Plot optimization history and print results
_, linear_opt_histories = optimization_utils.plot_optimization_history(recorder_filepath)  # plot optimization history
mass_0 = linear_opt_histories['nastran_solver.mass'][0, 0]
mass_percentage_variation = (linear_opt_histories['nastran_solver.mass'][-1, 0]/mass_0 - 1)*100
print(f"""Final mass: {linear_opt_histories['nastran_solver.mass'][-1, 0]*1e3:.0f} kg
Mass variation: {mass_percentage_variation:.2f} %
Final thickness vector [mm]:""")
print(linear_opt_histories['interp.t_cp'][-1])
print(f"""Final KS value of buckling load factor: {linear_opt_histories['nastran_solver.ks_buckling'][-1, 0]:.2f}
Final KS value for stress: {linear_opt_histories['nastran_solver.ks_stress'][-1, 0]:.2f} MPa""")


