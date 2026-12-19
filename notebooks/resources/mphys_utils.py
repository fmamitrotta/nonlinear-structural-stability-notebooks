from numpy import ndarray
import numpy as np
import openmdao.api as om
from pyNastran.bdf.bdf import BDF
from pyNastran.op2.op2 import read_op2
from resources import pynastran_utils
import os
from pyNastran.bdf.mesh_utils.mass_properties import mass_properties  # pyNastran function to calculate mass properties
from mpi4py import MPI  # import MPI module from mpi4py library
from mphys import Builder  # import Builder class from mphys library
from resources.optimization_utils import compute_ks_function  # function to compute KS function
from mphys.mask_converter import MaskedConverter, MaskedVariableDescription  # import MaskedConverter and MaskedVariableDescription classes from mphys library


FIRST_SUBCASE_ID = 1  # ID of the first subcase in the op2 file
SECOND_SUBCASE_ID = 2  # ID of the second subcase in the op2 file
FORCE_SET_ID = 11  # ID of the force set in the bdf file
AERO_FORCES_FILE = "aero_forces.bdf"  # name of the file containing aerodynamic forces


def get_original_nodes_coordinates(bdf):
    """
    Function to extract the original coordinates of the nodes from the BDF file.

    Parameters
    ----------
    bdf : BDF
        BDF object representing the Nastran input file.

    Returns
    -------
    ndarray
        Array containing the original coordinates of the nodes.
    """
    if bdf is not None:
        xpts = np.array([node.get_position() for node in bdf.nodes.values()]).flatten()
    else: 
        xpts = np.zeros(0)
    return xpts


class NastranModel:
    def __init__(self, bdf, transfer_nodes_ids, analysis_directory_path, input_name, run_flag, op2=None, comm=MPI.COMM_WORLD):
        # Assign input values to attributes
        self.bdf = bdf
        self.analysis_directory_path = analysis_directory_path
        self.input_name = input_name
        self.run_flag = run_flag
        self.op2 = op2
        self.comm = comm
        
        # Remove constrained nodes from the list of nodes participating to the load and displacement transfer
        spc_node_ids = []
        for spc_id in bdf.spcs.values():
            for spc in spc_id:
                spc_node_ids.extend(spc.node_ids)
        self.transfer_nodes_ids = np.setdiff1d(transfer_nodes_ids, spc_node_ids)


class NastranMesh(om.IndepVarComp):
    """
    Component to read the initial grid coordinates
    """

    def initialize(self):
        self.options.declare(
            "bdf",
            default=None,
            desc="BDF object representing Nastran input file",
            recordable=False,
        )

    def setup(self):
        bdf = self.options["bdf"]
        xpts = get_original_nodes_coordinates(bdf)
        self.add_output(
            "x_struct0",
            distributed=True,
            val=xpts,
            shape=xpts.size,
            desc="structural node coordinates",
            tags=["mphys_coordinates"],
        )


class NastranMeshGroup(om.Group):
    """
    Group to mask the structural nodes not participating to the load and displacement transfer and to output the coordinates of the remaining nodes.
    """
    def initialize(self):
        self.options.declare(
            "solver",
            default=None,
            desc="The NastranModel object holding the BDF object and the list of nodes participating in the load & displacement transfer.",
            recordable=False,
        )

    def setup(self):
        bdf = self.options["solver"].bdf
        transfer_nodes_ids = self.options["solver"].transfer_nodes_ids
        self.add_subsystem("fea_mesh", NastranMesh(bdf=bdf))
        
        # Create input and output mask components
        no_nodes = len(bdf.nodes)
        no_transfer_nodes = len(transfer_nodes_ids)
        mask_input = MaskedVariableDescription(
            "x_struct0", shape=no_nodes * 3, tags=["mphys_coordinates"]
        )
        mask_output = MaskedVariableDescription(
            "x_struct0_masked", shape=no_transfer_nodes * 3, tags=["mphys_coordinates"]
        )
        
        # Find original and masked coordinates
        node_ids = np.fromiter(bdf.nodes.keys(), dtype=int)  # extract array of node ids from the BDF file
        transfer_node_indices = np.where(np.isin(node_ids, transfer_nodes_ids))[0]  # extract indices of the nodes participating in the transfer
        mask = np.zeros([no_nodes, 3], dtype=bool)  # create a mask array with False values
        mask[:, :] = False  # set all values to False
        mask[transfer_node_indices, :] = True  # set True values for the nodes participating in the transfer
        x_original = get_original_nodes_coordinates(bdf)  # extract the original coordinates of all nodes
        x_masked = x_original[mask.flatten()]  # extract the coordinates of the nodes participating in the transfer
        
        # Create the MaskedConverter component and add it to the group
        masker = MaskedConverter(
            input=mask_input,
            output=mask_output,
            mask=mask.flatten(),
            init_output=x_masked,
            distributed=True,
        )
        self.add_subsystem(
            "masker", masker, promotes_outputs=[("x_struct0_masked", "x_struct0")]
        )

        # Connect the output of the NastranMesh component to the input of the MaskedConverter
        self.connect("fea_mesh.x_struct0", "masker.x_struct0")


# class NastranDVComp(om.ExplicitComponent):
#     # This component is inspired to TacsDVComp from the TACS builder (it doesn't really do anything in this case)
#     def initialize(self):
#         self.options.declare('bdf')

#     def setup(self):
#         no_thickness_patches = len(X_INTERP)
#         self.add_input('t_val', val=np.ones(no_thickness_patches), tags=["mphys_input"])
#         self.add_output('nastran_dvs',
#                         shape=no_thickness_patches,
#                         tags=["mphys_coupling"])
    
#     def setup_partials(self):
#         """
#         Declare partial derivatives for the component using finite difference method.
#         """
#         # Finite difference all partials
#         self.declare_partials('*', '*', method='fd', step=1e-6)

#     def compute(self, inputs, outputs):
#         bdf = self.options['bdf']
#         t_array = inputs['t_val']
#         for i, pid in enumerate(bdf.properties):
#             bdf.properties[pid].t = t_array[i]
#             bdf.properties[pid].z1 = -t_array[i]/2
#             bdf.properties[pid].z2 = t_array[i]/2
#         outputs['nastran_dvs'] = t_array


# class NastranPrecouplingGroup(om.Group):
#     def initialize(self):
#         self.options.declare(
#             "solver",
#             default=None,
#             desc="The NastranModel object holding the BDF and OP2 objects.",
#             recordable=False
#             )
#         self.options.declare(
#             "initial_dv_vals",
#             default=None,
#             desc="initial values for global design variable vector",
#             )

#     def setup(self):
#         # Promote state variables/rhs with physics-specific tag that MPhys expects
#         promotes_inputs = ["*"]

#         nastran_model = self.options["solver"]
#         initial_dv_vals = self.options["initial_dv_vals"]

#         self.add_subsystem(
#             "distributor",
#             NastranDVComp(
#                 nastran_model=nastran_model,
#                 initial_dv_vals=initial_dv_vals
#                 ),
#             promotes_inputs=promotes_inputs
#             )


class NastranSolver(om.ExplicitComponent):
    """
    Component to evaluate run a Nastran analysis based on the defined bdf object.

    Attributes
    ----------
    options : dict
        A dictionary of options for the component.

    Methods
    -------
    initialize()
        Declare options for the component.
    setup()
        Define the component's inputs and outputs.
    setup_partials()
        Declare partial derivatives for the component.
    compute(inputs, outputs, discrete_inputs, discrete_outputs)
        Run SOL 105 and calculate output functions.
    """

    def initialize(self):
        self.options.declare('solver')

    def setup(self):
        # Assign component options
        self.solver = self.options['solver']
        # Define inputs and outputs
        self.add_input('dv_struct', shape_by_conn=True, tags=['mphys_input'])
        self.add_input('x_struct0', shape_by_conn=True, tags=['mphys_coordinates'])
        self.add_input('f_struct', shape_by_conn=True, tags=['mphys_coupling'])
        self.add_output('u_struct', np.zeros(6*len(self.options['solver'].bdf.nodes)), tags=['mphys_coupling'])

    def compute(self, inputs, outputs):
        """
        Assign wall thickness value, run SOL 106 and calculate output functions.

        Parameters
        ----------
        inputs : dict
            Dictionary containing the input values.
        outputs : dict
            Dictionary containing the output values.
        discrete_inputs : dict
            Dictionary containing the discrete input values.
        discrete_outputs : dict
            Dictionary containing the discrete output values.
        """
        # Assign component options
        solver = self.options['solver']
        bdf = solver.bdf
        transfer_nodes_ids = solver.transfer_nodes_ids
        analysis_directory_path = solver.analysis_directory_path
        input_name = solver.input_name
        run_flag = solver.run_flag
        
        # Assign design variables (wall thickness)
        t_array = inputs['dv_struct']
        for i, pid in enumerate(bdf.properties):
            bdf.properties[pid].t = t_array[i]
            bdf.properties[pid].z1 = -t_array[i]/2
            bdf.properties[pid].z2 = t_array[i]/2
        
        # Create BDF file with applied forces
        force_bdf = BDF(debug=None)
        f_array = inputs['f_struct']  # extract array of forces from the input
        f_array = f_array.reshape(-1, 6)  # reshape array to have 6 columns, as MELD outputs 3 forces and 3 moments
        for i, nid in enumerate(transfer_nodes_ids):
            f_magnitude = np.linalg.norm(f_array[i, 0:3])
            if f_magnitude != 0:
                f_direction = f_array[i, 0:3]/f_magnitude
                force_bdf.add_force(sid=FORCE_SET_ID, node=nid, mag=f_magnitude, xyz=f_direction)
        force_bdf.write_bdf(os.path.join(analysis_directory_path, AERO_FORCES_FILE), is_double=True)  # write bdf file with double precision
        
        # Run analysis
        pynastran_utils.run_analysis(directory_path=analysis_directory_path, bdf=bdf, filename=input_name, run_flag=run_flag)
        
        # Read op2 file and store OP2 object in solver
        op2_filepath = os.path.join(analysis_directory_path, input_name + '.op2')
        solver.op2 = read_op2(op2_filename=op2_filepath, load_geometry=True, debug=None)
        
        # Read displacements and assign to output
        displacements = solver.op2.displacements[FIRST_SUBCASE_ID].data[-1, :, :]
        outputs['u_struct'] = displacements.flatten()


class NastranMass(om.ExplicitComponent):
    def initialize(self):
        self.options.declare('solver')

    def setup(self):
        self.solver = self.options['solver']
        
        self.add_input('dv_struct', shape_by_conn=True, tags=['mphys_input'])
        self.add_input('x_struct0', shape_by_conn=True, tags = ['mphys_coordinates'])
        self.add_output('mass', tags=['mphys_result'])
    
    def setup_partials(self):
        """
        Declare partial derivatives for the component using finite difference method.
        """
        # Finite difference all partials
        self.declare_partials('*', '*', method='fd', step=1e-6)

    def compute(self, inputs, outputs):
        outputs['mass'] = mass_properties(self.solver.bdf)[0]


class NastranFunctions(om.ExplicitComponent):
    def initialize(self):
        self.options.declare('solver')

    def setup(self):
        self.solver = self.options['solver']
        
        self.add_input('dv_struct', shape_by_conn=True, tags=['mphys_input'])
        self.add_input('x_struct0', shape_by_conn=True, tags = ['mphys_coordinates'])
        self.add_input('yield_stress', 0., tags=['mphys_input'])
        
        self.add_output('ks_stress', tags=['mphys_result'])
        if self.solver.bdf.sol == 105:
            self.add_output('ks_buckling', tags=['mphys_result'])
        elif self.solver.bdf.sol == 106:
            self.add_output('ks_stability', tags=['mphys_result'])
            self.add_output('applied_load', tags=['mphys_result'])
        else:
            raise ValueError("Invalid solution sequence number. Must be 105 or 106.")
    
    def setup_partials(self):
        """
        Declare partial derivatives for the component using finite difference method.
        """
        # Finite difference all partials
        self.declare_partials('*', '*', method='fd', step=1e-6)

    def compute(self, inputs, outputs):
        # Calculate output functions for SOL 105
        if self.solver.bdf.sol == 105:
            # Aggregate buckling load factors with KS function
            outputs['ks_buckling'] = compute_ks_function(
                np.array(self.solver.op2.eigenvectors[SECOND_SUBCASE_ID].eigrs), lower_flag=True, upper=1.)  # buckling load factor must be greater than 1 for the structure not to buckle
            
            # Aggregate von Mises stresses with KS function
            stresses = self.solver.op2.op2_results.stress.cquad4_stress[FIRST_SUBCASE_ID].data[0, :, 7]  # von Mises stress is in the 8th column of the stress array
            outputs['ks_stress'] = compute_ks_function(stresses, upper=inputs['yield_stress'])  # von Mises stress must be less than yield stress for the material not to yield
        
        # Calculate output functions for SOL 106
        elif self.solver.bdf.sol == 106:
            # Read eigenvalues of tangent stiffness matrix from f06 file and aggregate with KS function
            f06_filepath = os.path.join(self.solver.analysis_directory_path, self.solver.input_name + '.f06')  # path to .f06 file
            eigenvalues = pynastran_utils.read_kllrh_lowest_eigenvalues_from_f06(f06_filepath)  # read eigenvalues from f06 files
            outputs['ks_stability'] = compute_ks_function(eigenvalues[~np.isnan(eigenvalues)].flatten()*1e3, lower_flag=True)  # nan values are discarded and eigenvalues are converted from N/mm to N/m
            
            # Aggregate nonlinear von Mises stresses with KS function
            stresses = self.solver.op2.nonlinear_cquad4_stress[FIRST_SUBCASE_ID].data[-1, :, 5]
            outputs['ks_stress'] = compute_ks_function(stresses, upper=inputs['yield_stress'])  # von Mises stress must be less than yield stress for the material not to yield
            
            # Output final load step
            load_steps, _, _ = pynastran_utils.read_load_displacement_history_from_op2(op2=self.solver.op2)
            outputs['applied_load'] = load_steps[FIRST_SUBCASE_ID][-1]
            
        # Raise error if solution sequence number is invalid
        else:
            raise ValueError("Invalid solution sequence number. Must be 105 or 106.")


class NastranCouplingGroup(om.Group):
    def initialize(self):
        self.options.declare('solver')

    def setup(self):
        self.add_subsystem('solver', NastranSolver(
            solver=self.options['solver']), promotes=['*'])


class NastranPostcouplingGroup(om.Group):
    def initialize(self):
        self.options.declare('solver')

    def setup(self):
        self.add_subsystem('struct_mass', NastranMass(solver=self.options['solver']), promotes=['*'])

        self.add_subsystem('struct_function', NastranFunctions(solver=self.options['solver']), promotes=['*'])


class NastranBuilder(Builder):
    def __init__(self, bdf, transfer_nodes_ids, analysis_directory_path, input_name, run_flag=True):
        """
        Initialize the builder with the Nastran model and analysis settings.
        """
        self.bdf = bdf
        self.transfer_nodes_ids = transfer_nodes_ids
        self.analysis_directory_path = analysis_directory_path
        self.input_name = input_name
        self.run_flag = run_flag
    
    def initialize(self, comm=MPI.COMM_WORLD):
        """
        Initialize the builder with the MPI communicator.
        """
        self.solver = NastranModel(
            bdf=self.bdf,
            transfer_nodes_ids=self.transfer_nodes_ids,
            analysis_directory_path=self.analysis_directory_path,
            input_name=self.input_name,
            run_flag=self.run_flag,
            comm=comm)

    def get_mesh_coordinate_subsystem(self, scenario_name=None):
        """
        The subsystem that contains the subsystem that will return the mesh
        coordinates

        Parameters
        ----------
        scenario_name : str, optional
            The name of the scenario calling the builder.

        Returns
        -------
        mesh : :class:`~openmdao.api.Component` or :class:`~openmdao.api.Group`
            The openmdao subsystem that has an output of coordinates.
        """
        return NastranMeshGroup(solver=self.solver)
    
    # def get_pre_coupling_subsystem(self, scenario_name=None):
    #     """
    #     Define any pre-processing steps after the structural analysis.
    #     """
    #     return NastranPrecouplingGroup(solver=self.solver)

    def get_coupling_group_subsystem(self, scenario_name=None):
        """
        Return the coupling group subsystem that performs the Nastran SOL 106 analysis.
        """
        return NastranCouplingGroup(solver=self.solver)

    def get_post_coupling_subsystem(self, scenario_name=None):
        """
        Define any post-processing steps after the structural analysis.
        """
        return NastranPostcouplingGroup(solver=self.solver)

    def get_number_of_nodes(self):
        """
        Return the number of nodes participating to the load and displacement transfer.
        """
        no_transfer_nodes = len(self.solver.transfer_nodes_ids)
        return no_transfer_nodes

    def get_ndof(self):
        """
        Return the number of degrees of freedom per node, equal to 6 (3 translations and 3 rotations).
        """
        return 6
