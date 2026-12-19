import tkinter as tk
from tkinter import filedialog
from pyNastran.op2.op2 import read_op2
from resources import pynastran_utils
import numpy as np
import matplotlib.pyplot as plt


# Choose and read op2 file
root = tk.Tk()
root.withdraw()
op2_filepath = filedialog.askopenfilename()
op2_output = read_op2(op2_filename=op2_filepath, load_geometry=True, debug=None)

# Plot load-displacement diagram
sol_105_buckling_load = 9825
displacement_node_id = 14000
l = 29.38*1e3
component_index = 2
plt.rcParams['figure.dpi'] = 130
_, applied_loads, tip_displacements = pynastran_utils.read_load_displacement_history_from_op2(op2_object=op2_output, displacement_node_id=displacement_node_id)  # read load and displacement history
load_history = np.concatenate([applied_loads[subcase_id][:, component_index] for subcase_id in applied_loads])
displacement_history = np.concatenate([tip_displacements[subcase_id][:, component_index] for subcase_id in tip_displacements])
_, ax = plt.subplots()
ax.plot(displacement_history/l, load_history/sol_105_buckling_load, 'o')
plt.xlabel('$u_{z, tip}/l$')
plt.ylabel('$P/P_{design}$')
plt.grid()
plt.show()
