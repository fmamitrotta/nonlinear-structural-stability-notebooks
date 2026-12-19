import os
from pyNastran.op2.op2 import read_op2
from resources import pynastran_utils, plot_utils
import numpy as np
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import filedialog

# Choose and read op2 file
root = tk.Tk()
root.withdraw()
op2_filepath = filedialog.askopenfilename(filetypes=[("Nastran op2 files", ".op2")])
sol_106_op2 = read_op2(op2_filename=op2_filepath, load_geometry=False, debug=None)

# Read applied loads from op2 file
_, applied_loads, _ = pynastran_utils.read_load_displacement_history_from_op2(op2=sol_106_op2)

# Read eigenvalues from f06 file
f06_path = os.path.splitext(op2_filepath)[0] + ".f06"  # path to .f06 file
eigenvalues = pynastran_utils.read_kllrh_lowest_eigenvalues_from_f06(f06_path)

# Plot lowest eigenvalues vs applied load
reference_load = 39823.
plt.rcParams['figure.dpi'] = 130
plt.rcParams.update({'font.size': 14})

# Plot eigenvalues vs applied load
_, ax = plt.subplots()
nondimensional_loads = applied_loads[1][:, 2]/reference_load
plot_utils.plot_eigenvalue_diagram(ax, nondimensional_loads, eigenvalues*1e3)
ax.set_ylabel("$\lambda$, N/m")
ax.set_xlabel("$P/P_\mathrm{design}$")
ax.grid(visible=True)
plt.show()

# fig.savefig('OptimizedEigenvalueDiagramZoomed.eps', format='eps', bbox_inches='tight', pad_inches=0)
