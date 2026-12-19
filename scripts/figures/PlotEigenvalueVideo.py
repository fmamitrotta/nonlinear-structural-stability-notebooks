from matplotlib.lines import Line2D  # class holding the list of markers
import tol_colors as tc  # package for colorblind-friendly colors
import tkinter as tk
from tkinter import filedialog
from pyNastran.op2.op2 import read_op2
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import FancyArrowPatch
from resources import pynastran_utils, plot_utils
import os
import numpy as np
from mpl_toolkits.mplot3d import proj3d


# Constants
FIRST_SUBCASE_ID = 1
Z_COMPONENT_INDEX = 2
W = 3.41e3  # [mm] box beam width
H = 0.77e3  # [mm] box beam height
MARKERS = list(Line2D.markers.keys())[2:]  # list of marker characters
plt.rc(
    "axes", prop_cycle=plt.cycler("color", list(tc.tol_cset("bright")))
)  # set default color cycle to TOL bright
COLORS = plt.rcParams["axes.prop_cycle"].by_key()[
    "color"
]  # retrieve list with succession of standard matplotlib colors
UNSTABLE_COLOR = COLORS[1]  # red
GLASS_CEILING_COLOR = COLORS[2]  # green
del COLORS[1:3]  # delete green and red from list of colors
AMPLIFICATION_FACTOR = 50  # amplification factor for deformation plot
LENGTH_SCALE_FACTOR = 1e-3  # scale factor for length units
REFERENCE_LOAD = 12517.0  # [N] reference load
MONITOR_NODE_ID = 455  # node id of monitored node
X_LABEL = "$P/P_{\mathrm{SOL\,105}}$"  # y-axis label for load-displacement plot
NONDIMENSIONAL_LINEAR_BUCKLING_LOAD = 1.0  # nondimensional linear buckling load

# Choose and read op2 file
root = tk.Tk()
root.withdraw()
op2_filepath = filedialog.askopenfilename(filetypes=[("OP2 files", "*.op2")])
op2 = read_op2(op2_filename=op2_filepath, load_geometry=True, debug=None)

# Read load history
_, loads, _ = pynastran_utils.read_load_displacement_history_from_op2(
    op2=op2
)
nondimensional_loads = loads[FIRST_SUBCASE_ID][:, Z_COMPONENT_INDEX] / REFERENCE_LOAD

# Read eigenvalues from f06 file
f06_path = os.path.splitext(op2_filepath)[0] + ".f06"  # path to .f06 file
eigenvalues = pynastran_utils.read_kllrh_lowest_eigenvalues_from_f06(f06_path)

# Initialize figure and axes
fig, ax = plt.subplots(
    figsize=plt.figaspect(9 / 16)
)  # set up figure twice as wide as it is tall

# Plot full eigenvalue diagram
plot_utils.plot_eigenvalue_diagram(
    loads=nondimensional_loads,
    eigenvalues=eigenvalues,
    axes=ax
)

# Find axes limits and clear axes
x_min, x_max = ax.get_xlim()
y_min, y_max = ax.get_ylim()
ax.clear()
ax.set_xlim(x_min, x_max)
ax.set_ylim(y_min, y_max)

# Re-initialize plot
ax.set_xlabel(X_LABEL)
ax.set_ylabel("$\lambda$, N/m")
ax.grid(visible=True)  # show grid

# Adjust layout
fig.tight_layout()
# fig.subplots_adjust(left=0.1, right=0.95, top=0.95, bottom=0.1)


# Create update function for animation
def update(load_index):
    global cbar
    load_step = load_index + 1  # convert 0-based index to 1-based index
    # Clear and update load-displacement plot
    ax.clear()
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    plot_utils.plot_eigenvalue_diagram(
        loads=nondimensional_loads[:load_step],
        eigenvalues=eigenvalues[:, :load_step],
        axes=ax
    )
    ax.set_xlabel(X_LABEL)
    ax.set_ylabel("$\lambda$, N/m")
    ax.grid(visible=True)


# Create animation
ani = animation.FuncAnimation(fig, update, frames=len(nondimensional_loads))

# Show animation
# plt.show()

# Save
ani.save(
    filename=os.path.splitext(op2_filepath)[0] + "_eigenvalues.mp4",
    writer="ffmpeg",
    fps=12,
    dpi=200,
)
