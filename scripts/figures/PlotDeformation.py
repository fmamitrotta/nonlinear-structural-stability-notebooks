from pyNastran.op2.op2 import read_op2
from resources import pynastran_utils
import numpy as np
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import filedialog


# Define function to adjust axes ticks and labels' position
def adjust_3d_plot(axes, colorbar=None):
    axes.locator_params(axis="x", nbins=3)  # set number of ticks of x-axis
    axes.locator_params(axis="z", nbins=2)  # set number of ticks of z-axis
    axes.tick_params(axis="y", which="major", pad=20)  # adjust position of ticks' label of y-axis
    axes.tick_params(axis="z", which="major", pad=6)  # adjust position of ticks' label of z-axis
    axes.yaxis.labelpad = 70  # adjust position of y-axis's label
    axes.zaxis.labelpad = 10  # adjust position of z-axis's label
    if colorbar is not None:
        colorbar.ax.set_position(colorbar.ax.get_position().shrunk(1.0, .66))  # decrease colorbar size
        colorbar.ax.set_position(colorbar.ax.get_position().translated(-.05, .14))  # move colorbar upwards


# Choose and read op2 file
root = tk.Tk()
root.withdraw()
op2_filepath = filedialog.askopenfilename()
op2_output = read_op2(op2_filename=op2_filepath, load_geometry=True, debug=None)

# Plot final deformation
amplification_factor = 70
fig, ax, cbar = pynastran_utils.plot_static_deformation(op2_object=op2_output, displacement_component='rx', unit_scale_factor=1e-3,
                                                        length_unit='m', displacement_amplification_factor=amplification_factor, colormap='sunset')
adjust_3d_plot(ax, cbar)
plt.axis('off')
plt.show()

# Save figure
# fig.savefig('final_deformation.png', bbox_inches='tight', pad_inches=0., dpi=500)
