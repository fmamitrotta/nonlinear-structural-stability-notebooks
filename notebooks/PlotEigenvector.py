from pyNastran.op2.op2 import read_op2
from resources import pynastran_utils
import numpy as np
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import filedialog


# Choose and read op2 file
root = tk.Tk()
root.withdraw()
op2_filepath = filedialog.askopenfilename()
op2_output = read_op2(op2_filename=op2_filepath, load_geometry=True, debug=None)

# Define function to save nice plot
plt.rcParams['figure.dpi'] = 140
def save_3d_plot(axes, colorbar, figure, filename):
    axes.locator_params(axis="x", nbins=3)  # set number of ticks of x-axis
    axes.locator_params(axis="z", nbins=2)  # set number of ticks of z-axis
    axes.tick_params(axis="y", which="major", pad=20)  # adjust position of ticks' label of y-axis
    axes.tick_params(axis="z", which="major", pad=6)  # adjust position of ticks' label of z-axis
    axes.yaxis.labelpad = 80  # adjust position of y-axis's label
    axes.zaxis.labelpad = 10  # adjust position of z-axis's label
    colorbar.ax.set_position(colorbar.ax.get_position().shrunk(1.0, .66))  # decrease colorbar size
    colorbar.ax.set_position(colorbar.ax.get_position().translated(-.05, .14))  # move colorbar upwards
    plt.show()
    figure.savefig(filename + '.png', format='png', bbox_inches='tight', pad_inches=0)

# Plot eigenvector
mode_numbers = [1, 2, 3, -2]
for mode_number in mode_numbers:
    fig, ax, cbar = pynastran_utils.plot_buckling_mode(op2_object=op2_output, subcase_id=(1, 8, 1, 0, 0, '', ''),
                                                   mode_number=mode_number, displacement_amplification_factor=20,
                                                   length_unit='m', unit_scale_factor=1e-3,
                                                   displacement_component='tz', colormap='sunset')
    save_3d_plot(axes=ax, colorbar=cbar, figure=fig, filename=f"Mode{mode_number:d}")
