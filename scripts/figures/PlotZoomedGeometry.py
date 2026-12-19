import tkinter as tk
from tkinter import filedialog
import tecplot as tp
from tecplot.constant import PlotType, Color, ExportRegion, Palette, PrintRenderType, EPSPreviewImage, AxisMode


# Choose op2 file
root = tk.Tk()
root.withdraw()
op2_filepath = filedialog.askopenfilename()

# Ensure the file path is in the correct format for the macro command
op2_filepath = op2_filepath.replace('\\', '\\\\')

# Create new layout and get active frame
layout = tp.new_layout()
frame = tp.active_frame()

# Load data from op2 file
tp.macro.execute_command(f"""$!ReadDataSet  '\"StandardSyntax\" \"1.0\" \"FEALoaderVersion\" \"66051\" \"FILENAME_File\" 
                         \"{op2_filepath}\" \"AutoAssignStrandIDs\" \"Yes\"' DataSetReader = 'MSC/NASTRAN Output2 (FEA)'""")
dataset = frame.dataset

# Enable 3D cartesian plot
frame.plot_type=PlotType.Cartesian3D

# Set scale factor of z-axis
plot = frame.plot()
plot.axes.axis_mode=AxisMode.XYZDependent
plot.axes.xz_ratio=1

# Hide shade and show mesh
plot.show_shade=True
plot.show_mesh=True

# Change mesh line thickness
plot.fieldmaps(0).mesh.line_thickness=0.05

# Change view anlge
plot.view.theta=-30

# Remove frame border and change height
plot.frame.show_border=False

# Zoom into root
plot.view.zoom(xmin=-7500,
    xmax=-6500,
    ymin=-6500,
    ymax=-5500)

# Change magnification
plot.view.magnification=5.

# Change position of orientation axis
plot.axes.orientation_axis.position=(86, 6)

# Hide orientation axis
plot.axes.orientation_axis.show=True

# Delete zone
dataset.delete_zones([0])

# Export plot to EPS
folder_path = 'C:\\Users\\qa21944\\Github\\phd-jupyter-notebooks\\notebooks\\analyses\\ICAS_2024\\'
filename = 'CurvedSkin'
# tp.export.save_eps(folder_path + filename + '.eps',,
#     region=ExportRegion.CurrentFrame,
#     palette=Palette.Color,
#     force_extra_3d_sorting=False,
#     render_type=PrintRenderType.Vector,
#     extra_precision=0,
#     preview_type=EPSPreviewImage.TIFF,
#     preview_width=128,
#     preview_height=128,
#     preview_gray_scale_depth=0)
tp.export.save_png(folder_path + filename + '.png', width=1500, supersample=3,
                    region=ExportRegion.AllFrames)
