import tkinter as tk
from tkinter import filedialog
import tecplot as tp
from tecplot.constant import (
    PlotType,
    Color,
    ExportRegion,
    Palette,
    PrintRenderType,
    EPSPreviewImage,
    AxisMode,
)


# Set path to save plot
save_path = r"C:\Users\qa21944\OneDrive - University of Bristol\Documents\Thesis\Chapters\Introduction\include\\"
filename = "DistributedLoad"

# Choose op2 file
root = tk.Tk()
root.withdraw()
op2_filepath = filedialog.askopenfilename()

# Ensure the file path is in the correct format for the macro command
op2_filepath = op2_filepath.replace("\\", "\\\\")

# Create new layout and get active frame
layout = tp.new_layout()
frame = tp.active_frame()

# Load data from op2 file
tp.macro.execute_command(
    f"""$!ReadDataSet  '\"StandardSyntax\" \"1.0\" \"FEALoaderVersion\" \"66051\" \"FILENAME_File\" 
                         \"{op2_filepath}\" \"AutoAssignStrandIDs\" \"Yes\"' DataSetReader = 'MSC/NASTRAN Output2 (FEA)'"""
)
dataset = frame.dataset

# Enable 3D cartesian plot
frame.plot_type = PlotType.Cartesian3D

# Set scale factor of z-axis
plot = frame.plot()
plot.axes.axis_mode = AxisMode.XYZDependent
plot.axes.xz_ratio = 1

# Hide shade and show mesh
plot.show_mesh = True
plot.show_shade = True  # False to hide shade
plot.fieldmaps(0).shade.color=Color.White  # Change shade color to white

# Change mesh line thickness
plot.fieldmaps(0).mesh.line_thickness = 0.01

# Set up vector components and show vector
plot.vector.u_variable = dataset.variable("X External Force")
plot.vector.v_variable = dataset.variable("Y External Force")
plot.vector.w_variable = dataset.variable("Z External Force")
plot.show_vector = True

# Change vector color, thickness, and lenght
plot.fieldmaps(0).vector.color = Color.Custom6
plot.fieldmaps(0).vector.line_thickness = (
    0.5  # use 0.3 for distributed non-follower forces and 0.5 for non-follower forces applied to load reference axis
)
plot.vector.relative_length = 400.  # use 350. for distributed non-follower forces and 1. for non-follower forces applied to load reference axis

# Increase arrowhead size
plot.vector.size_arrowhead_by_fraction = True
plot.vector.arrowhead_fraction = 0.4

# Set vector spacing (do not use for non-follower forces applied to load reference axis)
plot.vector.use_even_spacing = True
plot.vector.even_spacing.x = 850  # 500
plot.vector.even_spacing.y = 850  # 500
plot.vector.even_spacing.z = 250  # 250

# Change view anlge
plot.view.psi = 60
plot.view.theta = -60  # -30

# Remove frame border and change height
plot.frame.show_border = False

# Fit view
plot.view.fit(consider_blanking=True)

# Change magnification
plot.view.magnification = 1.2

# Change position of orientation axis
plot.axes.orientation_axis.position = (85, 5)

# Hide orientation axis
plot.axes.orientation_axis.show = False

# Delete zone
dataset.delete_zones([0])

# Export plot to EPS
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

# Export plot to PNG
tp.export.save_png(
    save_path + filename + ".png",
    width=1500,
    supersample=3,
    region=ExportRegion.AllFrames,
)
