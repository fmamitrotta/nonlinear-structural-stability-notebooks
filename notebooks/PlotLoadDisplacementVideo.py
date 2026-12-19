"""Generate a side-by-side load-displacement + 3D-deformation video for a
SOL 106 nonlinear analysis of a wingbox structure.

Workflow
--------
1.  The user selects two OP2 files via GUI dialogs:

    - A SOL 105 linear-buckling result, used to derive:
        * the reference load  P_ref = |eigr * sum(F_z)|, where ``eigr`` is the
          lowest eigenvalue (buckling load factor) and ``F_z`` is the total
          applied load in the z-direction.
        * the *monitor node*, i.e. the node with the largest translational
          displacement magnitude in the first buckling eigenvector.  This node
          is tracked in the load-displacement diagram.

    - A SOL 106 nonlinear result providing:
        * the load and displacement history at every converged increment.
        * the displacement field at every increment, used to animate the
          deformed wingbox.

2.  The script auto-detects the wingbox geometry (width, height, span) by
    scanning the node coordinates in the nonlinear OP2 file.

3.  A ``matplotlib`` figure with two subplots is constructed **once**:
    - Left: a 2D nondimensional load-displacement diagram that grows
      increment by increment, colour-coded for structural stability.
    - Right: a 3D view of the deformed wingbox zoomed on the root, coloured
      by the chosen displacement component.

4.  ``FuncAnimation`` advances the animation frame by frame.  Only the
    data-dependent parts of the artists are updated per frame (no axis
    clears), which substantially reduces the time needed to generate the
    video compared with a naive clear-and-replot approach.

Configuration
-------------
All user-facing settings are defined as module-level constants immediately
below the imports.  Typical settings to adjust:

- ``DISPLACEMENT_COMPONENT`` – which DOF colours the 3D deformation.
- ``SPAN_VISIBLE_FRACTION`` – how much of the span is visible in the 3D view.
- ``DPI`` / ``FPS`` – video resolution and frame rate.

Output
------
The video is saved as an MP4 file next to the nonlinear OP2 file, using
``ffmpeg`` as the encoder.  ``ffmpeg`` must be available on the system PATH.
"""

import os
import tkinter as tk
from tkinter import filedialog

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
import tol_colors as tc
from matplotlib.lines import Line2D
from pyNastran.op2.op2 import read_op2

from resources import plot_utils, pynastran_utils


# =============================================================================
# User-configurable settings
# =============================================================================

# --- Deformation visualisation ---
# Amplification factor applied to the displacements when rendering the 3D
# deformed shape.
AMPLIFICATION_FACTOR = 10

# Matplotlib 3D view angles.
ELEVATION_ANGLE = 30  # degrees above the horizontal plane
AZIMUTH_ANGLE = -70  # degrees around the vertical axis, positive angle corresponding to a right-handed rotation

# Conversion factor from OP2 length units to the display unit.
LENGTH_SCALE_FACTOR = 1

# String labels used in axis titles and the colourbar.
LENGTH_UNIT = "m"
ANGLE_UNIT = "deg"

# --- Video encoding ---
# Resolution in dots per inch.  200 gives publication quality; 150 is faster
# to encode and is suitable for presentations.
DPI = 150

# Target duration for the output MP4.
TARGET_VIDEO_DURATION = 5  # seconds

# --- Displacement component shown in the 3D deformation colourbar ---
# Must be one of: "magnitude", "tx", "ty", "tz", "rx", "ry", "rz".
# "rx" (rotation about x) is the default because it is the primary indicator
# of cross-section twist / buckling in a swept wingbox.
DISPLACEMENT_COMPONENT = "rx"

# --- 3D view: zoom on the wing root ---
# The fraction of the total span (y-direction) that is visible in the 3D plot.
# 0.25 means only the first quarter of the span is shown, focusing on the root
# where buckling typically initiates.
SPAN_VISIBLE_FRACTION = 0.3

# --- Nastran subcase / mode identifiers ---
# Subcase ID used for the nonlinear (SOL 106) displacement output.
FIRST_SUBCASE_ID = 1

# Expected subcase ID for the buckling result in the SOL 105 OP2 file.
# By convention the buckling subcase follows the static preload subcase, so
# its ID is typically 2.  The script falls back to the first available key if
# this ID is not found.
LINEAR_BUCKLING_SUBCASE_ID = 2

# Index of the first (lowest) buckling mode to use when selecting the monitor
# node.  1-based (1 = lowest mode).
EIGENVECTOR_NUMBER = 1

# --- Nondimensionalisation and plot labels ---
# Column index in the 6-DOF load/displacement arrays : [Fx, Fy, Fz, Mx, My, Mz].
LOAD_COMPONENT_INDEX = 2
DISPLACEMENT_COMPONENT_INDEX = 2
COMPONENT_INDEX_DICT = {0: "x", 1: "y", 2: "z"}

# Reference length used to nondimensionalise the x-axis of the load-displacement plot.
REFERENCE_LENGTH = 3.5641025641025643
REFERENCE_LENGTH_LABEL = "MAC"

# The linear buckling load, expressed in the nondimensional units of the
# y-axis (P / P_SOL105).  Used to draw the horizontal reference line.
NONDIMENSIONAL_LINEAR_BUCKLING_LOAD = 1.0

# y-axis labels for the load-displacement diagram.
Y_LABEL = r"$P/P_{\mathrm{SOL\,105}}$"

# Mapping from component name to its 0-based column index in the 6-DOF
# displacement array [ux, uy, uz, rx, ry, rz].
COMPONENT_DICT = {"tx": 0, "ty": 1, "tz": 2, "rx": 3, "ry": 4, "rz": 5}

# --- Colour and marker style ---
# Use the TOL "bright" palette for colourblind accessibility.
plt.rcParams.update({"font.size": 11, "legend.fontsize": 13, "axes.labelsize": 13})
MARKERS = list(Line2D.markers.keys())[2:]
plt.rc("axes", prop_cycle=plt.cycler("color", list(tc.tol_cset("bright"))))
COLORS = plt.rcParams["axes.prop_cycle"].by_key()["color"]

# Reserve specific colours for stable/unstable and glass-ceiling visuals, then
# remove them from the general rotation so they are not reused accidentally.
UNSTABLE_COLOR = COLORS[1]       # red – unstable segments of the curve
GLASS_CEILING_COLOR = COLORS[2]  # green – linear buckling load reference line
del COLORS[1:3]


# =============================================================================
# Helper functions
# =============================================================================


def select_op2_files():
    """Prompt the user to select the two required OP2 files via GUI dialogs.

    Two sequential file dialogs are shown:

    1. The SOL 105 linear-buckling OP2 file, used to determine the reference
       load and the monitor node.
    2. The SOL 106 nonlinear analysis OP2 file, containing the load and
       displacement history.

    Returns
    -------
    lb_path : str
        Absolute path to the linear-buckling (SOL 105) OP2 file.
    nl_path : str
        Absolute path to the nonlinear (SOL 106) OP2 file.

    Raises
    ------
    FileNotFoundError
        If either dialog is cancelled without selecting a file.
    """
    root = tk.Tk()
    root.withdraw()  # hide the empty root window

    lb_path = filedialog.askopenfilename(
        title="Select linear buckling (SOL 105) OP2 file",
        filetypes=[("OP2 files", "*.op2")],
    )
    if not lb_path:
        raise FileNotFoundError("No linear buckling OP2 file selected.")

    nl_path = filedialog.askopenfilename(
        title="Select nonlinear (SOL 106) OP2 file",
        filetypes=[("OP2 files", "*.op2")],
    )
    if not nl_path:
        raise FileNotFoundError("No nonlinear OP2 file selected.")

    return lb_path, nl_path


def extract_wingbox_dimensions(op2):
    """Derive wingbox geometry from the bounding box of all OP2 node coordinates.

    The wingbox is assumed to be axis-aligned with the global coordinate system:
    - x-direction : width  (chordwise / cross-section width)
    - y-direction : span   (root at y_min, tip at y_max)
    - z-direction : height (cross-section depth)

    All coordinates and extents are returned in the native OP2 length unit (mm).

    Parameters
    ----------
    op2 : pyNastran.op2.op2.OP2
        OP2 object with geometry loaded (``load_geometry=True``).

    Returns
    -------
    width : float
        Bounding-box extent in the x-direction (mm).
    height : float
        Bounding-box extent in the z-direction (mm).
    span : float
        Bounding-box extent in the y-direction (mm).
    x_min : float
        Minimum x coordinate among all nodes (mm).
    y_min : float
        Minimum y coordinate among all nodes (mm).
    z_min : float
        Minimum z coordinate among all nodes (mm).
    x_max : float
        Maximum x coordinate among all nodes (mm).
    y_max : float
        Maximum y coordinate among all nodes (mm).
    z_max : float
        Maximum z coordinate among all nodes (mm).
    """
    # Stack the xyz array for every node into a (N_nodes, 3) matrix.
    xyz = np.vstack([op2.nodes[nid].xyz for nid in op2.nodes])
    x_min, y_min, z_min = xyz.min(axis=0)
    x_max, y_max, z_max = xyz.max(axis=0)
    width = x_max - x_min
    height = z_max - z_min
    span = y_max - y_min
    return width, height, span, x_min, y_min, z_min, x_max, y_max, z_max


def resolve_buckling_subcase_id(lb_op2):
    """Return the subcase ID that contains the buckling eigenvectors.

    By convention in Nastran SOL 105 decks the buckling subcase is assigned
    ID 2 (subcase 1 being the static preload from which the eigenvalue problem
    is generated).  If this default ID is not present in the OP2 file, the
    function falls back to the first available eigenvectors key.

    Parameters
    ----------
    lb_op2 : pyNastran.op2.op2.OP2
        OP2 object from a linear-buckling (SOL 105) analysis.

    Returns
    -------
    subcase_id : int or tuple
        Key into ``lb_op2.eigenvectors`` for the buckling result.
    """
    if LINEAR_BUCKLING_SUBCASE_ID in lb_op2.eigenvectors:
        return LINEAR_BUCKLING_SUBCASE_ID
    # Fall back gracefully rather than raising a KeyError.
    return next(iter(lb_op2.eigenvectors))


def compute_reference_load(lb_op2):
    """Compute the linear-buckling reference load from the SOL 105 OP2.

    The reference load is defined as::

        P_ref = |eigr * sum(F_z)|

    where ``eigr`` is the eigenvalue (buckling load factor) of the first
    buckling mode and ``sum(F_z)`` is the total applied force in the global
    z-direction in the static preload subcase.

    The absolute value is taken so that ``P_ref`` is always positive,
    regardless of the sign convention used for the applied load direction.

    Parameters
    ----------
    lb_op2 : pyNastran.op2.op2.OP2
        OP2 object from a linear-buckling (SOL 105) analysis with geometry
        and load vectors loaded.

    Returns
    -------
    reference_load : float
        The linear-buckling load in the same force units as the OP2 file
        (typically Newtons).
    """
    subcase_id = resolve_buckling_subcase_id(lb_op2)

    # The eigenvalue (buckling load factor) for the first mode.
    eigr = lb_op2.eigenvectors[subcase_id].eigr

    # Sum the z-component of all applied nodal forces at load step 0 (the
    # single static load step in a SOL 105 preload subcase).
    applied_load_z = np.sum(
        lb_op2.load_vectors[FIRST_SUBCASE_ID].data[0, :, LOAD_COMPONENT_INDEX]
    )

    return float(abs(eigr * applied_load_z))


def find_critical_buckling_node(lb_op2):
    """Return the node id that experiences the largest displacement in the first buckling mode.

    The node is found by computing the Euclidean norm of the translational
    displacement components (ux, uy, uz) for every node in the first
    eigenvector of the linear-buckling analysis, then selecting the node with
    the maximum norm.  This node is used as the *monitor node* whose
    z-displacement is plotted on the x-axis of the load-displacement diagram.

    Parameters
    ----------
    lb_op2 : pyNastran.op2.op2.OP2
        OP2 object from a linear-buckling (SOL 105) analysis.

    Returns
    -------
    monitor_node_id : int
        Nastran node ID with the maximum translational displacement in the
        first buckling eigenvector.
    """
    subcase_id = resolve_buckling_subcase_id(lb_op2)

    # Shape of eigenvectors data: (n_modes, n_nodes, 6).
    # We take mode EIGENVECTOR_NUMBER (1-based) and only the translational
    # components (columns 0:3 = ux, uy, uz).
    eigenvector = lb_op2.eigenvectors[subcase_id].data[EIGENVECTOR_NUMBER - 1, :, 0:3]

    # Find the node index (row) with the largest displacement magnitude.
    idx = int(np.argmax(np.linalg.norm(eigenvector, axis=1)))

    # node_gridtype[:, 0] holds the Nastran node IDs in the same row order as
    # the eigenvector data array.
    return int(lb_op2.eigenvectors[subcase_id].node_gridtype[idx, 0])


def get_component_label(component, length_unit, angle_unit):
    """Return a LaTeX-formatted colourbar label for the chosen displacement component.

    Parameters
    ----------
    component : str
        Displacement component identifier.  Must be one of ``"magnitude"``,
        ``"tx"``, ``"ty"``, ``"tz"``, ``"rx"``, ``"ry"``, ``"rz"``.
    length_unit : str
        Length unit string appended to translational component labels (e.g.
        ``"m"`` or ``"mm"``).
    angle_unit : str
        Angle unit string appended to rotational component labels (e.g.
        ``"deg"`` or ``"rad"``).

    Returns
    -------
    label : str
        LaTeX string suitable for use as a matplotlib colourbar label.
    """
    label_dict = {
        "tx": f"$u_x$, {length_unit}",
        "ty": f"$u_y$, {length_unit}",
        "tz": f"$u_z$, {length_unit}",
        "rx": rf"$\theta_x,\,\mathrm{{{angle_unit}}}$",
        "ry": rf"$\theta_y,\,\mathrm{{{angle_unit}}}$",
        "rz": rf"$\theta_z,\,\mathrm{{{angle_unit}}}$",
        "magnitude": rf"$\|u\|$, {length_unit}",
    }
    return label_dict[component]


def build_shell_topology(op2, displacement_nodes_ids):
    """Pre-compute undeformed node coordinates and shell-element connectivity.

    This function replicates the topology setup that ``plot_utils.plot_displacements``
    performs internally, so that the same data can be reused every animation
    frame without re-traversing the element dictionary.

    Parameters
    ----------
    op2 : pyNastran.op2.op2.OP2
        OP2 object with geometry loaded.
    displacement_nodes_ids : numpy.ndarray, shape (N_nodes,)
        Ordered array of Nastran node IDs matching the row order used in the
        displacement data arrays (from ``op2.displacements[subcase].node_gridtype[:, 0]``).

    Returns
    -------
    undeformed : numpy.ndarray, shape (N_nodes, 3)
        Undeformed (x, y, z) coordinates for every node in
        ``displacement_nodes_ids`` order, converted to the display length unit
        using ``LENGTH_SCALE_FACTOR``.
    shell_node_idx : numpy.ndarray, shape (N_elements, N_corners_per_element)
        Index array mapping each shell element corner to a row in
        ``undeformed`` (and in the displacement data arrays).  Enables
        vectorised vertex lookup: ``undeformed[shell_node_idx]`` gives the
        (N_elements, N_corners, 3) vertex array expected by Poly3DCollection.

    Notes
    -----
    Only shell elements of types ``CTRIA3``, ``CQUAD4``, ``CTRIAR``, and
    ``CQUADR`` are included; beam or solid elements are ignored.
    """
    # Stack all node coordinates in the iteration order of op2.nodes.  This
    # order must match displacement_nodes_ids for the index array below to be valid.
    undeformed = (
        np.vstack([op2.nodes[nid].xyz for nid in op2.nodes]) * LENGTH_SCALE_FACTOR
    )

    # Collect the corner node ids for every shell element.  The resulting array
    # has shape (N_elements, N_corners), where N_corners is 3 for triangles and
    # 4 for quads.
    shell_node_ids = np.array(
        [
            e.node_ids
            for e in op2.elements.values()
            if e.type in ("CTRIA3", "CQUAD4", "CTRIAR", "CQUADR")
        ]
    )

    # Convert node IDs to row indices in the displacement / coordinate arrays.
    # np.searchsorted is valid here because displacement_nodes_ids is sorted.
    shell_node_idx = np.searchsorted(displacement_nodes_ids, shell_node_ids)
    return undeformed, shell_node_idx


def nodal_scalar_for_component(displacement_data_frame, component, angle_unit):
    """Extract the per-node scalar values for a single displacement component.

    For translational components this is simply the corresponding column of
    the displacement array.  For rotational components an optional unit
    conversion from radians to degrees is applied.  For ``"magnitude"`` the
    Euclidean norm of the translational components is returned.

    Parameters
    ----------
    displacement_data_frame : numpy.ndarray, shape (N_nodes, 6)
        Displacement array for a single load increment.  Columns correspond to
        [ux, uy, uz, rx, ry, rz] in the OP2 convention.
    component : str
        One of ``"magnitude"``, ``"tx"``, ``"ty"``, ``"tz"``, ``"rx"``,
        ``"ry"``, ``"rz"``.
    angle_unit : str
        ``"deg"`` to convert rotations from radians to degrees; any other
        value leaves them in radians.

    Returns
    -------
    nodal_scalar : numpy.ndarray, shape (N_nodes,)
        Per-node scalar values for the chosen component.
    """
    if component == "magnitude":
        # L2 norm of the three translational DOFs for each node.
        return np.linalg.norm(displacement_data_frame[:, :3], axis=1)

    col = COMPONENT_DICT[component]
    values = displacement_data_frame[:, col]

    # Nastran stores rotations in radians; convert if the user wants degrees.
    if component in ("rx", "ry", "rz") and angle_unit == "deg":
        values = np.rad2deg(values)

    return values


def compute_fringe(displacement_data_frame, component, angle_unit, shell_node_idx):
    """Compute the per-element averaged fringe value for colourmap colouring.

    Each shell element is assigned the mean of the chosen scalar component
    across its corner nodes.  This is the same averaging scheme used by
    ``plot_utils.plot_displacements``.

    Parameters
    ----------
    displacement_data_frame : numpy.ndarray, shape (N_nodes, 6)
        Displacement data for a single load increment.
    component : str
        Displacement component to extract (see :func:`nodal_scalar_for_component`).
    angle_unit : str
        Angle unit for rotational components (``"deg"`` or ``"rad"``).
    shell_node_idx : numpy.ndarray, shape (N_elements, N_corners)
        Index array from :func:`build_shell_topology` mapping element corners
        to rows in the displacement/coordinate arrays.

    Returns
    -------
    fringe : numpy.ndarray, shape (N_elements,)
        Element-averaged scalar values ready for colourmap mapping.
    """
    nodal = nodal_scalar_for_component(displacement_data_frame, component, angle_unit)
    # shell_node_idx selects the nodal values for each element corner;
    # the mean along axis=1 averages over corners within each element.
    return np.mean(nodal[shell_node_idx], axis=1)


def compute_global_clim(displacement_data, component, angle_unit):
    """Compute the colourbar limits over all animation frames.

    Computing fixed colour limits once ensures that the colourbar does not
    rescale between frames, making the visualisation easier to interpret.

    Parameters
    ----------
    displacement_data : numpy.ndarray, shape (N_frames, N_nodes, 6)
        Full displacement history including the prepended undeformed state.
    component : str
        Displacement component identifier (see :func:`nodal_scalar_for_component`).
    angle_unit : str
        Angle unit for rotational components (``"deg"`` or ``"rad"``).

    Returns
    -------
    vmin : float
        Minimum scalar value across all frames and all nodes.
    vmax : float
        Maximum scalar value across all frames and all nodes.
    """
    if component == "magnitude":
        # displacement_data[..., :3] has shape (N_frames, N_nodes, 3).
        scalars = np.linalg.norm(displacement_data[..., :3], axis=-1)
    else:
        col = COMPONENT_DICT[component]
        scalars = displacement_data[..., col]
        if component in ("rx", "ry", "rz") and angle_unit == "deg":
            scalars = np.rad2deg(scalars)

    return float(np.amin(scalars)), float(np.amax(scalars))


def compute_stability_segments(eigenvalues):
    """Classify equilibrium points into stability segments over the full curve.

    This function mirrors the segmentation logic inside
    ``plot_utils.plot_2d_load_displacements_stability`` and pre-computes it
    for the *complete* load path.  The results are then sliced per frame inside
    the animation update function, avoiding redundant recomputation.

    A *segment* is a maximal sequence of consecutive equilibrium points with the
    same number of negative tangent-stiffness eigenvalues.  A stable segment has
    zero negative eigenvalues; an unstable segment has one or more.

    Parameters
    ----------
    eigenvalues : numpy.ndarray, shape (N_eigenvalues, N_points)
        Sorted (ascending) eigenvalues of the tangent stiffness matrix at
        every equilibrium point, including the prepended undeformed state.
        ``eigenvalues[0, :]`` is the lowest eigenvalue at each point.

    Returns
    -------
    segments_indices_list : list of list of int
        ``segments_indices_list[i]`` contains the column indices (0-based) into
        the eigenvalues / load / displacement arrays that belong to segment *i*.
    plot_indices_list : list of list of int
        Like ``segments_indices_list`` but with the first index of the
        *following* segment appended to each entry.  This extra overlap point
        ensures that adjacent segment lines share a common endpoint and therefore
        appear visually continuous.  The last segment has no overlap.
    actual_neg_list : list of int
        ``actual_neg_list[i]`` is the estimated number of actual negative
        eigenvalues for segment *i*, computed by
        ``plot_utils.estimate_actual_negative_eigenvalues``.  A value of 0
        indicates a stable segment.

    Notes
    -----
    ``plot_utils.estimate_actual_negative_eigenvalues`` resolves ambiguity near
    segment boundaries by linearly extrapolating the lowest eigenvalue and
    comparing with a tolerance derived from the recent change in eigenvalue.
    This prevents spurious stable/unstable transitions caused by eigenvalue
    sorting artefacts at load-step boundaries.
    """
    # Detect columns where the *count* of negative eigenvalues changes.
    # np.diff applied to a boolean array gives +1 or -1 at each transition.
    change_indices = np.where(np.diff((eigenvalues < 0).sum(axis=0)))[0] + 1

    # Build a list of index ranges, one per segment.
    segments_indices_list = [
        list(range(i, j))
        for i, j in zip(
            [0] + list(change_indices),
            list(change_indices) + [eigenvalues.shape[1]],
        )
    ]

    # Count how many eigenvalues are negative at the first point of each segment.
    no_neg_eigvals_list = [
        int(np.sum(eigenvalues[:, segment[0]] < 0, axis=0))
        for segment in segments_indices_list
    ]

    # For plotting, each segment includes one extra overlap point from the next
    # segment so adjacent line objects share a visual endpoint.
    plot_indices_list = [
        indices + [indices[-1] + 1] for indices in segments_indices_list[:-1]
    ]
    plot_indices_list.append(segments_indices_list[-1])  # last segment: no overlap

    # Determine the actual stability of each segment, accounting for possible
    # sign-change artefacts at eigenvalue crossings.
    lowest_eigenvalue_row = eigenvalues[0]  # row of the smallest eigenvalue
    actual_neg_list = [no_neg_eigvals_list[0]]  # first segment: no predecessor
    actual_neg = no_neg_eigvals_list[0]
    for i in range(1, len(segments_indices_list)):
        actual_neg = plot_utils.estimate_actual_negative_eigenvalues(
            segments_indices_list,
            i,
            lowest_eigenvalue_row,
            no_neg_eigvals_list,
            actual_neg,
        )
        actual_neg_list.append(actual_neg)

    return segments_indices_list, plot_indices_list, actual_neg_list


def add_3d_coordinate_system(ax, length=1.0, origin=(0.0, 0.0, 0.0)):
    """Draw a right-handed coordinate system triad on a 3D axis.

    Three arrows of equal length are drawn along the positive x, y, and z
    directions from ``origin``, labelled ``$x$``, ``$y$``, and ``$z$``.

    Parameters
    ----------
    ax : mpl_toolkits.mplot3d.Axes3D
        The 3D axes object on which to draw the coordinate system.
    length : float, optional
        Length of each coordinate axis arrow in the axes data units.
        Default is 1.0.
    origin : tuple of float, optional
        (x, y, z) coordinates of the triad origin in axes data units.
        Default is (0, 0, 0).
    """
    ox, oy, oz = origin
    arrow_kwargs = dict(color="k", linewidth=0.5, arrow_length_ratio=0.35)
    ax.quiver(ox, oy, oz, length, 0, 0, **arrow_kwargs)
    ax.quiver(ox, oy, oz, 0, length, 0, **arrow_kwargs)
    ax.quiver(ox, oy, oz, 0, 0, length, **arrow_kwargs)

    # Labels are offset slightly beyond the arrow tip for readability.
    offset = 0.1 * length
    ax.text(ox + length + offset, oy, oz, "$x$")
    ax.text(ox, oy + length + offset, oz, "$y$")
    ax.text(ox, oy, oz + length + offset, "$z$")


def op2_displacement_nodes_ids_from(nl_op2):
    """Return the ordered node ID array for the nonlinear displacement data.

    This array defines the row ordering shared by the displacement data arrays
    and the coordinate arrays returned by :func:`build_shell_topology`.

    Parameters
    ----------
    nl_op2 : pyNastran.op2.op2.OP2
        OP2 object from the nonlinear (SOL 106) analysis.

    Returns
    -------
    node_ids : numpy.ndarray, shape (N_nodes,)
        Sorted array of Nastran node IDs in the order used by
        ``nl_op2.displacements[FIRST_SUBCASE_ID].data``.
    """
    return nl_op2.displacements[FIRST_SUBCASE_ID].node_gridtype[:, 0]


# =============================================================================
# Figure construction (runs once)
# =============================================================================


def setup_figure(
    nl_op2,
    displacement_nodes_ids,
    displacement_data,
    eigenvalues,
    nondimensional_loads,
    nondimensional_displacements,
    bounds,
    monitor_node_id,
):
    """Construct the figure and all persistent matplotlib artists.

    Every artist that does not change between animation frames is created here
    and never touched by the update closure.  Only data-dependent elements
    (segment line data, polygon vertices and colours, and marker position) are
    updated per frame, which avoids the expensive axis-clear-and-replot cycle
    of a naive animation implementation.

    Parameters
    ----------
    nl_op2 : pyNastran.op2.op2.OP2
        OP2 object from the nonlinear analysis, used for the initial
        deformation render.
    displacement_nodes_ids : numpy.ndarray, shape (N_nodes,)
        Ordered node ID array (see :func:`op2_displacement_nodes_ids_from`).
    displacement_data : numpy.ndarray, shape (N_frames, N_nodes, 6)
        Full displacement history including the prepended undeformed state at
        frame 0.
    eigenvalues : numpy.ndarray, shape (N_eigenvalues, N_frames)
        Tangent stiffness eigenvalues at every equilibrium point, with the
        first column duplicated to represent the undeformed state.
    nondimensional_loads : numpy.ndarray, shape (N_frames,)
        Applied load at each frame, nondimensionalised by the reference load.
        Element 0 is 0.0 (undeformed state).
    nondimensional_displacements : numpy.ndarray, shape (N_frames,)
        Monitor-node z-displacement at each frame, as a percentage of the
        wingbox width.  Element 0 is 0.0.
    bounds : tuple
        Output of :func:`extract_wingbox_dimensions`:
        ``(width, height, span, x_min, y_min, z_min, x_max, y_max, z_max)``
        in OP2 units.
    monitor_node_id : int
        Nastran ID of the node tracked in the load-displacement diagram.

    Returns
    -------
    static : dict
        Dictionary of persistent artist references and precomputed data
        consumed by the closure returned from :func:`make_update`.  Keys:

        ``"fig"``
            The matplotlib Figure object.
        ``"load_disp_ax"``
            The 2D load-displacement Axes.
        ``"deformation_ax"``
            The 3D deformation Axes3D.
        ``"segment_lines"``
            List of Line2D objects, one per stability segment.
        ``"plot_indices_list"``
            Precomputed segment index lists (see :func:`compute_stability_segments`).
        ``"actual_neg_list"``
            Precomputed per-segment stability indicators.
        ``"point_to_segment"``
            Integer array mapping each frame index to its segment.
        ``"polygons"``
            The ``Poly3DCollection`` representing the deformed shell mesh.
        ``"scalar_mappable"``
            The ``ScalarMappable`` used to map fringe values to colours.
        ``"monitor_artist"``
            The Line2D marker for the monitor node.
        ``"monitor_node_index"``
            Row index of the monitor node in the displacement arrays.
        ``"stability_text"``
            The figure-level Text artist showing "Stable / Unstable equilibrium".
    """
    width, height, span, x_min, y_min, z_min, x_max, y_max, z_max = bounds

    # Create a 16:9 figure with two side-by-side subplots.
    fig = plt.figure(figsize=plt.figaspect(9 / 16))
    load_disp_ax = fig.add_subplot(1, 2, 1)
    deformation_ax = fig.add_subplot(1, 2, 2, projection="3d")

    # -----------------------------------------------------------------------
    # 2D load-displacement axis
    # -----------------------------------------------------------------------
    # Plot the complete curve once to let matplotlib auto-scale the axis limits,
    # then clear it.  The persistent segment Line2D objects that will be updated
    # per frame are added afterwards.
    plot_utils.plot_2d_load_displacements_stability(
        load_disp_ax,
        nondimensional_displacements,
        nondimensional_loads,
        eigenvalues,
        MARKERS[0],
        COLORS[0],
    )
    x_min_ld, x_max_ld = load_disp_ax.get_xlim()
    y_min_ld, y_max_ld = load_disp_ax.get_ylim()
    load_disp_ax.clear()

    # Re-apply the previously determined limits so the axis does not rescale
    # as more equilibrium points are revealed during the animation.
    load_disp_ax.set_xlim(x_min_ld, x_max_ld)
    load_disp_ax.set_ylim(y_min_ld, y_max_ld)

    # Horizontal dashed-dot line marking the linear buckling load (normalised
    # to 1.0 by definition of the chosen reference load).
    load_disp_ax.axhline(
        y=NONDIMENSIONAL_LINEAR_BUCKLING_LOAD,
        color=GLASS_CEILING_COLOR,
        linestyle="-.",
    )
    load_disp_ax.set_xlabel(rf"$u_{{{COMPONENT_INDEX_DICT[DISPLACEMENT_COMPONENT_INDEX]},\,\mathrm{{{monitor_node_id}}}}}/{REFERENCE_LENGTH_LABEL}$, %")
    load_disp_ax.set_ylabel(Y_LABEL)
    load_disp_ax.grid(visible=True)

    # Pre-classify the full load path into stability segments and create one
    # empty Line2D per segment.  Each frame reveals more data points along each
    # segment by calling Line2D.set_data() — far cheaper than redrawing.
    segments_indices_list, plot_indices_list, actual_neg_list = (
        compute_stability_segments(eigenvalues)
    )
    segment_lines = []
    for neg_count in actual_neg_list:
        if neg_count == 0:
            # Stable: solid line in the primary colour.
            line = Line2D([], [], linestyle="-", marker=MARKERS[0], color=COLORS[0])
        else:
            # Unstable: dashed line in the reserved red colour.
            line = Line2D(
                [], [], linestyle="--", marker=MARKERS[0], color=UNSTABLE_COLOR
            )
        load_disp_ax.add_line(line)
        segment_lines.append(line)

    # Build a figure-level legend using proxy artists. The legend is drawn once
    # and never recreated inside the update closure.
    stable_proxy = Line2D(
        [0], [0], linestyle="-", marker=MARKERS[0], color=COLORS[0], label="Stable"
    )
    unstable_proxy = Line2D(
        [0],
        [0],
        linestyle="--",
        marker=MARKERS[0],
        color=UNSTABLE_COLOR,
        label="Unstable",
    )
    linear_buckling_proxy = Line2D(
        [0],
        [0],
        linestyle="-.",
        color=GLASS_CEILING_COLOR,
        label="Linear buckling load",
    )
    
    # Create list of handles for the legend
    handles = [stable_proxy, linear_buckling_proxy]
    
    # Add unstable proxy to the list of handles only if there is at least one unstable segment, to avoid
    # showing it in the legend when not relevant.
    if any(neg > 0 for neg in actual_neg_list):
        handles.insert(1, unstable_proxy)
        
    # Place the legend in the upper right corner of the load-displacement plot, outside the axes.
    fig.legend(
        handles=handles,
        bbox_to_anchor=(0.82, 0.97),
        frameon=False,
    )

    # -----------------------------------------------------------------------
    # 3D deformation axis
    # -----------------------------------------------------------------------
    # Compute fixed colourbar limits over *all* frames so the colour scale is
    # consistent throughout the video.
    vmin, vmax = compute_global_clim(
        displacement_data, DISPLACEMENT_COMPONENT, ANGLE_UNIT
    )

    # Render the initial (undeformed) state.  This call also creates the
    # Poly3DCollection that will be updated in place each frame.
    _, _, scalar_mappable = plot_utils.plot_displacements(
        op2=nl_op2,
        displacement_data=displacement_data[0, :, :].copy(),
        displacement_nodes_ids=displacement_nodes_ids,
        axes=deformation_ax,
        displacement_component=DISPLACEMENT_COMPONENT,
        displacement_unit_scale_factor=LENGTH_SCALE_FACTOR,
        coordinate_unit_scale_factor=LENGTH_SCALE_FACTOR,
        displacement_amplification_factor=AMPLIFICATION_FACTOR,
        colormap="sunset",
        length_unit=LENGTH_UNIT,
        angle_unit=ANGLE_UNIT,
        clim=(vmin, vmax),
    )
    fig.colorbar(
        mappable=scalar_mappable,
        ax=deformation_ax,
        label=get_component_label(DISPLACEMENT_COMPONENT, LENGTH_UNIT, ANGLE_UNIT),
    )

    # Grab the Poly3DCollection that plot_displacements just added.  It is the
    # only collection on this axis at this point.
    polygons = deformation_ax.collections[0]

    # Zoom in on the root region.  The x/z limits span the full cross-section;
    # the y limit shows SPAN_VISIBLE_FRACTION of the total span starting from
    # the root (y_min).
    deformation_ax.set_xlim(
        (x_min + SPAN_VISIBLE_FRACTION * width*0.4) * LENGTH_SCALE_FACTOR,
        (x_min + SPAN_VISIBLE_FRACTION * width) * LENGTH_SCALE_FACTOR
    )
    deformation_ax.set_ylim(
        y_min * LENGTH_SCALE_FACTOR,
        (y_min + SPAN_VISIBLE_FRACTION * span) * LENGTH_SCALE_FACTOR,
    )
    deformation_ax.set_zlim((z_min + z_max)/2 * LENGTH_SCALE_FACTOR, z_max * LENGTH_SCALE_FACTOR)
    deformation_ax.set_aspect("equal", "box")
    deformation_ax.axis("off")
    deformation_ax.view_init(ELEVATION_ANGLE, AZIMUTH_ANGLE)

    # Place the coordinate triad below and slightly beyond the far corner of
    # the visible region.  The origin is expressed relative to the actual
    # geometry bounds to remain valid for different box-beam sizes.
    coord_origin = (
        (x_min + SPAN_VISIBLE_FRACTION * width*1.5) * LENGTH_SCALE_FACTOR,
        y_min * LENGTH_SCALE_FACTOR,
        (z_min + z_max)/2 * LENGTH_SCALE_FACTOR,
    )
    add_3d_coordinate_system(deformation_ax, 0.5, coord_origin)

    # -----------------------------------------------------------------------
    # Monitor-node marker
    # -----------------------------------------------------------------------
    # np.searchsorted is safe here because displacement_nodes_ids is sorted.
    monitor_node_index = int(np.searchsorted(displacement_nodes_ids, monitor_node_id))

    # Position of the monitor node at the initial (undeformed) state.
    node_xyz0 = (
        nl_op2.nodes[monitor_node_id].xyz * LENGTH_SCALE_FACTOR
        + displacement_data[0, monitor_node_index, 0:3]
        * LENGTH_SCALE_FACTOR
        * AMPLIFICATION_FACTOR
    )
    # Create the marker once; its position is updated each frame via set_data_3d.
    (monitor_artist,) = deformation_ax.plot(
        [node_xyz0[0]],
        [node_xyz0[1]],
        [node_xyz0[2]],
        "kx",
        label=f"Node {monitor_node_id:d}",
        zorder=6,
    )
    deformation_ax.legend(bbox_to_anchor=(0.8, 0.1))

    # -----------------------------------------------------------------------
    # Static text annotations
    # -----------------------------------------------------------------------
    # The stability label changes text/colour each frame; the amplification
    # note is truly static.
    stability_text = fig.text(0.525, 0.14, "Stable equilibrium", color=COLORS[0])
    fig.text(0.525, 0.1, f"Displacements amplified by a factor {AMPLIFICATION_FACTOR}")

    fig.tight_layout()
    fig.subplots_adjust(left=0.1, right=0.95, top=0.95, bottom=0.1)

    # -----------------------------------------------------------------------
    # Pre-build frame-to-segment lookup for the stability text
    # -----------------------------------------------------------------------
    # For each frame index (column in the eigenvalues array) record which
    # segment it belongs to.  This allows O(1) lookup inside the update closure.
    point_to_segment = np.empty(eigenvalues.shape[1], dtype=int)
    for seg_idx, segment in enumerate(segments_indices_list):
        for p in segment:
            point_to_segment[p] = seg_idx

    return {
        "fig": fig,
        "load_disp_ax": load_disp_ax,
        "deformation_ax": deformation_ax,
        "segment_lines": segment_lines,
        "plot_indices_list": plot_indices_list,
        "actual_neg_list": actual_neg_list,
        "point_to_segment": point_to_segment,
        "polygons": polygons,
        "scalar_mappable": scalar_mappable,
        "monitor_artist": monitor_artist,
        "monitor_node_index": monitor_node_index,
        "stability_text": stability_text,
    }


# =============================================================================
# Per-frame update (runs once per animation frame)
# =============================================================================


def make_update(static, nl_op2, displacement_data, monitor_node_id):
    """Return the ``FuncAnimation`` update closure.

    The closure updates only the data-dependent parts of the figure:

    - The 2D load-displacement segment lines (via ``Line2D.set_data``).
    - The stability text label and colour.
    - The 3D deformation polygon vertices and face colours (via
      ``Poly3DCollection.set_verts`` / ``set_facecolor``).
    - The monitor-node marker position (via ``Line2D.set_data_3d``).

    All static artists (axis limits, labels, legend, colourbar, coordinate
    triad) are created once in :func:`setup_figure` and are never touched here.

    Parameters
    ----------
    static : dict
        Persistent artist references returned by :func:`setup_figure`, with
        the two additional keys ``"_nondimensional_loads"`` and
        ``"_nondimensional_displacements"`` injected by :func:`main`.
    nl_op2 : pyNastran.op2.op2.OP2
        Nonlinear OP2 object, used to build the shell topology and to look up
        the undeformed monitor-node coordinates.
    displacement_data : numpy.ndarray, shape (N_frames, N_nodes, 6)
        Full displacement history including the undeformed state.
    monitor_node_id : int
        Nastran ID of the monitor node.

    Returns
    -------
    update : callable
        Function with signature ``update(load_index: int) -> None`` suitable
        for passing to ``matplotlib.animation.FuncAnimation``.
    """
    # Unpack static artists into local variables to avoid repeated dict lookups
    # inside the inner closure.
    segment_lines = static["segment_lines"]
    plot_indices_list = static["plot_indices_list"]
    actual_neg_list = static["actual_neg_list"]
    point_to_segment = static["point_to_segment"]
    polygons = static["polygons"]
    scalar_mappable = static["scalar_mappable"]
    monitor_artist = static["monitor_artist"]
    monitor_node_index = static["monitor_node_index"]
    stability_text = static["stability_text"]
    nondimensional_loads = static["_nondimensional_loads"]
    nondimensional_displacements = static["_nondimensional_displacements"]

    # Pre-compute topology (done once, not per frame).
    undeformed, shell_node_idx = build_shell_topology(
        nl_op2, op2_displacement_nodes_ids_from(nl_op2)
    )

    # Cache the undeformed position of the monitor node (in display units) so
    # only the displacement increment needs to be added each frame.
    monitor_node_xyz_undeformed = (
        nl_op2.nodes[monitor_node_id].xyz * LENGTH_SCALE_FACTOR
    )

    def update(load_index):
        """Advance all dynamic artists to frame ``load_index``.

        Parameters
        ----------
        load_index : int
            0-based frame index.  Frame 0 is the undeformed state;
            frame k corresponds to the k-th converged load increment.
        """
        # load_step is the 1-based count of equilibrium points to reveal;
        # any point with index < load_step is shown on the 2D plot.
        load_step = load_index + 1

        # -------------------------------------------------------------------
        # 2D load-displacement diagram
        # -------------------------------------------------------------------
        # Walk through every precomputed segment and reveal only the points
        # whose index falls within [0, load_step).  Points beyond that remain
        # hidden (empty data) so the curve grows frame by frame.
        current_segment_idx = None
        for seg_idx, indices in enumerate(plot_indices_list):
            visible = [i for i in indices if i < load_step]
            if visible:
                segment_lines[seg_idx].set_data(
                    nondimensional_displacements[visible],
                    nondimensional_loads[visible],
                )
                # The segment that contains the current (latest) point is the
                # one whose last visible index equals load_index.
                if visible[-1] == load_index:
                    current_segment_idx = seg_idx
            else:
                segment_lines[seg_idx].set_data([], [])

        # -------------------------------------------------------------------
        # Stability text
        # -------------------------------------------------------------------
        # If no segment claimed ownership of the current point above (e.g. the
        # current point is only in the overlap region of a preceding segment's
        # plot_indices), fall back to the precomputed lookup table.
        if current_segment_idx is None:
            current_segment_idx = int(point_to_segment[load_index])

        if actual_neg_list[current_segment_idx] == 0:
            stability_text.set_text("Stable equilibrium")
            stability_text.set_color(COLORS[0])
        else:
            stability_text.set_text("Unstable equilibrium")
            stability_text.set_color(UNSTABLE_COLOR)

        # -------------------------------------------------------------------
        # 3D deformation update
        # -------------------------------------------------------------------
        disp = displacement_data[load_index]  # shape (N_nodes, 6)

        # Compute deformed positions: undeformed + amplified displacement.
        deformed = (
            undeformed + disp[:, :3] * LENGTH_SCALE_FACTOR * AMPLIFICATION_FACTOR
        )

        # Update the Poly3DCollection vertices in place.
        # shell_node_idx maps element corners to rows in deformed.
        polygons.set_verts(deformed[shell_node_idx])

        # Recompute per-element fringe values and update face colours.
        fringe = compute_fringe(disp, DISPLACEMENT_COMPONENT, ANGLE_UNIT, shell_node_idx)
        rgba = scalar_mappable.to_rgba(fringe)
        polygons.set_facecolor(rgba)

        # Matplotlib caches projected 2D face/edge colours for Poly3DCollection
        # objects to avoid redundant reprojection.  After updating the face
        # colours we must invalidate those caches; otherwise the next draw call
        # will use the stale cached values and the colours will not update.
        polygons._facecolors2d = None
        polygons._edgecolors2d = None

        # -------------------------------------------------------------------
        # Monitor-node marker
        # -------------------------------------------------------------------
        node_xyz = (
            monitor_node_xyz_undeformed
            + disp[monitor_node_index, 0:3]
            * LENGTH_SCALE_FACTOR
            * AMPLIFICATION_FACTOR
        )
        monitor_artist.set_data_3d([node_xyz[0]], [node_xyz[1]], [node_xyz[2]])

    return update


# =============================================================================
# Entry point
# =============================================================================


def main():
    """Orchestrate file selection, data loading, and video generation."""
    # -----------------------------------------------------------------
    # 1. File selection and OP2 loading
    # -----------------------------------------------------------------
    lb_path, nl_path = select_op2_files()
    lb_op2 = read_op2(op2_filename=lb_path, load_geometry=True, debug=None)
    nl_op2 = read_op2(op2_filename=nl_path, load_geometry=True, debug=None)

    # -----------------------------------------------------------------
    # 2. Auto-detect geometry, reference load, and monitor node
    # -----------------------------------------------------------------
    bounds = extract_wingbox_dimensions(nl_op2)

    reference_load = compute_reference_load(lb_op2)
    monitor_node_id = find_critical_buckling_node(lb_op2)

    # Print the auto-detected values so the user can sanity-check them.
    print(
        f"Auto-detected geometry and reference quantities:\n"
        f"  Width  W = {bounds[0]:.4g} mm\n"
        f"  Height H = {bounds[1]:.4g} mm\n"
        f"  Span     = {bounds[2]:.4g} mm\n"
        f"  Reference load P_ref = {reference_load:.4g} N\n"
        f"  Monitor node ID = {monitor_node_id}"
    )

    # -----------------------------------------------------------------
    # 3. Load history from the nonlinear analysis
    # -----------------------------------------------------------------
    _, loads, displacements = pynastran_utils.read_load_displacement_history_from_op2(
        op2=nl_op2, node_ids=[monitor_node_id]
    )

    # Nondimensionalise loads by the linear-buckling reference load.
    nondimensional_loads = (
        loads[FIRST_SUBCASE_ID][:, LOAD_COMPONENT_INDEX] / reference_load
    )

    # Express the monitor-node displacement as a percentage of the reference
    # length so it is a meaningful geometric quantity.
    nondimensional_displacements = (
        displacements[monitor_node_id][FIRST_SUBCASE_ID][:, DISPLACEMENT_COMPONENT_INDEX]
        / REFERENCE_LENGTH
        * 100
    )

    # -----------------------------------------------------------------
    # 4. Tangent stiffness eigenvalues (stability indicator)
    # -----------------------------------------------------------------
    # The F06 file is expected to sit alongside the OP2 file.
    f06_path = os.path.splitext(nl_path)[0] + ".f06"
    eigenvalues = pynastran_utils.read_kllrh_lowest_eigenvalues_from_f06(f06_path)

    # -----------------------------------------------------------------
    # 5. Displacement data for the 3D animation
    # -----------------------------------------------------------------
    displacement_data = nl_op2.displacements[FIRST_SUBCASE_ID].data
    displacement_nodes_ids = nl_op2.displacements[FIRST_SUBCASE_ID].node_gridtype[:, 0]

    # -----------------------------------------------------------------
    # 6. Prepend the undeformed state (frame 0 at zero load)
    # -----------------------------------------------------------------
    # All arrays are extended so that the first animation frame shows the
    # structure at rest before any load is applied.
    nondimensional_loads = np.insert(nondimensional_loads, 0, 0.0)
    nondimensional_displacements = np.insert(nondimensional_displacements, 0, 0.0)

    # Duplicate the first converged eigenvalue column to give the undeformed
    # state a well-defined (positive) stability indicator.
    eigenvalues = np.hstack((eigenvalues[:, 0].reshape(-1, 1), eigenvalues))

    # Prepend a zero-displacement frame for the undeformed shape.
    displacement_data = np.concatenate(
        (
            np.zeros((1, displacement_data.shape[1], displacement_data.shape[2])),
            displacement_data,
        )
    )

    # -----------------------------------------------------------------
    # 7. Build the figure and generate the video
    # -----------------------------------------------------------------
    static = setup_figure(
        nl_op2,
        displacement_nodes_ids,
        displacement_data,
        eigenvalues,
        nondimensional_loads,
        nondimensional_displacements,
        bounds,
        monitor_node_id,
    )

    # Inject the dynamic data arrays that the update closure references.
    # These are set after setup_figure because setup_figure does not need them.
    static["_nondimensional_loads"] = nondimensional_loads
    static["_nondimensional_displacements"] = nondimensional_displacements

    update = make_update(static, nl_op2, displacement_data, monitor_node_id)
    
    n_frames = len(nondimensional_loads)

    # cache_frame_data=False prevents FuncAnimation from storing every rendered
    # frame in memory (important for long analyses with many increments).
    ani = animation.FuncAnimation(
        static["fig"],
        update,
        frames=n_frames,
        blit=False,
        cache_frame_data=False,
    )

    # Save the video next to the nonlinear OP2 file.
    output_path = os.path.splitext(nl_path)[0] + ".mp4"
    fps = max(1, int(n_frames / TARGET_VIDEO_DURATION))  # ensure at least 1 fps
    print(f"Saving video to: {output_path}")
    ani.save(
        filename=output_path,
        writer="ffmpeg",
        fps=fps,
        dpi=DPI,
    )
    print("Done.")


if __name__ == "__main__":
    main()
