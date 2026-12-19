import numpy as np
import matplotlib.pyplot as plt
import os
from resources import box_beam_utils

# Step 1: Define a function to load the airfoil coordinates from a given file
def load_airfoil_coordinates(file_path):
    """
    Load airfoil coordinates from a given text file.

    Parameters:
    file_path (str): The path to the file containing the airfoil coordinates.

    Returns:
    numpy.ndarray: The airfoil coordinates loaded from the file.
    """
    # Check if the file exists
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"The file {file_path} does not exist.")
    
    # Load the data from the file
    data = np.loadtxt(file_path, dtype=float)
    return data

# Step 2: Define a function to position the airfoils according to the chord
def position_airfoil(coordinates, chord):
    """
    Position the airfoil according to the chord.

    Parameters:
    coordinates (numpy.ndarray): The airfoil coordinates.
    chord (float): The chord length of the airfoil.

    Returns:
    numpy.ndarray: The positioned airfoil coordinates.
    """
    # Scale the coordinates based on the chord
    scaled_coords = coordinates * chord
    # Shift the airfoil so that the quarter-chord point is at x=0
    scaled_coords[:, 0] += - 0.25 * chord

    return scaled_coords

# Airfoil location data from the provided numpy array
airfoil_chord_data = np.array([  # [xi, chord] pairs
    [0.00, 13.6161],
    [0.10, 11.8976],
    [0.15, 11.0384],
    [0.20, 10.1790],
    [0.25,  9.3197],
    [0.30,  8.4604],
    [0.35,  7.6010],
    [0.37,  7.2573],
    [0.40,  7.0416],
    [0.45,  6.6821],
    [0.50,  6.3226],
    [0.55,  5.9631],
    [0.60,  5.6035],
    [0.65,  5.2440],
    [0.70,  4.8845],
    [0.75,  4.5250],
    [0.80,  4.1654],
    [0.85,  3.8059],
    [0.90,  3.4464],
    [0.95,  3.0869],
    [1.00,  2.7274]
])

# Define a function to plot the airfoils with given airfoil data and location data
def plot_airfoils(airfoil_data, airfoil_chord_data):
    """
    Plot all airfoils on a single graph.

    Parameters:
    airfoil_data (list): A list of numpy arrays containing airfoil coordinates.
    airfoil_chord_data (numpy.ndarray): Array containing the chord for each airfoil position.
    """
    _, ax = plt.subplots(figsize=(15, 10))

    for airfoil, (_, chord) in zip(airfoil_data, airfoil_chord_data):
        # Position the airfoil
        positioned_coords = position_airfoil(airfoil, chord)
        # Plot the airfoil
        ax.plot(positioned_coords[:, 0], positioned_coords[:, 1], 'k')

    # Set aspect ratio to equal for accurate representation
    ax.set_aspect('equal', adjustable='box')

    # Return the axis object for further customization
    return ax


# Load the airfoil coordinates from the files
# Path to the directory containing airfoil data files
data_directory = os.path.join(os.path.dirname(os.path.realpath(__file__)), "resources", "DATA_Taylor_20201201_ALL")

# List of positions along the semispan (these should match the file names)
positions = ['0', '10', '15', '20', '25', '30', '35', '37', '40', '45', '50', '55', '60', '65', '70', '75', '80', '85', '90', '95', '100']

# Initialize an empty list to store the airfoil data
airfoil_data = []

# Loop through each position and load the corresponding airfoil data
for position in positions:
    # Construct the file name based on the given pattern
    file_name = f'uCRM-9_wr{position}_profile.txt'
    # Construct the full file path
    file_path = os.path.join(data_directory, file_name)
    
    # Load the coordinates from the file
    try:
        airfoil_data.append(load_airfoil_coordinates(file_path))
    except Exception as e:
        print(f"An error occurred while loading data from {file_path}: {e}")
        # You might want to handle the error, skip the file, or use empty data
        # For example, here we append an empty array if the file cannot be loaded
        airfoil_data.append(np.array([]))

# Call the function to plot the airfoils
ax = plot_airfoils(airfoil_data, airfoil_chord_data)

# Calculate the arc's radius and center position based on beam geometry
width = 3.41  # width of the box beam [m]
height = .77  # height of the box beam [m]
arc_height = height/15  # height of the arc [m]
r = ((width / 2) ** 2 + arc_height ** 2) / (2 * arc_height)
x_c = width / 2
z_c_top = -r + arc_height + height / 2

# Find the coordinates of the upper surface of the box beam section
xz_coordinates_start = np.array([0, height/2])
xz_coordinates_end = np.array([width, height/2])
y = 0
element_length = .01
x_coordinates, _, _, z_coordinates_top = box_beam_utils.find_coordinates_along_arc(
                x_c, z_c_top, r, xz_coordinates_start, xz_coordinates_end, y, y, element_length)
z_coordinates_bottom = -z_coordinates_top

# Create arrays of coordinates to describe the full box beam section
x_coordinates_section = np.concatenate((x_coordinates, x_coordinates[::-1], x_coordinates[0:1]))
z_coordinates_section = np.concatenate((z_coordinates_top, z_coordinates_bottom[::-1], z_coordinates_top[0:1]))

# Plot the box beam section on the same graph as the airfoils
ax.plot(x_coordinates_section - .47, z_coordinates_section, 'b')
ax.set_xlabel('x [m]')
ax.set_ylabel('z [m]')
plt.show()
