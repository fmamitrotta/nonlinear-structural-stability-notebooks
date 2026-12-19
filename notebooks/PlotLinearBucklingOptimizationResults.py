import openmdao.api as om
import matplotlib.pyplot as plt
import numpy as np
import tkinter as tk
from tkinter import filedialog


# Choose and read sql file
root = tk.Tk()
root.withdraw()
sql_filepath = filedialog.askopenfilename()
cr = om.CaseReader(sql_filepath)

# Get driver cases (do not recurse to system/solver cases)
driver_cases = cr.get_cases('driver', recurse=False)

# Print mass reduction [%]
mass_reduction = (1 - driver_cases[-1]['sol_105.mass'][0]/driver_cases[0]['sol_105.mass'][0])*100
print(f'Mass reduction: {mass_reduction:.1f} %')

# Print final value of thickness
final_thickness = driver_cases[-1]['interp.t_cp']
np.set_printoptions(precision=2)
print("Final thickness:")
print(final_thickness)

# Print initial and final strength margin
ks_stress_0 = driver_cases[0]['sol_105.ks_stress'][0]
ks_stress_final = driver_cases[-1]['sol_105.ks_stress'][0]
ks_buckling_0 = driver_cases[0]['sol_105.ks_buckling'][0]
ks_buckling_final = driver_cases[-1]['sol_105.ks_buckling'][0]
print(f"""Initial stress margin: {ks_stress_0:.1f} MPa\nFinal stress margin: {ks_stress_final:.1f}\n
      Initial buckling margin: {ks_buckling_0:.2f}\nFinal buckling margin: {ks_buckling_final:.9f}""")

# Plot the path of objective, design variables and constraints to convergence
design_load = 9825
mass_values = []
thickness_values = []
ks_stress_values = []
ks_buckling_values = []
for case in driver_cases:
    mass_values.append(case['sol_105.mass'])
    thickness_values.append(case['interp.t_cp'])
    ks_stress_values.append(case['sol_105.ks_stress'])
    ks_buckling_values.append(case['sol_105.ks_buckling'])

plt.rcParams['figure.dpi'] = 150
fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, sharex=True)
# fig.subplots_adjust(left=None, bottom=None, right=None, top=None, wspace=None, hspace=1)

ax1.plot(np.arange(len(mass_values)), np.array(mass_values)*1e3)
ax1.set(ylabel='$m$, kg')
ax1.grid()

thickness_values = np.array(thickness_values)
ax2.plot(np.arange(len(thickness_values)), thickness_values[:, 0], label="root")
ax2.plot(np.arange(len(thickness_values)), thickness_values[:, 1], label="tip")
ax2.set(ylabel='$t$, mm')
ax2.legend()
ax2.grid()

ax3.plot(np.arange(len(ks_stress_values)), np.array(ks_stress_values))
ax3.set(ylabel='$g_{KS_\sigma}$, MPa')
ax3.grid()

ax4.plot(np.arange(len(ks_buckling_values)), np.array(ks_buckling_values))
ax4.set(xlabel='Iteration')
ax4.set(ylabel='$g_{KS_{BLF}}$')
ax4.grid()


plt.show()
# fig.savefig('OptimizationHistory.eps', format='eps')
