import numpy as np
import matplotlib.pyplot as plt

N = 100
file = "ray_traced.bin"
title = "Ray Traced Rendering of the sphere"

# Read binary file (doubles)
data = np.fromfile(file, dtype=np.float64)
grid = data.reshape((N, N))

plt.imshow(grid, cmap="gray", origin="lower")
# plt.colorbar(label="Brightness")
plt.title(title)
plt.axis("off")

plt.tight_layout()
plt.savefig(f"Ray_Traced_Sphere_CASLAKE_OMP_DP_100.png", dpi=300)
# plt.show()
