import numpy as np
import matplotlib.pyplot as plt

N = 1000
file = "ray_traced.bin"
title = "Ray Traced Rendering of the sphere"

<<<<<<< HEAD
# Read binary file (assuming doubles / float64)
=======
# Read binary file (doubles)
>>>>>>> 7a335f1 (Milestone 2: OpenMP and CUDA ray tracing)
data = np.fromfile(file, dtype=np.float64)
grid = data.reshape((N, N))

plt.imshow(grid, cmap="gray", origin="lower")
# plt.colorbar(label="Brightness")
plt.title(title)
plt.axis("off")

plt.tight_layout()
plt.savefig(f"Ray_Traced_Sphere_Rendering.png", dpi=300)
# plt.show()
