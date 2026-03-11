import numpy as np
import matplotlib.pyplot as plt

# Our symmetric matrix
A = np.diag([1, 1, 5])

# Generate random vectors on the unit sphere
rng = np.random.default_rng(0)
V = rng.normal(size=(100, 3))
V /= np.linalg.norm(V, axis=1, keepdims=True)

# Apply A to all vectors
AV = V @ A.T

# Split vectors whose z ≈ 0 (x–y plane) vs z large
mask_plane = np.abs(V[:, 2]) < 0.1
mask_axis = np.abs(V[:, 2]) > 0.9

# Visualize effect in 3D
fig = plt.figure(figsize=(7,6))
ax = fig.add_subplot(projection='3d')

# Original vectors
ax.quiver(np.zeros(100), np.zeros(100), np.zeros(100),
          V[:,0], V[:,1], V[:,2], color='gray', alpha=0.4, length=0.5)

# Transformed vectors A·v
ax.quiver(np.zeros(100), np.zeros(100), np.zeros(100),
          AV[:,0], AV[:,1], AV[:,2], color='red', alpha=0.6, length=0.5)

ax.set_title("Gray: v    Red: A·v")
ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
plt.show()
