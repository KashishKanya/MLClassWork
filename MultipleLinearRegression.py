import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Data
x1 = np.array([1, 2, 3, 4, 5])
x2 = np.array([0, 1, 1, 2, 2])
y  = np.array([30, 40, 50, 60, 70])

# Create X matrix
X = np.column_stack((np.ones(len(x1)), x1, x2))

# Normal equation
beta = np.linalg.inv(X.T.dot(X)).dot(X.T).dot(y)

b0, b1, b2 = beta

# Create grid
x1_grid, x2_grid = np.meshgrid(
    np.linspace(min(x1), max(x1), 10),
    np.linspace(min(x2), max(x2), 10)
)

y_grid = b0 + b1*x1_grid + b2*x2_grid

# Plot
fig = plt.figure()
ax = fig.add_subplot(projection='3d')

ax.scatter(x1, x2, y)
ax.plot_surface(x1_grid, x2_grid, y_grid, alpha=0.6)

ax.set_xlabel("Experience")
ax.set_ylabel("Certifications")
ax.set_zlabel("Salary")
ax.set_title("Multiple Linear Regression Plane")

plt.show()