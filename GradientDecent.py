import numpy as np
import matplotlib.pyplot as plt

# Data
x = np.array([1, 2, 3, 4, 5])
y = np.array([2, 4, 5, 4, 6])

# Initialize
m = 0
c = 0
alpha = 0.01
epochs = 1000
n = len(x)

# Gradient Descent
for i in range(epochs):
    y_pred = m * x + c

    dm = (-2/n) * sum(x * (y - y_pred))
    dc = (-2/n) * sum(y - y_pred)

    m = m - alpha * dm
    c = c - alpha * dc

print("Slope =", m)
print("Intercept =", c)

# Plot
plt.scatter(x, y)
plt.plot(x, m*x + c)
plt.title("Linear Regression using Gradient Descent")
plt.xlabel("X")
plt.ylabel("Y")
plt.show()