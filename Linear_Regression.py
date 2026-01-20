import numpy as np
import matplotlib.pyplot as plt

# Input data
x = np.array([1, 2, 3, 4, 5])
y = np.array([2, 4, 5, 4, 5])

# Number of data points
n = len(x)

# Calculate mean
mean_x = np.mean(x)
mean_y = np.mean(y)

# Calculate slope (m)
numerator = 0
denominator = 0

for i in range(n):
    numerator = numerator + (x[i] - mean_x) * (y[i] - mean_y)
    denominator = denominator + (x[i] - mean_x) ** 2

m = numerator / denominator

# Calculate intercept (c)
c = mean_y - (m * mean_x)

print("Slope (m):", m)
print("Intercept (c):", c)

# Predicted values
y_pred = []

for i in range(n):
    y_pred.append(m * x[i] + c)

# Plot
plt.scatter(x, y)
plt.plot(x, y_pred)
plt.xlabel("X values")
plt.ylabel("Y values")
plt.title("Linear Regression")
plt.show()