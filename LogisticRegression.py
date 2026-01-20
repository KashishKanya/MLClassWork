import numpy as np
import matplotlib.pyplot as plt

# Input data
x = np.array([1, 2, 3, 4, 5, 6])
y = np.array([0, 0, 0, 1, 1, 1])

# Initialize parameters
b0 = 0
b1 = 0
learning_rate = 0.1
epochs = 1000

# Sigmoid function
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# Training using gradient descent
for i in range(epochs):
    z = b0 + b1 * x
    y_pred = sigmoid(z)

    db0 = np.mean(y_pred - y)
    db1 = np.mean((y_pred - y) * x)

    b0 = b0 - learning_rate * db0
    b1 = b1 - learning_rate * db1

print("b0 =", b0)
print("b1 =", b1)

# Prediction curve
x_line = np.linspace(0, 7, 100)
y_line = sigmoid(b0 + b1 * x_line)

# Plot
plt.scatter(x, y)
plt.plot(x_line, y_line)
plt.xlabel("Study Hours")
plt.ylabel("Probability of Passing")
plt.title("Logistic Regression (Sigmoid Curve)")
plt.show()