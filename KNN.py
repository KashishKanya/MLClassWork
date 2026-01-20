import numpy as np
import matplotlib.pyplot as plt

# Data points
X = np.array([[2,3], [3,4], [6,7], [7,8]])
y = np.array([0, 0, 1, 1])   # 0 = A, 1 = B

# New point
new_point = np.array([5,6])

# Euclidean distance
distances = []

for i in range(len(X)):
    d = np.sqrt((X[i][0]-new_point[0])**2 + (X[i][1]-new_point[1])**2)
    distances.append(d)

# Get K nearest neighbors
K = 3
nearest_indices = np.argsort(distances)[:K]

# Majority voting
votes = []

for i in nearest_indices:
    votes.append(y[i])

prediction = max(set(votes), key=votes.count)

print("Predicted class:", prediction)

# Plot
plt.scatter(X[:,0], X[:,1])
plt.scatter(new_point[0], new_point[1])
plt.title("KNN Classification")
plt.xlabel("X")
plt.ylabel("Y")
plt.show()