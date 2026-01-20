from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib.pyplot as plt

# Dataset
X = [
    [22, 1],
    [25, 1],
    [47, 0],
    [52, 0],
    [46, 1],
    [56, 0]
]

y = [0, 0, 1, 1, 1, 0]

# Model
model = DecisionTreeClassifier(criterion="entropy")
model.fit(X, y)

# Plot tree
plt.figure(figsize=(12, 8))
plot_tree(
    model,
    feature_names=["Age", "Student"],
    class_names=["NoBuy", "Buy"],
    filled=True
)

plt.title("Decision Tree Classifier")
plt.show()