import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris, load_diabetes
from sklearn.model_selection import train_test_split

# Classification models
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Regression models
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# =====================================================
# PART 1: CLASSIFICATION
# =====================================================

iris = load_iris()
Xc, yc = iris.data, iris.target

Xc_train, Xc_test, yc_train, yc_test = train_test_split(
    Xc, yc, test_size=0.2, random_state=42
)

class_models = {
    "Logistic Regression": LogisticRegression(max_iter=200),
    "KNN Classifier": KNeighborsClassifier(),
    "Decision Tree Classifier": DecisionTreeClassifier()
}

class_results = []

for name, model in class_models.items():
    model.fit(Xc_train, yc_train)
    pred = model.predict(Xc_test)

    acc = accuracy_score(yc_test, pred)

    class_results.append({
        "Model": name,
        "Type": "Classification",
        "Score": acc
    })


# =====================================================
# PART 2: REGRESSION
# =====================================================

diabetes = load_diabetes()
Xr, yr = diabetes.data, diabetes.target

Xr_train, Xr_test, yr_train, yr_test = train_test_split(
    Xr, yr, test_size=0.2, random_state=42
)

reg_models = {
    "Linear Regression": LinearRegression(),
    "KNN Regressor": KNeighborsRegressor(),
    "Decision Tree Regressor": DecisionTreeRegressor()
}

reg_results = []

for name, model in reg_models.items():
    model.fit(Xr_train, yr_train)
    pred = model.predict(Xr_test)

    r2 = r2_score(yr_test, pred)

    reg_results.append({
        "Model": name,
        "Type": "Regression",
        "Score": r2
    })


# =====================================================
# PART 3: COMPARISON DATAFRAME
# =====================================================

final_df = pd.DataFrame(class_results + reg_results)

print("\n✅ Classification vs Regression Comparison")
print(final_df)


# =====================================================
# PART 4: GRAPH
# =====================================================

plt.figure(figsize=(12, 6))

for model_type in final_df["Type"].unique():
    subset = final_df[final_df["Type"] == model_type]

    plt.plot(
        subset["Model"],
        subset["Score"],
        marker="o",
        linewidth=2,
        label=model_type
    )

plt.title("Classification vs Regression Model Comparison")
plt.xlabel("Models")
plt.ylabel("Performance Score")
plt.ylim(0, 1.05)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()