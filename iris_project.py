# ===============================
# IRIS FLOWER CLASSIFICATION PROJECT
# ===============================

# Import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# -------------------------------
# 1. Load Dataset
# -------------------------------

iris = load_iris()

df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df['species'] = iris.target

print("First 5 Rows of Dataset:")
print(df.head())


# -------------------------------
# 2. Convert Target Numbers to Names
# -------------------------------

df['species'] = df['species'].map({
    0: 'Setosa',
    1: 'Versicolor',
    2: 'Virginica'
})

print("\nAfter Converting Target to Names:")
print(df.head())


# -------------------------------
# 3. Train Machine Learning Model (KNN)
# -------------------------------

# Features and Target
X = df.drop('species', axis=1)
y = df['species']

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create Model
model = KNeighborsClassifier(n_neighbors=3)

# Train Model
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy)


# -------------------------------
# 4. Evaluation
# -------------------------------

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n", cm)

# Precision, Recall, F1-score
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))


# -------------------------------
# 5. Data Visualization
# -------------------------------

plt.figure(figsize=(8,6))

sns.scatterplot(
    x='petal length (cm)',
    y='petal width (cm)',
    hue='species',
    data=df
)

plt.title("Petal Length vs Petal Width")
plt.show()
