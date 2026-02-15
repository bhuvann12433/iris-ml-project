import streamlit as st
from sklearn.datasets import load_iris
from sklearn.neighbors import KNeighborsClassifier

# Load dataset
iris = load_iris()
X = iris.data
y = iris.target

# Train model
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X, y)

st.title("Iris Flower Classification")

st.write("Enter the flower measurements:")

sepal_length = st.number_input("Sepal Length (cm)", 0.0)
sepal_width = st.number_input("Sepal Width (cm)", 0.0)
petal_length = st.number_input("Petal Length (cm)", 0.0)
petal_width = st.number_input("Petal Width (cm)", 0.0)

if st.button("Predict"):
    input_data = [[sepal_length, sepal_width, petal_length, petal_width]]
    prediction = model.predict(input_data)
    species = iris.target_names[prediction[0]]
    st.success(f"Predicted Species: {species}")
