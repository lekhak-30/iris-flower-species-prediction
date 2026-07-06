import streamlit as st
import numpy as np
import joblib
import tensorflow
from tensorflow.keras.models import load_model

# loading the scaler and model
scaler =joblib.load("models/scaler.pkl")
model = load_model("models/iris_model.keras")

#Page configuration
st.set_page_config(
    page_title = "Iris Flower Prediction",
    page_icon = "💐",
    layout="centered"
)
st.title("💐Iris Flower Species Prediction")
st.write("This Application Predicts the Species of Iris Flower based on the features provided by the user. The model is trained on the famous Iris dataset.")
#sidebar
st.sidebar.header("About")
st.sidebar.write(
"""
Model:
Neural Network

Dataset:
Iris Dataset

Classes:
• Setosa
• Versicolor
• Virginica
"""
)

col1, col2 =st.columns(2)
#taking input from the user
with col1:
    sepal_length = st.number_input("Sepal Length",
                               min_value=0.0,
                               max_value=10.0,
                               value=5.1)
    sepal_width=st.number_input("Sepal Width",
                            min_value=0.0,
                            max_value=10.0,
                            value=3.5)
with col2:
    petal_length=st.number_input("Petal Length",
                             min_value=0.0,
                             max_value=10.0,
                             value=1.4)
    petal_width=st.number_input("Petal Width",
                            min_value=0.0,
                            max_value=10.0,
                            value=0.2)

#predict button
if st.button("Predict"):
    
    #creating One row with 4 columns

    new_data=[[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]]


    #scale the data 
    scaled_data = scaler.transform(new_data)

# make prediction
    prediction=model.predict(scaled_data)

# prediction with which index has the highest value
    predicted_class=np.argmax(prediction)

#giving name to index instead of showing index number
    class_name={
        0:"Setosa",
        1:"Versicolor",
        2:"Virginica"
}
    flower = class_name[predicted_class]

#show result to user
    st.success(f"Predicted Flower: {flower}")
