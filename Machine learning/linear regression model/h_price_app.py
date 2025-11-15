import pandas as pd
import streamlit as st
import numpy as np
import pickle

model=pickle.load(open(r"E:\AVSCODE\DATA SCIENCE\Machine learning\linear regression model\house_pred_regression_model.pkl", "rb"))

# set the title for streamlit app
st.title("House Price Prediction app")

# Add brief description
st.write("This app predict  house price based on house size(in sqft) using a simple linear regression model")

# Add input weidget for user to enter size in sqft
house_size=st.number_input("Enter the house size(in sqft):",min_value=100,max_value=10000,value=100,step=50)

# when butten is clicked make prediction
if st.button("Predict price"):
    size_input=np.array([[house_size]])
    prediction=model.predict(size_input)
    
    # Display the result
    st.success(f"The predicted price for{house_size} sqft is: ${prediction[0]:,.2f}")

# Display the information
st.write("The model was trained using a dataset of prices and size of a house.")


