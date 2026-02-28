import streamlit as st
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

st.title("💓 Explainable AI - Heart Disease Prediction")

# Upload dataset
uploaded_file = st.file_uploader("Upload Heart Disease Dataset (CSV)", type=["csv"])

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)

    X = data.drop("target", axis=1)
    y = data["target"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    model = RandomForestClassifier()
    model.fit(X_train, y_train)

    st.success("Model Trained Successfully!")

    st.subheader("Enter Patient Details")

    user_input = []
    for col in X.columns:
        value = st.number_input(f"{col}", float(X[col].min()), float(X[col].max()))
        user_input.append(value)

    if st.button("Predict"):
        input_data = np.array(user_input).reshape(1, -1)
        prediction = model.predict(input_data)

        if prediction[0] == 1:
            st.error("⚠ High Risk of Heart Disease")
        else:
            st.success("✅ Low Risk of Heart Disease")

        # SHAP Explanation
        st.subheader("SHAP Explanation")
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test)

        fig, ax = plt.subplots()
        shap.summary_plot(shap_values[1], X_test, show=False)
        st.pyplot(fig)

