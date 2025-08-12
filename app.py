# app.py

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# App title
st.title("🍷 Wine Quality Prediction (WineQT Dataset)")

# Upload dataset
uploaded_file = st.file_uploader("Upload WineQT.csv", type=["csv"])

if uploaded_file is not None:
    # Load data
    df = pd.read_csv(uploaded_file)

    st.subheader("📄 Dataset Preview")
    st.dataframe(df.head())

    # Cleaning: remove duplicates, handle missing values
    st.subheader("🧹 Data Cleaning")
    st.write(f"Rows before cleaning: {df.shape[0]}")
    df.drop_duplicates(inplace=True)
    df.dropna(inplace=True)
    st.write(f"Rows after cleaning: {df.shape[0]}")

    # Show summary stats
    st.subheader("📊 Summary Statistics")
    st.write(df.describe())

    # Correlation heatmap
    st.subheader("🔍 Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(df.corr(), annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig)

    # Feature/target split
    if "quality" in df.columns:
        X = df.drop("quality", axis=1)
        y = df["quality"]

        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Train model
        model = LinearRegression()
        model.fit(X_train_scaled, y_train)

        # Predict
        y_pred = model.predict(X_test_scaled)

        # Evaluation
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        st.subheader("📈 Model Performance")
        st.write(f"Mean Squared Error: {mse:.2f}")
        st.write(f"R² Score: {r2:.2f}")

        # Prediction on user input
        st.subheader("🔮 Predict Wine Quality")
        user_input = {}
        for col in X.columns:
            user_input[col] = st.number_input(f"Enter {col}", value=float(df[col].mean()))

        if st.button("Predict"):
            user_df = pd.DataFrame([user_input])
            user_df_scaled = scaler.transform(user_df)
            prediction = model.predict(user_df_scaled)[0]
            st.success(f"Predicted Wine Quality: {prediction:.2f}")
    else:
        st.error("The dataset must contain a 'quality' column.")
else:
    st.info("Please upload the WineQT.csv file to start.")
