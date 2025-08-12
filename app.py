import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

# Load model and scaler
model = pickle.load(open('model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))

# Load dataset
df = pd.read_csv('data/WineQT.csv')

# ----------------- STREAMLIT APP -----------------
st.set_page_config(page_title="Wine Quality Prediction", layout="wide")

st.title("🍷 Wine Quality Prediction App")
st.write("This app predicts wine quality based on its physicochemical properties. Dataset: WineQT (Regression)")

# Sidebar navigation
menu = st.sidebar.radio("Navigation", ["Data Exploration", "Visualisation", "Prediction", "Model Performance"])

# ----------------- DATA EXPLORATION -----------------
if menu == "Data Exploration":
    st.subheader("Dataset Overview")
    st.write(f"Shape: {df.shape}")
    st.write(df.head())

    st.subheader("Data Types")
    st.write(df.dtypes)

    st.subheader("Missing Values")
    st.write(df.isnull().sum())

    st.subheader("Summary Statistics")
    st.write(df.describe())

    # Interactive filtering
    st.subheader("Filter Data")
    quality_filter = st.slider("Minimum Quality", float(df["quality"].min()), float(df["quality"].max()), float(df["quality"].min()))
    filtered_df = df[df["quality"] >= quality_filter]
    st.write(filtered_df)

# ----------------- VISUALISATION -----------------
elif menu == "Visualisation":
    st.subheader("Wine Data Visualisations")

    # 1. Histogram
    st.write("### Quality Distribution")
    fig1 = px.histogram(df, x="quality", nbins=20, title="Wine Quality Distribution")
    st.plotly_chart(fig1)

    # 2. Correlation Heatmap
    st.write("### Correlation Heatmap")
    fig2, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(df.corr(), annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig2)

    # 3. Scatter plot
    feature_x = st.selectbox("Select X-axis feature", df.columns[:-1])
    feature_y = st.selectbox("Select Y-axis feature", df.columns[:-1])
    fig3 = px.scatter(df, x=feature_x, y=feature_y, color="quality", title=f"{feature_x} vs {feature_y}")
    st.plotly_chart(fig3)

# ----------------- PREDICTION -----------------
elif menu == "Prediction":
    st.subheader("Predict Wine Quality")

    # Dynamically create inputs for all features
    feature_values = []
    for col in df.columns[:-1]:  # excluding 'quality'
        val = st.number_input(f"Enter {col}", float(df[col].min()), float(df[col].max()), float(df[col].mean()))
        feature_values.append(val)

    if st.button("Predict"):
        input_data = np.array([feature_values])
        input_scaled = scaler.transform(input_data)
        prediction = model.predict(input_scaled)[0]
        st.success(f"Predicted Wine Quality: {prediction:.2f}")

# ----------------- MODEL PERFORMANCE -----------------
elif menu == "Model Performance":
    st.subheader("Model Performance")

    from sklearn.metrics import mean_squared_error, r2_score

    # Prepare scaled test data
    X = df.drop("quality", axis=1)
    y = df["quality"]
    X_scaled = scaler.transform(X)
    y_pred = model.predict(X_scaled)

    mse = mean_squared_error(y, y_pred)
    r2 = r2_score(y, y_pred)

    st.write(f"**Mean Squared Error (MSE):** {mse:.2f}")
    st.write(f"**R² Score:** {r2:.2f}")

    # Plot actual vs predicted
    fig4 = px.scatter(x=y, y=y_pred, labels={'x': 'Actual Quality', 'y': 'Predicted Quality'}, title="Actual vs Predicted Quality")
    st.plotly_chart(fig4)
