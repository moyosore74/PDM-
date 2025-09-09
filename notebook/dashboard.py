import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import joblib
import os

st.set_page_config(page_title="Predictive Maintenance Dashboard", layout="wide")

st.title("📊 Predictive Maintenance Monitoring Dashboard")

st.sidebar.header("Upload Dataset")
uploaded_file = st.sidebar.file_uploader("Upload your sensor data (CSV)", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
else:
    st.sidebar.warning("No file uploaded yet. Using sample dataset.")
    df = pd.read_csv("predictive_maintenance_dataset.csv") 

st.write("### Dataset Preview")
st.write(df.head())

st.subheader("Failure Class Distribution")
fig1, ax1 = plt.subplots()
sns.countplot(x="failure", data=df, palette="viridis", ax=ax1)
st.pyplot(fig1)

st.subheader("Correlation Heatmap of Metrics")
numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
corr = df[numeric_cols].corr()
fig2, ax2 = plt.subplots(figsize=(10, 6))
sns.heatmap(corr, cmap="coolwarm", ax=ax2)
st.pyplot(fig2)

st.subheader("Boxplots for Outlier Detection")
fig3, ax3 = plt.subplots(figsize=(12, 6))
sns.boxplot(data=df[numeric_cols], ax=ax3)
plt.xticks(rotation=45)
st.pyplot(fig3)

st.subheader("Failure Prediction")

model_file = "final_rf_model.pkl"  
try:
    model = joblib.load(model_file)
    st.success("✅ Model Loaded Successfully")

    if uploaded_file is not None:
        # Drop non-numeric columns before prediction
        X_new = df.select_dtypes(include=['int64', 'float64'])
        predictions = model.predict(X_new)
        df['Predicted_Failure'] = predictions
        st.write("### Predictions")
        st.write(df[['failure', 'Predicted_Failure']].head())
        st.write(f"Total Predicted Failures: {sum(predictions)}")

        # Show predicted failure distribution
        st.subheader("Predicted Failure Distribution")
        fig4, ax4 = plt.subplots()
        sns.countplot(x="Predicted_Failure", data=df, palette="coolwarm", ax=ax4)
        st.pyplot(fig4)
    else:
        st.info("Upload a dataset to see predictions.")
except:
    st.warning("⚠ Model file not found. Place rf_tuned.pkl in the same folder.")
import seaborn as sns

st.subheader("📈 Failure Trend Over Time")
if 'date' in df.columns:
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    trend_data = df.groupby(df['date'].dt.date)['failure'].sum()
    st.line_chart(trend_data)
else:
    st.warning("No 'date' column found to plot trend.")


st.subheader("🌟 Top 5 Important Features")
if os.path.exists("final_rf_model.pkl"):
    model = joblib.load("final_rf_model.pkl")

     
    if hasattr(model, "feature_importances_"):
        trained_feature_count = len(model.feature_importances_)
        numeric_features = df.select_dtypes(include=['int64', 'float64']).drop(columns=['failure'], errors='ignore')
        aligned_features = numeric_features.columns[:trained_feature_count]
        feature_importances = pd.Series(model.feature_importances_[:len(aligned_features)], index=aligned_features)
        top_features = feature_importances.sort_values(ascending=False).head(5)
        st.bar_chart(top_features)
    else:
        st.warning("This model does not support feature importances.")
else:
    st.info("Save your trained model as final_rf_model.pkl to view feature importances.")

st.write("✅ Dashboard ready!")
# ✅ After showing predictions
if uploaded_file is not None:
    # Allow downloading predictions as CSV
    csv = df.to_csv(index=False)
    st.download_button(
        label="📥 Download Predictions as CSV",
        data=csv,
        file_name="predicted_failures.csv",
        mime="text/csv"
    )
