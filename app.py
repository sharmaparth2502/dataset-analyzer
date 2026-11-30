import streamlit as st
import pandas as pd

st.set_page_config(page_title="Dataset Analyzer", layout="wide")

st.title("Dataset Analyzer")
st.write("A simple tool to explore CSV datasets.")

uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)

        st.success("File uploaded successfully.")

        st.subheader("First Look at the Data")
        st.dataframe(df.head(10), use_container_width=True)

        st.subheader("Dataset Information")

        col1, col2, col3 = st.columns(3)

        col1.metric("Rows", df.shape[0])
        col2.metric("Columns", df.shape[1])
        col3.metric("Duplicate Rows", df.duplicated().sum())

        st.write("### Column Details")

        column_info = pd.DataFrame({
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Filled Values": df.count().values,
            "Missing Values": df.isnull().sum().values
        })

        st.dataframe(column_info, use_container_width=True)

        # Basic statistical analysis
        st.subheader("Statistical Summary")

        numeric_data = df.select_dtypes(include="number")

        if not numeric_data.empty:
            st.write("Summary of numerical columns:")
            st.dataframe(numeric_data.describe().round(2),
                         use_container_width=True)
        else:
            st.info("No numerical columns found in this dataset.")

    except Exception as e:
        st.error(f"Could not read this file: {e}")
