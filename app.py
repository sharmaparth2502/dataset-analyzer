import streamlit as st
import pandas as pd

st.set_page_config(page_title="Dataset Analyzer", layout="wide")

st.title("Dataset Analyzer")
st.write("Upload a CSV file to explore and analyze your data.")

uploaded_file = st.file_uploader(
    "Choose a CSV file",
    type=["csv"]
)

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)

        st.success("Dataset uploaded successfully!")

        # Dataset Preview
        st.subheader("Dataset Preview")
        st.dataframe(df.head(10), use_container_width=True)

        # Basic Dataset Information
        st.subheader("Dataset Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total Rows", df.shape[0])

        with col2:
            st.metric("Total Columns", df.shape[1])

        with col3:
            st.metric("Duplicate Rows", df.duplicated().sum())

        # Column Details
        st.subheader("Column Details")

        column_info = pd.DataFrame({
            "Column Name": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Non-Null Values": df.count().values,
            "Missing Values": df.isnull().sum().values
        })

        st.dataframe(column_info, use_container_width=True)

    except Exception as e:
        st.error(f"Unable to read the file: {e}")
