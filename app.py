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

        st.subheader("Dataset Preview")
        st.dataframe(df.head(10), use_container_width=True)

        st.write("Total Rows:", df.shape[0])
        st.write("Total Columns:", df.shape[1])

    except Exception as e:
        st.error(f"Unable to read the file: {e}")
