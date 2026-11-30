import streamlit as st

st.set_page_config(page_title="Dataset Analyzer", layout="wide")

st.title("Dataset Analyzer")
st.write("Upload a dataset and explore its contents.")

uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

if uploaded_file is not None:
    st.success("File uploaded successfully!")
