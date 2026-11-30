# Dataset Analyzer

Dataset Analyzer is a small Python project that helps users explore and understand their datasets. The idea is to make basic data analysis easier by allowing users to upload a CSV file and view useful information about it.

I'm building this project step by step while learning Python and working with data analysis libraries.

## Features

Currently, the project supports:

- Uploading CSV files
- Previewing the first 10 rows of a dataset
- Displaying the total number of rows and columns
- Checking column names and data types
- Finding duplicate rows
- Identifying missing values in each column
- Calculating the percentage of missing values
- Displaying basic statistical summaries of numerical columns

## Technologies Used

- Python
- Pandas
- Streamlit
- Matplotlib (planned for visualizations)

## Getting Started

Clone the repository:

```bash
git clone https://github.com/sharmaparth2502/dataset-analyzer.git
```

Move into the project folder:

```bash
cd dataset-analyzer
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\activate
```

Install the required libraries:

```bash
pip install pandas streamlit matplotlib
```

Run the application:

```bash
streamlit run app.py
```

## Project Status

This project is currently under development. New features and improvements will be added gradually.

## Future Improvements

- Better missing value analysis
- Data visualization using charts
- Correlation analysis
- More dataset exploration tools

---

Made as a personal learning project.