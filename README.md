# Dataset Analyzer

Dataset Analyzer is a simple Python application that helps users explore CSV datasets and understand their structure.

The project uses Pandas for data analysis and Streamlit to provide an interactive interface.

## Features

- Upload CSV files
- Preview the first 10 rows
- View total number of rows and columns
- Check column names and data types
- View filled and missing values for each column
- Generate statistical summaries of numerical columns
- Identify and display duplicate records
- Analyze missing values and their percentages
- Count unique values in each column

## Technologies Used

- Python
- Pandas
- Streamlit
- Matplotlib

## Installation

Clone the repository:

```bash
git clone https://github.com/sharmaparth2502/dataset-analyzer.git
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

Install the required packages:

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## Project Status

The project currently supports basic CSV exploration and analysis. More data analysis and visualization features will be added gradually.

## Future Improvements

- Add data visualization using charts
- Add correlation analysis
- Explore basic data cleaning options

---

Developed as a personal Python learning project.