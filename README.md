# Dataset Analyzer

Dataset Analyzer is a Python application that helps users explore, analyze, and visualize CSV datasets through an interactive web interface.

## Features

- Upload CSV files
- Preview the first 10 rows
- View dataset rows and columns
- Check column data types and missing values
- Generate statistical summaries
- Identify duplicate records
- Analyze unique values in each column
- Select numerical columns
- Visualize numerical data using histograms
- Visualize categorical data using bar charts
- Perform correlation analysis
- Display correlation heatmaps
- Filter datasets using column values
- Download filtered data as CSV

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

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## Future Improvements

- Improve correlation heatmap readability
- Add more data visualization options
- Add additional data cleaning features
- Improve the overall user interface

---

Developed as a personal Python learning project.