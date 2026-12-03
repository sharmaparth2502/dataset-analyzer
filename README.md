# Dataset Analyzer

A simple and interactive web application built with Python and Streamlit that helps users analyze CSV datasets. It provides useful information about the dataset, identifies data quality issues, creates visualizations, and allows users to filter and download data.

## Features

### 1. CSV File Upload
- Upload CSV files directly through the application.
- Handles different text encodings.
- Displays helpful error messages for invalid or empty files.

### 2. Dataset Preview
- View the uploaded dataset in a tabular format.
- Get a quick look at the first few rows.

### 3. Dataset Overview
- Total number of rows and columns.
- Number of numerical and categorical columns.
- Total missing values.
- Number of duplicate records.
- Dataset memory usage.

### 4. Column Information
- View column names and data types.
- Check non-null values in each column.
- Identify missing data.

### 5. Statistical Summary
- Generate descriptive statistics for numerical columns.
- Understand count, mean, standard deviation, minimum, maximum, and other statistical values.

### 6. Missing Values Analysis
- Identify missing values in each column.
- Understand the extent of missing data.

### 7. Duplicate Records Analysis
- Find duplicate rows in the dataset.
- View the total number of duplicate records.

### 8. Unique Values Analysis
- Explore the number of unique values in each column.
- Understand the variety of values present in the dataset.

### 9. Data Visualization
- Select numerical columns for visualization.
- Generate histograms with adjustable bin counts.
- Display mean and median values on numerical charts.
- Visualize categorical data using bar charts.
- Choose between horizontal and vertical chart orientations.
- Control the number of categories displayed.

### 10. Correlation Analysis
- Calculate correlations between numerical columns.
- Generate a correlation heatmap.
- Improve heatmap readability for easier interpretation.

### 11. Dataset Filtering
- Apply filters to multiple columns.
- Filter numerical columns using value ranges.
- Filter categorical columns using selected values.
- View the filtered dataset.

### 12. Download Filtered Data
- Download the filtered dataset as a CSV file.
- Use the downloaded data for further analysis.

## Technologies Used

- **Python** – Main programming language
- **Streamlit** – Web application framework
- **Pandas** – Data processing and analysis
- **Matplotlib** – Data visualization

## Project Structure

```text
dataset-analyzer/
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

Follow these steps to run the project locally.

### 1. Clone the Repository

```bash
git clone https://github.com/sharmaparth2502/dataset-analyzer.git
```

### 2. Open the Project Folder

```bash
cd dataset-analyzer
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
streamlit run app.py
```

The application will open in your default web browser.

## How to Use

1. Open the Dataset Analyzer application.
2. Upload a CSV file.
3. Explore the dataset preview and overview.
4. Check column information and statistical summaries.
5. Analyze missing values, duplicates, and unique values.
6. Generate visualizations and correlation heatmaps.
7. Apply filters to explore specific data.
8. Download the filtered dataset if required.

## Future Improvements

- Data cleaning options.
- More advanced visualizations.
- Improved user interface.
- Support for additional dataset formats.
- More detailed analysis and reporting.

## Author

**Parth Sharma**

GitHub: [sharmaparth2502](https://github.com/sharmaparth2502)

---

This project is being developed as a learning project to improve practical skills in Python, data analysis, and application development.