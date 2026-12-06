# Dataset Analyzer

A Python-based web application built with Streamlit that helps users upload, explore, analyze, visualize, and clean datasets through a simple and interactive interface.

The project is designed to make common data analysis and preprocessing tasks easier without requiring users to write code.

## Features

### 1. Dataset Upload and Preview
- Upload CSV datasets.
- Preview uploaded data in an interactive table.
- View dataset dimensions (rows and columns).
- Explore column names and data types.

### 2. Dataset Overview
- View basic dataset information.
- Generate descriptive statistical summaries.
- Explore numerical and categorical columns.
- Analyze the overall structure of the dataset.

### 3. Data Quality Analysis
- Identify missing values.
- View missing value counts and percentages.
- Find duplicate records.
- Analyze unique values in columns.
- Inspect column data types.

### 4. Data Visualization
- Generate histograms for numerical columns.
- Create box plots.
- Create scatter plots.
- Compare multiple numerical columns.
- Generate categorical visualizations.
- View correlation matrices and heatmaps.
- Customize chart titles and visualization settings.

### 5. Outlier Analysis
- Detect outliers using the Interquartile Range (IQR) method.
- Customize the IQR multiplier.
- View outlier counts and percentages.
- Inspect detected outlier records.

### 6. Data Cleaning
- Remove duplicate rows.
- Handle missing values using:
  - Mean
  - Median
  - Mode
  - Row removal
- Remove unwanted columns.
- Convert column data types.
- Apply multiple cleaning operations through a combined cleaning workflow.

### 7. Outlier Cleaning
- Remove rows containing detected outliers.
- Cap extreme numerical values using IQR-based boundaries.
- Review the dataset after outlier treatment.

### 8. Column Profiling Report
- Generate a detailed report for every column.
- View total, filled, missing, and unique values.
- Calculate missing value percentages and data completeness.
- View numerical statistics such as mean, median, minimum, maximum, and standard deviation.
- Identify the most frequent values in non-numerical columns.
- Inspect individual columns and their value distributions.
- Download the profiling report as a CSV file.

### 9. Filtering and Exporting
- Filter datasets based on column values.
- Preview filtered results.
- Download cleaned or filtered datasets as CSV files.
- Export column profiling reports.

## Technologies Used

- **Python** – Main programming language.
- **Streamlit** – Interactive web application framework.
- **Pandas** – Data manipulation and analysis.
- **Matplotlib** – Data visualization.

## Project Structure

```text
dataset-analyzer/
│
├── app.py
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/sharmaparth2502/dataset-analyzer.git
```

### 2. Navigate to the Project Directory

```bash
cd dataset-analyzer
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

**Windows:**

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

If you do not have a requirements file, install the required packages using:

```bash
pip install streamlit pandas matplotlib
```

### 6. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## How to Use

1. Start the application.
2. Upload a CSV dataset.
3. Explore the dataset overview and data quality information.
4. Analyze columns using statistical summaries and visualizations.
5. Identify missing values, duplicates, and outliers.
6. Apply the required data cleaning operations.
7. Generate a column profiling report.
8. Download the processed dataset or report.

## Future Improvements

- Support for additional dataset formats such as Excel.
- More advanced statistical analysis.
- Additional visualization options.
- Improved reporting and export functionality.
- Enhanced data preprocessing capabilities.

## Author

**Parth Sharma**

GitHub: [@sharmaparth2502](https://github.com/sharmaparth2502)

---

This project is being developed as a learning and portfolio project to explore Python, data analysis, data visualization, and interactive application development.