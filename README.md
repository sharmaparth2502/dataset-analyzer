# Dataset Analyzer

Dataset Analyzer is a Python-based web application built using Streamlit that helps users explore, analyze, visualize, compare, filter, and clean CSV datasets through an interactive interface.

## Features

### 1. Dataset Exploration
- Upload CSV files.
- Preview uploaded datasets.
- View dataset dimensions (rows and columns).
- Explore column information and data types.
- View statistical summaries of numerical columns.

### 2. Data Quality Analysis
- Analyze missing values in the dataset.
- Identify duplicate records.
- Explore unique values in individual columns.
- Detect numerical outliers using the IQR method.
- Remove outlier records.
- Cap outlier values.

### 3. Data Visualization
- Generate histograms for numerical columns.
- Create categorical data visualizations.
- Generate box plots.
- Create scatter plots.
- Compare numerical columns.
- Perform pairwise numerical comparisons.
- Generate correlation matrices and heatmaps.
- Customize visualization settings.

### 4. Advanced Data Analysis
- Generate detailed column profiling reports.
- Analyze numerical data grouped by categories.
- Perform date and time analysis.
- Group date records by day, week, month, quarter, and year.
- Compare two datasets based on their structure and data quality.

### 5. Data Filtering and Sampling
- Filter datasets using multiple conditions.
- Apply AND/OR logic between filter conditions.
- Filter numerical and categorical columns.
- Generate random samples from datasets.
- Select the first or last rows.
- Download filtered and sampled datasets.

### 6. Data Cleaning
- Remove duplicate records.
- Handle missing values.
- Fill missing numerical values using mean or median.
- Handle missing categorical values using mode.
- Remove unwanted columns.
- Convert column data types.
- Rename columns manually.
- Standardize column names.
- Perform multiple cleaning operations through a combined workflow.
- Download cleaned datasets.

## Technologies Used

- Python
- Streamlit
- Pandas
- Matplotlib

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

The application will open in your default browser.

## Project Structure

```text
dataset-analyzer/
│
├── app.py
├── requirements.txt
├── README.md
└── venv/
```

## How to Use

1. Run the Streamlit application.
2. Upload a CSV dataset.
3. Explore the dataset overview and data quality.
4. Analyze and visualize numerical and categorical data.
5. Apply filters and sampling when required.
6. Clean the dataset using the available cleaning tools.
7. Download the processed dataset or analysis reports.

## Future Improvements

- Support for additional file formats such as Excel.
- More advanced statistical analysis.
- Additional visualization options.
- Improved data processing capabilities.
- Enhanced user interface and experience.

## Author

**Parth Sharma**

GitHub: [sharmaparth2502](https://github.com/sharmaparth2502)

---

This project was developed to make dataset exploration, analysis, visualization, and cleaning easier through a simple and interactive web application.