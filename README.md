# Dataset Analyzer

A Python-based data analysis and cleaning web application built using **Streamlit, Pandas, and Matplotlib**. Dataset Analyzer allows users to upload CSV files, explore datasets, perform statistical analysis, visualize data, clean records, and download processed datasets — all through an interactive interface.

## Features

### 1. Dataset Upload & Overview
- Upload CSV datasets.
- Automatic encoding fallback for CSV files.
- Dataset preview.
- Overview of rows, columns, duplicate records, and missing values.
- Detailed column information.
- Statistical summary of numerical data.

### 2. Data Quality Analysis
- Missing values analysis.
- Duplicate records detection.
- Unique values analysis.
- Column profiling reports.
- Missing data pattern reports.
- Dataset Quality Scorecard.
- Data validation checks with numerical minimum and maximum limits.

### 3. Data Cleaning
- Remove duplicate records.
- Handle missing values using:
  - Drop missing values.
  - Mean.
  - Median.
  - Mode.
- Remove unwanted columns.
- Convert column data types:
  - Text.
  - Integer.
  - Float.
  - Date.
  - Category.
- Rename columns manually.
- Standardize column names.
- Detect and remove outliers.
- Cap outliers using the IQR method.
- Normalize text data by trimming whitespace, removing repeated spaces, changing text case, and handling empty strings.

### 4. Data Analysis
- Numerical data analysis.
- Categorical data analysis.
- Frequency distribution analysis.
- Text column analysis.
- Grouped data summaries.
- Date and time analysis.
- Calculated column creation using arithmetic operations.
- Advanced multi-condition filtering using AND/OR conditions.
- Random sampling.
- Dataset comparison.

### 5. Data Visualization
- Histograms.
- Categorical charts.
- Box plots.
- Scatter plots.
- Correlation matrix.
- Correlation heatmaps.
- Pairwise numerical comparisons.
- Advanced categorical visualizations.
- Customizable charts.

### 6. Data Export
- Download filtered datasets.
- Download cleaned datasets.
- Export processed datasets as CSV files.
- Download data quality reports.

## Tech Stack

- **Python** – Core programming language.
- **Streamlit** – Interactive web application.
- **Pandas** – Data manipulation and analysis.
- **Matplotlib** – Data visualization.

## Installation & Setup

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

For Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser, usually at:

```text
http://localhost:8501
```

## Project Structure

```text
dataset-analyzer/
│
├── app.py
├── requirements.txt
└── README.md
```

## How to Use

1. Start the application.
2. Upload a CSV dataset.
3. Explore the dataset overview and preview.
4. Analyze missing values, duplicates, numerical and categorical data.
5. Visualize patterns using different charts.
6. Apply filters and cleaning operations.
7. Create calculated columns and perform additional analysis.
8. Download the processed dataset.

## Future Improvements

- Support for additional file formats such as Excel.
- More advanced statistical analysis.
- Additional visualization options.
- Improved data reporting and export capabilities.
- Enhanced user interface and experience.

## Author

**Parth Sharma**

GitHub: [@sharmaparth2502](https://github.com/sharmaparth2502)

---

*Dataset Analyzer is a hands-on project focused on making data analysis, visualization, and cleaning easier through a simple and interactive web application.*