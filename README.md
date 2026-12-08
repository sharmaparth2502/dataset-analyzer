# Dataset Analyzer

Dataset Analyzer is a Python-based Streamlit application for exploring, analyzing, visualizing, comparing, filtering, and cleaning CSV datasets through an interactive interface.

## Features

### Dataset Exploration
- Upload CSV files with encoding fallback.
- Preview uploaded data and inspect dataset dimensions.
- Explore column information, data types, unique values, and statistical summaries.

### Data Quality and Validation
- Analyze missing values, duplicate records, and unique values.
- Generate missing-data pattern and completeness reports.
- Detect numerical outliers using the IQR method.
- Remove outlier rows or cap outlier values.
- Validate numerical columns against user-defined minimum and maximum limits.
- Analyze text values, blank entries, and text lengths.

### Analysis and Visualization
- Generate histograms and categorical visualizations.
- Create box plots and scatter plots.
- Compare numerical columns and inspect pairwise relationships.
- Generate correlation matrices and heatmaps.
- Generate detailed column profiling reports.
- Analyze frequency distributions for categorical and numerical columns.
- Summarize numerical values grouped by categories.
- Analyze date/time columns by day, week, month, quarter, or year.
- Compare the structure and quality of two CSV datasets.

### Filtering and Data Transformation
- Apply multiple filter conditions using AND/OR logic.
- Filter numerical and categorical columns.
- Create random samples or select the first or last rows.
- Create calculated numerical columns using arithmetic operations.
- Rename columns manually or standardize column names.

### Data Cleaning and Export
- Remove duplicate records and unwanted columns.
- Handle missing values using available cleaning options.
- Convert column data types.
- Apply multiple cleaning operations in one workflow.
- Download filtered, sampled, cleaned, and analysis-report CSV files.

## Technologies Used
- Python
- Streamlit
- Pandas
- Matplotlib

## Installation and Setup

1. Clone the repository:

   ```bash
   git clone https://github.com/sharmaparth2502/dataset-analyzer.git
   cd dataset-analyzer
   ```

2. Create a virtual environment:

   ```bash
   python -m venv venv
   ```

3. Activate it on Windows PowerShell:

   ```powershell
   .\venv\Scripts\Activate.ps1
   ```

4. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Run the application:

   ```bash
   streamlit run app.py
   ```

## How to Use
1. Start the Streamlit application.
2. Upload a CSV dataset.
3. Explore the dataset overview and quality reports.
4. Use analysis, visualization, filtering, and transformation tools.
5. Clean the dataset when required.
6. Download the resulting dataset or reports.

## Author
**Parth Sharma**

GitHub: [sharmaparth2502](https://github.com/sharmaparth2502)
