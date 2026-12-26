# Dataset Analyzer

A Streamlit-based CSV analysis tool for exploring, visualizing, comparing, cleaning, and preparing tabular datasets.

## Overview

Dataset Analyzer lets you upload a CSV file and work with its contents through an interactive Streamlit interface. It brings dataset summaries, data-quality checks, visual exploration, filtering, cleaning, feature creation, statistical analysis, and export options into one application.

## Features

### Dataset overview and quality

- Dataset Overview
- Data Quality Analysis
- Column Profiling Report
- Dataset Quality Scorecard
- Detailed Column Statistics Report
- Data Dictionary Generator
- Dataset Schema Export

### Cleaning and preparation

- Remove Outliers
- Cap Outliers
- Remove Duplicate Rows
- Handle Missing Values
- Remove Columns
- Change Column Data Type
- Clean Entire Dataset
- Text Data Normalization
- Custom Missing Value Token Cleaner
- Replace Column Values
- Numerical Data Scaling
- Numerical Data Transformation
- Duplicate Check by Selected Columns
- Duplicate Column Detection

### Filtering, sorting and sampling

- Filter Dataset
- Advanced Multi-Condition Filtering
- Random Data Sampling
- Sort and Rank Records
- Search Dataset Records
- Date Range Filtering
- Row Completeness Filter
- Multi-Column Sorting
- Stratified Sampling
- Stratified Data Sampling
- Selective Dataset Export

### Exploration and visualization

- Visualization Settings
- Numerical Data Visualization
- Advanced Categorical Visualization
- Box Plot Visualization
- Scatter Plot Visualization
- Pairwise Numerical Comparison
- Numerical Column Comparison
- Frequency Distribution Analysis
- Text Column Analysis
- Column Value Explorer
- Pivot Table Builder
- Categorical Cross-Tabulation Analysis
- Numerical Distribution Comparison
- Category Contribution (Pareto) Analysis
- Dataset Distribution Shift Comparison

### Feature engineering and transformation

- Column Name Tools
- Calculated Column Creator
- Date Feature Extraction
- Numerical Binning
- Categorical One-Hot Encoding
- Missingness Indicator Columns
- Text Feature Extraction
- IQR-Based Outlier Indicator Columns
- Date Difference Feature Generator
- Conditional Column Creator
- Dataset Row Identifier Generator
- Time Series Lag Feature Generator
- Rolling Statistics for Numerical Data
- Cumulative Statistics

### Statistical analysis

- Correlation Analysis
- Correlation Pair Ranking
- Period-over-Period Numeric Analysis
- Pairwise Missingness Relationship Analysis
- Categorical Association Strength
- Robust Numerical Statistics
- Outlier Detection Method Comparison
- Bootstrap Confidence Interval Estimator
- Two-Group Statistical Comparison
- Numerical Trend Analysis
- Categorical Proportion Confidence Intervals
- Categorical Entropy and Diversity Analysis
- Group-wise Outlier Detection
- Permutation Test for Numerical Correlation
- Numerical Distribution Shape Diagnostics

### Validation, comparison and machine-learning readiness

- Data Validation Checks
- Categorical Data Validation
- Train-Test Dataset Split
- Dataset Comparison
- Multi-Column Grouping Analysis
- Grouped Data Summary
- Group-wise Summary Comparison
- Row-Level Dataset Comparison
- Target Variable Analysis
- Machine Learning Readiness Audit

### Date, text and missingness analysis

- Missing Data Pattern Report
- Category-wise Missingness Analysis
- Date and Time Analysis
- Date Gap Analysis
- Text Pattern Search

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/sharmaparth2502/dataset-analyzer.git
cd dataset-analyzer
```

### 2. Create and activate a virtual environment (recommended)

On Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

On macOS/Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

Streamlit will provide a local URL in the terminal. Open that URL in your browser.

## How to Use

1. Start the application using the command above.
2. Upload a CSV file using the file uploader.
3. Explore the dataset overview, column details, and statistical summary.
4. Open the relevant analysis or cleaning sections and choose the columns and options.
5. Review the displayed tables, summaries, and charts.
6. Use the available download buttons to export supported results.

## Project Structure

```text
dataset-analyzer/
├── app.py
├── requirements.txt
└── README.md
```

## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Matplotlib

## Notes

- The application currently accepts CSV uploads.
- Some analyses are available only when the uploaded dataset contains suitable column types or enough records.
- Statistical tests and diagnostic measures have assumptions and limitations; interpret their results in the context of the dataset.
- The app includes downloadable outputs in the sections where export is provided.

## Future Improvements

- Organize the growing set of tools into clearer top-level navigation groups.
- Continue regression testing and improve edge-case handling.
- Refine the interface and documentation as the feature set is finalized.

## Author

[Parth Sharma](https://github.com/sharmaparth2502)

## License

No license has been specified for this repository yet.
