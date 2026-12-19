# Dataset Analyzer

A Streamlit-based application for exploring, analyzing, visualizing, comparing, and cleaning CSV datasets. The app is designed to make common data-analysis workflows accessible through an interactive interface.

## Features

- Dataset Overview
- Data Quality
- Outlier Detection
- Remove Outliers
- Cap Outliers
- Column Profiling Report
- Visualization Settings
- Numerical Visualization
- Categorical Visualization
- Box Plot
- Scatter Plot
- Pairwise Numerical Comparison
- Direct Numerical Column Comparison
- Correlation
- Filter Dataset
- Advanced Multi-Condition Filtering
- Grouped Data Summary
- Date and Time Analysis
- Dataset Comparison
- Random Data Sampling
- Column Name Tools
- Data Validation Checks
- Frequency Distribution Analysis
- Missing Data Pattern Report
- Text Column Analysis
- Calculated Column Creator
- Dataset Quality Scorecard
- Text Data Normalization
- Column Value Explorer
- Pivot Table Builder
- Train-Test Dataset Split
- Date Feature Extraction
- Numerical Binning
- Duplicate Check by Selected Columns
- Categorical One-Hot Encoding
- Correlation Pair Ranking
- Remove Duplicate Rows
- Handle Missing Values
- Remove Columns
- Change Column Data Type
- Combined Cleaning Workflow
- Sort and Rank Records
- Search Dataset Records
- Replace Column Values
- Numerical Data Scaling
- Multi-Column Grouping Analysis
- Detailed Column Statistics Report
- Selective Dataset Export
- Row Completeness Filter
- Multi-Column Sorting
- Stratified Sampling
- Missingness Indicator Columns
- Percentile Ranking
- Text Feature Extraction
- Date Range Filtering
- Rolling Statistics for Numerical Data
- IQR-Based Outlier Indicator Columns
- Date Difference Feature Generator
- Dataset Merge and Join
- Stratified Data Sampling
- Sampling each group separately preserves its share of the
- selected column in the resulting dataset.
- Cumulative Statistics
- Duplicate Column Detection
- Rare Category Grouping
- Conditional Column Creator
- Categorical Data Validation
- Dataset Schema Export
- Numerical Distribution Comparison
- Custom Missing Value Token Cleaner
- Dataset Row Identifier Generator
- Group-wise Summary Comparison
- Date Gap Analysis

## Getting Started

### Requirements
- Python 3.10 or newer
- Streamlit
- pandas
- matplotlib

### Install dependencies

```powershell
pip install -r requirements.txt
```

### Run the application

```powershell
streamlit run app.py
```

Open the local URL printed in the terminal, upload a CSV file, and use the expandable sections to explore the available tools.

## Notes
- The uploaded dataset is used as the source for analysis. Cleaning and transformation tools generally prepare a separate downloadable result rather than silently overwriting the uploaded file.
- Some tools require particular column types, such as numerical or categorical columns. The interface explains when a required column type is unavailable.
- Exported datasets and reports are available as CSV downloads.
