# Dataset Analyzer

A Streamlit-based application for exploring, analyzing, visualizing, cleaning, comparing, and exporting CSV datasets.

## Features

### Dataset overview and data quality
- Dataset overview, preview, column details, and statistical summary
- Data quality analysis, missing-data patterns, and dataset quality scorecard
- Column profiling and detailed column statistics
- Duplicate row checks, selected-column duplicate checks, and duplicate-column detection
- Data validation checks and categorical allowed-value validation
- Dataset schema export and column completeness reporting

### Analysis and visualization
- Numerical and categorical visualizations, box plots, and scatter plots
- Pairwise and direct numerical comparisons
- Correlation analysis, heatmaps, and correlation-pair ranking
- Frequency distributions, pivot tables, grouped summaries, and multi-column grouping
- Categorical cross-tabulation and group-wise summary comparison
- Numerical percentile summaries, binning, rolling statistics, and cumulative statistics
- Date/time analysis, date feature extraction, date-range filtering, date differences, and date-gap analysis
- Text-column analysis, text feature extraction, and regular-expression pattern search
- Period-over-period numerical analysis with absolute and percentage changes
- Category contribution analysis with cumulative contribution percentages
- Numerical transformations including square, square root, natural logarithm, absolute value, and reciprocal

### Filtering and data preparation
- Dataset filtering and advanced multi-condition filtering
- Search dataset records and regular-expression text pattern search
- Row completeness filtering and missingness indicator columns
- Sorting, ranking, random sampling, stratified sampling, and train-test splitting
- Column renaming, standardization, removal, and data-type conversion
- Calculated and conditional column creation
- Numerical scaling and outlier detection, removal, capping, and indicator columns
- Missing-value handling and custom missing-value token cleaning
- Categorical one-hot encoding and rare-category grouping
- Replace column values and clean the entire dataset
- Generate unique row identifiers

### Dataset comparison and export
- Dataset overview and schema comparison
- Row-level comparison between two CSV files
- Numerical and categorical distribution comparison between two datasets
- Dataset merge and join
- Selective dataset export and downloadable reports/results

## Getting Started

### Requirements
- Python 3.9 or later
- Streamlit
- pandas
- matplotlib

### Install dependencies

```bash
pip install streamlit pandas matplotlib
```

### Run the application

```bash
streamlit run app.py
```

Then open the local URL displayed in the terminal, upload a CSV file, and use the expandable sections to analyze or prepare your data.

## Notes
- The uploaded source dataset is not modified by analysis tools. Cleaning and transformation features create separate results that can be previewed and downloaded.
- Some features require suitable columns, such as numerical, categorical, text, or date-like columns.
- The application supports CSV uploads and provides downloadable CSV outputs for many analysis and cleaning operations.
