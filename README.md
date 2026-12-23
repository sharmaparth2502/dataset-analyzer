# Dataset Analyzer

A Streamlit-based application for exploring, analyzing, visualizing,
cleaning, comparing, and exporting CSV datasets. Upload a dataset and
use the available tools to understand its structure, assess data
quality, discover patterns, prepare data, and download analysis results.

## Features

### Dataset overview and data quality

-   Dataset overview with row count, column count, missing values,
    duplicate records, dataset preview, column details, and statistical
    summary
-   Data quality analysis, missing-data patterns, and dataset quality
    scorecard
-   Column profiling and detailed column statistics
-   Duplicate row checks, selected-column duplicate checks, and
    duplicate-column detection
-   Data validation checks and categorical allowed-value validation
-   Dataset schema export, column completeness reporting, and automatic
    data dictionary generation
-   Pairwise missingness relationship analysis
-   Missingness indicators and row-completeness analysis

### Analysis and visualization

-   Numerical and categorical visualizations, histograms, box plots, and
    scatter plots
-   Pairwise and direct numerical comparisons
-   Correlation analysis, correlation heatmaps, and correlation-pair
    ranking
-   Categorical association strength analysis using Cramer's V
-   Frequency distributions, pivot tables, grouped summaries, and
    multi-column grouping
-   Categorical cross-tabulation and group-wise summary comparison
-   Numerical percentile summaries, robust numerical statistics,
    binning, rolling statistics, and cumulative statistics
-   Outlier detection with method comparison, plus outlier removal,
    capping, and indicator columns
-   Bootstrap confidence interval estimation for numerical statistics
-   Two-group statistical comparison with permutation testing and
    effect-size reporting
-   Categorical proportion confidence intervals
-   Numerical trend analysis
-   Target variable analysis and machine-learning readiness audit
-   Time-series lag feature generation
-   Date/time analysis, date feature extraction, date-range filtering,
    date differences, and date-gap analysis
-   Text-column analysis, text feature extraction, and text pattern
    search
-   Pareto category contribution analysis

### Filtering and data preparation

-   Dataset filtering and advanced multi-condition filtering
-   Search dataset records and regular-expression text pattern search
-   Row completeness filtering and missingness indicator columns
-   Sorting, ranking, random sampling, stratified sampling, and
    train-test splitting
-   Column renaming, standardization, removal, and data-type conversion
-   Calculated and conditional column creation
-   Numerical scaling and numerical data transformations
-   Missing-value handling and custom missing-value token cleaning
-   Categorical one-hot encoding and rare-category grouping
-   Replace column values and clean the entire dataset
-   Generate unique row identifiers
-   Date-range filtering and date/time feature extraction

### Dataset comparison and export

-   Dataset overview and schema comparison
-   Row-level comparison between two CSV files
-   Period-over-period numerical analysis
-   Numerical distribution and dataset distribution-shift comparison
-   Category contribution (Pareto) analysis
-   Dataset merge and join
-   Selective dataset export and downloadable analysis reports/results

## Getting Started

### Requirements

-   Python 3.9 or later
-   Streamlit
-   pandas
-   matplotlib
-   numpy

### Install dependencies

``` bash
pip install streamlit pandas matplotlib numpy
```

### Run the application

``` bash
streamlit run app.py
```

Then open the local URL displayed in the terminal, upload a CSV file,
and use the available sections to analyze or prepare your data.

## Notes

-   The uploaded source dataset is not modified by analysis tools.
    Cleaning and transformation features create separate results that
    can be previewed and downloaded.
-   Some features require suitable columns, such as numerical,
    categorical, text, or date-like columns.
-   The application supports CSV uploads and provides downloadable CSV
    outputs for many analysis and cleaning operations.
-   For time-based analysis, check that the dataset is in the intended
    chronological order when a feature uses row order.
