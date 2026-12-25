# Dataset Analyzer

A Streamlit-based CSV analysis application for exploring, analyzing, visualizing, cleaning, comparing, and preparing tabular datasets. Upload a CSV file to inspect data quality, discover patterns, perform statistical analysis, create features, and export results through an interactive interface.

## Features

### 1. Dataset overview and data quality
- Dataset preview with row and column counts.
- Missing-value and duplicate-record summaries.
- Column data types, unique values, completeness, and descriptive statistics.
- Column profiling and detailed column statistics.
- Dataset quality scorecard and missing-data pattern analysis.
- Pairwise missingness relationship analysis.
- Duplicate-row, selected-column duplicate, and duplicate-column detection.
- Numerical range checks and categorical allowed-value validation.
- Dataset schema export and automatic data dictionary generation.

### 2. Analysis and visualization
- Numerical and categorical charts, histograms, box plots, and scatter plots.
- Pairwise numerical comparisons and correlation analysis with heatmaps.
- Correlation-pair ranking and categorical association strength using Cramer's V.
- Permutation-based significance testing for Pearson or Spearman numerical correlation.
- Frequency distributions, cross-tabulations, pivot tables, grouped summaries, and multi-column grouping.
- Numerical percentiles, robust statistics, rolling statistics, and cumulative statistics.
- Numerical distribution shape diagnostics, including skewness, excess kurtosis, coefficient of variation, quartiles, median absolute deviation, and a Jarque-Bera diagnostic.
- Outlier detection method comparison, group-wise outlier detection, outlier removal, IQR capping, and outlier indicator columns.
- Bootstrap confidence interval estimation for numerical statistics.
- Two-group statistical comparison with effect-size reporting.
- Categorical proportion confidence intervals using the Wilson interval.
- Categorical entropy and diversity analysis using Shannon entropy, normalized entropy, and effective category count.
- Numerical trend analysis, including trend direction and fitted trend statistics.
- Target variable analysis and machine-learning readiness audit.
- Time-series lag feature generation.
- Date/time analysis, date feature extraction, date differences, and date-gap analysis.
- Text-column analysis, text feature extraction, and regular-expression text search.
- Pareto category contribution analysis.

### 3. Filtering and data preparation
- Standard dataset filtering and advanced multi-condition filters with AND/OR logic.
- Record search, regular-expression text search, and row-completeness filtering.
- Sorting, ranking, random sampling, stratified sampling, and train-test splitting.
- Column selection, renaming, standardization, removal, and data-type conversion.
- Calculated and conditional column creation.
- Numerical scaling, binning, and other numerical transformations.
- Missing-value handling and custom missing-value token cleaning.
- Missingness indicators and unique row identifier generation.
- Categorical one-hot encoding and rare-category grouping.
- Value replacement, text normalization, and combined dataset cleaning.
- Date-range filtering and date/time feature extraction.

### 4. Dataset comparison and export
- Dataset overview and schema comparison.
- Row-level comparison between two CSV files.
- Period-over-period numerical analysis.
- Numerical distribution and dataset distribution-shift comparison.
- Dataset merge and join.
- Selective column export and downloadable analysis reports/results.

## Getting Started

### Requirements
- Python 3.9 or later
- Streamlit
- pandas
- matplotlib
- numpy

### 1. Clone the repository
```bash
git clone https://github.com/sharmaparth2502/dataset-analyzer.git
cd dataset-analyzer
```

### 2. Create and activate a virtual environment

**Windows PowerShell**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install streamlit pandas matplotlib numpy
```

If a `requirements.txt` file is available and maintained with the project, you can install dependencies with:
```bash
pip install -r requirements.txt
```

### 4. Run the application
```bash
streamlit run app.py
```

Open the local URL displayed in the terminal.

## How to Use
1. Run the application.
2. Upload a CSV file.
3. Open the relevant analysis, visualization, filtering, comparison, or cleaning section.
4. Select the required columns and configure the available options.
5. Review the resulting tables, metrics, or charts.
6. Download generated reports or transformed datasets where download options are provided.

## Project Structure
```text
dataset-analyzer/
├── app.py
├── README.md
└── requirements.txt
```

## Notes
- The original uploaded dataset is not overwritten by analysis tools. Cleaning and transformation workflows create separate results for preview and download.
- Some tools require suitable column types, such as numerical, categorical, text, or date/time columns.
- Many analysis and transformation sections provide downloadable CSV outputs.
- Group-wise outlier detection applies IQR thresholds separately within each category and skips groups below the configured minimum valid-value count.
- Permutation-test results depend on the selected columns, correlation method, sample size, and number of permutations. Statistical significance does not establish causation.
- Entropy describes how evenly category frequencies are distributed; it does not measure category quality. Missing values are treated as a separate category in that analysis.
- For time-based analysis, verify that records are in the intended chronological order when a calculation uses the current row order.
- Statistical results depend on the selected columns, available observations, and assumptions of each method. Interpret them in the context of the dataset.

## Author
**Parth Sharma**

GitHub: [sharmaparth2502](https://github.com/sharmaparth2502)
