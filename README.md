# Dataset Analyzer

A Streamlit-based application for exploring, analyzing, visualizing,
comparing, and cleaning CSV datasets. Upload a CSV file and use the
available tools to inspect data quality, understand patterns, perform
statistical analysis, prepare data, and export results.

## Features

The application currently includes the following tools:

### 1. Dataset overview and data quality

-   Dataset overview with row/column counts, missing-value and
    duplicate-row counts
-   Dataset preview, column details, and statistical summary
-   Data quality analysis and quality scorecard
-   Column profiling and detailed column statistics reports
-   Missing-data pattern report and category-wise missingness analysis
-   Pairwise missingness relationship analysis
-   Row completeness filtering and missingness indicator columns
-   Data validation checks and categorical data validation
-   Dataset schema export, data dictionary generation, and dataset
    quality reporting

### 2. Data cleaning and preparation

-   Remove duplicate rows and check duplicates across selected columns
-   Handle missing values
-   Remove unwanted columns
-   Change column data types
-   Clean the entire dataset through a combined workflow
-   Remove or cap outliers
-   Custom missing-value-token cleaning
-   Text data normalization
-   Replace column values
-   Numerical data scaling and numerical transformations
-   Duplicate-column detection

### 3. Filtering, sorting, sampling, and combining data

-   Dataset filtering and advanced multi-condition filtering
-   Date-range filtering and dataset record search
-   Sort and rank records; multi-column sorting
-   Random sampling and stratified sampling
-   Stratified data sampling
-   Train-test dataset splitting
-   Dataset merge and join
-   Dataset comparison and row-level dataset comparison
-   Selective dataset export

### 4. Exploratory data analysis and visualization

-   Numerical data visualization
-   Advanced categorical visualization
-   Box plots and scatter plots
-   Pairwise numerical comparison and numerical column comparison
-   Correlation analysis and correlation-pair ranking
-   Frequency distributions and column value exploration
-   Grouped data summaries and multi-column grouping analysis
-   Pivot table builder and categorical cross-tabulation
-   Category contribution (Pareto) analysis
-   Numerical distribution comparison and distribution-shift comparison
-   Numerical distribution shape diagnostics
-   Robust numerical statistics

### 5. Statistical analysis

-   Categorical entropy and diversity analysis
-   Categorical association strength and Cramer's V association matrix
-   Two-group statistical comparison
-   Multi-group numerical comparison (ANOVA)
-   Permutation testing for numerical correlation
-   Bootstrap confidence interval estimation
-   Categorical proportion confidence intervals
-   Bland-Altman agreement analysis
-   Partial correlation analysis
-   Variance Inflation Factor (VIF) analysis
-   Group-wise summary comparison and group-wise outlier detection
-   Outlier detection method comparison

### 6. Feature engineering and transformations

-   Calculated and conditional column creation
-   Date feature extraction and date-difference feature generation
-   Date-gap analysis
-   Numerical binning and percentile ranking
-   Text feature extraction and text-pattern search
-   Categorical one-hot encoding and rare-category grouping
-   Dataset row-identifier generation
-   Time-series lag feature generation
-   Rolling statistics and cumulative statistics
-   Numerical trend analysis
-   Period-over-period numerical analysis

### 7. Machine-learning and multivariate analysis

-   Machine-learning readiness audit
-   Target-variable analysis
-   Principal Component Analysis (PCA)
-   Numerical covariance matrix analysis
-   Train-test dataset split

## Getting started

### Requirements

-   Python 3.10 or newer recommended
-   Streamlit
-   pandas
-   NumPy
-   Matplotlib

### Installation

1.  Clone the repository:

    ``` bash
    git clone https://github.com/sharmaparth2502/dataset-analyzer.git
    cd dataset-analyzer
    ```

2.  (Recommended) Create and activate a virtual environment.

    **Windows PowerShell:**

    ``` powershell
    python -m venv venv
    .\venv\Scripts\Activate.ps1
    ```

    **macOS / Linux:**

    ``` bash
    python -m venv venv
    source venv/bin/activate
    ```

3.  Install the dependencies:

    ``` bash
    pip install streamlit pandas numpy matplotlib
    ```

4.  Start the application:

    ``` bash
    streamlit run app.py
    ```

5.  Open the local URL printed by Streamlit in your browser, then upload
    a CSV file.

## Using the application

1.  Upload a `.csv` file using the file uploader.
2.  Review the dataset overview and available analysis sections.
3.  Open the relevant tools to explore, clean, filter, transform, or
    compare data.
4.  Where a tool provides an export option, download its result as a CSV
    file.

The application attempts a standard CSV read first and retries with
`latin-1` encoding if a Unicode decoding error occurs. It displays an
error for unreadable or empty CSV files.

## Project structure

``` text
dataset-analyzer/
├── app.py
└── README.md
```

## Notes

-   The application works with CSV files.
-   Analysis options depend on the data types and columns present in the
    uploaded dataset.
-   Some tools require numerical, categorical, or date-like columns.
-   Export availability depends on the selected tool.
-   The tools are presented as Streamlit sections in the current
    application interface.

## Future improvements

Potential future work includes further interface organization, expanded
testing across varied datasets, and additional analysis capabilities.

## License

No license is specified in this repository yet. Add a `LICENSE` file if
you intend to publish the project under a particular open-source
license.
