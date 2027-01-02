# Dataset Analyzer

A Streamlit-based application for exploring, analyzing, visualizing, comparing, and cleaning CSV datasets. Upload a CSV file to access a collection of data-quality checks, statistical tools, visualizations, feature-engineering utilities, and downloadable outputs.

## Features

### Dataset overview and data quality
- Dataset summary, preview, column details, and descriptive statistics
- Dataset memory-usage analysis with per-column byte/KB usage, percentage share, a largest-column summary, a chart, and a downloadable CSV report
- Missing-value and duplicate-record analysis
- Unique-value inspection and data validation checks
- Categorical validation and data-quality diagnostics
- Data dictionary generation and machine-learning readiness audit

### Data cleaning and preparation
- Missing-value handling and duplicate removal
- Column removal, renaming, and name standardization
- Data-type conversion and numerical transformations
- Filtering, sampling, and numerical binning
- Feature creation for text, dates, and time-series data

### Statistical analysis
- Descriptive and robust numerical statistics
- Correlation, partial correlation, covariance, and association analysis
- Pearson and Spearman rank-correlation analysis, including comparison of selected variable pairs
- Hypothesis tests, permutation tests, confidence intervals, and ANOVA
- Chi-Square Test of Independence with observed and expected frequency tables, Cramer's V, and an approximate p-value
- Kruskal-Wallis H Test for comparing independent groups, including tie correction, group summaries, and a box plot
- Mann-Whitney U Test for comparing two independent groups, with tie and continuity corrections
- Friedman Test for comparing three or more related measurements, including tie correction
- Fisher's Exact Test for association in a selected 2 × 2 categorical contingency table
- Levene Test for assessing equality of variances across groups
- Wilcoxon Signed-Rank Test for comparing paired numerical measurements
- Kendall's Tau-b rank correlation for assessing monotonic association while adjusting the coefficient for tied ranks
- One-Sample t-Test for comparing a numerical sample mean with a hypothesized population mean
- Paired t-Test for comparing the mean difference between two matched numerical measurements
- Welch's Two-Sample t-Test for comparing two independent group means without assuming equal variances
- Exact Sign Test for paired measurements using the direction of non-zero differences
- McNemar's Test for assessing changes in paired binary categorical outcomes
- Runs Test for checking sequence randomness around a selected numerical threshold
- Normality assessment using the Jarque-Bera test, with skewness and kurtosis statistics
- Outlier detection and distribution diagnostics
- Principal Component Analysis (PCA)
- Benford's Law leading-digit comparison

### Regression analysis
- Simple linear regression using one numerical predictor and one numerical outcome
- Multiple linear regression using multiple numerical predictors for one numerical target
- Polynomial regression for exploring curved relationships between two numerical columns
- Model coefficients and fit metrics, including R-squared, RMSE, and MAE; adjusted R-squared is also reported for multiple linear regression
- Observed-versus-predicted comparisons, residual plots, and downloadable prediction results

### Visualization and relationships
- Numerical and categorical charts
- Correlation and association matrices
- Distribution, trend, and group-wise comparisons
- Time-series and rolling-statistic visualizations

### Dataset comparison and reporting
- Compare dataset structure and contents
- Period-over-period and distribution-shift analysis
- Export selected analysis results and processed datasets as CSV files

## Requirements

- Python 3.10 or later
- Streamlit
- pandas
- NumPy
- Matplotlib

## Installation

Clone the repository:

```bash
git clone https://github.com/sharmaparth2502/dataset-analyzer.git
cd dataset-analyzer
```

Create and activate a virtual environment (recommended):

```bash
python -m venv venv
```

Windows PowerShell:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal, usually `http://localhost:8501`.

## How to use

1. Start the Streamlit application.
2. Upload a CSV file.
3. Explore the analysis sections and select the columns or options required by each tool.
4. Review the generated tables, metrics, and charts.
5. Download available results or processed datasets as CSV files.

## Notes

- Some analyses require numerical columns, categorical columns, date-like values, or a minimum number of valid records.
- Regression analyses use complete, valid observations for the selected columns. The available fit metrics describe the fitted data and should not be treated as proof of causation or guaranteed predictive performance.
- Time-series tools generally use the current row order. Sort the data chronologically before using them when appropriate.
- Statistical outputs are exploratory and should be interpreted in the context of the dataset. For example, a deviation from Benford's Law is not evidence of wrongdoing by itself.
- Spearman correlation measures monotonic association, while Pearson correlation measures linear association; neither establishes causation.
- The Jarque-Bera test evaluates departures from normality using skewness and kurtosis. Its reported p-value uses a large-sample chi-square approximation, so interpret results carefully for small samples or dependent observations.
- Some statistical tests report approximate p-values based on large-sample normal or chi-square distributions rather than exact small-sample calculations. Check the explanation shown by each test and interpret results in light of sample size and test assumptions.
- The Chi-Square and Fisher's Exact tests assess association between categorical variables; they do not establish causation. Fisher's Exact Test is limited to a selected 2 × 2 table.
- The Kruskal-Wallis and Mann-Whitney tests compare independent groups, while the Friedman and Wilcoxon signed-rank tests are intended for related or paired measurements. Choose a test that matches the study design and observation structure.
- Levene's test assesses whether group variances are equal; it does not test whether group means are equal.
- Kendall's Tau-b, the t-tests, McNemar's test, and the runs test rely on their stated sampling and pairing assumptions. Some reported p-values use large-sample approximations; the paired sign test reports an exact binomial p-value.
- The app does not upload datasets to a separate service; processing is performed by the running Streamlit application.

## Project structure

```text
dataset-analyzer/
├── app.py
├── requirements.txt
└── README.md
```

## Author

Parth Sharma

## License

No license has been specified for this repository yet.
