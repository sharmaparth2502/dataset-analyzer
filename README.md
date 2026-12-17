# Dataset Analyzer

A Streamlit-based CSV analysis application that helps users inspect, visualize, compare, filter, transform, and clean tabular datasets through an interactive interface.

## Features

### Dataset overview and quality
- CSV upload with fallback support for Latin-1 encoded files.
- Dataset preview, row and column counts, missing-value count, and duplicate-row count.
- Column data types, filled values, missing values, unique values, and statistical summaries.
- Column profiling report with completeness percentages and individual column details.
- Dataset quality scorecard and missing-data pattern report.
- Data validation checks for numerical ranges.

### Analysis and visualization
- Numerical histograms, categorical charts, box plots, and scatter plots.
- Pairwise numerical comparison and correlation analysis with a heatmap.
- Outlier detection, outlier removal, and IQR-based outlier capping.
- Frequency distribution analysis for categorical and numerical columns.
- Text-column analysis and detailed column statistics.
- Grouped summaries, multi-column grouping, and pivot-table analysis.
- Categorical cross-tabulation with counts, row percentages, or column percentages.
- Rolling numerical statistics (mean, sum, minimum, maximum, and standard deviation).
- Correlation pair ranking and numerical percentile ranking.

### Filtering, sampling, and comparison
- Standard column-based filters and advanced multi-condition filters using AND/OR logic.
- Date-range filtering and date/time analysis.
- Random, first-row, and last-row sampling.
- Stratified sampling by categorical groups.
- Multi-column sorting and record search.
- Row completeness filtering.
- Dataset comparison using a second CSV upload.

### Data cleaning and transformation
- Remove duplicate rows and check duplicates across selected columns.
- Handle missing values and remove unwanted columns.
- Convert column data types and clean an entire dataset in one workflow.
- Rename columns manually or standardize column names.
- Replace selected column values and normalize text.
- Numerical data scaling and numerical binning.
- Create calculated columns and extract date features.
- Create missingness indicator columns and IQR-based outlier indicator columns.
- Extract character-count and word-count text features.
- Generate date-difference features between two date-like columns.
- One-hot encode categorical columns.
- Select columns and export a customized dataset.

### Downloads
Most analysis and transformation sections provide CSV downloads of their generated tables or updated datasets.

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/sharmaparth2502/dataset-analyzer.git
cd dataset-analyzer
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv venv
.env\Scripts\Activate.ps1
```

macOS / Linux:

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

Streamlit will display a local URL in the terminal. Open that URL in your browser.

## How to Use

1. Start the application.
2. Upload a CSV file using the file uploader.
3. Expand the analysis, visualization, filtering, or cleaning sections you need.
4. Select the relevant columns and configure the available options.
5. Review the generated tables, charts, or transformed dataset.
6. Use the download buttons to export results where available.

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
- Matplotlib

## Notes

- The application analyzes the uploaded dataset in memory; it does not overwrite the original CSV file.
- Transformation sections generally create a separate result for preview and download.
- Rolling statistics use the current row order. Sort records first if the intended calculation depends on chronological order.
- Date-based features rely on columns detected as datetime fields or columns whose names contain `date` or `time`.
- For reliable results, review inferred data types and date parsing before interpreting analysis outputs.

## Future Improvements

- Automated test coverage for analysis and transformation workflows.
- Additional interactive visualizations and export formats.
- More configurable data-quality rules and reporting.
- Deployment with a streamlined user experience.

## Author

**Parth Sharma**

GitHub: [sharmaparth2502](https://github.com/sharmaparth2502)

## License

This project is available under the terms of the license specified in the repository. If no license file is present, all rights are reserved by the author.

## Additional Data Operations

### Dataset Merge and Join
- Upload a second CSV dataset.
- Merge datasets using matching columns.
- Supports Inner, Left, Right, and Outer joins.
- Customize suffixes for overlapping columns.
- Preview and download merged datasets.

### Stratified Data Sampling
- Generate samples while maintaining category proportions.
- Select the column used for stratification.
- Customize sample percentage and random seed.
- Preview and download sampled datasets.

### Cumulative Statistics
- Calculate cumulative sum, maximum, minimum, and average.
- Select multiple numerical columns.
- Generate additional statistical columns.
- Download the transformed dataset.

### Duplicate Column Detection
- Identify columns containing identical values.
- Group matching columns for easier inspection.
- Display duplicate column group counts.
- Original dataset remains unchanged.

### Additional data validation and transformation
- Group infrequent categorical values under a configurable replacement label.
- Create a new column from numerical or text-based conditions.
- Validate categorical columns against a user-defined list of allowed values.
- Export a dataset schema report with data types, missing-value counts, completeness, and unique-value counts.

### Numerical distribution comparison
- Select two numerical columns for comparison.
- Review descriptive statistics side by side.
- Compare distributions with an overlaid histogram.

