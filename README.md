# Dataset Analyzer

A Streamlit-based CSV analysis application that helps users inspect, visualize, compare, filter, transform, and clean tabular datasets through an interactive interface.

## Features

### Dataset Overview and Data Quality
- Upload CSV files, including fallback support for Latin-1 encoded files.
- Review dataset dimensions, previews, missing values, duplicate rows, and column data types.
- Explore filled values, missing values, unique values, and statistical summaries.
- Generate column profiling reports with completeness percentages and individual column details.
- Review a dataset quality scorecard and missing-data patterns.
- Run numerical range validation checks.
- Validate categorical columns against a user-defined list of allowed values.
- Detect duplicate columns containing identical values.

### Data Analysis and Visualization
- Create numerical histograms, categorical charts, box plots, and scatter plots.
- Compare numerical columns using pairwise comparisons and distribution histograms.
- Analyze correlations with a heatmap and rank highly correlated numerical pairs.
- Detect outliers, remove them, cap values using IQR-based limits, and create outlier indicator columns.
- Analyze frequency distributions for categorical and numerical columns.
- Explore text-column characteristics and detailed column statistics.
- Generate grouped summaries, multi-column grouping analysis, and pivot tables.
- Analyze categorical cross-tabulations using counts, row percentages, or column percentages.
- Calculate rolling statistics and cumulative sum, maximum, minimum, and average values.
- Calculate percentile ranks for numerical columns.

### Filtering, Sampling, and Dataset Comparison
- Filter records using standard column filters and advanced multi-condition AND/OR logic.
- Filter records by date ranges and analyze date/time information.
- Search records and sort by one or multiple columns.
- Generate random, first-row, or last-row samples.
- Perform stratified sampling and stratified data sampling to maintain category proportions.
- Filter rows based on completeness.
- Compare the uploaded dataset with a second CSV file.
- Merge two datasets using matching columns with Inner, Left, Right, or Outer joins.
- Customize suffixes for overlapping columns and download merged results.

### Data Cleaning and Transformation
- Remove duplicate rows or check duplicates across selected columns.
- Handle missing values and remove unwanted columns.
- Convert column data types and clean a dataset through a combined workflow.
- Rename columns manually or standardize column names.
- Replace selected values and normalize text.
- Scale numerical data and create numerical bins.
- Create calculated columns using numerical columns.
- Create conditional columns using numerical or text-based conditions.
- Group infrequent categorical values under a configurable replacement label.
- Create missingness indicator columns.
- Extract date features and calculate date differences between date-like columns.
- Extract character-count and word-count text features.
- One-hot encode categorical columns.
- Export selected columns and customized datasets.

### Reports and Downloads
- Export a dataset schema report containing column names, data types, missing-value counts, completeness, and unique-value counts.
- Download generated analysis tables, reports, sampled datasets, merged datasets, and transformed datasets wherever download options are provided.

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
.\venv\Scripts\Activate.ps1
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
3. Expand the analysis, visualization, filtering, or cleaning sections you want to use.
4. Select the relevant columns and configure the available options.
5. Review the generated tables, charts, validation results, or transformed datasets.
6. Use the available download buttons to export results.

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

- The application processes uploaded datasets in memory and does not overwrite the original CSV file.
- Transformation sections generally create a separate result for preview and download.
- Rolling statistics use the current row order. Sort records first if the intended calculation depends on chronological order.
- Date-based features depend on the application's date detection and parsing for the selected columns.
- Review inferred data types and date parsing before interpreting analysis results.
- Available operations depend on the columns and data types in the uploaded dataset.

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
