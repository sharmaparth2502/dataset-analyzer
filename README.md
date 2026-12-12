# Dataset Analyzer

Dataset Analyzer is an interactive CSV analysis and data preparation application built with **Python, Streamlit, Pandas, and Matplotlib**. It helps users inspect datasets, understand data quality, visualize patterns, filter and transform records, and export processed results.

## Features

### 1. Dataset Overview and Data Quality
- Upload and preview CSV datasets.
- View row count, column count, missing values, and duplicate rows.
- Inspect column data types, filled values, missing values, and unique values.
- View descriptive statistical summaries.
- Generate column profiling and completeness reports.
- Review missing-data patterns and a dataset quality scorecard.

### 2. Data Analysis
- Analyze numerical and categorical columns.
- Explore unique values and frequency distributions.
- Generate detailed column statistics.
- Analyze text columns, including blank values, text lengths, and common values.
- Compare numerical columns and rank correlation pairs.
- Analyze date and time columns.
- Compare the structure and quality summaries of two CSV datasets.

### 3. Data Visualization
- Numerical histograms.
- Categorical bar charts, horizontal bar charts, and pie charts.
- Box plots and scatter plots.
- Pairwise numerical comparisons.
- Correlation matrices and heatmaps.
- Column completeness and missing-value charts.
- Custom chart titles, dimensions, and grid settings.

### 4. Filtering, Searching, and Sorting
- Filter numerical and categorical columns.
- Apply multiple conditions using AND/OR logic.
- Search selected columns for text.
- Sort records by one column or multiple columns.
- Filter records by a selected date range.
- Filter rows using a minimum completeness threshold.
- Explore and export matching records.

### 5. Data Cleaning and Transformation
- Remove duplicate rows.
- Check duplicates using selected columns.
- Handle missing values.
- Remove unwanted columns.
- Change column data types.
- Rename columns manually or standardize column names.
- Replace exact column values.
- Normalize text data.
- Detect, remove, and cap numerical outliers.
- Scale numerical data using Min-Max or Z-score methods.
- Create calculated numerical columns.
- Create missingness indicator columns.
- Extract character-count and word-count features from text.
- Add percentile-rank columns for numerical values.
- Extract date-based features.
- Apply numerical binning.
- Encode categorical columns using one-hot encoding.

### 6. Dataset Exploration and Sampling
- Generate random samples or select the first or last rows.
- Create stratified samples that preserve category representation.
- Build grouped summaries and multi-column grouping reports.
- Create pivot tables.
- Split datasets into training and testing sets.
- Sort and rank records.
- Generate selective exports containing chosen columns and rows.

### 7. Export Options
Download processed data and reports as CSV files, including:
- Filtered, searched, sorted, and sampled datasets.
- Cleaned and transformed datasets.
- Grouped summaries and pivot tables.
- Column profiling and statistical reports.
- Missing-data and data-quality reports.
- Date analysis and validation results.

## Technology Stack
- **Python** – Application logic
- **Streamlit** – Interactive web interface
- **Pandas** – Data manipulation and analysis
- **Matplotlib** – Data visualization

## Project Structure

```text
dataset-analyzer/
├── app.py
├── requirements.txt
├── README.md
└── venv/                 # Local virtual environment (not required in Git)
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/sharmaparth2502/dataset-analyzer.git
cd dataset-analyzer
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the virtual environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
streamlit run app.py
```

Streamlit will provide a local URL in the terminal. Open that URL in your browser to use the application.

## How to Use
1. Start the application.
2. Upload a CSV file.
3. Review the dataset overview and data-quality information.
4. Open the analysis and visualization sections you need.
5. Use filtering, cleaning, sampling, and transformation tools.
6. Preview the resulting data.
7. Download the processed dataset or generated report.

## Future Improvements
- Support for additional input and export formats.
- More advanced statistical analysis.
- Additional interactive visualization options.
- Performance improvements for large datasets.
- Expanded automated data validation and preprocessing.

## Author

**Parth Sharma**

GitHub: [sharmaparth2502](https://github.com/sharmaparth2502)

## License

This project is developed for educational and portfolio purposes.