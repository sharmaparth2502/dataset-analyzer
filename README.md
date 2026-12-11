# Dataset Analyzer

A Python-based data analysis and cleaning application built using **Streamlit, Pandas, and Matplotlib**. Dataset Analyzer allows users to upload CSV files, explore their data, perform analysis, clean datasets, generate visualizations, and export processed results through a simple interactive interface.

## Features

### 1. Dataset Overview
- Upload CSV datasets.
- View dataset dimensions (rows and columns).
- Explore column information and data types.
- Preview dataset records.
- Analyze missing values and data quality.

### 2. Data Analysis
- Numerical column analysis.
- Categorical column analysis.
- Unique value analysis.
- Duplicate record detection.
- Frequency distribution analysis.
- Detailed column statistics.
- Column profiling.
- Dataset quality scorecard.
- Missing data pattern report.
- Text column analysis.
- Correlation pair ranking.

### 3. Data Visualization
- Numerical data histograms.
- Categorical data visualizations.
- Correlation heatmaps.
- Box plots.
- Scatter plots.
- Pairwise numerical comparisons.
- Direct numerical comparisons.

### 4. Data Filtering and Exploration
- Filter datasets using selected columns.
- Apply multiple filtering conditions.
- Search records using selected columns.
- Sort and rank dataset records.
- Explore individual column values.
- Generate grouped data summaries.
- Perform multi-column grouping analysis.
- Generate pivot tables.
- Create random dataset samples.

### 5. Data Cleaning and Transformation
- Remove duplicate records.
- Handle missing values.
- Remove unwanted columns.
- Convert column data types.
- Replace selected column values.
- Normalize text data.
- Perform numerical data scaling.
- Apply numerical binning.
- Extract date-based features.
- Create calculated columns.
- Apply one-hot encoding to categorical columns.

### 6. Advanced Dataset Operations
- Compare two datasets.
- Perform data validation checks.
- Detect and handle outliers.
- Filter rows based on data completeness.
- Check duplicates using selected columns.
- Split datasets into training and testing sets.
- Generate detailed column statistics reports.

### 7. Dataset Export
- Download filtered datasets.
- Export cleaned datasets.
- Download sorted and searched records.
- Export grouped summaries and pivot tables.
- Export selected columns.
- Download processed datasets in CSV format.

## Technologies Used

- **Python** – Core programming language
- **Streamlit** – Interactive web application framework
- **Pandas** – Data manipulation and analysis
- **Matplotlib** – Data visualization

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/sharmaparth2502/dataset-analyzer.git
```

### 2. Navigate to the Project Directory

```bash
cd dataset-analyzer
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
streamlit run app.py
```

The application will open in your default browser.

## Project Structure

```text
dataset-analyzer/
│
├── app.py
├── requirements.txt
├── README.md
└── venv/
```

## How to Use

1. Run the application using Streamlit.
2. Upload a CSV dataset.
3. Explore the dataset overview and available analysis tools.
4. Perform data analysis and generate visualizations.
5. Clean, filter, and transform the dataset.
6. Download the processed dataset or analysis results.

## Future Improvements

- Support for additional file formats such as Excel.
- More advanced statistical analysis.
- Improved visualization options.
- Interactive dashboards.
- Additional data preprocessing capabilities.
- Improved application performance for larger datasets.

## Author

**Parth Sharma**

GitHub: [sharmaparth2502](https://github.com/sharmaparth2502)

## License

This project is developed for educational and portfolio purposes.