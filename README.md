# Dataset Analyzer

A Python-based web application built with Streamlit that helps users explore, analyze, visualize, and clean CSV datasets through a simple interactive interface.

## Features

### 1. CSV Upload
- Upload CSV files directly through the application.
- Supports UTF-8 files and Latin-1 encoding fallback.
- Displays an error message for invalid or empty datasets.

### 2. Dataset Overview
- View total rows and columns.
- Check missing values and duplicate records.
- Preview uploaded data.
- Explore column data types and unique values.
- Generate descriptive statistical summaries.

### 3. Data Quality Analysis
- Identify missing values in individual columns.
- Calculate missing value percentages.
- Detect duplicate records.
- Explore unique values and their frequencies.

### 4. Data Visualization
- Generate histograms for numerical columns.
- Display mean and median reference lines.
- Create bar charts and horizontal bar charts.
- Generate pie charts for categorical data.
- Create box plots to understand numerical distributions.
- Generate scatter plots to compare numerical columns.
- View correlation tables and heatmaps.
- Compare numerical columns using statistical summaries.

### 5. Chart Customization
- Customize chart titles.
- Adjust chart width and height.
- Show or hide chart grids.
- Select chart types and categories for visualization.

### 6. Dataset Filtering
- Filter numerical columns using value ranges.
- Filter categorical columns using selected values.
- Preview filtered records.
- Download filtered datasets as CSV files.

### 7. Data Cleaning
- Remove duplicate rows while keeping the first or last occurrence.
- Handle missing values using:
  - Remove rows
  - Mean replacement
  - Median replacement
  - Mode replacement
- Remove unwanted columns.
- Convert column data types:
  - Text
  - Integer
  - Float
  - Date/Datetime
  - Category
- View conversion failures and download converted datasets.

### 8. Combined Data Cleaning
- Apply multiple cleaning operations together.
- Remove duplicates.
- Handle missing values.
- Remove selected columns.
- View a cleaning summary.
- Download the final cleaned dataset.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Interactive web application |
| Pandas | Dataset processing and analysis |
| Matplotlib | Data visualization |

## Installation and Setup

### Prerequisites
- Python installed on your system
- Git installed on your system

### 1. Clone the Repository

```bash
git clone https://github.com/sharmaparth2502/dataset-analyzer.git
```

### 2. Navigate to the Project Folder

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
.\venv\Scripts\Activate
```

### 5. Install Dependencies

```bash
pip install streamlit pandas matplotlib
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
├── README.md
└── .gitignore
```

## How to Use

1. Start the application.
2. Upload a CSV dataset.
3. Explore the dataset overview and data quality information.
4. Generate visualizations and compare numerical columns.
5. Filter records according to your requirements.
6. Apply individual or combined data cleaning operations.
7. Download the resulting datasets as CSV files.

## Project Goal

The goal of this project is to build a practical dataset analysis tool while learning Python, Pandas, data visualization, data cleaning, and application development using Streamlit.

The project is being developed incrementally with a focus on useful functionality, readable code, and practical data analysis workflows.