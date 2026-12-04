# Dataset Analyzer

A Python-based web application built with Streamlit that helps users upload, explore, visualize, filter, and clean CSV datasets.

## Features

### 1. Dataset Overview
- Upload CSV files.
- Preview uploaded datasets.
- View total rows and columns.
- Check missing values and duplicate records.
- View column data types and memory usage.

### 2. Data Analysis
- Generate statistical summaries.
- View unique values in individual columns.
- Identify missing values with percentages.
- Analyze duplicate records.

### 3. Data Visualization
- Generate histograms for numerical columns.
- Adjust histogram bins.
- Display mean and median reference lines.
- Create charts for categorical columns.
- Choose vertical or horizontal chart layouts.
- Generate correlation tables and heatmaps.

### 4. Dataset Filtering
- Filter datasets using multiple columns.
- Apply numerical range filters.
- Select categorical values.
- Preview and download filtered datasets.

### 5. Data Cleaning
- Remove duplicate records while keeping the first or last occurrence.
- Handle missing values using different methods:
  - Remove rows containing missing values.
  - Fill numerical values using mean.
  - Fill numerical values using median.
  - Fill missing values using mode.
- Remove unwanted columns.
- Convert column data types into text, integer, float, date/datetime, or category.
- Apply multiple cleaning operations together using the combined cleaning workflow.
- Preview and download cleaned datasets.

## Technologies Used

- Python
- Streamlit
- Pandas
- Matplotlib

## Installation and Setup

1. Clone the repository:

   ```bash
   git clone https://github.com/sharmaparth2502/dataset-analyzer.git
   ```

2. Open the project folder:

   ```bash
   cd dataset-analyzer
   ```

3. Create a virtual environment:

   ```bash
   python -m venv venv
   ```

4. Activate the virtual environment on Windows:

   ```bash
   venv\Scripts\activate
   ```

5. Install the required libraries:

   ```bash
   pip install streamlit pandas matplotlib
   ```

## Run the Application

Start the Streamlit application using:

```bash
streamlit run app.py
```

The application will open in your default web browser.

## How to Use

1. Start the application.
2. Upload a CSV dataset.
3. Explore the dataset overview and column information.
4. Analyze numerical and categorical data.
5. Create visualizations and apply filters.
6. Use the available cleaning tools.
7. Download the filtered or cleaned dataset.

## Project Goal

The goal of this project is to make basic data analysis and data cleaning easier through a simple, interactive interface.

This project is being developed incrementally as a practical Python and data analysis learning project.
