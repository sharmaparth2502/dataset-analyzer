import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(page_title="Dataset Analyzer", layout="wide")

st.title("Dataset Analyzer")
st.write("A simple tool to explore and clean CSV datasets.")

uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])

if uploaded_file is not None:
    try:
        try:
            df = pd.read_csv(uploaded_file, encoding="utf-8")
        except UnicodeDecodeError:
            uploaded_file.seek(0)
            df = pd.read_csv(uploaded_file, encoding="latin-1")

        if df.empty or len(df.columns) == 0:
            st.warning("The uploaded file does not contain any data.")
            st.stop()

        st.success("File uploaded successfully.")

        # Dataset Preview
        st.subheader("First Look at the Data")
        st.dataframe(df.head(10), width="stretch")

        # Dataset Overview
        st.subheader("Dataset Information")

        numerical_columns = df.select_dtypes(include="number").columns.tolist()
        categorical_columns = df.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()

        total_missing = df.isnull().sum().sum()
        duplicate_count = df.duplicated().sum()
        memory_mb = df.memory_usage(deep=True).sum() / (1024 * 1024)

        col1, col2, col3 = st.columns(3)
        col1.metric("Rows", df.shape[0])
        col2.metric("Columns", df.shape[1])
        col3.metric("Duplicate Rows", duplicate_count)

        col4, col5, col6 = st.columns(3)
        col4.metric("Numerical Columns", len(numerical_columns))
        col5.metric("Categorical Columns", len(categorical_columns))
        col6.metric("Missing Values", total_missing)

        st.write(f"**Dataset Memory Usage:** {memory_mb:.2f} MB")

        # Column Details
        st.subheader("Column Details")

        column_info = pd.DataFrame({
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Filled Values": df.count().values,
            "Missing Values": df.isnull().sum().values
        })

        st.dataframe(column_info, width="stretch")

        # Statistical Summary
        st.subheader("Statistical Summary")

        numeric_data = df.select_dtypes(include="number")

        if not numeric_data.empty:
            st.dataframe(numeric_data.describe().round(2), width="stretch")
        else:
            st.info("No numerical columns found.")

        # Missing Values Analysis
        st.subheader("Missing Values Analysis")

        missing_count = df.isnull().sum()
        missing_percentage = (missing_count / len(df)) * 100

        missing_info = pd.DataFrame({
            "Column": df.columns,
            "Missing Values": missing_count.values,
            "Missing Percentage": missing_percentage.round(2).values
        })

        st.dataframe(missing_info, width="stretch")

        if total_missing == 0:
            st.success("No missing values found.")
        else:
            st.warning(f"Total missing values: {total_missing}")

        # Duplicate Records Analysis
        st.subheader("Duplicate Records")

        duplicate_rows = df[df.duplicated()]

        if duplicate_rows.empty:
            st.success("No duplicate records found.")
        else:
            st.write(f"Duplicate records: {len(duplicate_rows)}")
            st.dataframe(duplicate_rows, width="stretch")

        # Duplicate Records Cleaning
        st.subheader("Remove Duplicate Records")

        if duplicate_count > 0:
            keep_option = st.radio(
                "Which occurrence should be kept?",
                ["First occurrence", "Last occurrence"],
                horizontal=True
            )

            keep_value = "first" if keep_option == "First occurrence" else "last"

            duplicate_cleaned_df = df.drop_duplicates(keep=keep_value)

            clean_col1, clean_col2, clean_col3 = st.columns(3)
            clean_col1.metric("Original Rows", len(df))
            clean_col2.metric("Duplicates Removed", len(df) - len(duplicate_cleaned_df))
            clean_col3.metric("Cleaned Rows", len(duplicate_cleaned_df))

            st.dataframe(duplicate_cleaned_df.head(10), width="stretch")

            st.download_button(
                "Download Duplicate-Free CSV",
                data=duplicate_cleaned_df.to_csv(index=False).encode("utf-8"),
                file_name="duplicate_free_dataset.csv",
                mime="text/csv"
            )
        else:
            st.info("No duplicates available to remove.")

        # Missing Values Cleaning
        st.subheader("Missing Values Cleaning")

        missing_col1, missing_col2 = st.columns(2)
        missing_col1.metric("Missing Values", total_missing)
        missing_col2.metric(
            "Columns with Missing Values",
            (df.isnull().sum() > 0).sum()
        )

        if total_missing > 0:
            cleaning_option = st.selectbox(
                "Choose a missing values cleaning method",
                [
                    "Remove rows with missing values",
                    "Fill numerical values with Mean",
                    "Fill numerical values with Median",
                    "Fill missing values with Mode"
                ]
            )

            cleaned_missing_df = df.copy()

            if cleaning_option == "Remove rows with missing values":
                cleaned_missing_df = cleaned_missing_df.dropna()

            elif cleaning_option == "Fill numerical values with Mean":
                for column in numerical_columns:
                    if cleaned_missing_df[column].isnull().any():
                        cleaned_missing_df[column] = cleaned_missing_df[column].fillna(
                            cleaned_missing_df[column].mean()
                        )

            elif cleaning_option == "Fill numerical values with Median":
                for column in numerical_columns:
                    if cleaned_missing_df[column].isnull().any():
                        cleaned_missing_df[column] = cleaned_missing_df[column].fillna(
                            cleaned_missing_df[column].median()
                        )

            else:
                for column in cleaned_missing_df.columns:
                    if cleaned_missing_df[column].isnull().any():
                        mode_values = cleaned_missing_df[column].mode()
                        if not mode_values.empty:
                            cleaned_missing_df[column] = cleaned_missing_df[column].fillna(
                                mode_values[0]
                            )

            st.write("### Cleaned Dataset Preview")
            st.dataframe(cleaned_missing_df.head(10), width="stretch")

            st.metric(
                "Remaining Missing Values",
                cleaned_missing_df.isnull().sum().sum()
            )

            st.download_button(
                "Download Dataset After Missing Values Cleaning",
                data=cleaned_missing_df.to_csv(index=False).encode("utf-8"),
                file_name="missing_values_cleaned.csv",
                mime="text/csv"
            )
        else:
            st.success("No missing values found!")

        # Remove Unwanted Columns
        st.subheader("Remove Unwanted Columns")

        columns_to_remove = st.multiselect(
            "Select columns you want to remove",
            df.columns.tolist()
        )

        if columns_to_remove:
            columns_cleaned_df = df.drop(columns=columns_to_remove)

            col1, col2, col3 = st.columns(3)
            col1.metric("Original Columns", len(df.columns))
            col2.metric("Removed Columns", len(columns_to_remove))
            col3.metric("Remaining Columns", len(columns_cleaned_df.columns))

            st.write("### Updated Dataset Preview")
            st.dataframe(columns_cleaned_df.head(10), width="stretch")

            st.download_button(
                "Download Dataset Without Selected Columns",
                data=columns_cleaned_df.to_csv(index=False).encode("utf-8"),
                file_name="columns_cleaned_dataset.csv",
                mime="text/csv"
            )
        else:
            st.info("Select columns above to remove them from a separate dataset copy.")

        # Unique Values Analysis
        st.subheader("Unique Values Analysis")

        unique_info = pd.DataFrame({
            "Column": df.columns,
            "Unique Values": df.nunique().values
        })

        st.dataframe(unique_info, width="stretch")

        # Numerical Column Selection
        st.subheader("Numerical Column Selection")

        if numerical_columns:
            selected_columns = st.multiselect(
                "Select numerical columns",
                numerical_columns,
                default=numerical_columns
            )

            if selected_columns:
                selected_column = st.selectbox(
                    "Choose a column for histogram",
                    selected_columns
                )

                # Histogram Visualization
                st.subheader("Histogram Visualization")

                bin_count = st.slider("Select number of bins", 5, 50, 20)

                histogram_data = df[selected_column].dropna()

                if not histogram_data.empty:
                    fig, ax = plt.subplots(figsize=(9, 5))

                    ax.hist(histogram_data, bins=bin_count, edgecolor="black", alpha=0.7)
                    ax.axvline(histogram_data.mean(), linestyle="--", linewidth=2,
                               label=f"Mean: {histogram_data.mean():.2f}")
                    ax.axvline(histogram_data.median(), linestyle="-.", linewidth=2,
                               label=f"Median: {histogram_data.median():.2f}")

                    ax.set_title(f"Distribution of {selected_column}")
                    ax.set_xlabel(selected_column)
                    ax.set_ylabel("Frequency")
                    ax.legend()

                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)
            else:
                st.info("Please select at least one numerical column.")
        else:
            st.info("No numerical columns available.")

        # Categorical Data Visualization
        st.subheader("Categorical Data Visualization")

        if categorical_columns:
            selected_category = st.selectbox(
                "Choose a categorical column",
                categorical_columns
            )

            category_limit = st.slider("Number of categories to display", 5, 30, 15)

            chart_orientation = st.radio(
                "Choose chart orientation",
                ["Vertical", "Horizontal"],
                horizontal=True
            )

            category_counts = df[selected_category].value_counts().head(category_limit)

            if not category_counts.empty:
                fig, ax = plt.subplots(figsize=(9, 5))

                if chart_orientation == "Vertical":
                    category_counts.plot(kind="bar", ax=ax, edgecolor="black")
                    ax.set_xlabel(selected_category)
                    ax.set_ylabel("Count")
                    plt.xticks(rotation=45, ha="right")
                else:
                    category_counts.sort_values().plot(kind="barh", ax=ax, edgecolor="black")
                    ax.set_xlabel("Count")
                    ax.set_ylabel(selected_category)

                ax.set_title(f"Distribution of {selected_category}")
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
        else:
            st.info("No categorical columns found.")

        # Correlation Analysis
        st.subheader("Correlation Analysis")

        if len(numerical_columns) >= 2:
            correlation = df[numerical_columns].corr()
            st.dataframe(correlation.round(2), width="stretch")

            # Correlation Heatmap
            st.subheader("Correlation Heatmap")

            heatmap_columns = st.multiselect(
                "Select columns for heatmap",
                numerical_columns,
                default=numerical_columns
            )

            if len(heatmap_columns) >= 2:
                heatmap_data = df[heatmap_columns].corr()
                column_count = len(heatmap_columns)

                fig, ax = plt.subplots(figsize=(max(7, column_count * 0.8), max(7, column_count * 0.8)))

                heatmap = ax.imshow(heatmap_data, cmap="coolwarm", vmin=-1, vmax=1)

                ax.set_xticks(range(column_count))
                ax.set_yticks(range(column_count))
                ax.set_xticklabels(heatmap_columns, rotation=45, ha="right")
                ax.set_yticklabels(heatmap_columns)

                if column_count <= 10:
                    for i in range(column_count):
                        for j in range(column_count):
                            value = heatmap_data.iloc[i, j]
                            label = "N/A" if pd.isna(value) else f"{value:.2f}"
                            ax.text(j, i, label, ha="center", va="center")

                fig.colorbar(heatmap, ax=ax, label="Correlation")
                ax.set_title("Correlation Heatmap")

                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
            else:
                st.info("Select at least two columns for the heatmap.")
        else:
            st.info("At least two numerical columns are required.")

        # Dataset Filtering
        st.subheader("Dataset Filtering")

        filtered_df = df.copy()

        filter_columns = st.multiselect(
            "Select columns to filter",
            df.columns.tolist()
        )

        for column in filter_columns:
            st.write(f"**Filter: {column}**")

            if column in numerical_columns:
                valid_values = pd.to_numeric(df[column], errors="coerce").dropna()

                if not valid_values.empty:
                    min_value = float(valid_values.min())
                    max_value = float(valid_values.max())

                    if min_value < max_value:
                        selected_range = st.slider(
                            f"Select range for {column}",
                            min_value=min_value,
                            max_value=max_value,
                            value=(min_value, max_value),
                            key=f"range_{column}"
                        )

                        filtered_df = filtered_df[
                            filtered_df[column].between(selected_range[0], selected_range[1])
                        ]
            else:
                available_values = df[column].dropna().unique().tolist()

                selected_values = st.multiselect(
                    f"Select values for {column}",
                    available_values,
                    default=available_values,
                    key=f"values_{column}"
                )

                filtered_df = filtered_df[filtered_df[column].isin(selected_values)]

        include_missing = st.checkbox(
            "Include rows with missing values in selected filter columns"
        )

        if include_missing and filter_columns:
            missing_rows = df[filter_columns].isna().any(axis=1)
            filtered_df = pd.concat([filtered_df, df[missing_rows]]).drop_duplicates()

        st.write("Filtered Rows:", len(filtered_df))
        st.dataframe(filtered_df, width="stretch")

        # Download Filtered Dataset
        st.subheader("Download Filtered Dataset")

        st.download_button(
            "Download Filtered CSV",
            data=filtered_df.to_csv(index=False).encode("utf-8"),
            file_name="filtered_dataset.csv",
            mime="text/csv"
        )

    except pd.errors.EmptyDataError:
        st.error("The uploaded CSV file is empty.")
    except pd.errors.ParserError:
        st.error("The CSV file contains invalid formatting.")
    except Exception as e:
        st.error(f"An unexpected error occurred: {e}")
