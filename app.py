import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(page_title="Dataset Analyzer", layout="wide")

st.title("Dataset Analyzer")
st.write("A simple tool to explore CSV datasets.")

uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])

if uploaded_file is not None:
    try:
        # CSV File Upload
        try:
            df = pd.read_csv(uploaded_file, encoding="utf-8")
        except UnicodeDecodeError:
            uploaded_file.seek(0)
            df = pd.read_csv(uploaded_file, encoding="latin-1")
        except pd.errors.EmptyDataError:
            st.error("The uploaded CSV file is empty.")
            st.stop()
        except pd.errors.ParserError:
            st.error("The CSV file format is invalid or contains parsing errors.")
            st.stop()

        if df.empty or len(df.columns) == 0:
            st.warning("The uploaded file does not contain any data.")
            st.stop()

        st.success("File uploaded successfully.")

        # First Look at the Data
        st.subheader("First Look at the Data")
        st.dataframe(df.head(10), width="stretch")

        # Dataset Information
        st.subheader("Dataset Information")

        numerical_columns = df.select_dtypes(include="number").columns.tolist()
        categorical_columns = df.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()

        total_missing = df.isnull().sum().sum()
        duplicate_count = df.duplicated().sum()
        memory_usage = df.memory_usage(deep=True).sum()
        memory_mb = memory_usage / (1024 * 1024)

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
        st.write("### Column Details")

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
            st.dataframe(
                numeric_data.describe().round(2),
                width="stretch"
            )
        else:
            st.info("No numerical columns found in this dataset.")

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

        st.write("Total missing values:", total_missing)

        if total_missing == 0:
            st.success("No missing values found in this dataset.")
        else:
            st.warning("Some missing values were found.")

        # Duplicate Records
        st.subheader("Duplicate Records")

        duplicate_rows = df[df.duplicated()]

        if duplicate_rows.empty:
            st.write("No duplicate records found.")
        else:
            st.write("Number of duplicate records:", len(duplicate_rows))
            st.dataframe(duplicate_rows, width="stretch")

        # Data Cleaning - Remove Duplicate Records
        st.subheader("Data Cleaning")
        st.write("Remove duplicate records from your dataset.")

        if duplicate_count > 0:
            keep_option = st.radio(
                "Which duplicate record should be kept?",
                ["First occurrence", "Last occurrence"],
                horizontal=True
            )

            if keep_option == "First occurrence":
                keep_value = "first"
            else:
                keep_value = "last"

            cleaned_df = df.drop_duplicates(keep=keep_value)

            removed_count = len(df) - len(cleaned_df)

            clean_col1, clean_col2, clean_col3 = st.columns(3)

            clean_col1.metric("Original Rows", len(df))
            clean_col2.metric("Duplicates Removed", removed_count)
            clean_col3.metric("Cleaned Rows", len(cleaned_df))

            st.write("### Cleaned Dataset Preview")
            st.dataframe(cleaned_df.head(10), width="stretch")

            cleaned_csv = cleaned_df.to_csv(index=False).encode("utf-8")

            st.download_button(
                label="Download Cleaned CSV",
                data=cleaned_csv,
                file_name="cleaned_dataset.csv",
                mime="text/csv"
            )

        else:
            cleaned_df = df.copy()

            st.success("No duplicate records found. Your dataset is already free of duplicate rows.")

            st.download_button(
                label="Download Cleaned CSV",
                data=cleaned_df.to_csv(index=False).encode("utf-8"),
                file_name="cleaned_dataset.csv",
                mime="text/csv"
            )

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
                st.write("Selected columns:", ", ".join(selected_columns))

                # Histogram Visualization
                st.subheader("Histogram Visualization")

                selected_column = st.selectbox(
                    "Choose a column for histogram",
                    selected_columns
                )

                bin_count = st.slider(
                    "Select number of bins",
                    min_value=5,
                    max_value=50,
                    value=20
                )

                histogram_data = df[selected_column].dropna()

                if not histogram_data.empty:
                    mean_value = histogram_data.mean()
                    median_value = histogram_data.median()

                    fig, ax = plt.subplots(figsize=(9, 5))

                    ax.hist(
                        histogram_data,
                        bins=bin_count,
                        edgecolor="black",
                        alpha=0.7
                    )

                    ax.axvline(
                        mean_value,
                        linestyle="--",
                        linewidth=2,
                        label=f"Mean: {mean_value:.2f}"
                    )

                    ax.axvline(
                        median_value,
                        linestyle="-.",
                        linewidth=2,
                        label=f"Median: {median_value:.2f}"
                    )

                    ax.set_title(f"Distribution of {selected_column}")
                    ax.set_xlabel(selected_column)
                    ax.set_ylabel("Frequency")
                    ax.legend()

                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)

                else:
                    st.info("No valid numerical values available.")

            else:
                st.info("Please select at least one numerical column.")

        else:
            st.info("No numerical columns available for selection.")

        # Categorical Data Visualization
        st.subheader("Categorical Data Visualization")

        if categorical_columns:
            selected_category = st.selectbox(
                "Choose a categorical column",
                categorical_columns
            )

            category_limit = st.slider(
                "Number of categories to display",
                min_value=5,
                max_value=30,
                value=15
            )

            chart_orientation = st.radio(
                "Choose chart orientation",
                ["Vertical", "Horizontal"],
                horizontal=True
            )

            category_counts = (
                df[selected_category]
                .value_counts()
                .head(category_limit)
            )

            if not category_counts.empty:
                fig, ax = plt.subplots(figsize=(9, 5))

                if chart_orientation == "Vertical":
                    category_counts.plot(
                        kind="bar",
                        ax=ax,
                        edgecolor="black"
                    )

                    ax.set_xlabel(selected_category)
                    ax.set_ylabel("Count")
                    plt.xticks(rotation=45, ha="right")

                else:
                    category_counts.sort_values().plot(
                        kind="barh",
                        ax=ax,
                        edgecolor="black"
                    )

                    ax.set_xlabel("Count")
                    ax.set_ylabel(selected_category)

                ax.set_title(f"Distribution of {selected_category}")

                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            else:
                st.info("No category values available in this column.")

        else:
            st.info("No categorical columns found in this dataset.")

        # Correlation Analysis
        st.subheader("Correlation Analysis")

        if len(numerical_columns) >= 2:
            correlation = df[numerical_columns].corr()

            st.write("Correlation between numerical columns:")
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
                figure_size = max(7, column_count * 0.8)

                fig, ax = plt.subplots(
                    figsize=(figure_size, figure_size)
                )

                heatmap = ax.imshow(
                    heatmap_data,
                    cmap="coolwarm",
                    vmin=-1,
                    vmax=1
                )

                ax.set_xticks(range(column_count))
                ax.set_yticks(range(column_count))

                ax.set_xticklabels(
                    heatmap_columns,
                    rotation=45,
                    ha="right"
                )

                ax.set_yticklabels(heatmap_columns)

                if column_count <= 10:
                    for i in range(column_count):
                        for j in range(column_count):
                            value = heatmap_data.iloc[i, j]
                            label = "N/A" if pd.isna(value) else f"{value:.2f}"

                            ax.text(
                                j, i, label,
                                ha="center",
                                va="center"
                            )

                fig.colorbar(heatmap, ax=ax, label="Correlation")
                ax.set_title("Correlation Heatmap")

                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            else:
                st.info(
                    "Please select at least two columns "
                    "to display the heatmap."
                )

        else:
            st.info(
                "At least two numerical columns are required "
                "for correlation analysis."
            )

        # Dataset Filtering
        st.subheader("Dataset Filtering")
        st.write("Apply filters to narrow down your dataset.")

        filtered_df = df.copy()

        filter_columns = st.multiselect(
            "Select columns to filter",
            df.columns.tolist()
        )

        for column in filter_columns:
            st.write(f"**Filter: {column}**")

            if column in numerical_columns:
                valid_values = pd.to_numeric(
                    df[column],
                    errors="coerce"
                ).dropna()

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
                            filtered_df[column].between(
                                selected_range[0],
                                selected_range[1]
                            )
                        ]

                    else:
                        st.info(
                            f"{column} has only one unique numerical value."
                        )

            else:
                available_values = df[column].dropna().unique().tolist()

                selected_values = st.multiselect(
                    f"Select values for {column}",
                    available_values,
                    default=available_values,
                    key=f"values_{column}"
                )

                filtered_df = filtered_df[
                    filtered_df[column].isin(selected_values)
                ]

        include_missing = st.checkbox(
            "Include rows with missing values in selected filter columns"
        )

        if include_missing and filter_columns:
            missing_rows = df[filter_columns].isna().any(axis=1)

            filtered_df = pd.concat([
                filtered_df,
                df[missing_rows]
            ]).drop_duplicates()

        st.write("Filtered Rows:", len(filtered_df))
        st.dataframe(filtered_df, width="stretch")

        # Download Filtered Dataset
        st.subheader("Download Filtered Dataset")

        csv_data = filtered_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download Filtered CSV",
            data=csv_data,
            file_name="filtered_dataset.csv",
            mime="text/csv"
        )

    except Exception as e:
        st.error(f"An unexpected error occurred: {e}")
