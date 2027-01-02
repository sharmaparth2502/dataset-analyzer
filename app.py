import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import re
import math
import numpy as np

st.set_page_config(page_title="Dataset Analyzer", layout="wide")
st.title("Dataset Analyzer")
st.caption("Explore, visualize, compare and clean your CSV datasets.")

uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])

if uploaded_file is not None:
    try:
        try:
            df = pd.read_csv(uploaded_file)
        except UnicodeDecodeError:
            uploaded_file.seek(0)
            df = pd.read_csv(uploaded_file, encoding="latin-1")
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeError) as e:
        st.error(f"Could not read the CSV file: {e}")
        st.stop()
    except Exception as e:
        st.error(f"Something went wrong: {e}")
        st.stop()

    if df.empty or len(df.columns) == 0:
        st.warning("The uploaded file does not contain any data.")
        st.stop()

    st.success("CSV file uploaded successfully.")

    numerical_columns = df.select_dtypes(include="number").columns.tolist()
    categorical_columns = df.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    # Dataset Overview
    with st.expander("Dataset Overview", expanded=True):
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Rows", df.shape[0])
        col2.metric("Columns", df.shape[1])
        col3.metric("Missing Values", int(df.isna().sum().sum()))
        col4.metric("Duplicate Rows", int(df.duplicated().sum()))

        st.subheader("Dataset Preview")
        st.dataframe(df.head(10), width="stretch")

        st.subheader("Column Details")
        column_info = pd.DataFrame({
            "Data Type": df.dtypes.astype(str),
            "Filled Values": df.notna().sum(),
            "Missing Values": df.isna().sum(),
            "Unique Values": df.nunique()
        })
        st.dataframe(column_info, width="stretch")

        st.subheader("Statistical Summary")
        st.dataframe(df.describe(include="all").transpose(), width="stretch")

    # Data Quality
    with st.expander("Data Quality Analysis"):
        st.subheader("Missing Values")
        missing = df.isna().sum()
        missing = missing[missing > 0]

        if missing.empty:
            st.success("No missing values found.")
        else:
            missing_info = pd.DataFrame({
                "Column": missing.index,
                "Missing Values": missing.values,
                "Percentage": (missing.values / len(df) * 100).round(2)
            })
            st.dataframe(missing_info, width="stretch")

        st.subheader("Duplicate Records")
        duplicate_rows = df[df.duplicated(keep=False)]
        st.write(f"Duplicate records found: {df.duplicated().sum()}")

        if not duplicate_rows.empty:
            st.dataframe(duplicate_rows, width="stretch")

        st.subheader("Unique Values")
        unique_column = st.selectbox(
            "Choose a column", df.columns, key="unique_column"
        )
        st.write(f"Unique values: {df[unique_column].nunique()}")
        st.write(df[unique_column].value_counts(dropna=False).head(20))

    # Outlier Detection
    with st.expander("Outlier Detection"):
        if numerical_columns:
            outlier_columns = st.multiselect(
                "Select numerical columns for outlier detection",
                numerical_columns,
                default=numerical_columns[:min(3, len(numerical_columns))],
                key="outlier_detection_columns"
            )

            iqr_multiplier = st.slider(
                "IQR multiplier",
                min_value=1.0,
                max_value=3.0,
                value=1.5,
                step=0.1,
                key="outlier_detection_multiplier"
            )

            if outlier_columns:
                outlier_summary = []
                outlier_row_mask = pd.Series(False, index=df.index)

                for column in outlier_columns:
                    values = df[column].dropna()

                    if len(values) >= 4:
                        q1 = values.quantile(0.25)
                        q3 = values.quantile(0.75)
                        iqr = q3 - q1
                        lower_bound = q1 - iqr_multiplier * iqr
                        upper_bound = q3 + iqr_multiplier * iqr

                        column_mask = (
                            (df[column] < lower_bound) |
                            (df[column] > upper_bound)
                        ).fillna(False)

                        outlier_row_mask = outlier_row_mask | column_mask

                        outlier_count = int(column_mask.sum())
                        outlier_summary.append({
                            "Column": column,
                            "Q1": round(float(q1), 2),
                            "Q3": round(float(q3), 2),
                            "Lower Bound": round(float(lower_bound), 2),
                            "Upper Bound": round(float(upper_bound), 2),
                            "Outliers": outlier_count,
                            "Outlier Percentage": round(
                                outlier_count / len(values) * 100, 2
                            )
                        })

                if outlier_summary:
                    st.subheader("Outlier Detection Summary")
                    st.dataframe(
                        pd.DataFrame(outlier_summary), width="stretch"
                    )

                    outlier_rows = df[outlier_row_mask].copy()
                    st.write(f"Total rows containing outliers: {len(outlier_rows)}")
                    if not outlier_rows.empty:
                        st.dataframe(outlier_rows.head(20), width="stretch")
                        st.download_button(
                            "Download Rows Containing Outliers",
                            outlier_rows.to_csv(index=False).encode("utf-8"),
                            "detected_outlier_rows.csv",
                            "text/csv",
                            key="download_detected_outliers"
                        )
                    else:
                        st.success("No outliers found in the selected columns.")
                else:
                    st.info(
                        "At least four valid numerical values are needed "
                        "in a selected column."
                    )
            else:
                st.info("Select at least one numerical column.")
        else:
            st.info("No numerical columns available for outlier detection.")

    # Remove Outliers
    with st.expander("Remove Outliers"):
        if numerical_columns:
            removal_columns = st.multiselect(
                "Select numerical columns to check",
                numerical_columns,
                default=numerical_columns[:min(3, len(numerical_columns))],
                key="outlier_removal_columns"
            )

            removal_multiplier = st.slider(
                "IQR multiplier for removal",
                min_value=1.0,
                max_value=3.0,
                value=1.5,
                step=0.1,
                key="outlier_removal_multiplier"
            )

            if removal_columns:
                remove_outlier_mask = pd.Series(False, index=df.index)
                removal_summary = []

                for column in removal_columns:
                    values = df[column].dropna()

                    if len(values) >= 4:
                        q1 = values.quantile(0.25)
                        q3 = values.quantile(0.75)
                        iqr = q3 - q1
                        lower_bound = q1 - removal_multiplier * iqr
                        upper_bound = q3 + removal_multiplier * iqr

                        column_mask = (
                            (df[column] < lower_bound) |
                            (df[column] > upper_bound)
                        ).fillna(False)

                        remove_outlier_mask = (
                            remove_outlier_mask | column_mask
                        )

                        removal_summary.append({
                            "Column": column,
                            "Lower Bound": round(float(lower_bound), 2),
                            "Upper Bound": round(float(upper_bound), 2),
                            "Outliers Found": int(column_mask.sum())
                        })

                if removal_summary:
                    cleaned_outlier_df = df[~remove_outlier_mask].copy()
                    st.subheader("Outlier Removal Summary")
                    st.dataframe(
                        pd.DataFrame(removal_summary), width="stretch"
                    )

                    metric1, metric2 = st.columns(2)
                    metric1.metric(
                        "Rows Removed",
                        len(df) - len(cleaned_outlier_df)
                    )
                    metric2.metric(
                        "Rows Remaining",
                        len(cleaned_outlier_df)
                    )

                    st.subheader("Dataset After Outlier Removal")
                    st.dataframe(
                        cleaned_outlier_df.head(20), width="stretch"
                    )

                    st.download_button(
                        "Download Dataset Without Outliers",
                        cleaned_outlier_df.to_csv(
                            index=False
                        ).encode("utf-8"),
                        "outliers_removed_dataset.csv",
                        "text/csv",
                        key="download_outliers_removed"
                    )
                else:
                    st.info(
                        "At least four valid numerical values are needed "
                        "in a selected column."
                    )
            else:
                st.info("Select at least one numerical column.")
        else:
            st.info("No numerical columns available for outlier removal.")

    # Cap Outliers
    with st.expander("Cap Outliers"):
        st.write(
            "Replace values outside the IQR limits with the nearest limit "
            "instead of removing entire rows."
        )

        if numerical_columns:
            capping_columns = st.multiselect(
                "Select numerical columns for capping",
                numerical_columns,
                default=numerical_columns[:min(3, len(numerical_columns))],
                key="outlier_capping_columns"
            )

            capping_multiplier = st.slider(
                "IQR multiplier for capping",
                min_value=1.0,
                max_value=3.0,
                value=1.5,
                step=0.1,
                key="outlier_capping_multiplier"
            )

            if capping_columns:
                capped_df = df.copy()
                capping_summary = []

                for column in capping_columns:
                    values = df[column].dropna()

                    if len(values) >= 4:
                        q1 = values.quantile(0.25)
                        q3 = values.quantile(0.75)
                        iqr = q3 - q1
                        lower_bound = q1 - capping_multiplier * iqr
                        upper_bound = q3 + capping_multiplier * iqr

                        below_limit = df[column] < lower_bound
                        above_limit = df[column] > upper_bound
                        changed_count = int(
                            (below_limit | above_limit).fillna(False).sum()
                        )

                        capped_df[column] = df[column].clip(
                            lower=lower_bound,
                            upper=upper_bound
                        )

                        capping_summary.append({
                            "Column": column,
                            "Lower Bound": round(float(lower_bound), 2),
                            "Upper Bound": round(float(upper_bound), 2),
                            "Values Capped": changed_count
                        })

                if capping_summary:
                    st.subheader("Outlier Capping Summary")
                    st.dataframe(
                        pd.DataFrame(capping_summary), width="stretch"
                    )

                    st.metric(
                        "Total Values Capped",
                        sum(item["Values Capped"] for item in capping_summary)
                    )

                    st.subheader("Dataset After Capping")
                    st.dataframe(capped_df.head(20), width="stretch")

                    st.download_button(
                        "Download Dataset With Capped Values",
                        capped_df.to_csv(index=False).encode("utf-8"),
                        "outliers_capped_dataset.csv",
                        "text/csv",
                        key="download_outliers_capped"
                    )
                else:
                    st.info(
                        "At least four valid numerical values are needed "
                        "in a selected column."
                    )
            else:
                st.info("Select at least one numerical column.")
        else:
            st.info("No numerical columns available for outlier capping.")

    # Column Profiling Report
    with st.expander("Column Profiling Report"):
        st.subheader("Detailed Column Analysis")

        profiling_data = []

        for column in df.columns:
            total_values = len(df)
            missing_count = int(df[column].isna().sum())
            filled_count = total_values - missing_count
            unique_count = int(df[column].nunique())

            profile = {
                "Column": column,
                "Data Type": str(df[column].dtype),
                "Total Values": total_values,
                "Filled Values": filled_count,
                "Missing Values": missing_count,
                "Missing Percentage": round(
                    missing_count / total_values * 100, 2
                ),
                "Unique Values": unique_count,
                "Completeness": round(
                    filled_count / total_values * 100, 2
                )
            }

            if pd.api.types.is_numeric_dtype(df[column]):
                profile["Mean"] = round(df[column].mean(), 2)
                profile["Median"] = round(df[column].median(), 2)
                profile["Minimum"] = df[column].min()
                profile["Maximum"] = df[column].max()
                profile["Standard Deviation"] = round(
                    df[column].std(), 2
                )
            else:
                mode_values = df[column].mode()
                profile["Most Frequent Value"] = (
                    str(mode_values.iloc[0])
                    if not mode_values.empty else "N/A"
                )

            profiling_data.append(profile)

        profiling_df = pd.DataFrame(profiling_data)

        st.dataframe(profiling_df, width="stretch")

        st.subheader("Column Completeness")

        completeness_data = profiling_df[
            ["Column", "Completeness"]
        ].sort_values("Completeness")

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.barh(
            completeness_data["Column"].astype(str),
            completeness_data["Completeness"]
        )
        ax.set_xlabel("Completeness (%)")
        ax.set_xlim(0, 100)
        ax.set_title("Column Data Completeness")
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Individual Column Profile")

        profile_column = st.selectbox(
            "Select a column to inspect",
            df.columns,
            key="individual_profile_column"
        )

        selected_data = df[profile_column]

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Values", len(selected_data))
        col2.metric("Unique Values", selected_data.nunique())
        col3.metric("Missing Values", int(selected_data.isna().sum()))

        st.write("Sample Values")
        st.dataframe(
            selected_data.head(20).to_frame(),
            width="stretch"
        )

        if pd.api.types.is_numeric_dtype(selected_data):
            st.write("Numerical Distribution")
            st.dataframe(
                selected_data.describe().to_frame(),
                width="stretch"
            )
        else:
            st.write("Most Frequent Values")
            frequency = (
                selected_data.fillna("Missing")
                .astype(str)
                .value_counts()
                .head(10)
                .reset_index()
            )
            frequency.columns = ["Value", "Count"]
            st.dataframe(frequency, width="stretch")

        st.download_button(
            "Download Column Profiling Report",
            profiling_df.to_csv(index=False).encode("utf-8"),
            "column_profiling_report.csv",
            "text/csv",
            key="download_column_profile"
        )            
    # Visualization Settings
    with st.expander("Visualization Settings"):
        chart_title = st.text_input(
            "Custom chart title",
            value="Dataset Visualization",
            key="custom_chart_title"
        )

        chart_width = st.slider(
            "Chart width", 5, 16, 10, key="custom_chart_width"
        )

        chart_height = st.slider(
            "Chart height", 3, 10, 5, key="custom_chart_height"
        )

        show_grid = st.checkbox(
            "Show chart grid", value=True, key="custom_chart_grid"
        )

    # Numerical Visualization
    with st.expander("Numerical Data Visualization"):
        if numerical_columns:
            selected_column = st.selectbox(
                "Choose a numerical column",
                numerical_columns,
                key="numerical_column"
            )

            bins = st.slider("Histogram bins", 5, 50, 20)
            values = df[selected_column].dropna()

            if not values.empty:
                fig, ax = plt.subplots(figsize=(chart_width, chart_height))
                ax.hist(values, bins=bins)
                ax.axvline(values.mean(), linestyle="--", label="Mean")
                ax.axvline(values.median(), linestyle=":", label="Median")
                ax.set_title(chart_title)
                ax.set_xlabel(selected_column)
                ax.set_ylabel("Frequency")

                if show_grid:
                    ax.grid(axis="y", linestyle="--", alpha=0.4)

                ax.legend()
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
        else:
            st.info("No numerical columns available.")

    # Categorical Visualization
    with st.expander("Advanced Categorical Visualization"):
        if categorical_columns:
            selected_category = st.selectbox(
                "Choose a categorical column",
                categorical_columns,
                key="category_column"
            )

            category_limit = st.slider(
                "Number of categories to display", 3, 30, 10
            )

            chart_type = st.selectbox(
                "Choose visualization type",
                ["Bar Chart", "Horizontal Bar Chart", "Pie Chart"],
                key="category_chart_type"
            )

            counts = (
                df[selected_category]
                .fillna("Missing")
                .astype(str)
                .value_counts()
                .head(category_limit)
            )

            category_summary = pd.DataFrame({
                "Category": counts.index,
                "Count": counts.values,
                "Percentage": (
                    counts.values / len(df) * 100
                ).round(2)
            })

            st.subheader("Category Frequency Summary")
            st.dataframe(category_summary, width="stretch")

            fig, ax = plt.subplots(figsize=(chart_width, chart_height))

            if chart_type == "Bar Chart":
                counts.plot(kind="bar", ax=ax)
                ax.set_xlabel(selected_category)
                ax.set_ylabel("Count")
                ax.tick_params(axis="x", rotation=30)

                if show_grid:
                    ax.grid(axis="y", linestyle="--", alpha=0.4)

            elif chart_type == "Horizontal Bar Chart":
                counts.sort_values().plot(kind="barh", ax=ax)
                ax.set_xlabel("Count")
                ax.set_ylabel(selected_category)

                if show_grid:
                    ax.grid(axis="x", linestyle="--", alpha=0.4)

            else:
                ax.pie(
                    counts.values,
                    labels=counts.index,
                    autopct="%1.1f%%",
                    startangle=90
                )
                ax.axis("equal")

            ax.set_title(chart_title)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            st.write(f"Categories displayed: {len(counts)}")
        else:
            st.info("No categorical columns available.")

    # Box Plot
    with st.expander("Box Plot Visualization"):
        if numerical_columns:
            box_columns = st.multiselect(
                "Select numerical columns",
                numerical_columns,
                default=numerical_columns[:min(3, len(numerical_columns))],
                key="box_plot_columns"
            )

            if box_columns:
                box_data = df[box_columns].dropna()

                if not box_data.empty:
                    show_means = st.checkbox(
                        "Show mean values", value=True, key="box_plot_means"
                    )

                    fig, ax = plt.subplots(
                        figsize=(chart_width, chart_height)
                    )
                    ax.boxplot(
                        [box_data[column] for column in box_columns],
                        tick_labels=box_columns,
                        showmeans=show_means
                    )
                    ax.set_title(chart_title)
                    ax.set_ylabel("Values")
                    ax.tick_params(axis="x", rotation=30)

                    if show_grid:
                        ax.grid(axis="y", linestyle="--", alpha=0.5)

                    fig.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)
                else:
                    st.info("No valid numerical data available.")
        else:
            st.info("No numerical columns available.")

    # Scatter Plot
    with st.expander("Scatter Plot Visualization"):
        if len(numerical_columns) >= 2:
            scatter_col1, scatter_col2 = st.columns(2)

            with scatter_col1:
                x_column = st.selectbox(
                    "X-axis column", numerical_columns, key="scatter_x"
                )

            available_y_columns = [
                column for column in numerical_columns
                if column != x_column
            ]

            with scatter_col2:
                y_column = st.selectbox(
                    "Y-axis column", available_y_columns, key="scatter_y"
                )

            scatter_data = df[[x_column, y_column]].dropna()

            if not scatter_data.empty:
                fig, ax = plt.subplots(
                    figsize=(chart_width, chart_height)
                )
                ax.scatter(
                    scatter_data[x_column],
                    scatter_data[y_column],
                    alpha=0.6
                )
                ax.set_xlabel(x_column)
                ax.set_ylabel(y_column)
                ax.set_title(chart_title)

                if show_grid:
                    ax.grid(linestyle="--", alpha=0.4)

                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

                st.write(f"Data points displayed: {len(scatter_data)}")
            else:
                st.info("No valid data available.")
        else:
            st.info("At least two numerical columns are needed.")

    # Pairwise Numerical Comparison
    with st.expander("Pairwise Numerical Comparison"):
        if len(numerical_columns) >= 2:
            comparison_columns = st.multiselect(
                "Select numerical columns",
                numerical_columns,
                default=numerical_columns[:min(4, len(numerical_columns))],
                key="pairwise_columns"
            )

            if len(comparison_columns) >= 2:
                comparison_data = df[comparison_columns].agg(
                    ["count", "mean", "median", "std", "min", "max"]
                ).transpose().round(2)

                st.dataframe(comparison_data, width="stretch")

                metric_choice = st.selectbox(
                    "Choose a metric",
                    ["mean", "median", "std", "min", "max"],
                    key="pairwise_metric"
                )

                fig, ax = plt.subplots(
                    figsize=(chart_width, chart_height)
                )
                comparison_data[metric_choice].plot(kind="bar", ax=ax)
                ax.set_title(f"{metric_choice.capitalize()} Comparison")
                ax.set_xlabel("Columns")
                ax.set_ylabel(metric_choice.capitalize())
                ax.tick_params(axis="x", rotation=30)

                if show_grid:
                    ax.grid(axis="y", linestyle="--", alpha=0.4)

                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
            else:
                st.info("Select at least two numerical columns.")
        else:
            st.info("At least two numerical columns are needed.")

    # Direct Numerical Column Comparison
    with st.expander("Numerical Column Comparison"):
        if len(numerical_columns) >= 2:
            compare_col1, compare_col2 = st.columns(2)

            with compare_col1:
                first_column = st.selectbox(
                    "First numerical column",
                    numerical_columns,
                    key="direct_compare_first"
                )

            second_options = [
                column for column in numerical_columns
                if column != first_column
            ]

            with st.columns(2)[1]:
                second_column = st.selectbox(
                    "Second numerical column",
                    second_options,
                    key="direct_compare_second"
                )

            paired_data = df[[first_column, second_column]].dropna()

            if not paired_data.empty:
                first_values = paired_data[first_column]
                second_values = paired_data[second_column]

                stats_data = pd.DataFrame({
                    first_column: [
                        first_values.count(), first_values.mean(),
                        first_values.median(), first_values.min(),
                        first_values.max(), first_values.std()
                    ],
                    second_column: [
                        second_values.count(), second_values.mean(),
                        second_values.median(), second_values.min(),
                        second_values.max(), second_values.std()
                    ]
                }, index=[
                    "Count", "Mean", "Median", "Minimum", "Maximum",
                    "Standard Deviation"
                ])

                st.dataframe(stats_data.round(2), width="stretch")

                mean_difference = first_values.mean() - second_values.mean()
                correlation = first_values.corr(second_values)

                metric1, metric2, metric3 = st.columns(3)
                metric1.metric("Mean Difference", f"{mean_difference:.2f}")
                metric2.metric(
                    "Correlation",
                    f"{correlation:.2f}" if pd.notna(correlation) else "N/A"
                )
                metric3.metric("Paired Records", len(paired_data))

                fig, ax = plt.subplots(
                    figsize=(chart_width, chart_height)
                )
                stats_data.loc[["Mean", "Median"]].plot(kind="bar", ax=ax)
                ax.set_title("Mean and Median Comparison")
                ax.set_ylabel("Value")

                if show_grid:
                    ax.grid(axis="y", linestyle="--", alpha=0.4)

                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

                fig, ax = plt.subplots(
                    figsize=(chart_width, chart_height)
                )
                ax.scatter(first_values, second_values, alpha=0.6)
                ax.set_xlabel(first_column)
                ax.set_ylabel(second_column)
                ax.set_title(f"{first_column} vs {second_column}")

                if show_grid:
                    ax.grid(linestyle="--", alpha=0.4)

                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
            else:
                st.info("No paired valid numerical records found.")
        else:
            st.info("At least two numerical columns are needed.")

    # Correlation
    with st.expander("Correlation Analysis"):
        if len(numerical_columns) >= 2:
            st.dataframe(df[numerical_columns].corr(), width="stretch")

            heatmap_columns = st.multiselect(
                "Columns for heatmap",
                numerical_columns,
                default=numerical_columns[:min(8, len(numerical_columns))]
            )

            if len(heatmap_columns) >= 2:
                fig, ax = plt.subplots(
                    figsize=(chart_width, chart_height)
                )
                matrix = df[heatmap_columns].corr()
                chart = ax.imshow(
                    matrix, cmap="coolwarm", vmin=-1, vmax=1
                )
                ax.set_xticks(range(len(heatmap_columns)))
                ax.set_yticks(range(len(heatmap_columns)))
                ax.set_xticklabels(
                    heatmap_columns, rotation=45, ha="right"
                )
                ax.set_yticklabels(heatmap_columns)
                ax.set_title("Correlation Heatmap")
                fig.colorbar(chart)
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
        else:
            st.info("At least two numerical columns are needed.")

    # Filter Dataset
    with st.expander("Filter Dataset"):
        filter_columns = st.multiselect(
            "Choose columns to filter", df.columns, key="filter_columns"
        )

        filtered_df = df.copy()

        for i, column in enumerate(filter_columns):
            st.subheader(column)

            if pd.api.types.is_numeric_dtype(df[column]):
                values = df[column].dropna()

                if not values.empty and values.min() < values.max():
                    selected_range = st.slider(
                        f"Value range for {column}",
                        float(values.min()),
                        float(values.max()),
                        (float(values.min()), float(values.max())),
                        key=f"filter_range_{i}"
                    )
                    filtered_df = filtered_df[
                        filtered_df[column].between(*selected_range) |
                        filtered_df[column].isna()
                    ]
            else:
                options = df[column].dropna().unique().tolist()
                selected_values = st.multiselect(
                    f"Values for {column}",
                    options,
                    default=options,
                    key=f"filter_values_{i}"
                )
                filtered_df = filtered_df[
                    filtered_df[column].isin(selected_values) |
                    filtered_df[column].isna()
                ]

        st.write(f"Rows after filtering: {len(filtered_df)}")
        st.dataframe(filtered_df, width="stretch")

        st.download_button(
            "Download filtered CSV",
            filtered_df.to_csv(index=False).encode("utf-8"),
            "filtered_dataset.csv",
            "text/csv"
        )

    # Advanced Multi-Condition Filtering
    with st.expander("Advanced Multi-Condition Filtering"):
        st.write(
            "Build multiple filter conditions and combine them using AND or OR."
        )

        condition_count = st.number_input(
            "Number of conditions",
            min_value=1,
            max_value=5,
            value=2,
            step=1,
            key="advanced_filter_condition_count"
        )

        filter_logic = st.radio(
            "Combine conditions using",
            ["AND (all conditions must match)", "OR (any condition can match)"],
            horizontal=True,
            key="advanced_filter_logic"
        )

        advanced_conditions = []

        for condition_index in range(int(condition_count)):
            st.markdown(f"**Condition {condition_index + 1}**")
            condition_col1, condition_col2, condition_col3 = st.columns(3)

            with condition_col1:
                condition_column = st.selectbox(
                    f"Column {condition_index + 1}",
                    df.columns,
                    key=f"advanced_filter_column_{condition_index}"
                )

            with condition_col2:
                if pd.api.types.is_numeric_dtype(df[condition_column]):
                    condition_options = [
                        "Equals", "Not equals", "Greater than",
                        "Greater than or equal", "Less than",
                        "Less than or equal", "Is missing", "Is not missing"
                    ]
                else:
                    condition_options = [
                        "Equals", "Not equals", "Contains",
                        "Does not contain", "Is missing", "Is not missing"
                    ]

                condition_operator = st.selectbox(
                    f"Condition {condition_index + 1} operation",
                    condition_options,
                    key=f"advanced_filter_operator_{condition_index}"
                )

            with condition_col3:
                condition_value = None

                if condition_operator not in ["Is missing", "Is not missing"]:
                    if pd.api.types.is_numeric_dtype(df[condition_column]):
                        condition_value = st.number_input(
                            f"Value {condition_index + 1}",
                            value=0.0,
                            key=f"advanced_filter_value_{condition_index}"
                        )
                    else:
                        condition_value = st.text_input(
                            f"Value {condition_index + 1}",
                            key=f"advanced_filter_value_{condition_index}"
                        )

            advanced_conditions.append(
                (condition_column, condition_operator, condition_value)
            )

        if st.button("Apply Advanced Filters", key="apply_advanced_filters"):
            condition_masks = []

            for condition_column, condition_operator, condition_value in advanced_conditions:
                column_data = df[condition_column]

                if condition_operator == "Equals":
                    mask = column_data == condition_value
                elif condition_operator == "Not equals":
                    mask = column_data != condition_value
                elif condition_operator == "Greater than":
                    mask = column_data > condition_value
                elif condition_operator == "Greater than or equal":
                    mask = column_data >= condition_value
                elif condition_operator == "Less than":
                    mask = column_data < condition_value
                elif condition_operator == "Less than or equal":
                    mask = column_data <= condition_value
                elif condition_operator == "Contains":
                    mask = column_data.astype("string").str.contains(
                        str(condition_value), case=False, na=False, regex=False
                    )
                elif condition_operator == "Does not contain":
                    mask = ~column_data.astype("string").str.contains(
                        str(condition_value), case=False, na=False, regex=False
                    )
                elif condition_operator == "Is missing":
                    mask = column_data.isna()
                else:
                    mask = column_data.notna()

                condition_masks.append(mask.fillna(False))

            if filter_logic.startswith("AND"):
                combined_mask = condition_masks[0]
                for condition_mask in condition_masks[1:]:
                    combined_mask = combined_mask & condition_mask
            else:
                combined_mask = condition_masks[0]
                for condition_mask in condition_masks[1:]:
                    combined_mask = combined_mask | condition_mask

            advanced_filtered_df = df[combined_mask].copy()
            st.session_state["advanced_filtered_df"] = advanced_filtered_df

        if "advanced_filtered_df" in st.session_state:
            advanced_filtered_df = st.session_state["advanced_filtered_df"]

            result_col1, result_col2 = st.columns(2)
            result_col1.metric("Matching Rows", len(advanced_filtered_df))
            result_col2.metric("Rows Excluded", len(df) - len(advanced_filtered_df))

            st.subheader("Advanced Filter Results")
            st.dataframe(advanced_filtered_df, width="stretch")

            st.download_button(
                "Download Advanced Filter Results",
                advanced_filtered_df.to_csv(index=False).encode("utf-8"),
                "advanced_filtered_dataset.csv",
                "text/csv",
                key="download_advanced_filtered_dataset"
            )

    # Grouped Data Summary
    with st.expander("Grouped Data Summary"):
        if categorical_columns and numerical_columns:
            group_column = st.selectbox(
                "Choose a category to group by",
                categorical_columns,
                key="group_summary_category"
            )
            value_column = st.selectbox(
                "Choose a numerical column",
                numerical_columns,
                key="group_summary_value"
            )
            aggregation = st.selectbox(
                "Aggregation",
                ["Mean", "Sum", "Minimum", "Maximum", "Median", "Count"],
                key="group_summary_aggregation"
            )
            aggregation_map = {
                "Mean": "mean",
                "Sum": "sum",
                "Minimum": "min",
                "Maximum": "max",
                "Median": "median",
                "Count": "count"
            }
            grouped_result = (
                df.groupby(group_column, dropna=False)[value_column]
                .agg(aggregation_map[aggregation])
                .reset_index()
                .sort_values(value_column, ascending=False)
            )
            st.dataframe(grouped_result, width="stretch")
            st.download_button(
                "Download Grouped Summary",
                grouped_result.to_csv(index=False).encode("utf-8"),
                "grouped_summary.csv",
                "text/csv",
                key="download_grouped_summary"
            )
        else:
            st.info("Grouped summary requires at least one categorical and one numerical column.")

    # Date and Time Analysis
    with st.expander("Date and Time Analysis"):
        date_candidates = []
        for column in df.columns:
            if (
                pd.api.types.is_datetime64_any_dtype(df[column])
                or "date" in str(column).lower()
                or "time" in str(column).lower()
            ):
                date_candidates.append(column)

        if date_candidates:
            date_column = st.selectbox(
                "Choose a date or time column",
                date_candidates,
                key="date_analysis_column"
            )
            parsed_dates = pd.to_datetime(df[date_column], errors="coerce")
            valid_dates = parsed_dates.dropna()

            if not valid_dates.empty:
                date_summary = pd.DataFrame({
                    "Metric": ["Valid dates", "Invalid or missing dates", "Earliest date", "Latest date"],
                    "Value": [
                        len(valid_dates),
                        len(df) - len(valid_dates),
                        valid_dates.min().strftime("%Y-%m-%d %H:%M:%S"),
                        valid_dates.max().strftime("%Y-%m-%d %H:%M:%S")
                    ]
                })
                st.dataframe(date_summary, hide_index=True, width="stretch")

                frequency = st.selectbox(
                    "Group records by",
                    ["Day", "Week", "Month", "Quarter", "Year"],
                    key="date_analysis_frequency"
                )
                frequency_map = {
                    "Day": "D",
                    "Week": "W",
                    "Month": "M",
                    "Quarter": "Q",
                    "Year": "Y"
                }
                date_counts = (
                    parsed_dates.dropna()
                    .dt.to_period(frequency_map[frequency])
                    .value_counts()
                    .sort_index()
                )
                date_counts.index = date_counts.index.astype(str)
                date_counts = date_counts.rename("Records").reset_index()
                date_counts.columns = ["Period", "Records"]
                st.bar_chart(date_counts.set_index("Period"))
                st.dataframe(date_counts, width="stretch")
                st.download_button(
                    "Download Date Analysis",
                    date_counts.to_csv(index=False).encode("utf-8"),
                    "date_analysis.csv",
                    "text/csv",
                    key="download_date_analysis"
                )
            else:
                st.warning("No valid dates could be read from the selected column.")
        else:
            st.info("No likely date or time columns were detected. Use a column name containing 'date' or 'time', or convert a column to a date type first.")

    # Dataset Comparison
    with st.expander("Dataset Comparison"):
        comparison_file = st.file_uploader(
            "Upload another CSV file to compare",
            type=["csv"],
            key="comparison_csv_upload"
        )

        if comparison_file is not None:
            try:
                try:
                    comparison_df = pd.read_csv(comparison_file)
                except UnicodeDecodeError:
                    comparison_file.seek(0)
                    comparison_df = pd.read_csv(comparison_file, encoding="latin-1")

                comparison_summary = pd.DataFrame({
                    "Metric": ["Rows", "Columns", "Duplicate Rows", "Missing Values"],
                    "Current Dataset": [
                        df.shape[0],
                        df.shape[1],
                        int(df.duplicated().sum()),
                        int(df.isna().sum().sum())
                    ],
                    "Comparison Dataset": [
                        comparison_df.shape[0],
                        comparison_df.shape[1],
                        int(comparison_df.duplicated().sum()),
                        int(comparison_df.isna().sum().sum())
                    ]
                })
                st.subheader("Dataset Overview Comparison")
                st.dataframe(comparison_summary, hide_index=True, width="stretch")

                current_columns = set(df.columns.astype(str))
                other_columns = set(comparison_df.columns.astype(str))
                schema_comparison = pd.DataFrame({
                    "Column": sorted(current_columns | other_columns)
                })
                schema_comparison["In Current Dataset"] = schema_comparison["Column"].isin(current_columns)
                schema_comparison["In Comparison Dataset"] = schema_comparison["Column"].isin(other_columns)
                st.subheader("Column Comparison")
                st.dataframe(schema_comparison, hide_index=True, width="stretch")

                common_columns = sorted(current_columns & other_columns)
                st.write(f"Common columns: {len(common_columns)}")
                st.write(f"Only in current dataset: {len(current_columns - other_columns)}")
                st.write(f"Only in comparison dataset: {len(other_columns - current_columns)}")
            except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeError) as error:
                st.error(f"Could not read the comparison CSV: {error}")
        else:
            st.info("Upload a second CSV file to compare its size, data quality and column structure with the current dataset.")

    # Random Data Sampling
    with st.expander("Random Data Sampling"):
        st.write("Create a smaller sample of the uploaded dataset.")
        sample_method = st.radio(
            "Sampling method",
            ["Random sample", "First rows", "Last rows"],
            horizontal=True,
            key="sampling_method"
        )
        sample_size = st.number_input(
            "Number of rows",
            min_value=1,
            max_value=len(df),
            value=min(100, len(df)),
            step=1,
            key="sampling_size"
        )

        if sample_method == "Random sample":
            sample_seed = st.number_input(
                "Random seed",
                min_value=0,
                max_value=1000000,
                value=42,
                step=1,
                key="sampling_seed"
            )
            sampled_df = df.sample(
                n=int(sample_size),
                random_state=int(sample_seed)
            )
        elif sample_method == "First rows":
            sampled_df = df.head(int(sample_size))
        else:
            sampled_df = df.tail(int(sample_size))

        st.metric("Sample rows", len(sampled_df))
        st.dataframe(sampled_df, width="stretch")
        st.download_button(
            "Download Sampled Dataset",
            sampled_df.to_csv(index=False).encode("utf-8"),
            "sampled_dataset.csv",
            "text/csv",
            key="download_sampled_dataset"
        )

    # Column Name Tools
    with st.expander("Column Name Tools"):
        st.write("Rename columns or standardize their names for easier analysis.")
        rename_mode = st.radio(
            "Choose an operation",
            ["Rename columns manually", "Standardize all column names"],
            horizontal=True,
            key="column_name_operation"
        )

        if rename_mode == "Rename columns manually":
            selected_column = st.selectbox(
                "Select a column to rename",
                df.columns.tolist(),
                key="manual_rename_column"
            )
            new_column_name = st.text_input(
                "New column name",
                value=str(selected_column),
                key="manual_new_column_name"
            )
            if st.button("Apply Column Rename", key="apply_manual_column_rename"):
                cleaned_name = new_column_name.strip()
                if not cleaned_name:
                    st.error("Column name cannot be empty.")
                elif cleaned_name != selected_column and cleaned_name in df.columns:
                    st.error("A column with that name already exists.")
                else:
                    renamed_df = df.rename(columns={selected_column: cleaned_name})
                    st.session_state["renamed_columns_df"] = renamed_df
                    st.success("Column renamed successfully.")
        else:
            if st.button("Standardize Column Names", key="standardize_column_names"):
                standardized_columns = (
                    pd.Index(df.columns.astype(str))
                    .str.strip()
                    .str.lower()
                    .str.replace(r"[^a-z0-9]+", "_", regex=True)
                    .str.strip("_")
                )
                if standardized_columns.duplicated().any():
                    st.error("Standardizing these names would create duplicate column names. Rename the conflicting columns manually.")
                else:
                    renamed_df = df.copy()
                    renamed_df.columns = standardized_columns
                    st.session_state["renamed_columns_df"] = renamed_df
                    st.success("Column names standardized successfully.")

        if "renamed_columns_df" in st.session_state:
            renamed_df = st.session_state["renamed_columns_df"]
            st.subheader("Updated Dataset")
            st.dataframe(renamed_df, width="stretch")
            st.download_button(
                "Download Dataset with Updated Column Names",
                renamed_df.to_csv(index=False).encode("utf-8"),
                "renamed_columns_dataset.csv",
                "text/csv",
                key="download_renamed_columns_dataset"
            )

    # Data Validation Checks
    with st.expander("Data Validation Checks"):
        st.write("Check whether numerical values fall within limits you define.")
        if numerical_columns:
            validation_column = st.selectbox(
                "Select a numerical column",
                numerical_columns,
                key="validation_column"
            )
            valid_values = df[validation_column].dropna()

            if not valid_values.empty:
                default_min = float(valid_values.min())
                default_max = float(valid_values.max())

                lower_limit = st.number_input(
                    "Minimum allowed value",
                    value=default_min,
                    key="validation_lower_limit"
                )
                upper_limit = st.number_input(
                    "Maximum allowed value",
                    value=default_max,
                    key="validation_upper_limit"
                )

                if lower_limit <= upper_limit:
                    invalid_mask = (
                        (df[validation_column] < lower_limit)
                        | (df[validation_column] > upper_limit)
                    ).fillna(False)
                    invalid_rows = df[invalid_mask].copy()
                    valid_count = int((~invalid_mask & df[validation_column].notna()).sum())
                    missing_count = int(df[validation_column].isna().sum())

                    metric1, metric2, metric3 = st.columns(3)
                    metric1.metric("Valid Values", valid_count)
                    metric2.metric("Outside Limits", len(invalid_rows))
                    metric3.metric("Missing Values", missing_count)

                    if invalid_rows.empty:
                        st.success("All non-missing values are within the selected limits.")
                    else:
                        st.warning(f"{len(invalid_rows)} rows are outside the allowed range.")
                        st.dataframe(invalid_rows, width="stretch")
                        st.download_button(
                            "Download Invalid Rows",
                            invalid_rows.to_csv(index=False).encode("utf-8"),
                            "invalid_rows.csv",
                            "text/csv",
                            key="download_invalid_rows"
                        )
                else:
                    st.error("The minimum allowed value cannot be greater than the maximum.")
            else:
                st.info("The selected column does not contain any numerical values.")
        else:
            st.info("Data validation requires at least one numerical column.")

    # Frequency Distribution Analysis
    with st.expander("Frequency Distribution Analysis"):
        distribution_type = st.radio(
            "Choose column type",
            ["Categorical", "Numerical"],
            horizontal=True,
            key="frequency_distribution_type"
        )

        if distribution_type == "Categorical":
            if categorical_columns:
                frequency_column = st.selectbox(
                    "Select a categorical column",
                    categorical_columns,
                    key="categorical_frequency_column"
                )
                frequency_table = (
                    df[frequency_column]
                    .value_counts(dropna=False)
                    .rename_axis("Value")
                    .reset_index(name="Frequency")
                )
                frequency_table["Percentage"] = (
                    frequency_table["Frequency"] / len(df) * 100
                ).round(2)
                st.dataframe(frequency_table.head(30), width="stretch")
                st.bar_chart(
                    frequency_table.head(20).set_index("Value")["Frequency"]
                )
                st.download_button(
                    "Download Frequency Table",
                    frequency_table.to_csv(index=False).encode("utf-8"),
                    "categorical_frequency.csv",
                    "text/csv",
                    key="download_categorical_frequency"
                )
            else:
                st.info("No categorical columns are available.")
        else:
            if numerical_columns:
                frequency_column = st.selectbox(
                    "Select a numerical column",
                    numerical_columns,
                    key="numerical_frequency_column"
                )
                bin_count = st.slider(
                    "Number of intervals",
                    min_value=5,
                    max_value=30,
                    value=10,
                    key="numerical_frequency_bins"
                )
                numeric_values = df[frequency_column].dropna()

                if not numeric_values.empty:
                    frequency_counts = pd.cut(
                        numeric_values,
                        bins=bin_count,
                        include_lowest=True
                    ).value_counts().sort_index()
                    frequency_table = pd.DataFrame({
                        "Interval": frequency_counts.index.astype(str),
                        "Frequency": frequency_counts.values
                    })
                    frequency_table["Percentage"] = (
                        frequency_table["Frequency"] / len(numeric_values) * 100
                    ).round(2)
                    st.dataframe(frequency_table, width="stretch")
                    st.bar_chart(frequency_table.set_index("Interval")["Frequency"])
                    st.download_button(
                        "Download Numerical Frequency Table",
                        frequency_table.to_csv(index=False).encode("utf-8"),
                        "numerical_frequency.csv",
                        "text/csv",
                        key="download_numerical_frequency"
                    )
                else:
                    st.info("The selected column has no numerical values to analyze.")
            else:
                st.info("No numerical columns are available.")

    # Missing Data Pattern Report
    with st.expander("Missing Data Pattern Report"):
        missing_counts = df.isna().sum()
        missing_report = pd.DataFrame({
            "Column": df.columns.astype(str),
            "Missing Values": missing_counts.values,
            "Completeness (%)": (
                (1 - missing_counts.values / len(df)) * 100
            ).round(2)
        }).sort_values("Missing Values", ascending=False)

        rows_with_missing = df.isna().sum(axis=1)
        total_missing = int(missing_counts.sum())
        affected_rows = int((rows_with_missing > 0).sum())

        metric1, metric2, metric3 = st.columns(3)
        metric1.metric("Total Missing Cells", total_missing)
        metric2.metric("Rows with Missing Data", affected_rows)
        metric3.metric(
            "Rows with Complete Data",
            int((rows_with_missing == 0).sum())
        )

        st.subheader("Missing Values by Column")
        st.dataframe(missing_report, hide_index=True, width="stretch")

        if total_missing > 0:
            st.bar_chart(
                missing_report.set_index("Column")["Missing Values"]
            )
            st.subheader("Rows with Missing Values")
            missing_rows = df[rows_with_missing > 0].copy()
            missing_rows.insert(
                0,
                "Missing Cells in Row",
                rows_with_missing[rows_with_missing > 0].values
            )
            st.dataframe(missing_rows.head(50), width="stretch")
            st.download_button(
                "Download Missing Data Report",
                missing_report.to_csv(index=False).encode("utf-8"),
                "missing_data_report.csv",
                "text/csv",
                key="download_missing_data_report"
            )
            st.download_button(
                "Download Rows with Missing Values",
                missing_rows.to_csv(index=False).encode("utf-8"),
                "rows_with_missing_values.csv",
                "text/csv",
                key="download_rows_with_missing"
            )
        else:
            st.success("The dataset does not contain missing values.")
            st.download_button(
                "Download Completeness Report",
                missing_report.to_csv(index=False).encode("utf-8"),
                "data_completeness_report.csv",
                "text/csv",
                key="download_completeness_report"
            )

    # Text Column Analysis
    with st.expander("Text Column Analysis"):
        text_columns = df.select_dtypes(
            include=["object", "string", "category"]
        ).columns.tolist()

        if text_columns:
            text_column = st.selectbox(
                "Select a text column",
                text_columns,
                key="text_analysis_column"
            )
            text_values = df[text_column].dropna().astype(str)
            text_lengths = text_values.str.len()

            if not text_values.empty:
                blank_count = int(text_values.str.strip().eq("").sum())
                metric1, metric2, metric3 = st.columns(3)
                metric1.metric("Non-missing Text Values", len(text_values))
                metric2.metric("Blank Text Values", blank_count)
                metric3.metric("Unique Text Values", int(text_values.nunique()))

                length_summary = pd.DataFrame({
                    "Metric": ["Minimum Length", "Average Length", "Maximum Length"],
                    "Value": [
                        int(text_lengths.min()),
                        round(float(text_lengths.mean()), 2),
                        int(text_lengths.max())
                    ]
                })
                st.subheader("Text Length Summary")
                st.dataframe(length_summary, hide_index=True, width="stretch")
                st.subheader("Most Common Values")
                common_values = (
                    text_values.value_counts()
                    .head(20)
                    .rename_axis("Text")
                    .reset_index(name="Frequency")
                )
                st.dataframe(common_values, width="stretch")
                st.bar_chart(common_values.set_index("Text")["Frequency"])
                st.download_button(
                    "Download Text Analysis",
                    common_values.to_csv(index=False).encode("utf-8"),
                    "text_column_analysis.csv",
                    "text/csv",
                    key="download_text_analysis"
                )
            else:
                st.info("The selected column has no non-missing text values.")
        else:
            st.info("No text or categorical columns are available.")

    # Calculated Column Creator
    with st.expander("Calculated Column Creator"):
        st.write("Create a new numerical column using two existing numerical columns.")
        if len(numerical_columns) >= 2:
            left_column = st.selectbox(
                "First numerical column",
                numerical_columns,
                key="calculated_left_column"
            )
            right_column = st.selectbox(
                "Second numerical column",
                numerical_columns,
                index=1,
                key="calculated_right_column"
            )
            calculation = st.selectbox(
                "Operation",
                ["Addition", "Subtraction", "Multiplication", "Division"],
                key="calculated_operation"
            )
            new_column_name = st.text_input(
                "New column name",
                value="calculated_value",
                key="calculated_column_name"
            )

            if st.button("Create Calculated Column", key="create_calculated_column"):
                clean_name = new_column_name.strip()
                if not clean_name:
                    st.error("Please enter a name for the new column.")
                elif clean_name in df.columns:
                    st.error("A column with this name already exists.")
                else:
                    left_values = df[left_column]
                    right_values = df[right_column]

                    if calculation == "Addition":
                        calculated_values = left_values + right_values
                    elif calculation == "Subtraction":
                        calculated_values = left_values - right_values
                    elif calculation == "Multiplication":
                        calculated_values = left_values * right_values
                    else:
                        calculated_values = left_values.div(
                            right_values.replace(0, float("nan"))
                        )

                    calculated_values = calculated_values.replace(
                        [float("inf"), float("-inf")], float("nan")
                    )
                    calculated_df = df.copy()
                    calculated_df[clean_name] = calculated_values
                    st.session_state["calculated_column_result"] = calculated_df
                    st.session_state["calculated_column_name_result"] = clean_name
                    st.success("Calculated column created.")

            if "calculated_column_result" in st.session_state:
                calculated_df = st.session_state["calculated_column_result"]
                st.subheader("Dataset with Calculated Column")
                st.dataframe(calculated_df.head(50), width="stretch")
                st.download_button(
                    "Download Dataset with Calculated Column",
                    calculated_df.to_csv(index=False).encode("utf-8"),
                    "dataset_with_calculated_column.csv",
                    "text/csv",
                    key="download_calculated_column_dataset"
                )
        else:
            st.info("At least two numerical columns are required.")

    # Dataset Quality Scorecard
    with st.expander("Dataset Quality Scorecard"):
        total_cells = int(df.shape[0] * df.shape[1])
        missing_cells = int(df.isna().sum().sum())
        duplicate_rows = int(df.duplicated().sum())
        completeness_score = ((total_cells - missing_cells) / total_cells * 100) if total_cells else 100.0
        duplicate_free_score = ((len(df) - duplicate_rows) / len(df) * 100) if len(df) else 100.0
        columns_with_missing = int((df.isna().sum() > 0).sum())
        fully_complete_columns = int((df.isna().sum() == 0).sum())

        score_col1, score_col2, score_col3 = st.columns(3)
        score_col1.metric("Data Completeness", f"{completeness_score:.1f}%")
        score_col2.metric("Duplicate-Free Rows", f"{duplicate_free_score:.1f}%")
        score_col3.metric("Columns with Missing Data", columns_with_missing)

        quality_details = pd.DataFrame({
            "Quality Check": [
                "Total Rows", "Total Columns", "Total Cells", "Missing Cells",
                "Rows with Missing Values", "Duplicate Rows",
                "Columns with Missing Data", "Fully Complete Columns",
                "Data Completeness (%)", "Duplicate-Free Rows (%)"
            ],
            "Result": [
                len(df), len(df.columns), total_cells, missing_cells,
                int(df.isna().any(axis=1).sum()), duplicate_rows,
                columns_with_missing, fully_complete_columns,
                round(completeness_score, 2), round(duplicate_free_score, 2)
            ]
        })

        st.subheader("Quality Check Details")
        st.dataframe(quality_details, hide_index=True, width="stretch")
        if missing_cells == 0 and duplicate_rows == 0:
            st.success("No missing values or duplicate rows were found.")
        else:
            st.info("Review the quality details above to identify areas that may need cleaning.")

        st.download_button(
            "Download Dataset Quality Scorecard",
            quality_details.to_csv(index=False).encode("utf-8"),
            "dataset_quality_scorecard.csv",
            "text/csv",
            key="download_dataset_quality_scorecard"
        )

    # Text Data Normalization
    with st.expander("Text Data Normalization"):
        text_columns_for_cleaning = df.select_dtypes(
            include=["object", "string"]
        ).columns.tolist()

        if text_columns_for_cleaning:
            selected_text_columns = st.multiselect(
                "Select text columns to normalize",
                text_columns_for_cleaning,
                default=[],
                key="text_normalization_columns"
            )
            trim_whitespace = st.checkbox(
                "Remove leading and trailing whitespace",
                value=True,
                key="normalize_trim_whitespace"
            )
            collapse_spaces = st.checkbox(
                "Replace repeated spaces with a single space",
                value=False,
                key="normalize_collapse_spaces"
            )
            change_case = st.selectbox(
                "Text case",
                ["Keep original case", "Lowercase", "Uppercase", "Title Case"],
                key="normalize_text_case"
            )
            convert_empty_to_missing = st.checkbox(
                "Convert empty text values to missing values",
                value=True,
                key="normalize_empty_to_missing"
            )

            if selected_text_columns and st.button(
                "Preview Normalized Data",
                key="preview_text_normalization"
            ):
                normalized_df = df.copy()
                changed_counts = {}

                for column in selected_text_columns:
                    original_values = normalized_df[column].astype("string")
                    updated_values = original_values.copy()
                    if trim_whitespace:
                        updated_values = updated_values.str.strip()
                    if collapse_spaces:
                        updated_values = updated_values.str.replace(r"\s+", " ", regex=True)
                    if change_case == "Lowercase":
                        updated_values = updated_values.str.lower()
                    elif change_case == "Uppercase":
                        updated_values = updated_values.str.upper()
                    elif change_case == "Title Case":
                        updated_values = updated_values.str.title()
                    if convert_empty_to_missing:
                        updated_values = updated_values.replace("", pd.NA)

                    changed_counts[column] = int(
                        (original_values.fillna("<NA>") != updated_values.fillna("<NA>")).sum()
                    )
                    normalized_df[column] = updated_values

                st.session_state["normalized_text_dataset"] = normalized_df
                st.session_state["normalized_text_change_counts"] = changed_counts

            if "normalized_text_dataset" in st.session_state:
                normalized_df = st.session_state["normalized_text_dataset"]
                change_counts = st.session_state.get("normalized_text_change_counts", {})
                st.subheader("Normalization Preview")
                st.dataframe(normalized_df.head(50), width="stretch")
                if change_counts:
                    change_report = pd.DataFrame({
                        "Column": list(change_counts.keys()),
                        "Changed Values": list(change_counts.values())
                    })
                    st.dataframe(change_report, hide_index=True, width="stretch")

                st.download_button(
                    "Download Normalized Dataset",
                    normalized_df.to_csv(index=False).encode("utf-8"),
                    "normalized_text_dataset.csv",
                    "text/csv",
                    key="download_normalized_text_dataset"
                )
            elif not selected_text_columns:
                st.info("Select at least one text column to preview normalization.")
        else:
            st.info("No text columns are available for normalization.")

    # Column Value Explorer
    with st.expander("Column Value Explorer"):
        explore_column = st.selectbox("Select a column to explore", df.columns, key="value_explorer_column")
        explore_series = df[explore_column]
        value_counts = explore_series.value_counts(dropna=False).head(30)
        value_table = value_counts.rename_axis("Value").reset_index(name="Count")
        value_table["Percentage"] = (value_table["Count"] / len(df) * 100).round(2)
        st.write(f"Distinct values: {explore_series.nunique(dropna=True)}")
        st.dataframe(value_table, hide_index=True, width="stretch")
        st.download_button("Download value distribution", value_table.to_csv(index=False).encode("utf-8"), "column_value_distribution.csv", "text/csv", key="download_value_distribution")

    # Pivot Table Builder
    with st.expander("Pivot Table Builder"):
        pivot_index = st.multiselect("Group rows by", df.columns, key="pivot_index_columns")
        pivot_values = st.multiselect("Values to summarize", numerical_columns, key="pivot_value_columns")
        pivot_agg = st.selectbox("Summary operation", ["sum", "mean", "median", "min", "max", "count"], key="pivot_aggregation")
        if pivot_index and pivot_values:
            try:
                pivot_result = pd.pivot_table(df, index=pivot_index, values=pivot_values, aggfunc=pivot_agg, dropna=False).reset_index()
                st.dataframe(pivot_result, width="stretch")
                st.download_button("Download pivot table", pivot_result.to_csv(index=False).encode("utf-8"), "pivot_table.csv", "text/csv", key="download_pivot_table")
            except (ValueError, TypeError) as error:
                st.error(f"Could not create pivot table: {error}")
        else:
            st.info("Choose at least one grouping column and one numerical value column.")

    # Train-Test Dataset Split
    with st.expander("Train-Test Dataset Split"):
        test_fraction = st.slider("Test dataset size (%)", 10, 50, 20, 5, key="split_test_fraction")
        split_seed = st.number_input("Random seed", min_value=0, max_value=999999, value=42, step=1, key="split_random_seed")
        if st.button("Create train-test split", key="create_train_test_split"):
            shuffled = df.sample(frac=1, random_state=int(split_seed))
            split_at = int(len(shuffled) * (1 - test_fraction / 100))
            train_result = shuffled.iloc[:split_at].copy()
            test_result = shuffled.iloc[split_at:].copy()
            st.session_state["train_test_split_result"] = (train_result, test_result)
        if "train_test_split_result" in st.session_state:
            train_result, test_result = st.session_state["train_test_split_result"]
            st.write(f"Training rows: {len(train_result)} | Testing rows: {len(test_result)}")
            split_col1, split_col2 = st.columns(2)
            with split_col1:
                st.subheader("Training Dataset")
                st.dataframe(train_result.head(10), width="stretch")
                st.download_button("Download training CSV", train_result.to_csv(index=False).encode("utf-8"), "training_dataset.csv", "text/csv", key="download_training_dataset")
            with split_col2:
                st.subheader("Testing Dataset")
                st.dataframe(test_result.head(10), width="stretch")
                st.download_button("Download testing CSV", test_result.to_csv(index=False).encode("utf-8"), "testing_dataset.csv", "text/csv", key="download_testing_dataset")

    # Date Feature Extraction
    with st.expander("Date Feature Extraction"):
        date_column = st.selectbox("Select a date column", df.columns, key="date_feature_column")
        date_new_prefix = st.text_input("New column prefix", value="date", key="date_feature_prefix").strip()
        date_parts = st.multiselect("Date parts to extract", ["Year", "Month", "Day", "Day of Week", "Quarter", "Is Weekend"], default=["Year", "Month", "Day"], key="date_feature_parts")
        if st.button("Extract date features", key="extract_date_features"):
            parsed_dates = pd.to_datetime(df[date_column], errors="coerce")
            if parsed_dates.notna().sum() == 0:
                st.error("No valid dates were found in the selected column.")
            elif not date_new_prefix:
                st.error("Enter a prefix for the new columns.")
            else:
                date_result = df.copy()
                date_extractors = {"Year": parsed_dates.dt.year, "Month": parsed_dates.dt.month, "Day": parsed_dates.dt.day, "Day of Week": parsed_dates.dt.dayofweek, "Quarter": parsed_dates.dt.quarter, "Is Weekend": parsed_dates.dt.dayofweek.isin([5, 6])}
                for part in date_parts:
                    new_name = f"{date_new_prefix}_{part.lower().replace(' ', '_')}"
                    if new_name in date_result.columns:
                        st.error(f"Column '{new_name}' already exists. Choose another prefix.")
                        break
                    date_result[new_name] = date_extractors[part]
                else:
                    st.session_state["date_feature_result"] = date_result
        if "date_feature_result" in st.session_state:
            date_result = st.session_state["date_feature_result"]
            st.dataframe(date_result.head(20), width="stretch")
            st.download_button("Download dataset with date features", date_result.to_csv(index=False).encode("utf-8"), "dataset_with_date_features.csv", "text/csv", key="download_date_features")

    # Numerical Binning
    with st.expander("Numerical Binning"):
        if numerical_columns:
            bin_column = st.selectbox("Select numerical column", numerical_columns, key="bin_numeric_column")
            bin_count = st.slider("Number of bins", 2, 20, 5, key="numeric_bin_count")
            bin_name = st.text_input("New category column name", value=f"{bin_column}_group", key="numeric_bin_name").strip()
            if st.button("Create numerical bins", key="create_numeric_bins"):
                if not bin_name:
                    st.error("Enter a name for the new column.")
                elif bin_name in df.columns:
                    st.error("That column name already exists.")
                elif df[bin_column].dropna().nunique() < 2:
                    st.error("At least two distinct numerical values are required.")
                else:
                    binned_result = df.copy()
                    binned_result[bin_name] = pd.cut(binned_result[bin_column], bins=bin_count, include_lowest=True, duplicates="drop")
                    st.session_state["numeric_binning_result"] = binned_result
            if "numeric_binning_result" in st.session_state:
                binned_result = st.session_state["numeric_binning_result"]
                st.dataframe(binned_result[[bin_column, bin_name]].head(30), width="stretch")
                st.download_button("Download binned dataset", binned_result.to_csv(index=False).encode("utf-8"), "binned_dataset.csv", "text/csv", key="download_binned_dataset")
        else:
            st.info("No numerical columns are available for binning.")

    # Duplicate Check by Selected Columns
    with st.expander("Duplicate Check by Selected Columns"):
        duplicate_subset_columns = st.multiselect("Choose columns that define a duplicate", df.columns, key="duplicate_subset_columns")
        if duplicate_subset_columns:
            subset_duplicate_mask = df.duplicated(subset=duplicate_subset_columns, keep=False)
            subset_duplicates = df.loc[subset_duplicate_mask].sort_values(duplicate_subset_columns)
            st.write(f"Rows involved in duplicate groups: {int(subset_duplicate_mask.sum())}")
            if subset_duplicates.empty:
                st.success("No duplicates were found for the selected columns.")
            else:
                st.dataframe(subset_duplicates, width="stretch")
                st.download_button("Download matching duplicate rows", subset_duplicates.to_csv(index=False).encode("utf-8"), "selected_column_duplicates.csv", "text/csv", key="download_subset_duplicates")
        else:
            st.info("Select one or more columns to check for duplicate combinations.")

    # Categorical One-Hot Encoding
    with st.expander("Categorical One-Hot Encoding"):
        onehot_columns = st.multiselect("Select categorical columns", categorical_columns, key="onehot_columns")
        drop_first_category = st.checkbox("Drop the first category from each encoded column", value=False, key="onehot_drop_first")
        if st.button("Create one-hot encoded dataset", key="create_onehot_dataset"):
            if not onehot_columns:
                st.error("Select at least one categorical column.")
            else:
                try:
                    onehot_result = pd.get_dummies(df, columns=onehot_columns, drop_first=drop_first_category, dtype=int)
                    st.session_state["onehot_dataset_result"] = onehot_result
                except (ValueError, TypeError) as error:
                    st.error(f"Encoding failed: {error}")
        if "onehot_dataset_result" in st.session_state:
            onehot_result = st.session_state["onehot_dataset_result"]
            st.write(f"Original columns: {len(df.columns)} | Encoded columns: {len(onehot_result.columns)}")
            st.dataframe(onehot_result.head(20), width="stretch")
            st.download_button("Download one-hot encoded CSV", onehot_result.to_csv(index=False).encode("utf-8"), "one_hot_encoded_dataset.csv", "text/csv", key="download_onehot_dataset")

    # Correlation Pair Ranking
    with st.expander("Correlation Pair Ranking"):
        if len(numerical_columns) >= 2:
            correlation_threshold = st.slider("Minimum absolute correlation", 0.0, 1.0, 0.5, 0.05, key="correlation_pair_threshold")
            correlation_method = st.selectbox("Correlation method", ["pearson", "spearman", "kendall"], key="correlation_pair_method")
            corr_matrix = df[numerical_columns].corr(method=correlation_method)
            pair_rows = []
            for i, first_col in enumerate(numerical_columns):
                for second_col in numerical_columns[i + 1:]:
                    corr_value = corr_matrix.loc[first_col, second_col]
                    if pd.notna(corr_value) and abs(corr_value) >= correlation_threshold:
                        pair_rows.append({"Column 1": first_col, "Column 2": second_col, "Correlation": round(float(corr_value), 4), "Relationship": "Positive" if corr_value > 0 else "Negative" if corr_value < 0 else "None"})
            pair_result = pd.DataFrame(pair_rows, columns=["Column 1", "Column 2", "Correlation", "Relationship"])
            if pair_result.empty:
                st.info("No column pairs meet the selected correlation threshold.")
            else:
                pair_result["Absolute Correlation"] = pair_result["Correlation"].abs()
                pair_result = pair_result.sort_values("Absolute Correlation", ascending=False).drop(columns="Absolute Correlation")
                st.dataframe(pair_result, hide_index=True, width="stretch")
                st.download_button("Download correlation pair report", pair_result.to_csv(index=False).encode("utf-8"), "correlation_pair_report.csv", "text/csv", key="download_correlation_pairs")
        else:
            st.info("At least two numerical columns are required to compare correlations.")

    # Remove Duplicate Rows
    with st.expander("Remove Duplicate Rows"):
        keep_option = st.radio(
            "Which copy should be kept?",
            ["First", "Last"],
            horizontal=True
        )

        duplicate_cleaned = df.drop_duplicates(
            keep="first" if keep_option == "First" else "last"
        )

        st.write(f"Rows removed: {len(df) - len(duplicate_cleaned)}")
        st.dataframe(duplicate_cleaned.head(10), width="stretch")

        st.download_button(
            "Download without duplicates",
            duplicate_cleaned.to_csv(index=False).encode("utf-8"),
            "duplicate_free_dataset.csv",
            "text/csv"
        )

    # Handle Missing Values
    with st.expander("Handle Missing Values"):
        missing_method = st.selectbox(
            "Choose a method",
            [
                "Drop rows with missing values",
                "Fill numerical values with mean",
                "Fill numerical values with median",
                "Fill all columns with mode"
            ]
        )

        missing_cleaned = df.copy()

        if missing_method == "Drop rows with missing values":
            missing_cleaned = missing_cleaned.dropna()

        elif missing_method == "Fill numerical values with mean":
            for column in numerical_columns:
                if missing_cleaned[column].notna().any():
                    missing_cleaned[column] = missing_cleaned[column].fillna(
                        missing_cleaned[column].mean()
                    )

        elif missing_method == "Fill numerical values with median":
            for column in numerical_columns:
                if missing_cleaned[column].notna().any():
                    missing_cleaned[column] = missing_cleaned[column].fillna(
                        missing_cleaned[column].median()
                    )

        else:
            for column in missing_cleaned.columns:
                mode = missing_cleaned[column].mode()
                if not mode.empty:
                    missing_cleaned[column] = missing_cleaned[column].fillna(
                        mode.iloc[0]
                    )

        st.write(
            f"Missing values remaining: {missing_cleaned.isna().sum().sum()}"
        )
        st.dataframe(missing_cleaned.head(10), width="stretch")

        st.download_button(
            "Download cleaned CSV",
            missing_cleaned.to_csv(index=False).encode("utf-8"),
            "missing_values_cleaned.csv",
            "text/csv"
        )

    # Remove Columns
    with st.expander("Remove Columns"):
        columns_to_remove = st.multiselect(
            "Select columns to remove",
            df.columns,
            key="columns_to_remove"
        )

        columns_cleaned = df.drop(columns=columns_to_remove)

        st.write(f"Columns remaining: {len(columns_cleaned.columns)}")
        st.dataframe(columns_cleaned.head(10), width="stretch")

        st.download_button(
            "Download dataset without selected columns",
            columns_cleaned.to_csv(index=False).encode("utf-8"),
            "columns_cleaned_dataset.csv",
            "text/csv"
        )

    # Change Column Data Type
    with st.expander("Change Column Data Type"):
        dtype_column = st.selectbox(
            "Select a column", df.columns, key="dtype_column"
        )

        new_type = st.selectbox(
            "Convert into",
            ["Text", "Integer", "Float", "Date/Datetime", "Category"]
        )

        if st.button("Convert column"):
            converted_df = df.copy()
            original = converted_df[dtype_column].copy()

            try:
                if new_type == "Text":
                    converted = original.astype("string")

                elif new_type == "Integer":
                    numeric = pd.to_numeric(original, errors="coerce")
                    valid_numbers = numeric.dropna()

                    if not (valid_numbers % 1 == 0).all():
                        st.error(
                            "This column has decimal values. Choose Float instead."
                        )
                        converted = None
                    else:
                        converted = numeric.astype("Int64")

                elif new_type == "Float":
                    converted = pd.to_numeric(original, errors="coerce")

                elif new_type == "Date/Datetime":
                    converted = pd.to_datetime(original, errors="coerce")

                else:
                    converted = original.astype("category")

                if converted is not None:
                    converted_df[dtype_column] = converted
                    failed = int(
                        (original.notna() & converted.isna()).sum()
                    )

                    st.write(f"Previous type: {original.dtype}")
                    st.write(f"New type: {converted.dtype}")
                    st.write(f"Values that could not be converted: {failed}")

                    if failed:
                        st.warning(
                            "Some values could not be converted and are now missing."
                        )

                    st.dataframe(converted_df.head(10), width="stretch")

                    st.download_button(
                        "Download converted CSV",
                        converted_df.to_csv(index=False).encode("utf-8"),
                        "converted_dataset.csv",
                        "text/csv"
                    )

            except (ValueError, TypeError, OverflowError) as e:
                st.error(f"Conversion failed: {e}")

    # Combined Cleaning Workflow
    with st.expander("Clean Entire Dataset"):
        st.write("Choose the cleaning operations you want to apply together.")

        remove_duplicates = st.checkbox(
            "Remove duplicate rows", key="combined_remove_duplicates"
        )

        if remove_duplicates:
            duplicate_choice = st.radio(
                "Keep which duplicate?",
                ["First", "Last"],
                horizontal=True,
                key="combined_duplicate_choice"
            )

        missing_choice = st.selectbox(
            "How should missing values be handled?",
            [
                "Do nothing",
                "Remove rows with missing values",
                "Fill numerical values with mean",
                "Fill numerical values with median",
                "Fill all columns with mode"
            ],
            key="combined_missing_choice"
        )

        remove_columns = st.multiselect(
            "Columns to remove",
            df.columns,
            key="combined_remove_columns"
        )

        if st.button("Apply cleaning operations"):
            cleaned_df = df.copy()
            original_rows = len(cleaned_df)
            original_columns = len(cleaned_df.columns)

            if remove_duplicates:
                keep = "first" if duplicate_choice == "First" else "last"
                cleaned_df = cleaned_df.drop_duplicates(keep=keep)

            if missing_choice == "Remove rows with missing values":
                cleaned_df = cleaned_df.dropna()

            elif missing_choice == "Fill numerical values with mean":
                for column in cleaned_df.select_dtypes(
                    include="number"
                ).columns:
                    if cleaned_df[column].notna().any():
                        cleaned_df[column] = cleaned_df[column].fillna(
                            cleaned_df[column].mean()
                        )

            elif missing_choice == "Fill numerical values with median":
                for column in cleaned_df.select_dtypes(
                    include="number"
                ).columns:
                    if cleaned_df[column].notna().any():
                        cleaned_df[column] = cleaned_df[column].fillna(
                            cleaned_df[column].median()
                        )

            elif missing_choice == "Fill all columns with mode":
                for column in cleaned_df.columns:
                    mode = cleaned_df[column].mode()
                    if not mode.empty:
                        cleaned_df[column] = cleaned_df[column].fillna(
                            mode.iloc[0]
                        )

            if remove_columns:
                cleaned_df = cleaned_df.drop(columns=remove_columns)

            st.session_state["combined_cleaned_df"] = cleaned_df
            st.session_state["combined_cleaning_summary"] = {
                "original_rows": original_rows,
                "remaining_rows": len(cleaned_df),
                "original_columns": original_columns,
                "remaining_columns": len(cleaned_df.columns)
            }

        if "combined_cleaned_df" in st.session_state:
            cleaned_df = st.session_state["combined_cleaned_df"]
            summary = st.session_state["combined_cleaning_summary"]

            st.subheader("Cleaning Summary")

            col1, col2, col3 = st.columns(3)
            col1.metric(
                "Rows Removed",
                summary["original_rows"] - summary["remaining_rows"]
            )
            col2.metric(
                "Columns Removed",
                summary["original_columns"] - summary["remaining_columns"]
            )
            col3.metric(
                "Remaining Missing Values",
                int(cleaned_df.isna().sum().sum())
            )

            st.subheader("Final Dataset")
            st.dataframe(cleaned_df, width="stretch")

            st.download_button(
                "Download Final Cleaned Dataset",
                cleaned_df.to_csv(index=False).encode("utf-8"),
                "final_cleaned_dataset.csv",
                "text/csv",
                key="download_combined_cleaned"
            )


    # Sort and Rank Records
    with st.expander("Sort and Rank Records"):
        st.write("Sort the dataset by a selected column and inspect the highest or lowest records.")
        sort_column = st.selectbox(
            "Column to sort by", df.columns, key="sort_rank_column"
        )
        sort_order = st.radio(
            "Sort order", ["Ascending", "Descending"],
            horizontal=True, key="sort_rank_order"
        )
        sort_limit = st.number_input(
            "Maximum rows to display", min_value=1, max_value=len(df),
            value=min(20, len(df)), step=1, key="sort_rank_limit"
        )
        sorted_df = df.sort_values(
            by=sort_column,
            ascending=(sort_order == "Ascending"),
            na_position="last"
        )
        st.dataframe(sorted_df.head(int(sort_limit)), width="stretch")
        st.download_button(
            "Download Sorted Dataset",
            sorted_df.to_csv(index=False).encode("utf-8"),
            "sorted_dataset.csv", "text/csv", key="download_sorted_dataset"
        )


    # Search Dataset Records
    with st.expander("Search Dataset Records"):
        st.write("Find rows containing a phrase in any selected column.")
        search_columns = st.multiselect(
            "Columns to search", df.columns.tolist(),
            default=df.columns.tolist(), key="record_search_columns"
        )
        search_term = st.text_input(
            "Search phrase", key="record_search_term"
        )
        if search_term.strip():
            if search_columns:
                search_mask = pd.Series(False, index=df.index)
                for column in search_columns:
                    matches = df[column].astype("string").str.contains(
                        search_term.strip(), case=False, regex=False, na=False
                    )
                    search_mask = search_mask | matches
                search_results = df[search_mask].copy()
                st.metric("Matching Records", len(search_results))
                st.dataframe(search_results, width="stretch")
                st.download_button(
                    "Download Search Results",
                    search_results.to_csv(index=False).encode("utf-8"),
                    "dataset_search_results.csv", "text/csv",
                    key="download_dataset_search_results"
                )
            else:
                st.info("Select at least one column to search.")
        else:
            st.info("Enter a search phrase to find matching records.")


    # Replace Column Values
    with st.expander("Replace Column Values"):
        st.write("Replace an exact value in one column and download the updated dataset.")
        replace_column = st.selectbox(
            "Select a column", df.columns.tolist(), key="replace_value_column"
        )
        if pd.api.types.is_numeric_dtype(df[replace_column]):
            replace_old = st.number_input(
                "Value to replace", value=0.0, key="replace_numeric_old"
            )
            replace_new = st.number_input(
                "Replacement value", value=0.0, key="replace_numeric_new"
            )
        else:
            replace_old = st.text_input(
                "Exact value to replace", key="replace_text_old"
            )
            replace_new = st.text_input(
                "Replacement value", key="replace_text_new"
            )
        if st.button("Preview Value Replacement", key="preview_value_replacement"):
            if pd.api.types.is_numeric_dtype(df[replace_column]):
                replacement_mask = df[replace_column].eq(replace_old)
            else:
                replacement_mask = df[replace_column].astype("string").eq(
                    str(replace_old)
                ).fillna(False)
            replacement_count = int(replacement_mask.sum())
            replaced_df = df.copy()
            if isinstance(replaced_df[replace_column].dtype, pd.CategoricalDtype):
                replaced_df[replace_column] = replaced_df[replace_column].astype("object")
            replaced_df.loc[replacement_mask, replace_column] = replace_new
            st.session_state["value_replacement_df"] = replaced_df
            st.session_state["value_replacement_count"] = replacement_count
        if "value_replacement_df" in st.session_state:
            replaced_df = st.session_state["value_replacement_df"]
            st.metric("Values Replaced", st.session_state["value_replacement_count"])
            st.dataframe(replaced_df.head(50), width="stretch")
            st.download_button(
                "Download Dataset with Replaced Values",
                replaced_df.to_csv(index=False).encode("utf-8"),
                "value_replaced_dataset.csv", "text/csv",
                key="download_value_replaced_dataset"
            )


    # Numerical Data Scaling
    with st.expander("Numerical Data Scaling"):
        st.write("Scale selected numerical columns using Min-Max scaling or Z-score standardization.")
        if numerical_columns:
            scaling_columns = st.multiselect(
                "Select columns to scale", numerical_columns,
                key="scaling_columns"
            )
            scaling_method = st.selectbox(
                "Scaling method", ["Min-Max (0 to 1)", "Z-score"],
                key="scaling_method"
            )
            if scaling_columns:
                scaled_df = df.copy()
                scaling_summary = []
                for column in scaling_columns:
                    values = pd.to_numeric(scaled_df[column], errors="coerce")
                    if scaling_method == "Min-Max (0 to 1)":
                        minimum, maximum = values.min(), values.max()
                        if pd.isna(minimum) or pd.isna(maximum):
                            st.warning(f"{column}: no valid values to scale.")
                            continue
                        if maximum == minimum:
                            scaled_df[column] = values.where(values.isna(), 0.0)
                        else:
                            scaled_df[column] = (values - minimum) / (maximum - minimum)
                    else:
                        mean, std = values.mean(), values.std()
                        if pd.isna(mean):
                            st.warning(f"{column}: no valid values to scale.")
                            continue
                        if pd.isna(std) or std == 0:
                            scaled_df[column] = values.where(values.isna(), 0.0)
                        else:
                            scaled_df[column] = (values - mean) / std
                    scaling_summary.append({
                        "Column": column,
                        "Method": scaling_method,
                        "Valid Values": int(values.notna().sum())
                    })
                if scaling_summary:
                    st.dataframe(pd.DataFrame(scaling_summary), hide_index=True, width="stretch")
                    st.dataframe(scaled_df.head(50), width="stretch")
                    st.download_button(
                        "Download Scaled Dataset",
                        scaled_df.to_csv(index=False).encode("utf-8"),
                        "scaled_dataset.csv", "text/csv",
                        key="download_scaled_dataset"
                    )
            else:
                st.info("Select at least one numerical column.")
        else:
            st.info("No numerical columns are available for scaling.")


    # Multi-Column Grouping Analysis
    with st.expander("Multi-Column Grouping Analysis"):
        st.write("Group records using more than one category and calculate a numerical summary.")
        if categorical_columns and numerical_columns:
            grouping_columns = st.multiselect(
                "Select grouping columns", categorical_columns,
                key="multi_grouping_columns"
            )
            grouping_value = st.selectbox(
                "Numerical column to summarize", numerical_columns,
                key="multi_grouping_value"
            )
            grouping_aggregation = st.selectbox(
                "Aggregation method", ["Sum", "Mean", "Median", "Minimum", "Maximum", "Count"],
                key="multi_grouping_aggregation"
            )
            if grouping_columns:
                aggregation_function = {
                    "Sum": "sum", "Mean": "mean", "Median": "median",
                    "Minimum": "min", "Maximum": "max", "Count": "count"
                }[grouping_aggregation]
                multi_group_result = (
                    df.groupby(grouping_columns, dropna=False)[grouping_value]
                    .agg(aggregation_function).reset_index()
                )
                st.dataframe(multi_group_result, width="stretch")
                st.download_button(
                    "Download Multi-Column Grouping",
                    multi_group_result.to_csv(index=False).encode("utf-8"),
                    "multi_column_grouping.csv", "text/csv",
                    key="download_multi_column_grouping"
                )
            else:
                st.info("Select at least one grouping column.")
        else:
            st.info("This analysis requires categorical and numerical columns.")


    # Detailed Column Statistics Report
    with st.expander("Detailed Column Statistics Report"):
        statistics_rows = []
        for column in df.columns:
            series = df[column]
            row = {
                "Column": str(column),
                "Data Type": str(series.dtype),
                "Non-Missing": int(series.notna().sum()),
                "Missing": int(series.isna().sum()),
                "Unique": int(series.nunique(dropna=True))
            }
            if pd.api.types.is_numeric_dtype(series):
                row.update({
                    "Mean": series.mean(),
                    "Median": series.median(),
                    "Standard Deviation": series.std(),
                    "Minimum": series.min(),
                    "Maximum": series.max()
                })
            else:
                modes = series.mode(dropna=True)
                row["Most Frequent Value"] = (
                    str(modes.iloc[0]) if not modes.empty else "N/A"
                )
            statistics_rows.append(row)
        detailed_statistics = pd.DataFrame(statistics_rows)
        st.dataframe(detailed_statistics, hide_index=True, width="stretch")
        st.download_button(
            "Download Detailed Statistics Report",
            detailed_statistics.to_csv(index=False).encode("utf-8"),
            "detailed_column_statistics.csv", "text/csv",
            key="download_detailed_column_statistics"
        )


    # Selective Dataset Export
    with st.expander("Selective Dataset Export"):
        st.write("Choose the columns and rows to include in a separate CSV export.")
        export_columns = st.multiselect(
            "Columns to include", df.columns.tolist(),
            default=df.columns.tolist(), key="selective_export_columns"
        )
        export_limit = st.number_input(
            "Maximum number of rows (0 means all rows)",
            min_value=0, max_value=len(df), value=0,
            step=1, key="selective_export_limit"
        )
        if export_columns:
            selective_export_df = df[export_columns].copy()
            if int(export_limit) > 0:
                selective_export_df = selective_export_df.head(int(export_limit))
            st.metric("Rows in Export", len(selective_export_df))
            st.metric("Columns in Export", len(selective_export_df.columns))
            st.dataframe(selective_export_df.head(20), width="stretch")
            st.download_button(
                "Download Selected Data",
                selective_export_df.to_csv(index=False).encode("utf-8"),
                "selected_dataset_export.csv", "text/csv",
                key="download_selective_dataset_export"
            )
        else:
            st.info("Select at least one column to export.")


    # Row Completeness Filter
    with st.expander("Row Completeness Filter"):
        st.write("Keep rows that meet a minimum percentage of non-missing cells.")
        completeness_threshold = st.slider(
            "Minimum row completeness (%)", min_value=0, max_value=100,
            value=80, step=5, key="row_completeness_threshold"
        )
        row_completeness = df.notna().mean(axis=1) * 100
        complete_rows_df = df[row_completeness >= completeness_threshold].copy()
        metric1, metric2 = st.columns(2)
        metric1.metric("Rows Retained", len(complete_rows_df))
        metric2.metric("Rows Excluded", len(df) - len(complete_rows_df))
        st.dataframe(complete_rows_df.head(50), width="stretch")
        st.download_button(
            "Download Rows Meeting Completeness Threshold",
            complete_rows_df.to_csv(index=False).encode("utf-8"),
            "row_completeness_filtered.csv", "text/csv",
            key="download_row_completeness_filtered"
        )


    # Multi-Column Sorting
    with st.expander("Multi-Column Sorting"):
        st.write("Sort records using multiple columns, with an independent sort direction for each column.")
        multi_sort_columns = st.multiselect(
            "Select sorting columns", df.columns.tolist(),
            key="multi_sort_columns"
        )
        if multi_sort_columns:
            sort_directions = []
            for sort_index, sort_name in enumerate(multi_sort_columns):
                direction = st.selectbox(
                    f"Sort direction for {sort_name}",
                    ["Ascending", "Descending"],
                    key=f"multi_sort_direction_{sort_index}"
                )
                sort_directions.append(direction == "Ascending")
            multi_sorted_df = df.sort_values(
                by=multi_sort_columns,
                ascending=sort_directions,
                na_position="last"
            )
            st.dataframe(multi_sorted_df.head(100), width="stretch")
            st.download_button(
                "Download Multi-Column Sorted Dataset",
                multi_sorted_df.to_csv(index=False).encode("utf-8"),
                "multi_column_sorted_dataset.csv", "text/csv",
                key="download_multi_column_sorted_dataset"
            )
        else:
            st.info("Select at least one column to sort.")



    # Stratified Sampling
    with st.expander("Stratified Sampling"):
        st.write("Create a sample that preserves the representation of each category in a selected column.")
        if categorical_columns:
            stratify_column = st.selectbox(
                "Column to preserve category proportions",
                categorical_columns,
                key="stratified_sample_column"
            )
            stratify_fraction = st.slider(
                "Sample fraction per category",
                min_value=0.1, max_value=1.0, value=0.5, step=0.1,
                key="stratified_sample_fraction"
            )
            stratify_seed = st.number_input(
                "Random seed", min_value=0, max_value=1000000,
                value=42, step=1, key="stratified_sample_seed"
            )
            stratified_parts = []
            for _, category_group in df.groupby(
                stratify_column, dropna=False, sort=False
            ):
                take_count = max(1, int(round(len(category_group) * stratify_fraction)))
                take_count = min(take_count, len(category_group))
                stratified_parts.append(
                    category_group.sample(
                        n=take_count, random_state=int(stratify_seed)
                    )
                )
            stratified_df = (
                pd.concat(stratified_parts)
                .sort_index()
                if stratified_parts else df.iloc[0:0].copy()
            )
            st.metric("Rows in Stratified Sample", len(stratified_df))
            st.dataframe(stratified_df, width="stretch")
            st.download_button(
                "Download Stratified Sample",
                stratified_df.to_csv(index=False).encode("utf-8"),
                "stratified_sample.csv", "text/csv",
                key="download_stratified_sample"
            )
        else:
            st.info("Stratified sampling requires at least one categorical column.")



    # Missingness Indicator Columns
    with st.expander("Missingness Indicator Columns"):
        st.write("Create additional True/False columns showing whether selected fields are missing.")
        indicator_columns = st.multiselect(
            "Select columns to check for missing values",
            df.columns.tolist(), key="missing_indicator_columns"
        )
        if indicator_columns:
            indicator_names = [f"{column}_is_missing" for column in indicator_columns]
            name_conflicts = [name for name in indicator_names if name in df.columns]
            if name_conflicts:
                st.warning(
                    "These indicator column names already exist: "
                    + ", ".join(name_conflicts)
                )
            else:
                indicator_df = df.copy()
                for column, indicator_name in zip(indicator_columns, indicator_names):
                    indicator_df[indicator_name] = indicator_df[column].isna()
                st.metric("Indicator Columns Created", len(indicator_names))
                st.dataframe(indicator_df.head(50), width="stretch")
                st.download_button(
                    "Download Dataset with Missingness Indicators",
                    indicator_df.to_csv(index=False).encode("utf-8"),
                    "dataset_with_missing_indicators.csv", "text/csv",
                    key="download_missingness_indicators"
                )
        else:
            st.info("Select at least one column to create missingness indicators.")



    # Percentile Ranking
    with st.expander("Numerical Percentile Ranking"):
        st.write("Add percentile-rank columns to compare the relative position of numerical values.")
        if numerical_columns:
            percentile_columns = st.multiselect(
                "Select numerical columns to rank",
                numerical_columns, key="percentile_rank_columns"
            )
            if percentile_columns:
                percentile_df = df.copy()
                rank_names = [f"{column}_percentile_rank" for column in percentile_columns]
                conflicts = [name for name in rank_names if name in df.columns]
                if conflicts:
                    st.warning(
                        "These rank column names already exist: "
                        + ", ".join(conflicts)
                    )
                else:
                    for column, rank_name in zip(percentile_columns, rank_names):
                        percentile_df[rank_name] = (
                            percentile_df[column].rank(pct=True, method="average") * 100
                        ).round(2)
                    st.dataframe(percentile_df.head(50), width="stretch")
                    st.download_button(
                        "Download Dataset with Percentile Ranks",
                        percentile_df.to_csv(index=False).encode("utf-8"),
                        "dataset_with_percentile_ranks.csv", "text/csv",
                        key="download_percentile_rank_dataset"
                    )
            else:
                st.info("Select at least one numerical column.")
        else:
            st.info("No numerical columns are available for percentile ranking.")



    # Text Feature Extraction
    with st.expander("Text Feature Extraction"):
        st.write("Create character-count and word-count features from selected text columns.")
        feature_text_columns = df.select_dtypes(
            include=["object", "string", "category"]
        ).columns.tolist()
        if feature_text_columns:
            selected_text_features = st.multiselect(
                "Select text columns",
                feature_text_columns, key="text_feature_columns"
            )
            if selected_text_features:
                proposed_names = []
                for column in selected_text_features:
                    proposed_names.extend([
                        f"{column}_character_count",
                        f"{column}_word_count"
                    ])
                conflicts = [name for name in proposed_names if name in df.columns]
                if conflicts:
                    st.warning(
                        "These generated column names already exist: "
                        + ", ".join(conflicts)
                    )
                else:
                    text_features_df = df.copy()
                    for column in selected_text_features:
                        text_series = text_features_df[column].astype("string")
                        text_features_df[f"{column}_character_count"] = (
                            text_series.str.len().astype("Int64")
                        )
                        text_features_df[f"{column}_word_count"] = (
                            text_series.str.split().str.len().astype("Int64")
                        )
                    st.dataframe(text_features_df.head(50), width="stretch")
                    st.download_button(
                        "Download Dataset with Text Features",
                        text_features_df.to_csv(index=False).encode("utf-8"),
                        "dataset_with_text_features.csv", "text/csv",
                        key="download_text_feature_dataset"
                    )
            else:
                st.info("Select at least one text column.")
        else:
            st.info("No text or categorical columns are available.")



    # Date Range Filtering
    with st.expander("Date Range Filtering"):
        st.write("Filter records between two dates using a selected date-like column.")
        possible_date_columns = [
            column for column in df.columns
            if (
                pd.api.types.is_datetime64_any_dtype(df[column])
                or "date" in str(column).lower()
                or "time" in str(column).lower()
            )
        ]
        if possible_date_columns:
            range_date_column = st.selectbox(
                "Select date column",
                possible_date_columns, key="date_range_filter_column"
            )
            parsed_range_dates = pd.to_datetime(
                df[range_date_column], errors="coerce"
            )
            valid_range_dates = parsed_range_dates.dropna()
            if not valid_range_dates.empty:
                earliest_date = valid_range_dates.min().date()
                latest_date = valid_range_dates.max().date()
                selected_date_range = st.date_input(
                    "Choose date range",
                    value=(earliest_date, latest_date),
                    min_value=earliest_date,
                    max_value=latest_date,
                    key="date_range_filter_value"
                )
                include_invalid_dates = st.checkbox(
                    "Include rows with missing or invalid dates",
                    value=False, key="include_invalid_date_rows"
                )
                if isinstance(selected_date_range, (tuple, list)) and len(selected_date_range) == 2:
                    start_date, end_date = selected_date_range
                    date_mask = (
                        parsed_range_dates.dt.date.ge(start_date)
                        & parsed_range_dates.dt.date.le(end_date)
                    )
                    if include_invalid_dates:
                        date_mask = date_mask | parsed_range_dates.isna()
                    date_filtered_df = df[date_mask.fillna(False)].copy()
                    result1, result2 = st.columns(2)
                    result1.metric("Rows Retained", len(date_filtered_df))
                    result2.metric("Rows Excluded", len(df) - len(date_filtered_df))
                    st.dataframe(date_filtered_df, width="stretch")
                    st.download_button(
                        "Download Date-Filtered Dataset",
                        date_filtered_df.to_csv(index=False).encode("utf-8"),
                        "date_filtered_dataset.csv", "text/csv",
                        key="download_date_filtered_dataset"
                    )
                else:
                    st.info("Choose both a start date and an end date.")
            else:
                st.warning("The selected column does not contain any valid dates.")
        else:
            st.info("No likely date columns were detected. Use a column name containing 'date' or 'time'.")




    with st.expander("Categorical Cross-Tabulation Analysis"):
        st.write("Compare the frequency distribution of two categorical columns.")
        cross_tab_columns = df.select_dtypes(
            include=["object", "category", "string", "bool"]
        ).columns.tolist()

        if len(cross_tab_columns) >= 2:
            cross_col1, cross_col2 = st.columns(2)
            with cross_col1:
                cross_row_column = st.selectbox(
                    "Rows", cross_tab_columns, key="crosstab_row_column"
                )
            available_cross_columns = [
                column for column in cross_tab_columns
                if column != cross_row_column
            ]
            with cross_col2:
                cross_col_column = st.selectbox(
                    "Columns", available_cross_columns,
                    key="crosstab_column_column"
                )

            cross_tab_mode = st.selectbox(
                "Display values as",
                ["Counts", "Row percentages", "Column percentages"],
                key="crosstab_display_mode"
            )
            cross_tab = pd.crosstab(
                df[cross_row_column],
                df[cross_col_column],
                dropna=False
            )

            if cross_tab_mode == "Row percentages":
                cross_tab_display = (
                    cross_tab.div(cross_tab.sum(axis=1).replace(0, float("nan")), axis=0)
                    .mul(100).round(2)
                )
            elif cross_tab_mode == "Column percentages":
                cross_tab_display = (
                    cross_tab.div(cross_tab.sum(axis=0).replace(0, float("nan")), axis=1)
                    .mul(100).round(2)
                )
            else:
                cross_tab_display = cross_tab

            st.subheader("Cross-Tabulation Result")
            st.dataframe(cross_tab_display, width="stretch")
            st.download_button(
                "Download Cross-Tabulation",
                cross_tab_display.to_csv().encode("utf-8"),
                "categorical_crosstab.csv",
                "text/csv",
                key="download_categorical_crosstab"
            )
        else:
            st.info("At least two categorical columns are required.")

    # Rolling Statistics for Numerical Data
    with st.expander("Rolling Statistics for Numerical Data"):
        st.write(
            "Calculate moving averages and other rolling statistics using the "
            "current row order. Sort the dataset first if chronological order is needed."
        )
        if numerical_columns and len(df) >= 2:
            rolling_column = st.selectbox(
                "Select a numerical column",
                numerical_columns,
                key="rolling_statistics_column"
            )
            rolling_window = st.slider(
                "Window size",
                min_value=2,
                max_value=min(len(df), 100),
                value=min(7, len(df)),
                key="rolling_statistics_window"
            )
            rolling_operation = st.selectbox(
                "Rolling calculation",
                ["Mean", "Sum", "Minimum", "Maximum", "Standard deviation"],
                key="rolling_statistics_operation"
            )
            rolling_min_periods = st.selectbox(
                "Minimum valid values required",
                list(range(1, int(rolling_window) + 1)),
                index=int(rolling_window) - 1,
                key="rolling_statistics_min_periods"
            )
            operation_map = {
                "Mean": "mean",
                "Sum": "sum",
                "Minimum": "min",
                "Maximum": "max",
                "Standard deviation": "std"
            }
            rolling_df = df.copy()
            result_column = f"{rolling_column}_rolling_{operation_map[rolling_operation]}"
            if result_column in rolling_df.columns:
                st.warning(
                    f"The result column '{result_column}' already exists. "
                    "Choose another source column or rename the existing column first."
                )
            else:
                rolling_df[result_column] = (
                    rolling_df[rolling_column]
                    .rolling(
                        window=int(rolling_window),
                        min_periods=int(rolling_min_periods)
                    )
                    .agg(operation_map[rolling_operation])
                )
                st.dataframe(rolling_df.head(50), width="stretch")
                st.download_button(
                    "Download Dataset with Rolling Statistics",
                    rolling_df.to_csv(index=False).encode("utf-8"),
                    "dataset_with_rolling_statistics.csv",
                    "text/csv",
                    key="download_rolling_statistics_dataset"
                )
        elif not numerical_columns:
            st.info("No numerical columns are available.")
        else:
            st.info("At least two rows are required for rolling statistics.")

    # IQR-Based Outlier Indicator Columns
    with st.expander("IQR-Based Outlier Indicator Columns"):
        st.write(
            "Add True/False columns to identify values outside the selected "
            "IQR limits. This marks potential outliers without deleting rows."
        )
        if numerical_columns:
            indicator_columns = st.multiselect(
                "Select numerical columns",
                numerical_columns,
                key="iqr_indicator_columns"
            )
            indicator_multiplier = st.slider(
                "IQR multiplier",
                min_value=1.0,
                max_value=3.0,
                value=1.5,
                step=0.1,
                key="iqr_indicator_multiplier"
            )
            if indicator_columns:
                indicator_df = df.copy()
                indicator_summary = []
                proposed_indicator_names = [
                    f"{column}_is_outlier" for column in indicator_columns
                ]
                conflicts = [
                    name for name in proposed_indicator_names
                    if name in df.columns
                ]
                if conflicts:
                    st.warning(
                        "These indicator columns already exist: "
                        + ", ".join(conflicts)
                    )
                else:
                    for column, indicator_name in zip(
                        indicator_columns, proposed_indicator_names
                    ):
                        valid_values = df[column].dropna()
                        if len(valid_values) >= 4:
                            q1 = valid_values.quantile(0.25)
                            q3 = valid_values.quantile(0.75)
                            iqr = q3 - q1
                            lower_bound = q1 - indicator_multiplier * iqr
                            upper_bound = q3 + indicator_multiplier * iqr
                            outlier_mask = (
                                (df[column] < lower_bound)
                                | (df[column] > upper_bound)
                            ).fillna(False)
                            indicator_df[indicator_name] = outlier_mask.astype(bool)
                            indicator_summary.append({
                                "Column": column,
                                "Lower Bound": round(float(lower_bound), 3),
                                "Upper Bound": round(float(upper_bound), 3),
                                "Flagged Values": int(outlier_mask.sum()),
                                "Indicator Column": indicator_name
                            })
                        else:
                            st.warning(
                                f"'{column}' needs at least four non-missing "
                                "values; no indicator was created for it."
                            )

                    if indicator_summary:
                        st.subheader("Outlier Indicator Summary")
                        st.dataframe(
                            pd.DataFrame(indicator_summary),
                            hide_index=True,
                            width="stretch"
                        )
                        st.dataframe(indicator_df.head(50), width="stretch")
                        st.download_button(
                            "Download Dataset with Outlier Indicators",
                            indicator_df.to_csv(index=False).encode("utf-8"),
                            "dataset_with_outlier_indicators.csv",
                            "text/csv",
                            key="download_iqr_indicator_dataset"
                        )
            else:
                st.info("Select at least one numerical column.")
        else:
            st.info("No numerical columns are available for outlier indicators.")

    # Date Difference Feature Generator
    with st.expander("Date Difference Feature Generator"):
        st.write(
            "Create a numerical feature showing the time difference between "
            "two date-like columns. Invalid or missing dates remain missing."
        )
        date_feature_candidates = [
            column for column in df.columns
            if (
                pd.api.types.is_datetime64_any_dtype(df[column])
                or "date" in str(column).lower()
                or "time" in str(column).lower()
            )
        ]
        if len(date_feature_candidates) >= 2:
            date_start_column = st.selectbox(
                "Earlier / start date column",
                date_feature_candidates,
                key="date_difference_start_column"
            )
            end_date_options = [
                column for column in date_feature_candidates
                if column != date_start_column
            ]
            date_end_column = st.selectbox(
                "Later / end date column",
                end_date_options,
                key="date_difference_end_column"
            )
            date_difference_unit = st.selectbox(
                "Difference unit",
                ["Days", "Hours", "Minutes", "Seconds"],
                key="date_difference_unit"
            )
            date_difference_name = st.text_input(
                "New feature column name",
                value="date_difference_days" if date_difference_unit == "Days"
                else f"date_difference_{date_difference_unit.lower()}",
                key="date_difference_feature_name"
            )
            if st.button(
                "Create Date Difference Feature",
                key="create_date_difference_feature"
            ):
                clean_difference_name = date_difference_name.strip()
                if not clean_difference_name:
                    st.error("Please enter a name for the new feature.")
                elif clean_difference_name in df.columns:
                    st.error("A column with this name already exists.")
                else:
                    parsed_start = pd.to_datetime(
                        df[date_start_column], errors="coerce"
                    )
                    parsed_end = pd.to_datetime(
                        df[date_end_column], errors="coerce"
                    )
                    difference = parsed_end - parsed_start
                    seconds_per_unit = {
                        "Days": 86400,
                        "Hours": 3600,
                        "Minutes": 60,
                        "Seconds": 1
                    }
                    difference_values = (
                        difference.dt.total_seconds()
                        / seconds_per_unit[date_difference_unit]
                    )
                    date_difference_df = df.copy()
                    date_difference_df[clean_difference_name] = difference_values
                    st.session_state["date_difference_feature_result"] = (
                        date_difference_df
                    )
                    st.session_state["date_difference_feature_name"] = (
                        clean_difference_name
                    )
                    st.success("Date difference feature created.")
            if "date_difference_feature_result" in st.session_state:
                date_difference_df = st.session_state[
                    "date_difference_feature_result"
                ]
                st.dataframe(date_difference_df.head(50), width="stretch")
                st.download_button(
                    "Download Dataset with Date Difference",
                    date_difference_df.to_csv(index=False).encode("utf-8"),
                    "dataset_with_date_difference.csv",
                    "text/csv",
                    key="download_date_difference_dataset"
                )
        elif len(date_feature_candidates) == 1:
            st.info("At least two date-like columns are required.")
        else:
            st.info(
                "No date-like columns were detected. Use column names containing "
                "'date' or 'time', or convert columns to datetime first."
            )



    # Dataset Merge and Join
    with st.expander("Dataset Merge and Join"):
        st.write(
            "Combine the uploaded dataset with a second CSV file using one or "
            "more matching columns. Choose an inner, left, right, or outer join."
        )

        second_uploaded_file = st.file_uploader(
            "Upload a second CSV file",
            type=["csv"],
            key="merge_second_csv_upload"
        )

        if second_uploaded_file is not None:
            try:
                try:
                    second_df = pd.read_csv(second_uploaded_file)
                except UnicodeDecodeError:
                    second_uploaded_file.seek(0)
                    second_df = pd.read_csv(
                        second_uploaded_file, encoding="latin-1"
                    )
            except (
                pd.errors.EmptyDataError,
                pd.errors.ParserError,
                UnicodeError
            ) as merge_error:
                st.error(f"Could not read the second CSV file: {merge_error}")
                second_df = None

            if second_df is not None:
                if second_df.empty or len(second_df.columns) == 0:
                    st.warning("The second CSV file does not contain any data.")
                else:
                    st.write(
                        f"First dataset: {len(df):,} rows × {len(df.columns):,} columns"
                    )
                    st.write(
                        f"Second dataset: {len(second_df):,} rows × "
                        f"{len(second_df.columns):,} columns"
                    )

                    common_merge_columns = [
                        column for column in df.columns
                        if column in second_df.columns
                    ]

                    merge_left_keys = st.multiselect(
                        "Matching column(s) from the first dataset",
                        df.columns.tolist(),
                        default=common_merge_columns[:1],
                        key="merge_left_keys"
                    )
                    merge_right_keys = st.multiselect(
                        "Matching column(s) from the second dataset",
                        second_df.columns.tolist(),
                        default=common_merge_columns[:1],
                        key="merge_right_keys"
                    )
                    st.caption(
                        "Select corresponding columns in the same order. "
                        "The column names may differ between the datasets."
                    )

                    merge_how = st.selectbox(
                        "Join type",
                        ["Inner", "Left", "Right", "Outer"],
                        key="dataset_merge_how"
                    )
                    merge_suffix_left = st.text_input(
                        "Suffix for overlapping columns in first dataset",
                        value="_first",
                        key="merge_suffix_left"
                    )
                    merge_suffix_right = st.text_input(
                        "Suffix for overlapping columns in second dataset",
                        value="_second",
                        key="merge_suffix_right"
                    )
                    merge_indicator = st.checkbox(
                        "Add a column showing where each row came from",
                        value=False,
                        key="merge_add_indicator"
                    )

                    if st.button(
                        "Merge Datasets",
                        key="run_dataset_merge"
                    ):
                        if (
                            not merge_left_keys
                            or not merge_right_keys
                        ):
                            st.error("Select matching columns in both datasets.")
                        elif len(merge_left_keys) != len(merge_right_keys):
                            st.error(
                                "Select the same number of matching columns "
                                "from both datasets."
                            )
                        elif not merge_suffix_left or not merge_suffix_right:
                            st.error("Enter both column suffixes.")
                        elif merge_suffix_left == merge_suffix_right:
                            st.error("The two column suffixes must be different.")
                        else:
                            try:
                                merged_result = pd.merge(
                                    df,
                                    second_df,
                                    how=merge_how.lower(),
                                    left_on=merge_left_keys,
                                    right_on=merge_right_keys,
                                    suffixes=(
                                        merge_suffix_left,
                                        merge_suffix_right
                                    ),
                                    indicator=merge_indicator,
                                    sort=False
                                )
                                st.session_state["dataset_merge_result"] = (
                                    merged_result
                                )
                                st.success(
                                    "Datasets merged successfully."
                                )
                            except (ValueError, TypeError, KeyError) as merge_error:
                                st.error(
                                    f"Could not merge the datasets: {merge_error}"
                                )

                    if "dataset_merge_result" in st.session_state:
                        merged_result = st.session_state["dataset_merge_result"]
                        merge_metric1, merge_metric2, merge_metric3 = st.columns(3)
                        merge_metric1.metric(
                            "Merged Rows", f"{len(merged_result):,}"
                        )
                        merge_metric2.metric(
                            "Merged Columns", f"{len(merged_result.columns):,}"
                        )
                        merge_metric3.metric(
                            "Duplicate Rows", f"{int(merged_result.duplicated().sum()):,}"
                        )
                        st.dataframe(
                            merged_result.head(100),
                            width="stretch"
                        )
                        st.download_button(
                            "Download Merged Dataset",
                            merged_result.to_csv(index=False).encode("utf-8"),
                            "merged_dataset.csv",
                            "text/csv",
                            key="download_merged_dataset"
                        )
        else:
            st.info("Upload a second CSV file to use the merge feature.")


    # Stratified Data Sampling
    with st.expander("Stratified Data Sampling"):
        st.write(
            "Create a sample that keeps approximately the same proportion of "
            "each category as the original dataset."
        )

        stratify_column = st.selectbox(
            "Select the column to preserve category proportions",
            df.columns.tolist(),
            key="stratified_sampling_column"
        )
        sample_fraction = st.slider(
            "Percentage of rows to sample",
            min_value=5,
            max_value=100,
            value=20,
            step=5,
            key="stratified_sampling_fraction"
        )
        random_seed = st.number_input(
            "Random seed",
            min_value=0,
            max_value=999999,
            value=42,
            step=1,
            key="stratified_sampling_seed"
        )

        if st.button(
            "Generate Stratified Sample",
            key="generate_stratified_sample"
        ):
            try:
                # Sampling each group separately preserves its share of the
                # selected column in the resulting dataset.
                stratified_result = (
                    df.groupby(
                        stratify_column,
                        dropna=False,
                        group_keys=False
                    )
                    .sample(
                        frac=sample_fraction / 100,
                        random_state=int(random_seed)
                    )
                    .sort_index()
                )

                st.session_state["stratified_sampling_result"] = (
                    stratified_result
                )
                st.success("Stratified sample generated successfully.")
            except (ValueError, TypeError, KeyError) as sampling_error:
                st.error(
                    f"Could not generate the stratified sample: {sampling_error}"
                )

        if "stratified_sampling_result" in st.session_state:
            stratified_result = st.session_state["stratified_sampling_result"]
            sample_metric1, sample_metric2, sample_metric3 = st.columns(3)
            sample_metric1.metric(
                "Original Rows", f"{len(df):,}"
            )
            sample_metric2.metric(
                "Sample Rows", f"{len(stratified_result):,}"
            )
            sample_metric3.metric(
                "Sample Size", f"{len(stratified_result) / len(df) * 100:.1f}%"
                if len(df) else "0%"
            )

            st.write("Sample preview")
            st.dataframe(
                stratified_result.head(100),
                width="stretch"
            )
            st.download_button(
                "Download Stratified Sample",
                stratified_result.to_csv(index=False).encode("utf-8"),
                "stratified_sample.csv",
                "text/csv",
                key="download_stratified_sample"
            )


    # Cumulative Statistics
    with st.expander("Cumulative Statistics"):
        st.write(
            "Calculate running totals, maximums, minimums, and averages "
            "for selected numerical columns."
        )

        if numerical_columns:
            cumulative_columns = st.multiselect(
                "Select numerical columns",
                numerical_columns,
                key="cumulative_statistics_columns"
            )
            cumulative_operations = st.multiselect(
                "Select cumulative calculations",
                ["Cumulative Sum", "Cumulative Maximum",
                 "Cumulative Minimum", "Cumulative Average"],
                default=["Cumulative Sum", "Cumulative Average"],
                key="cumulative_statistics_operations"
            )
            cumulative_prefix = st.text_input(
                "Generated column suffix",
                value="_cumulative",
                key="cumulative_statistics_suffix"
            ).strip()

            if st.button(
                "Calculate Cumulative Statistics",
                key="calculate_cumulative_statistics"
            ):
                if not cumulative_columns:
                    st.error("Select at least one numerical column.")
                elif not cumulative_operations:
                    st.error("Select at least one cumulative calculation.")
                elif not cumulative_prefix:
                    st.error("Enter a suffix for the generated columns.")
                else:
                    cumulative_result = df.copy()
                    operation_map = {
                        "Cumulative Sum": "sum",
                        "Cumulative Maximum": "max",
                        "Cumulative Minimum": "min",
                        "Cumulative Average": "mean"
                    }
                    generated_names = []
                    for column in cumulative_columns:
                        for operation in cumulative_operations:
                            new_name = (
                                f"{column}{cumulative_prefix}_"
                                f"{operation.lower().replace(' ', '_')}"
                            )
                            generated_names.append(new_name)

                    conflicts = [
                        name for name in generated_names
                        if name in cumulative_result.columns
                    ]

                    if conflicts:
                        st.error(
                            "These generated column names already exist: "
                            + ", ".join(conflicts)
                        )
                    else:
                        for column in cumulative_columns:
                            values = pd.to_numeric(
                                cumulative_result[column], errors="coerce"
                            )
                            for operation in cumulative_operations:
                                operation_name = operation_map[operation]
                                new_name = (
                                    f"{column}{cumulative_prefix}_"
                                    f"{operation.lower().replace(' ', '_')}"
                                )
                                if operation_name == "sum":
                                    cumulative_result[new_name] = values.cumsum()
                                elif operation_name == "max":
                                    cumulative_result[new_name] = values.cummax()
                                elif operation_name == "min":
                                    cumulative_result[new_name] = values.cummin()
                                else:
                                    cumulative_result[new_name] = (
                                        values.expanding(min_periods=1).mean()
                                    )

                        st.session_state["cumulative_statistics_result"] = (
                            cumulative_result
                        )
                        st.success("Cumulative statistics calculated.")

            if "cumulative_statistics_result" in st.session_state:
                cumulative_result = st.session_state[
                    "cumulative_statistics_result"
                ]
                st.dataframe(
                    cumulative_result.head(100),
                    width="stretch"
                )
                st.download_button(
                    "Download Dataset with Cumulative Statistics",
                    cumulative_result.to_csv(index=False).encode("utf-8"),
                    "dataset_with_cumulative_statistics.csv",
                    "text/csv",
                    key="download_cumulative_statistics"
                )
        else:
            st.info("No numerical columns are available for cumulative statistics.")


    # Duplicate Column Detection
    with st.expander("Duplicate Column Detection"):
        st.write(
            "Find columns that contain exactly the same values in every row. "
            "This can help identify redundant columns."
        )

        duplicate_column_groups = []
        checked_columns = set()

        for column in df.columns:
            if column in checked_columns:
                continue

            matching_columns = [column]
            for other_column in df.columns:
                if other_column == column or other_column in checked_columns:
                    continue

                try:
                    if df[column].equals(df[other_column]):
                        matching_columns.append(other_column)
                except (TypeError, ValueError):
                    continue

            if len(matching_columns) > 1:
                duplicate_column_groups.append(matching_columns)
                checked_columns.update(matching_columns)

        if duplicate_column_groups:
            duplicate_column_rows = []
            for group_number, columns_in_group in enumerate(
                duplicate_column_groups, start=1
            ):
                duplicate_column_rows.append({
                    "Group": group_number,
                    "Matching Columns": ", ".join(
                        str(name) for name in columns_in_group
                    ),
                    "Number of Matching Columns": len(columns_in_group)
                })

            duplicate_columns_summary = pd.DataFrame(
                duplicate_column_rows
            )
            st.metric(
                "Duplicate Column Groups",
                len(duplicate_column_groups)
            )
            st.dataframe(
                duplicate_columns_summary,
                width="stretch"
            )
            st.caption(
                "Columns are considered duplicates only when their values "
                "and row order match exactly."
            )
        else:
            st.success("No identical columns were found.")

    # Rare Category Grouping
    with st.expander("Rare Category Grouping"):
        st.write(
            "Combine infrequent values in a categorical column into a single "
            "group. The original dataset is not changed."
        )
        if categorical_columns:
            rare_column = st.selectbox(
                "Select a categorical column",
                categorical_columns,
                key="rare_category_column"
            )
            rare_threshold = st.slider(
                "Minimum category frequency",
                min_value=1,
                max_value=max(2, len(df)),
                value=min(5, max(1, len(df))),
                step=1,
                key="rare_category_threshold"
            )
            rare_label = st.text_input(
                "Replacement label for rare categories",
                value="Other",
                key="rare_category_label"
            ).strip()

            if rare_label:
                rare_result = df.copy()
                category_counts = rare_result[rare_column].value_counts(
                    dropna=True
                )
                rare_values = category_counts[
                    category_counts < int(rare_threshold)
                ].index
                rare_mask = rare_result[rare_column].isin(rare_values)
                missing_mask = rare_result[rare_column].isna()
                rare_result[rare_column] = rare_result[rare_column].astype(object)
                rare_result.loc[rare_mask | missing_mask, rare_column] = rare_label

                rare_summary = pd.DataFrame({
                    "Metric": [
                        "Original categories",
                        "Rare categories grouped",
                        "Rows grouped"
                    ],
                    "Value": [
                        int(df[rare_column].nunique(dropna=False)),
                        int(len(rare_values) + (1 if missing_mask.any() else 0)),
                        int((rare_mask | missing_mask).sum())
                    ]
                })
                st.dataframe(rare_summary, hide_index=True, width="stretch")
                st.subheader("Updated Category Frequencies")
                st.dataframe(
                    rare_result[rare_column].value_counts(dropna=False)
                    .rename("Count").reset_index(),
                    hide_index=True,
                    width="stretch"
                )
                st.dataframe(rare_result.head(50), width="stretch")
                st.download_button(
                    "Download Dataset with Grouped Categories",
                    rare_result.to_csv(index=False).encode("utf-8"),
                    "dataset_with_grouped_categories.csv",
                    "text/csv",
                    key="download_rare_category_grouping"
                )
            else:
                st.warning("Enter a replacement label before grouping categories.")
        else:
            st.info("Rare category grouping requires at least one categorical column.")

    # Conditional Column Creator
    with st.expander("Conditional Column Creator"):
        st.write("Create a new column by assigning one value when a condition is met and another when it is not.")
        condition_column = st.selectbox("Condition column", df.columns.tolist(), key="conditional_column_source")
        condition_series = df[condition_column]
        condition_type = "Numerical" if pd.api.types.is_numeric_dtype(condition_series) else "Categorical / Text"
        condition_operator = st.selectbox(
            "Condition", 
            (["Equals", "Does not equal", "Greater than", "Greater than or equal to", "Less than", "Less than or equal to", "Between", "Is missing", "Is not missing"] if condition_type == "Numerical" else ["Equals", "Does not equal", "Contains", "Does not contain", "Is missing", "Is not missing"]),
            key="conditional_column_operator"
        )
        condition_mask = None
        if condition_operator in ["Is missing", "Is not missing"]:
            condition_mask = condition_series.isna() if condition_operator == "Is missing" else condition_series.notna()
        elif condition_type == "Numerical":
            if condition_operator == "Between":
                low_value = st.number_input("Minimum value", value=float(condition_series.min()) if condition_series.notna().any() else 0.0, key="conditional_low")
                high_value = st.number_input("Maximum value", value=float(condition_series.max()) if condition_series.notna().any() else 0.0, key="conditional_high")
                if low_value <= high_value:
                    condition_mask = condition_series.between(low_value, high_value, inclusive="both")
                else:
                    st.warning("Minimum value must not exceed maximum value.")
            else:
                compare_value = st.number_input("Compare with", value=float(condition_series.median()) if condition_series.notna().any() else 0.0, key="conditional_compare_number")
                operations = {
                    "Equals": condition_series == compare_value,
                    "Does not equal": condition_series != compare_value,
                    "Greater than": condition_series > compare_value,
                    "Greater than or equal to": condition_series >= compare_value,
                    "Less than": condition_series < compare_value,
                    "Less than or equal to": condition_series <= compare_value,
                }
                condition_mask = operations[condition_operator]
        else:
            compare_text = st.text_input("Compare with", key="conditional_compare_text")
            if condition_operator == "Equals":
                condition_mask = condition_series.astype("string").eq(compare_text)
            elif condition_operator == "Does not equal":
                condition_mask = condition_series.astype("string").ne(compare_text)
            elif condition_operator == "Contains":
                condition_mask = condition_series.astype("string").str.contains(compare_text, case=False, na=False, regex=False)
            elif condition_operator == "Does not contain":
                condition_mask = ~condition_series.astype("string").str.contains(compare_text, case=False, na=False, regex=False)
        output_name = st.text_input("New column name", value="Condition Result", key="conditional_output_name").strip()
        true_value = st.text_input("Value when condition is true", value="Yes", key="conditional_true_value")
        false_value = st.text_input("Value when condition is false", value="No", key="conditional_false_value")
        if condition_mask is not None:
            if not output_name:
                st.warning("Enter a name for the new column.")
            elif output_name in df.columns:
                st.warning("A column with this name already exists. Choose a different name.")
            else:
                conditional_result = df.copy()
                conditional_result[output_name] = condition_mask.fillna(False).map({True: true_value, False: false_value})
                st.metric("Rows matching condition", int(condition_mask.fillna(False).sum()))
                st.dataframe(conditional_result[[condition_column, output_name]].head(50), width="stretch")
                st.download_button("Download Dataset with Conditional Column", conditional_result.to_csv(index=False).encode("utf-8"), "dataset_with_conditional_column.csv", "text/csv", key="download_conditional_column")

    # Categorical Data Validation
    with st.expander("Categorical Data Validation"):
        st.write("Define the allowed values for a categorical column and identify records outside that list.")
        if categorical_columns:
            validation_column = st.selectbox("Column to validate", categorical_columns, key="category_validation_column")
            allowed_text = st.text_area("Allowed values (enter one value per line)", key="category_allowed_values", placeholder="Approved\nPending\nRejected")
            allowed_values = [value.strip() for value in allowed_text.splitlines() if value.strip()]
            if allowed_values:
                validation_result = df.copy()
                valid_mask = validation_result[validation_column].astype("string").isin(allowed_values) & validation_result[validation_column].notna()
                invalid_mask = ~valid_mask
                st.metric("Invalid or missing records", int(invalid_mask.sum()))
                validation_summary = pd.DataFrame({"Status": ["Valid", "Invalid or missing"], "Rows": [int(valid_mask.sum()), int(invalid_mask.sum())]})
                st.dataframe(validation_summary, hide_index=True, width="stretch")
                if invalid_mask.any():
                    st.subheader("Records requiring review")
                    st.dataframe(validation_result.loc[invalid_mask], width="stretch")
                else:
                    st.success("All records match the allowed values.")
                st.download_button("Download Validation Results", validation_result.loc[invalid_mask].to_csv(index=False).encode("utf-8"), "categorical_validation_issues.csv", "text/csv", key="download_category_validation")
            else:
                st.info("Enter at least one allowed value to run validation.")
        else:
            st.info("Categorical data validation requires a text or categorical column.")

    # Dataset Schema Export
    with st.expander("Dataset Schema Export"):
        st.write("Create a downloadable data dictionary describing each column in the uploaded dataset.")
        schema_report = pd.DataFrame({
            "Column": [str(column) for column in df.columns],
            "Data Type": [str(dtype) for dtype in df.dtypes],
            "Non-Missing Values": [int(value) for value in df.notna().sum()],
            "Missing Values": [int(value) for value in df.isna().sum()],
            "Missing Percentage": [(float(value) / len(df) * 100) for value in df.isna().sum()],
            "Unique Values": [int(value) for value in df.nunique(dropna=True)],
        })
        st.dataframe(schema_report, hide_index=True, width="stretch")
        st.download_button("Download Dataset Schema", schema_report.to_csv(index=False).encode("utf-8"), "dataset_schema.csv", "text/csv", key="download_dataset_schema")

    # Numerical Distribution Comparison
    with st.expander("Numerical Distribution Comparison"):
        st.write("Compare the distributions of two numerical columns using summary statistics and histograms.")
        if len(numerical_columns) >= 2:
            distribution_columns = st.multiselect("Select two numerical columns", numerical_columns, default=numerical_columns[:2], max_selections=2, key="distribution_comparison_columns")
            if len(distribution_columns) == 2:
                first_values = df[distribution_columns[0]].dropna()
                second_values = df[distribution_columns[1]].dropna()
                distribution_summary = pd.DataFrame({
                    distribution_columns[0]: first_values.describe(),
                    distribution_columns[1]: second_values.describe()
                })
                st.dataframe(distribution_summary, width="stretch")
                figure, axis = plt.subplots()
                axis.hist(first_values, bins=20, alpha=0.55, label=distribution_columns[0])
                axis.hist(second_values, bins=20, alpha=0.55, label=distribution_columns[1])
                axis.set_title("Numerical Distribution Comparison")
                axis.set_xlabel("Value")
                axis.set_ylabel("Frequency")
                axis.legend()
                st.pyplot(figure)
                plt.close(figure)
            else:
                st.info("Select exactly two numerical columns to compare.")
        else:
            st.info("At least two numerical columns are required for this comparison.")


    # Custom Missing Value Token Cleaner
    with st.expander("Custom Missing Value Token Cleaner"):
        st.write("Convert text placeholders such as N/A, unknown or '-' into real missing values.")
        text_candidates = df.select_dtypes(include=["object", "category", "string"]).columns.tolist()
        token_text = st.text_area(
            "Missing-value tokens (one per line)",
            value="N/A\nNA\nnull\nNone\nunknown\n-",
            key="custom_missing_tokens"
        )
        custom_tokens = [token.strip() for token in token_text.splitlines() if token.strip()]
        if text_candidates and custom_tokens:
            token_columns = st.multiselect(
                "Columns to check", text_candidates,
                default=text_candidates,
                key="custom_missing_token_columns"
            )
            if token_columns:
                token_result = df.copy()
                replacement_counts = {}
                for column in token_columns:
                    values = token_result[column].astype("string").str.strip()
                    mask = values.str.casefold().isin([token.casefold() for token in custom_tokens]) & token_result[column].notna()
                    replacement_counts[column] = int(mask.sum())
                    token_result.loc[mask, column] = pd.NA
                token_summary = pd.DataFrame({
                    "Column": list(replacement_counts),
                    "Placeholder Values Converted": list(replacement_counts.values())
                })
                st.dataframe(token_summary, hide_index=True, width="stretch")
                st.metric("Total placeholders converted", sum(replacement_counts.values()))
                st.dataframe(token_result.head(50), width="stretch")
                st.download_button(
                    "Download Cleaned Dataset",
                    token_result.to_csv(index=False).encode("utf-8"),
                    "dataset_with_standardized_missing_values.csv", "text/csv",
                    key="download_custom_missing_tokens"
                )
            else:
                st.info("Select at least one text column.")
        else:
            st.info("This feature requires at least one text column and one missing-value token.")


    # Dataset Row Identifier Generator
    with st.expander("Dataset Row Identifier Generator"):
        st.write("Add a unique identifier to each row without changing the original uploaded dataset.")
        id_column_name = st.text_input(
            "Identifier column name", value="Record_ID", key="generated_row_id_name"
        ).strip()
        id_start = st.number_input(
            "Starting number", min_value=0, value=1, step=1, key="generated_row_id_start"
        )
        if not id_column_name:
            st.warning("Enter a name for the identifier column.")
        elif id_column_name in df.columns:
            st.warning("That column name already exists. Choose a different name.")
        else:
            identified_df = df.copy()
            identified_df.insert(0, id_column_name, range(int(id_start), int(id_start) + len(df)))
            st.metric("Unique identifiers generated", len(identified_df))
            st.dataframe(identified_df.head(50), width="stretch")
            st.download_button(
                "Download Dataset with Row Identifiers",
                identified_df.to_csv(index=False).encode("utf-8"),
                "dataset_with_row_identifiers.csv", "text/csv",
                key="download_generated_row_ids"
            )


    # Group-wise Summary Comparison
    with st.expander("Group-wise Summary Comparison"):
        st.write("Compare a numerical measure across the categories of a selected grouping column.")
        if categorical_columns and numerical_columns:
            group_column = st.selectbox(
                "Group records by", categorical_columns, key="group_compare_category"
            )
            measure_column = st.selectbox(
                "Numerical measure", numerical_columns, key="group_compare_measure"
            )
            summary_stat = st.selectbox(
                "Summary statistic", ["Mean", "Median", "Sum", "Minimum", "Maximum", "Count"],
                key="group_compare_statistic"
            )
            stat_map = {
                "Mean": "mean", "Median": "median", "Sum": "sum",
                "Minimum": "min", "Maximum": "max", "Count": "count"
            }
            grouped_comparison = (
                df.groupby(group_column, dropna=False)[measure_column]
                .agg(stat_map[summary_stat]).reset_index(name=summary_stat)
                .sort_values(summary_stat, ascending=False)
            )
            st.dataframe(grouped_comparison, hide_index=True, width="stretch")
            st.bar_chart(grouped_comparison.set_index(group_column)[summary_stat])
            st.download_button(
                "Download Group-wise Comparison",
                grouped_comparison.to_csv(index=False).encode("utf-8"),
                "group_wise_summary_comparison.csv", "text/csv",
                key="download_group_wise_comparison"
            )
        else:
            st.info("This analysis requires at least one categorical and one numerical column.")


    # Date Gap Analysis
    with st.expander("Date Gap Analysis"):
        st.write("Measure the time gaps between consecutive valid dates in a selected date column.")
        date_candidates = [
            column for column in df.columns
            if "date" in str(column).lower() or "time" in str(column).lower()
        ]
        if date_candidates:
            gap_column = st.selectbox(
                "Select date or time column", date_candidates, key="date_gap_column"
            )
            parsed_for_gaps = pd.to_datetime(df[gap_column], errors="coerce").dropna().sort_values()
            if len(parsed_for_gaps) >= 2:
                gaps = parsed_for_gaps.diff().dropna()
                gap_report = pd.DataFrame({
                    "Metric": ["Valid dates", "Consecutive gaps", "Smallest gap (days)", "Average gap (days)", "Largest gap (days)"],
                    "Value": [
                        int(len(parsed_for_gaps)), int(len(gaps)),
                        round(gaps.min().total_seconds() / 86400, 3),
                        round(gaps.mean().total_seconds() / 86400, 3),
                        round(gaps.max().total_seconds() / 86400, 3)
                    ]
                })
                gap_details = pd.DataFrame({
                    "Earlier Date": parsed_for_gaps.iloc[:-1].reset_index(drop=True),
                    "Later Date": parsed_for_gaps.iloc[1:].reset_index(drop=True),
                    "Gap (Days)": gaps.dt.total_seconds().to_numpy() / 86400
                })
                st.dataframe(gap_report, hide_index=True, width="stretch")
                st.subheader("Consecutive Date Gaps")
                st.dataframe(gap_details.head(100), hide_index=True, width="stretch")
                st.download_button(
                    "Download Date Gap Report",
                    gap_details.to_csv(index=False).encode("utf-8"),
                    "date_gap_analysis.csv", "text/csv",
                    key="download_date_gap_analysis"
                )
            else:
                st.info("At least two valid dates are required to calculate gaps.")
        else:
            st.info("No date/time-named columns were detected in this dataset.")



    # Category-wise Missingness Analysis
    with st.expander("Category-wise Missingness Analysis"):
        st.write("Compare missing-value counts and completeness across groups in a categorical column.")
        if categorical_columns:
            missing_group_column = st.selectbox(
                "Group records by", categorical_columns,
                key="missingness_group_column"
            )
            missing_analysis_columns = st.multiselect(
                "Columns to inspect for missing values",
                [column for column in df.columns if column != missing_group_column],
                default=[column for column in df.columns if column != missing_group_column][:5],
                key="missingness_analysis_columns"
            )
            if missing_analysis_columns:
                grouped_missing = df.groupby(
                    missing_group_column, dropna=False
                )[missing_analysis_columns].agg(
                    lambda values: int(values.isna().sum())
                )
                group_sizes = df.groupby(
                    missing_group_column, dropna=False
                ).size()
                missing_percentages = grouped_missing.div(
                    group_sizes.replace(0, float("nan")), axis=0
                ).mul(100).round(2)
                st.subheader("Missing-value counts by group")
                st.dataframe(grouped_missing, width="stretch")
                st.subheader("Missing-value percentage by group")
                st.dataframe(missing_percentages, width="stretch")
                st.download_button(
                    "Download Category-wise Missingness Report",
                    missing_percentages.to_csv().encode("utf-8"),
                    "category_wise_missingness.csv", "text/csv",
                    key="download_category_wise_missingness"
                )
            else:
                st.info("Select at least one column to inspect.")
        else:
            st.info("This report requires at least one categorical column.")



    # Numerical Percentile Summary
    with st.expander("Numerical Percentile Summary"):
        st.write("Inspect selected percentiles for one or more numerical columns.")
        if numerical_columns:
            percentile_columns = st.multiselect(
                "Select numerical columns",
                numerical_columns,
                default=numerical_columns[:min(3, len(numerical_columns))],
                key="percentile_summary_columns"
            )
            percentile_choices = st.multiselect(
                "Choose percentiles",
                [1, 5, 10, 25, 50, 75, 90, 95, 99],
                default=[25, 50, 75, 90],
                key="percentile_summary_choices"
            )
            if percentile_columns and percentile_choices:
                percentile_table = df[percentile_columns].quantile(
                    [value / 100 for value in percentile_choices]
                ).transpose()
                percentile_table.columns = [
                    f"{value}th Percentile" for value in percentile_choices
                ]
                percentile_table.insert(
                    0, "Non-Missing Values",
                    df[percentile_columns].count()
                )
                st.dataframe(percentile_table.round(3), width="stretch")
                st.download_button(
                    "Download Percentile Summary",
                    percentile_table.to_csv().encode("utf-8"),
                    "numerical_percentile_summary.csv", "text/csv",
                    key="download_numerical_percentile_summary"
                )
            elif not percentile_columns:
                st.info("Select at least one numerical column.")
            else:
                st.info("Select at least one percentile.")
        else:
            st.info("No numerical columns are available for percentile analysis.")



    # Row-Level Dataset Comparison
    with st.expander("Row-Level Dataset Comparison"):
        st.write("Compare records in the uploaded dataset with another CSV using their shared columns.")
        row_comparison_file = st.file_uploader(
            "Upload a second CSV for row comparison",
            type=["csv"],
            key="row_level_comparison_upload"
        )
        if row_comparison_file is not None:
            try:
                try:
                    row_comparison_df = pd.read_csv(row_comparison_file)
                except UnicodeDecodeError:
                    row_comparison_file.seek(0)
                    row_comparison_df = pd.read_csv(
                        row_comparison_file, encoding="latin-1"
                    )

                shared_row_columns = [
                    column for column in df.columns
                    if column in row_comparison_df.columns
                ]
                if not shared_row_columns:
                    st.warning("The two datasets do not have any columns in common.")
                else:
                    selected_match_columns = st.multiselect(
                        "Columns used to match records",
                        shared_row_columns,
                        default=shared_row_columns,
                        key="row_comparison_match_columns"
                    )
                    if selected_match_columns:
                        current_keys = df[selected_match_columns].astype("string").fillna("<MISSING>")
                        other_keys = row_comparison_df[selected_match_columns].astype("string").fillna("<MISSING>")
                        current_tuples = set(map(tuple, current_keys.to_numpy()))
                        other_tuples = set(map(tuple, other_keys.to_numpy()))
                        current_mask = current_keys.apply(tuple, axis=1).isin(other_tuples)
                        other_mask = other_keys.apply(tuple, axis=1).isin(current_tuples)
                        current_only = df.loc[~current_mask].copy()
                        other_only = row_comparison_df.loc[~other_mask].copy()
                        matching_count = int(current_mask.sum())

                        compare_metric1, compare_metric2, compare_metric3 = st.columns(3)
                        compare_metric1.metric("Matching Current Rows", matching_count)
                        compare_metric2.metric("Only in Current Dataset", len(current_only))
                        compare_metric3.metric("Only in Second Dataset", len(other_only))

                        st.subheader("Rows only in the current dataset")
                        st.dataframe(current_only, width="stretch")
                        st.subheader("Rows only in the second dataset")
                        st.dataframe(other_only, width="stretch")
                        st.download_button(
                            "Download Current-only Rows",
                            current_only.to_csv(index=False).encode("utf-8"),
                            "rows_only_in_current_dataset.csv", "text/csv",
                            key="download_current_only_rows"
                        )
                        st.download_button(
                            "Download Second-dataset-only Rows",
                            other_only.to_csv(index=False).encode("utf-8"),
                            "rows_only_in_second_dataset.csv", "text/csv",
                            key="download_second_only_rows"
                        )
                    else:
                        st.info("Select at least one shared column for matching.")
            except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeError) as compare_error:
                st.error(f"Could not read the comparison CSV: {compare_error}")
        else:
            st.info("Upload another CSV to compare its records with the current dataset.")



    # Text Pattern Search
    with st.expander("Text Pattern Search"):
        st.write("Find records that match a regular-expression pattern in selected text columns.")
        pattern_columns = df.select_dtypes(
            include=["object", "category", "string"]
        ).columns.tolist()
        if pattern_columns:
            selected_pattern_columns = st.multiselect(
                "Text columns to search",
                pattern_columns,
                default=pattern_columns,
                key="text_pattern_columns"
            )
            pattern_text = st.text_input(
                "Regular-expression pattern",
                placeholder=r"e.g. ^[A-Z]{2}[0-9]+$",
                key="text_pattern_input"
            )
            pattern_case_sensitive = st.checkbox(
                "Case-sensitive matching",
                value=False,
                key="text_pattern_case_sensitive"
            )
            if pattern_text.strip() and selected_pattern_columns:
                try:
                    pattern_mask = pd.Series(False, index=df.index)
                    for pattern_column in selected_pattern_columns:
                        pattern_matches = df[pattern_column].astype("string").str.contains(
                            pattern_text,
                            case=pattern_case_sensitive,
                            regex=True,
                            na=False
                        )
                        pattern_mask = pattern_mask | pattern_matches
                    pattern_results = df.loc[pattern_mask].copy()
                    st.metric("Matching Records", len(pattern_results))
                    st.dataframe(pattern_results, width="stretch")
                    st.download_button(
                        "Download Pattern Search Results",
                        pattern_results.to_csv(index=False).encode("utf-8"),
                        "text_pattern_search_results.csv", "text/csv",
                        key="download_text_pattern_results"
                    )
                except re.error as pattern_error:
                    st.error(f"Invalid regular-expression pattern: {pattern_error}")
            elif not selected_pattern_columns:
                st.info("Select at least one text column.")
            else:
                st.info("Enter a regular-expression pattern to search.")
        else:
            st.info("No text or categorical columns are available for pattern search.")


    # Period-over-Period Numeric Analysis
    with st.expander("Period-over-Period Numeric Analysis"):
        date_options = [
            column for column in df.columns
            if "date" in str(column).lower()
            or "time" in str(column).lower()
            or pd.api.types.is_datetime64_any_dtype(df[column])
        ]

        if date_options and numerical_columns:
            period_date_column = st.selectbox(
                "Select a date or time column",
                date_options,
                key="period_change_date_column"
            )
            period_value_column = st.selectbox(
                "Select a numerical column",
                numerical_columns,
                key="period_change_value_column"
            )
            period_frequency = st.selectbox(
                "Analysis period",
                ["Day", "Week", "Month", "Quarter", "Year"],
                key="period_change_frequency"
            )
            period_aggregation = st.selectbox(
                "Aggregation",
                ["Sum", "Mean", "Count"],
                key="period_change_aggregation"
            )

            frequency_map = {
                "Day": "D", "Week": "W", "Month": "MS",
                "Quarter": "QS", "Year": "YS"
            }
            aggregation_map = {
                "Sum": "sum", "Mean": "mean", "Count": "count"
            }

            period_data = pd.DataFrame({
                "Date": pd.to_datetime(df[period_date_column], errors="coerce"),
                "Value": df[period_value_column]
            }).dropna(subset=["Date"])

            if not period_data.empty:
                period_result = (
                    period_data.set_index("Date")["Value"]
                    .resample(frequency_map[period_frequency])
                    .agg(aggregation_map[period_aggregation])
                    .dropna()
                    .rename("Current Period")
                    .to_frame()
                )
                period_result["Previous Period"] = period_result["Current Period"].shift(1)
                period_result["Absolute Change"] = (
                    period_result["Current Period"] - period_result["Previous Period"]
                )
                period_result["Percentage Change"] = (
                    period_result["Current Period"].pct_change(fill_method=None) * 100
                )
                period_result = period_result.reset_index()
                period_result["Date"] = period_result["Date"].astype(str)

                st.subheader("Period-wise Results")
                st.dataframe(period_result.round(2), hide_index=True, width="stretch")
                st.line_chart(
                    period_result.set_index("Date")[["Current Period", "Previous Period"]]
                )
                st.download_button(
                    "Download Period-over-Period Report",
                    period_result.to_csv(index=False).encode("utf-8"),
                    "period_over_period_analysis.csv",
                    "text/csv",
                    key="download_period_over_period"
                )
            else:
                st.info("No valid dates were found in the selected column.")
        else:
            st.info(
                "This analysis requires at least one date-like column and "
                "one numerical column."
            )


    # Category Contribution Analysis
    with st.expander("Category Contribution (Pareto) Analysis"):
        if categorical_columns and numerical_columns:
            contribution_category = st.selectbox(
                "Group records by",
                categorical_columns,
                key="contribution_category_column"
            )
            contribution_value = st.selectbox(
                "Numerical value column",
                numerical_columns,
                key="contribution_value_column"
            )
            contribution_method = st.selectbox(
                "Calculate contribution using",
                ["Sum", "Record Count"],
                key="contribution_method"
            )
            contribution_limit = st.slider(
                "Number of categories to display",
                min_value=5,
                max_value=30,
                value=10,
                key="contribution_category_limit"
            )

            if contribution_method == "Sum":
                contribution_data = (
                    df.groupby(contribution_category, dropna=False)[contribution_value]
                    .sum(min_count=1)
                    .rename("Contribution Value")
                    .reset_index()
                )
            else:
                contribution_data = (
                    df.groupby(contribution_category, dropna=False)
                    .size()
                    .rename("Contribution Value")
                    .reset_index()
                )

            contribution_data = contribution_data.dropna(
                subset=["Contribution Value"]
            ).sort_values("Contribution Value", ascending=False)

            if not contribution_data.empty:
                total_contribution = contribution_data["Contribution Value"].sum()
                if total_contribution > 0 and (
                    contribution_data["Contribution Value"] >= 0
                ).all():
                    contribution_data["Contribution (%)"] = (
                        contribution_data["Contribution Value"]
                        / total_contribution * 100
                    )
                    contribution_data["Cumulative Contribution (%)"] = (
                        contribution_data["Contribution (%)"].cumsum()
                    )

                    displayed_contribution = contribution_data.head(
                        contribution_limit
                    ).copy()

                    st.subheader("Category Contribution Table")
                    st.dataframe(
                        displayed_contribution.round(2),
                        hide_index=True,
                        width="stretch"
                    )

                    fig, ax = plt.subplots(figsize=(chart_width, chart_height))
                    positions = range(len(displayed_contribution))
                    ax.bar(
                        positions,
                        displayed_contribution["Contribution (%)"],
                        label="Contribution (%)"
                    )
                    ax.set_xticks(list(positions))
                    ax.set_xticklabels(
                        displayed_contribution[contribution_category]
                        .fillna("Missing").astype(str),
                        rotation=35,
                        ha="right"
                    )
                    ax.set_ylabel("Contribution (%)")
                    ax.set_xlabel(contribution_category)
                    ax.set_title("Category Contribution")
                    ax.grid(axis="y", linestyle="--", alpha=0.4)
                    fig.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)

                    st.download_button(
                        "Download Category Contribution Report",
                        contribution_data.to_csv(index=False).encode("utf-8"),
                        "category_contribution_report.csv",
                        "text/csv",
                        key="download_category_contribution"
                    )
                else:
                    st.warning(
                        "Contribution percentages require non-negative values "
                        "and a positive total. Try Record Count or another column."
                    )
            else:
                st.info("No usable category values were found.")
        else:
            st.info(
                "Category contribution analysis requires categorical and "
                "numerical columns."
            )


    # Numerical Data Transformation
    with st.expander("Numerical Data Transformation"):
        if numerical_columns:
            transform_columns = st.multiselect(
                "Select numerical columns to transform",
                numerical_columns,
                key="numeric_transform_columns"
            )
            transform_method = st.selectbox(
                "Transformation",
                [
                    "Square", "Square Root", "Natural Logarithm",
                    "Absolute Value", "Reciprocal"
                ],
                key="numeric_transform_method"
            )
            transformed_column_suffix = st.text_input(
                "New column name suffix",
                value="_transformed",
                key="numeric_transform_suffix"
            )

            if st.button(
                "Apply Numerical Transformation",
                key="apply_numeric_transformation"
            ):
                suffix = transformed_column_suffix.strip()
                if not transform_columns:
                    st.warning("Select at least one numerical column.")
                elif not suffix:
                    st.error("Enter a suffix for the new columns.")
                elif any(f"{column}{suffix}" in df.columns for column in transform_columns):
                    st.error(
                        "A generated column name already exists. Choose a different suffix."
                    )
                else:
                    transformed_df = df.copy()
                    transformation_summary = []

                    for column in transform_columns:
                        original_values = df[column]
                        if transform_method == "Square":
                            new_values = original_values ** 2
                        elif transform_method == "Square Root":
                            valid_mask = original_values >= 0
                            new_values = original_values.where(valid_mask) ** 0.5
                        elif transform_method == "Natural Logarithm":
                            valid_mask = original_values > 0
                            new_values = original_values.where(valid_mask).map(
                                lambda value: math.log(value) if pd.notna(value) else float("nan")
                            )
                        elif transform_method == "Absolute Value":
                            new_values = original_values.abs()
                        else:
                            valid_mask = original_values != 0
                            new_values = (1 / original_values.where(valid_mask))

                        new_values = new_values.replace(
                            [float("inf"), float("-inf")], float("nan")
                        )
                        transformed_name = f"{column}{suffix}"
                        transformed_df[transformed_name] = new_values

                        invalid_count = int(
                            (original_values.notna() & new_values.isna()).sum()
                        )
                        transformation_summary.append({
                            "Original Column": column,
                            "New Column": transformed_name,
                            "Transformation": transform_method,
                            "Values Converted to Missing": invalid_count
                        })

                    st.session_state["numeric_transformation_result"] = transformed_df
                    st.session_state["numeric_transformation_summary"] = pd.DataFrame(
                        transformation_summary
                    )
                    st.success("Numerical transformation completed.")

            if "numeric_transformation_result" in st.session_state:
                transformed_df = st.session_state["numeric_transformation_result"]
                transformation_summary = st.session_state[
                    "numeric_transformation_summary"
                ]
                st.subheader("Transformation Summary")
                st.dataframe(
                    transformation_summary,
                    hide_index=True,
                    width="stretch"
                )
                st.subheader("Transformed Dataset Preview")
                st.dataframe(transformed_df.head(50), width="stretch")
                st.download_button(
                    "Download Transformed Dataset",
                    transformed_df.to_csv(index=False).encode("utf-8"),
                    "numerically_transformed_dataset.csv",
                    "text/csv",
                    key="download_numeric_transformation"
                )
        else:
            st.info("Numerical transformation requires at least one numerical column.")


    # Dataset Distribution Shift Comparison
    with st.expander("Dataset Distribution Shift Comparison"):
        st.write(
            "Compare numerical summaries and categorical distributions between "
            "the uploaded dataset and a second CSV file."
        )
        drift_file = st.file_uploader(
            "Upload a second CSV for distribution comparison",
            type=["csv"],
            key="distribution_shift_csv_upload"
        )

        if drift_file is not None:
            try:
                try:
                    drift_df = pd.read_csv(drift_file)
                except UnicodeDecodeError:
                    drift_file.seek(0)
                    drift_df = pd.read_csv(drift_file, encoding="latin-1")

                if drift_df.empty or len(drift_df.columns) == 0:
                    st.warning("The comparison file does not contain usable data.")
                else:
                    shared_columns = [
                        column for column in df.columns
                        if column in drift_df.columns
                    ]
                    numeric_shared = [
                        column for column in shared_columns
                        if pd.api.types.is_numeric_dtype(df[column])
                        and pd.api.types.is_numeric_dtype(drift_df[column])
                    ]
                    categorical_shared = [
                        column for column in shared_columns
                        if column in categorical_columns
                        and (
                            pd.api.types.is_object_dtype(drift_df[column])
                            or isinstance(drift_df[column].dtype, pd.CategoricalDtype)
                            or pd.api.types.is_string_dtype(drift_df[column])
                        )
                    ]

                    st.metric("Shared Columns", len(shared_columns))

                    if numeric_shared:
                        st.subheader("Numerical Distribution Comparison")
                        drift_numeric_column = st.selectbox(
                            "Select a shared numerical column",
                            numeric_shared,
                            key="drift_numeric_column"
                        )
                        current_values = df[drift_numeric_column].dropna()
                        comparison_values = drift_df[drift_numeric_column].dropna()

                        numeric_comparison = pd.DataFrame({
                            "Metric": ["Valid Values", "Mean", "Median", "Standard Deviation"],
                            "Current Dataset": [
                                len(current_values),
                                current_values.mean(),
                                current_values.median(),
                                current_values.std()
                            ],
                            "Second Dataset": [
                                len(comparison_values),
                                comparison_values.mean(),
                                comparison_values.median(),
                                comparison_values.std()
                            ]
                        })
                        st.dataframe(
                            numeric_comparison.round(3),
                            hide_index=True,
                            width="stretch"
                        )

                        if not current_values.empty and not comparison_values.empty:
                            combined_values = pd.DataFrame({
                                "Current Dataset": current_values.describe(),
                                "Second Dataset": comparison_values.describe()
                            })
                            st.bar_chart(
                                combined_values.loc[
                                    ["mean", "50%", "std"],
                                    ["Current Dataset", "Second Dataset"]
                                ]
                            )
                    else:
                        st.info("No shared numerical columns with compatible data types.")

                    if categorical_shared:
                        st.subheader("Categorical Distribution Comparison")
                        drift_category_column = st.selectbox(
                            "Select a shared categorical column",
                            categorical_shared,
                            key="drift_categorical_column"
                        )
                        current_counts = (
                            df[drift_category_column].fillna("Missing")
                            .astype(str).value_counts(normalize=True) * 100
                        )
                        comparison_counts = (
                            drift_df[drift_category_column].fillna("Missing")
                            .astype(str).value_counts(normalize=True) * 100
                        )
                        category_distribution = pd.concat(
                            [
                                current_counts.rename("Current Dataset (%)"),
                                comparison_counts.rename("Second Dataset (%)")
                            ],
                            axis=1
                        ).fillna(0)
                        category_distribution["Absolute Difference (pp)"] = (
                            category_distribution["Current Dataset (%)"]
                            - category_distribution["Second Dataset (%)"]
                        ).abs()
                        total_variation = (
                            category_distribution["Absolute Difference (pp)"].sum() / 2
                        )

                        st.metric(
                            "Categorical Distribution Difference",
                            f"{total_variation:.2f} percentage points"
                        )
                        st.dataframe(
                            category_distribution.sort_values(
                                "Absolute Difference (pp)", ascending=False
                            ).round(2).head(30),
                            width="stretch"
                        )
                        st.bar_chart(
                            category_distribution[
                                ["Current Dataset (%)", "Second Dataset (%)"]
                            ].head(15)
                        )
                        st.download_button(
                            "Download Categorical Distribution Comparison",
                            category_distribution.reset_index().rename(
                                columns={"index": "Category"}
                            ).to_csv(index=False).encode("utf-8"),
                            "categorical_distribution_comparison.csv",
                            "text/csv",
                            key="download_categorical_distribution_comparison"
                        )
                    else:
                        st.info(
                            "No shared categorical columns with compatible data types."
                        )

                    if not shared_columns:
                        st.warning("The two datasets do not have any shared column names.")

            except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeError) as error:
                st.error(f"Could not read the distribution comparison CSV: {error}")
            except Exception as error:
                st.error(f"Distribution comparison could not be completed: {error}")
        else:
            st.info("Upload a second CSV file to compare its column distributions.")

    # Pairwise Missingness Relationship Analysis
    with st.expander("Pairwise Missingness Relationship Analysis"):
        st.write(
            "Identify columns whose missing values tend to occur in the same rows."
        )
        missing_candidate_columns = st.multiselect(
            "Select columns to compare for missingness",
            df.columns.tolist(),
            default=df.columns.tolist()[:min(10, len(df.columns))],
            key="pair_missing_columns"
        )
        if len(missing_candidate_columns) >= 2:
            missing_masks = df[missing_candidate_columns].isna()
            pair_results = []
            for first_index in range(len(missing_candidate_columns)):
                for second_index in range(first_index + 1, len(missing_candidate_columns)):
                    first_name = missing_candidate_columns[first_index]
                    second_name = missing_candidate_columns[second_index]
                    first_missing = missing_masks[first_name]
                    second_missing = missing_masks[second_name]
                    both_missing = int((first_missing & second_missing).sum())
                    either_missing = int((first_missing | second_missing).sum())
                    first_count = int(first_missing.sum())
                    second_count = int(second_missing.sum())
                    expected = (first_count * second_count) / len(df) if len(df) else 0
                    lift = both_missing / expected if expected else 0.0
                    jaccard = both_missing / either_missing if either_missing else 0.0
                    pair_results.append({
                        "First Column": first_name,
                        "Second Column": second_name,
                        "First Missing": first_count,
                        "Second Missing": second_count,
                        "Both Missing": both_missing,
                        "Jaccard Similarity": round(jaccard, 3),
                        "Co-missingness Lift": round(lift, 3)
                    })
            pair_missing_df = pd.DataFrame(pair_results).sort_values(
                ["Both Missing", "Co-missingness Lift"], ascending=False
            )
            st.dataframe(pair_missing_df, hide_index=True, width="stretch")
            st.download_button(
                "Download Pairwise Missingness Report",
                pair_missing_df.to_csv(index=False).encode("utf-8"),
                "pairwise_missingness_report.csv",
                "text/csv",
                key="download_pairwise_missingness"
            )
            st.caption(
                "Lift above 1 means the two columns are missing together more often "
                "than expected if their missingness patterns were independent."
            )
        else:
            st.info("Select at least two columns to compare missingness patterns.")

    # Categorical Association Strength
    with st.expander("Categorical Association Strength"):
        st.write(
            "Measure the strength of association between categorical column pairs "
            "using Cramer's V. This measures association, not causation."
        )
        if len(categorical_columns) >= 2:
            association_columns = st.multiselect(
                "Select categorical columns",
                categorical_columns,
                default=categorical_columns[:min(6, len(categorical_columns))],
                key="categorical_association_columns"
            )
            category_cap = st.slider(
                "Maximum categories per column",
                min_value=2,
                max_value=30,
                value=10,
                key="categorical_association_cap"
            )
            if len(association_columns) >= 2:
                association_results = []
                for first_index in range(len(association_columns)):
                    for second_index in range(first_index + 1, len(association_columns)):
                        first_name = association_columns[first_index]
                        second_name = association_columns[second_index]
                        pair_data = df[[first_name, second_name]].dropna().copy()
                        if pair_data.empty:
                            continue
                        first_top = pair_data[first_name].value_counts().head(category_cap).index
                        second_top = pair_data[second_name].value_counts().head(category_cap).index
                        pair_data = pair_data[
                            pair_data[first_name].isin(first_top)
                            & pair_data[second_name].isin(second_top)
                        ]
                        if pair_data[first_name].nunique() < 2 or pair_data[second_name].nunique() < 2:
                            continue
                        contingency = pd.crosstab(pair_data[first_name], pair_data[second_name])
                        observed = contingency.to_numpy(dtype=float)
                        total = observed.sum()
                        if total == 0:
                            continue
                        expected = (
                            observed.sum(axis=1, keepdims=True)
                            @ observed.sum(axis=0, keepdims=True)
                        ) / total
                        valid = expected > 0
                        chi_square = float((((observed - expected) ** 2)[valid] / expected[valid]).sum())
                        rows_count, columns_count = observed.shape
                        denominator = total * min(rows_count - 1, columns_count - 1)
                        cramers_v = math.sqrt(chi_square / denominator) if denominator > 0 else 0.0
                        association_results.append({
                            "First Column": first_name,
                            "Second Column": second_name,
                            "Records Compared": int(total),
                            "Cramer's V": round(cramers_v, 3)
                        })
                if association_results:
                    association_df = pd.DataFrame(association_results).sort_values(
                        "Cramer's V", ascending=False
                    )
                    st.dataframe(association_df, hide_index=True, width="stretch")
                    association_df["Column Pair"] = (
                        association_df["First Column"] + " × " + association_df["Second Column"]
                    )
                    st.bar_chart(association_df.set_index("Column Pair")["Cramer's V"])
                    st.download_button(
                        "Download Categorical Association Report",
                        association_df.drop(columns=["Column Pair"]).to_csv(index=False).encode("utf-8"),
                        "categorical_association_report.csv",
                        "text/csv",
                        key="download_categorical_association"
                    )
                else:
                    st.info("No usable categorical pairs were found with the selected settings.")
            else:
                st.info("Select at least two categorical columns.")
        else:
            st.info("At least two categorical columns are required.")

    # Robust Numerical Statistics
    with st.expander("Robust Numerical Statistics"):
        st.write(
            "Compare conventional statistics with robust measures that are less "
            "sensitive to unusually large or small values."
        )
        if numerical_columns:
            robust_columns = st.multiselect(
                "Select numerical columns",
                numerical_columns,
                default=numerical_columns[:min(5, len(numerical_columns))],
                key="robust_statistics_columns"
            )
            if robust_columns:
                robust_rows = []
                for column in robust_columns:
                    values = df[column].dropna().astype(float)
                    if values.empty:
                        continue
                    median_value = float(values.median())
                    mad_value = float((values - median_value).abs().median())
                    lower_trim = values.quantile(0.10)
                    upper_trim = values.quantile(0.90)
                    trimmed_values = values[(values >= lower_trim) & (values <= upper_trim)]
                    mean_value = float(values.mean())
                    std_value = float(values.std()) if len(values) > 1 else 0.0
                    robust_rows.append({
                        "Column": column,
                        "Valid Values": len(values),
                        "Mean": round(mean_value, 3),
                        "Median": round(median_value, 3),
                        "Standard Deviation": round(std_value, 3),
                        "Median Absolute Deviation": round(mad_value, 3),
                        "IQR": round(float(values.quantile(0.75) - values.quantile(0.25)), 3),
                        "10%-Trimmed Mean": round(float(trimmed_values.mean()), 3),
                        "Skewness": round(float(values.skew()), 3) if len(values) > 2 else None,
                        "Excess Kurtosis": round(float(values.kurt()), 3) if len(values) > 3 else None
                    })
                if robust_rows:
                    robust_df = pd.DataFrame(robust_rows)
                    st.dataframe(robust_df, hide_index=True, width="stretch")
                    st.download_button(
                        "Download Robust Statistics Report",
                        robust_df.to_csv(index=False).encode("utf-8"),
                        "robust_numerical_statistics.csv",
                        "text/csv",
                        key="download_robust_statistics"
                    )
                    st.caption(
                        "The 10%-trimmed mean excludes values below the 10th percentile "
                        "and above the 90th percentile. MAD is the median absolute deviation."
                    )
                else:
                    st.info("No valid numerical values were found in the selected columns.")
            else:
                st.info("Select at least one numerical column.")
        else:
            st.info("No numerical columns are available.")

    # Data Dictionary Generator
    with st.expander("Data Dictionary Generator"):
        st.write(
            "Create a compact reference describing each column, its data type, "
            "completeness, distinct values and representative examples."
        )
        dictionary_rows = []
        for column in df.columns:
            series = df[column]
            non_missing = series.dropna()
            dtype_name = str(series.dtype)
            if pd.api.types.is_datetime64_any_dtype(series):
                suggested_role = "Date/time"
            elif pd.api.types.is_numeric_dtype(series):
                suggested_role = "Numerical measure or identifier"
            elif series.nunique(dropna=True) <= 20:
                suggested_role = "Category or label"
            else:
                suggested_role = "Text or high-cardinality category"
            examples = non_missing.astype(str).drop_duplicates().head(3).tolist()
            if pd.api.types.is_numeric_dtype(series) and not non_missing.empty:
                description = (
                    f"Numeric field ranging from {non_missing.min()} to {non_missing.max()}."
                )
            elif pd.api.types.is_datetime64_any_dtype(series) and not non_missing.empty:
                description = (
                    f"Date/time field from {non_missing.min()} to {non_missing.max()}."
                )
            else:
                description = f"{suggested_role} field."
            dictionary_rows.append({
                "Column": str(column),
                "Data Type": dtype_name,
                "Suggested Role": suggested_role,
                "Description": description,
                "Non-missing Values": int(series.notna().sum()),
                "Missing Values": int(series.isna().sum()),
                "Missing Percentage": round(float(series.isna().mean() * 100), 2),
                "Distinct Values": int(series.nunique(dropna=True)),
                "Example Values": " | ".join(examples)
            })
        data_dictionary_df = pd.DataFrame(dictionary_rows)
        st.dataframe(data_dictionary_df, hide_index=True, width="stretch")
        st.download_button(
            "Download Data Dictionary",
            data_dictionary_df.to_csv(index=False).encode("utf-8"),
            "dataset_data_dictionary.csv",
            "text/csv",
            key="download_data_dictionary"
        )
        st.caption(
            "Suggested roles and descriptions are automatically inferred from the "
            "uploaded data; review them before using the dictionary as formal documentation."
        )


    # Outlier Detection Method Comparison
    with st.expander("Outlier Detection Method Comparison"):
        st.write(
            "Compare IQR, Z-score and Modified Z-score methods on the same "
            "numerical columns. Results are indicators for review, not automatic errors."
        )
        if numerical_columns:
            method_columns = st.multiselect(
                "Select numerical columns to compare",
                numerical_columns,
                default=numerical_columns[:min(5, len(numerical_columns))],
                key="outlier_method_comparison_columns"
            )
            z_threshold = st.slider(
                "Z-score threshold",
                min_value=1.5, max_value=4.0, value=3.0, step=0.1,
                key="outlier_method_z_threshold"
            )
            modified_threshold = st.slider(
                "Modified Z-score threshold",
                min_value=2.0, max_value=5.0, value=3.5, step=0.1,
                key="outlier_method_modified_threshold"
            )
            iqr_factor = st.slider(
                "IQR multiplier",
                min_value=1.0, max_value=3.0, value=1.5, step=0.1,
                key="outlier_method_iqr_factor"
            )
            if method_columns:
                method_rows = []
                for column in method_columns:
                    values = df[column].dropna().astype(float)
                    if values.empty:
                        continue
                    q1, q3 = values.quantile([0.25, 0.75])
                    iqr = q3 - q1
                    iqr_mask = (values < q1 - iqr_factor * iqr) | (values > q3 + iqr_factor * iqr)
                    std = values.std()
                    if len(values) > 1 and pd.notna(std) and std > 0:
                        z_mask = ((values - values.mean()).abs() / std) > z_threshold
                    else:
                        z_mask = pd.Series(False, index=values.index)
                    median = values.median()
                    mad = (values - median).abs().median()
                    if pd.notna(mad) and mad > 0:
                        modified_scores = 0.6745 * (values - median).abs() / mad
                        modified_mask = modified_scores > modified_threshold
                    else:
                        modified_mask = pd.Series(False, index=values.index)
                    method_rows.append({
                        "Column": column,
                        "Valid Values": len(values),
                        "IQR Outliers": int(iqr_mask.sum()),
                        "Z-score Outliers": int(z_mask.sum()),
                        "Modified Z-score Outliers": int(modified_mask.sum())
                    })
                if method_rows:
                    method_df = pd.DataFrame(method_rows)
                    st.dataframe(method_df, hide_index=True, width="stretch")
                    st.bar_chart(method_df.set_index("Column")[[
                        "IQR Outliers", "Z-score Outliers", "Modified Z-score Outliers"
                    ]])
                    st.download_button(
                        "Download Outlier Method Comparison",
                        method_df.to_csv(index=False).encode("utf-8"),
                        "outlier_method_comparison.csv",
                        "text/csv",
                        key="download_outlier_method_comparison"
                    )
                else:
                    st.info("No valid numerical values were found in the selected columns.")
            else:
                st.info("Select at least one numerical column.")
        else:
            st.info("No numerical columns are available.")


    # Target Variable Analysis
    with st.expander("Target Variable Analysis"):
        st.write(
            "Inspect a proposed target column before building a predictive model. "
            "This is a descriptive check and does not train a model."
        )
        target_column = st.selectbox(
            "Choose the target variable",
            df.columns.tolist(),
            key="target_variable_analysis_column"
        )
        target_series = df[target_column]
        target_missing = int(target_series.isna().sum())
        target_unique = int(target_series.nunique(dropna=True))
        target_metrics = st.columns(4)
        target_metrics[0].metric("Total Rows", len(df))
        target_metrics[1].metric("Missing Target Values", target_missing)
        target_metrics[2].metric("Distinct Values", target_unique)
        target_metrics[3].metric("Missing (%)", f"{target_series.isna().mean() * 100:.1f}%")

        if pd.api.types.is_numeric_dtype(target_series):
            valid_target = target_series.dropna()
            if not valid_target.empty:
                target_summary = valid_target.describe().to_frame("Value").round(3)
                st.subheader("Numerical Target Summary")
                st.dataframe(target_summary, width="stretch")
                fig, ax = plt.subplots(figsize=(chart_width, chart_height))
                ax.hist(valid_target, bins=min(30, max(5, int(valid_target.nunique()))))
                ax.set_title(f"Distribution of {target_column}")
                ax.set_xlabel(target_column)
                ax.set_ylabel("Frequency")
                if show_grid:
                    ax.grid(axis="y", linestyle="--", alpha=0.4)
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
                if valid_target.nunique() <= 20:
                    st.subheader("Value Frequency")
                    st.dataframe(
                        valid_target.value_counts().sort_index().rename_axis("Value")
                        .reset_index(name="Count"),
                        hide_index=True, width="stretch"
                    )
            else:
                st.info("The selected target column contains no valid numerical values.")
        else:
            target_counts = (
                target_series.fillna("Missing").astype(str)
                .value_counts().rename_axis("Class").reset_index(name="Count")
            )
            target_counts["Percentage"] = (
                target_counts["Count"] / len(df) * 100
            ).round(2)
            st.subheader("Class Distribution")
            st.dataframe(target_counts, hide_index=True, width="stretch")
            st.bar_chart(target_counts.set_index("Class")["Count"])
            non_missing_counts = target_series.dropna().value_counts()
            if len(non_missing_counts) >= 2 and non_missing_counts.min() > 0:
                imbalance_ratio = non_missing_counts.max() / non_missing_counts.min()
                st.metric("Largest-to-smallest class ratio", f"{imbalance_ratio:.2f}:1")
                if imbalance_ratio >= 3:
                    st.warning(
                        "The target classes are unevenly represented. Consider "
                        "stratified evaluation and suitable class-aware metrics."
                    )
        st.download_button(
            "Download Target Variable Summary",
            (target_counts if not pd.api.types.is_numeric_dtype(target_series)
             else target_series.describe().rename_axis("Metric").reset_index(name="Value"))
            .to_csv(index=False).encode("utf-8"),
            "target_variable_summary.csv",
            "text/csv",
            key="download_target_variable_summary"
        )


    # Machine Learning Readiness Audit
    with st.expander("Machine Learning Readiness Audit"):
        st.write(
            "Review common dataset issues before model development. The checks are "
            "heuristics and should be interpreted in the context of your task."
        )
        audit_rows = []
        for column in df.columns:
            series = df[column]
            non_missing = series.dropna()
            unique_count = int(series.nunique(dropna=True))
            unique_ratio = unique_count / max(len(non_missing), 1)
            name_lower = str(column).strip().lower()
            id_name_hint = any(token in name_lower for token in [
                "id", "identifier", "uuid", "key", "record_no", "record_number"
            ])
            likely_identifier = (
                id_name_hint or (
                    len(non_missing) > 0 and unique_ratio >= 0.95
                    and unique_count > 20
                )
            )
            constant_column = unique_count <= 1
            missing_pct = float(series.isna().mean() * 100)
            flags = []
            if missing_pct > 0:
                flags.append("Missing values")
            if constant_column:
                flags.append("Constant or empty")
            if likely_identifier:
                flags.append("Possible identifier")
            if pd.api.types.is_object_dtype(series) and unique_count > 50:
                flags.append("High-cardinality text/category")
            audit_rows.append({
                "Column": str(column),
                "Data Type": str(series.dtype),
                "Missing (%)": round(missing_pct, 2),
                "Distinct Values": unique_count,
                "Distinct / Filled Ratio": round(unique_ratio, 3),
                "Potential Identifier": "Yes" if likely_identifier else "No",
                "Review Flags": ", ".join(flags) if flags else "No common issue detected"
            })
        audit_df = pd.DataFrame(audit_rows)
        flagged_count = int(
            audit_df["Review Flags"].ne("No common issue detected").sum()
        )
        metric1, metric2, metric3 = st.columns(3)
        metric1.metric("Columns Reviewed", len(df.columns))
        metric2.metric("Columns with Review Flags", flagged_count)
        metric3.metric("Duplicate Rows", int(df.duplicated().sum()))
        st.dataframe(audit_df, hide_index=True, width="stretch")
        st.download_button(
            "Download ML Readiness Audit",
            audit_df.to_csv(index=False).encode("utf-8"),
            "machine_learning_readiness_audit.csv",
            "text/csv",
            key="download_ml_readiness_audit"
        )
        st.caption(
            "A high-uniqueness column is not automatically an identifier, and a "
            "flagged column is not automatically unsuitable. Review each finding."
        )


    # Time Series Lag Feature Generator
    with st.expander("Time Series Lag Feature Generator"):
        st.write(
            "Create lagged versions of numerical columns using the current row order. "
            "Sort the dataset chronologically before generating lags when appropriate."
        )
        if numerical_columns and len(df) >= 2:
            lag_columns = st.multiselect(
                "Select numerical columns",
                numerical_columns,
                default=numerical_columns[:min(2, len(numerical_columns))],
                key="lag_feature_columns"
            )
            lag_values = st.multiselect(
                "Lag periods (number of rows)",
                list(range(1, min(len(df), 31))),
                default=[1, 2] if len(df) > 2 else [1],
                key="lag_feature_periods"
            )
            lag_prefix = st.text_input(
                "Generated column suffix",
                value="_lag",
                key="lag_feature_suffix"
            )
            if lag_columns and lag_values:
                lagged_df = df.copy()
                generated_columns = []
                conflicts = []
                for column in lag_columns:
                    for period in sorted(lag_values):
                        new_name = f"{column}{lag_prefix}{period}"
                        if new_name in lagged_df.columns:
                            conflicts.append(new_name)
                        else:
                            lagged_df[new_name] = df[column].shift(int(period))
                            generated_columns.append(new_name)
                if conflicts:
                    st.warning(
                        "Some output names already exist and were skipped: "
                        + ", ".join(conflicts)
                    )
                if generated_columns:
                    st.metric("Lag features created", len(generated_columns))
                    st.dataframe(lagged_df.head(50), width="stretch")
                    st.download_button(
                        "Download Dataset with Lag Features",
                        lagged_df.to_csv(index=False).encode("utf-8"),
                        "dataset_with_lag_features.csv",
                        "text/csv",
                        key="download_lag_features"
                    )
                else:
                    st.info("No new lag features were created. Check column names and settings.")
            else:
                st.info("Select at least one numerical column and one lag period.")
        else:
            st.info("Lag feature generation requires a numerical column and at least two rows.")

    # Bootstrap Confidence Interval Estimator
    with st.expander("Bootstrap Confidence Interval Estimator"):
        st.write("Estimate a confidence interval for a numerical column using repeated sampling with replacement.")
        if numerical_columns:
            bootstrap_column = st.selectbox("Select numerical column", numerical_columns, key="bootstrap_ci_column")
            bootstrap_statistic = st.selectbox("Statistic", ["Mean", "Median"], key="bootstrap_ci_statistic")
            bootstrap_confidence = st.selectbox("Confidence level", [90, 95, 99], index=1, key="bootstrap_ci_confidence")
            bootstrap_iterations = st.number_input("Bootstrap resamples", min_value=500, max_value=10000, value=2000, step=500, key="bootstrap_ci_iterations")
            bootstrap_values = pd.to_numeric(df[bootstrap_column], errors="coerce").dropna().to_numpy(dtype=float)
            if len(bootstrap_values) >= 2:
                rng = np.random.default_rng(42)
                bootstrap_estimates = np.empty(int(bootstrap_iterations), dtype=float)
                batch_size = max(1, min(200, 1_000_000 // len(bootstrap_values)))
                for batch_start in range(0, int(bootstrap_iterations), batch_size):
                    batch_end = min(batch_start + batch_size, int(bootstrap_iterations))
                    bootstrap_samples = rng.choice(
                        bootstrap_values,
                        size=(batch_end - batch_start, len(bootstrap_values)),
                        replace=True
                    )
                    if bootstrap_statistic == "Mean":
                        bootstrap_estimates[batch_start:batch_end] = bootstrap_samples.mean(axis=1)
                    else:
                        bootstrap_estimates[batch_start:batch_end] = np.median(bootstrap_samples, axis=1)
                if bootstrap_statistic == "Mean":
                    point_estimate = float(bootstrap_values.mean())
                else:
                    point_estimate = float(np.median(bootstrap_values))
                tail = (100 - bootstrap_confidence) / 2
                lower_ci, upper_ci = np.percentile(bootstrap_estimates, [tail, 100 - tail])
                metric1, metric2, metric3 = st.columns(3)
                metric1.metric(f"Sample {bootstrap_statistic.lower()}", f"{point_estimate:,.4f}")
                metric2.metric("Lower bound", f"{lower_ci:,.4f}")
                metric3.metric("Upper bound", f"{upper_ci:,.4f}")
                st.caption(f"{bootstrap_confidence}% percentile bootstrap confidence interval from {int(bootstrap_iterations):,} resamples and {len(bootstrap_values):,} valid observations.")
                fig, ax = plt.subplots()
                ax.hist(bootstrap_estimates, bins=30, edgecolor="black")
                ax.axvline(lower_ci, linestyle="--", label="Lower bound")
                ax.axvline(upper_ci, linestyle="--", label="Upper bound")
                ax.axvline(point_estimate, linestyle="-", label="Sample estimate")
                ax.set_title("Bootstrap Sampling Distribution")
                ax.set_xlabel(bootstrap_statistic)
                ax.set_ylabel("Resample count")
                ax.legend()
                st.pyplot(fig)
                plt.close(fig)
            else:
                st.info("At least two valid numerical observations are required.")
        else:
            st.info("Bootstrap confidence intervals require a numerical column.")

    # Two-Group Statistical Comparison
    with st.expander("Two-Group Statistical Comparison"):
        st.write("Compare the mean of a numerical variable across two groups using a two-sided permutation test.")
        if numerical_columns and categorical_columns:
            group_column = st.selectbox("Grouping column", categorical_columns, key="two_group_category")
            metric_column = st.selectbox("Numerical column", numerical_columns, key="two_group_metric")
            comparison_data = df[[group_column, metric_column]].copy()
            comparison_data[metric_column] = pd.to_numeric(comparison_data[metric_column], errors="coerce")
            comparison_data[group_column] = comparison_data[group_column].astype("object").where(comparison_data[group_column].notna(), "(Missing)").astype(str)
            group_options = comparison_data[group_column].value_counts().index.tolist()
            if len(group_options) >= 2:
                group1 = st.selectbox("First group", group_options, index=0, key="two_group_first")
                group2 = st.selectbox("Second group", group_options, index=1, key="two_group_second")
                permutations = st.number_input("Permutation iterations", min_value=500, max_value=10000, value=2000, step=500, key="two_group_iterations")
                values1 = comparison_data.loc[comparison_data[group_column] == group1, metric_column].dropna().to_numpy(dtype=float)
                values2 = comparison_data.loc[comparison_data[group_column] == group2, metric_column].dropna().to_numpy(dtype=float)
                if group1 != group2 and len(values1) >= 2 and len(values2) >= 2:
                    observed_difference = float(values1.mean() - values2.mean())
                    combined = np.concatenate([values1, values2])
                    n_first = len(values1)
                    rng = np.random.default_rng(42)
                    extreme = 0
                    for _ in range(int(permutations)):
                        shuffled = rng.permutation(combined)
                        difference = shuffled[:n_first].mean() - shuffled[n_first:].mean()
                        if abs(difference) >= abs(observed_difference):
                            extreme += 1
                    p_value = (extreme + 1) / (int(permutations) + 1)
                    pooled_variance = (((len(values1) - 1) * values1.var(ddof=1)) + ((len(values2) - 1) * values2.var(ddof=1))) / (len(values1) + len(values2) - 2)
                    cohens_d = observed_difference / np.sqrt(pooled_variance) if pooled_variance > 0 else np.nan
                    metric1, metric2, metric3 = st.columns(3)
                    metric1.metric(f"Mean: {group1}", f"{values1.mean():,.4f}")
                    metric2.metric(f"Mean: {group2}", f"{values2.mean():,.4f}")
                    metric3.metric("Mean difference", f"{observed_difference:,.4f}")
                    st.write(f"Permutation-test p-value: **{p_value:.4f}**")
                    st.write(f"Cohen's d: **{cohens_d:.4f}**" if np.isfinite(cohens_d) else "Cohen's d is undefined because both groups have no pooled variation.")
                    st.caption(f"Valid observations: {len(values1)} in the first group and {len(values2)} in the second. The test is two-sided and uses {int(permutations):,} permutations.")
                elif group1 == group2:
                    st.warning("Choose two different groups.")
                else:
                    st.info("Each selected group needs at least two valid numerical observations.")
            else:
                st.info("The selected grouping column must contain at least two distinct groups.")
        else:
            st.info("This analysis requires at least one categorical and one numerical column.")

    # Numerical Trend Analysis
    with st.expander("Numerical Trend Analysis"):
        st.write("Fit a simple linear trend to a numerical column using row order or a date/time column.")
        if numerical_columns and len(df) >= 3:
            trend_column = st.selectbox("Numerical column", numerical_columns, key="trend_numeric_column")
            date_candidates = [c for c in df.columns if "date" in str(c).lower() or "time" in str(c).lower()]
            trend_axis = st.radio("Trend x-axis", ["Current row order", "Date/time column"], horizontal=True, key="trend_axis")
            if trend_axis == "Date/time column" and date_candidates:
                trend_date_column = st.selectbox("Date/time column", date_candidates, key="trend_date_column")
                parsed_dates = pd.to_datetime(df[trend_date_column], errors="coerce")
                x_values = (parsed_dates - parsed_dates.min()).dt.total_seconds() / 86400
                x_label = f"Days since first valid {trend_date_column}"
            elif trend_axis == "Date/time column":
                st.info("No column with 'date' or 'time' in its name was detected. Choose current row order or rename/convert a date column first.")
                x_values = pd.Series(np.arange(len(df)), index=df.index, dtype=float)
                x_label = "Row order"
            else:
                x_values = pd.Series(np.arange(len(df)), index=df.index, dtype=float)
                x_label = "Row order"
            trend_values = pd.to_numeric(df[trend_column], errors="coerce")
            trend_frame = pd.DataFrame({"x": x_values, "y": trend_values}).replace([np.inf, -np.inf], np.nan).dropna()
            if len(trend_frame) >= 3 and trend_frame["x"].nunique() >= 2:
                slope, intercept = np.polyfit(trend_frame["x"].to_numpy(), trend_frame["y"].to_numpy(), 1)
                predicted = slope * trend_frame["x"].to_numpy() + intercept
                ss_total = float(((trend_frame["y"] - trend_frame["y"].mean()) ** 2).sum())
                ss_residual = float(((trend_frame["y"].to_numpy() - predicted) ** 2).sum())
                r_squared = 1 - ss_residual / ss_total if ss_total > 0 else np.nan
                metric1, metric2, metric3 = st.columns(3)
                metric1.metric("Trend slope", f"{slope:,.4f}")
                metric2.metric("R-squared", f"{r_squared:.4f}" if np.isfinite(r_squared) else "Not defined")
                metric3.metric("Observations used", len(trend_frame))
                trend_frame = trend_frame.sort_values("x")
                fig, ax = plt.subplots()
                ax.scatter(trend_frame["x"], trend_frame["y"], alpha=0.6, label="Observed")
                ax.plot(trend_frame["x"], slope * trend_frame["x"] + intercept, label="Linear trend")
                ax.set_xlabel(x_label)
                ax.set_ylabel(trend_column)
                ax.set_title(f"Linear Trend: {trend_column}")
                ax.legend()
                st.pyplot(fig)
                plt.close(fig)
                st.caption("This is a descriptive linear fit, not a forecast or proof of causation.")
            else:
                st.info("At least three valid observations with two distinct x-axis values are required.")
        else:
            st.info("Trend analysis requires a numerical column and at least three rows.")

    # Categorical Proportion Confidence Intervals
    with st.expander("Categorical Proportion Confidence Intervals"):
        st.write("Estimate the proportion of rows belonging to a selected category using a Wilson confidence interval.")
        if categorical_columns and len(df) > 0:
            proportion_column = st.selectbox("Categorical column", categorical_columns, key="proportion_ci_column")
            proportion_series = df[proportion_column].astype("object").where(df[proportion_column].notna(), "(Missing)").astype(str)
            proportion_options = proportion_series.value_counts(dropna=False).index.tolist()
            selected_category = st.selectbox("Category", proportion_options, key="proportion_ci_category")
            proportion_confidence = st.selectbox("Confidence level", [90, 95, 99], index=1, key="proportion_ci_confidence")
            successes = int((proportion_series == selected_category).sum())
            total = int(len(proportion_series))
            proportion = successes / total
            z_values = {90: 1.6448536269514722, 95: 1.959963984540054, 99: 2.5758293035489004}
            z = z_values[proportion_confidence]
            denominator = 1 + z**2 / total
            center = (proportion + z**2 / (2 * total)) / denominator
            margin = z * math.sqrt((proportion * (1 - proportion) / total) + (z**2 / (4 * total**2))) / denominator
            lower_bound = max(0.0, center - margin)
            upper_bound = min(1.0, center + margin)
            metric1, metric2, metric3 = st.columns(3)
            metric1.metric("Category count", f"{successes:,} / {total:,}")
            metric2.metric("Observed proportion", f"{proportion:.2%}")
            metric3.metric(f"{proportion_confidence}% Wilson interval", f"{lower_bound:.2%} – {upper_bound:.2%}")
            st.caption("Missing values are treated as a separate '(Missing)' category. The interval describes sampling uncertainty under a binomial proportion model.")
        else:
            st.info("Proportion confidence intervals require a categorical column and at least one row.")

    # Categorical Entropy and Diversity Analysis
    with st.expander("Categorical Entropy and Diversity Analysis"):
        st.write(
            "Measure how evenly values are distributed across categories. "
            "Higher normalized entropy indicates a more even distribution."
        )
        if categorical_columns:
            entropy_column = st.selectbox(
                "Select a categorical column",
                categorical_columns,
                key="entropy_category_column"
            )
            entropy_values = (
                df[entropy_column]
                .astype("object")
                .where(df[entropy_column].notna(), "(Missing)")
                .astype(str)
            )
            entropy_counts = entropy_values.value_counts(dropna=False)
            total_categories = int(entropy_counts.sum())
            probabilities = entropy_counts / total_categories
            shannon_entropy = float(
                -(probabilities * np.log2(probabilities)).sum()
            )
            category_count = int(len(entropy_counts))
            maximum_entropy = float(np.log2(category_count)) if category_count > 1 else 0.0
            normalized_entropy = (
                shannon_entropy / maximum_entropy
                if maximum_entropy > 0 else 0.0
            )
            effective_categories = float(2 ** shannon_entropy)

            metric1, metric2, metric3 = st.columns(3)
            metric1.metric("Distinct categories", f"{category_count:,}")
            metric2.metric("Shannon entropy", f"{shannon_entropy:.4f} bits")
            metric3.metric("Normalized entropy", f"{normalized_entropy:.2%}")
            st.metric(
                "Effective number of equally common categories",
                f"{effective_categories:.2f}"
            )

            entropy_table = entropy_counts.rename("Count").reset_index()
            entropy_table.columns = ["Category", "Count"]
            entropy_table["Percentage"] = (
                entropy_table["Count"] / total_categories * 100
            ).round(2)
            entropy_table["Probability"] = (
                entropy_table["Count"] / total_categories
            ).round(4)
            st.subheader("Category Distribution")
            st.dataframe(entropy_table, width="stretch")
            fig, ax = plt.subplots(figsize=(chart_width, chart_height))
            top_entropy = entropy_table.head(20).sort_values("Count")
            ax.barh(top_entropy["Category"].astype(str), top_entropy["Count"])
            ax.set_xlabel("Count")
            ax.set_ylabel(entropy_column)
            ax.set_title("Category Frequency")
            if show_grid:
                ax.grid(axis="x", linestyle="--", alpha=0.4)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            st.download_button(
                "Download Category Diversity Report",
                entropy_table.to_csv(index=False).encode("utf-8"),
                "categorical_entropy_report.csv",
                "text/csv",
                key="download_categorical_entropy_report"
            )
            st.caption(
                "Entropy measures distribution evenness, not category quality. "
                "Missing values are counted as a separate category."
            )
        else:
            st.info("Categorical entropy analysis requires a categorical column.")

    # Group-wise Outlier Detection
    with st.expander("Group-wise Outlier Detection"):
        st.write(
            "Detect numerical outliers within each category separately. "
            "This can reveal unusual values that a whole-dataset threshold may miss."
        )
        if categorical_columns and numerical_columns:
            group_outlier_column = st.selectbox(
                "Grouping column",
                categorical_columns,
                key="group_outlier_category"
            )
            group_outlier_metric = st.selectbox(
                "Numerical column to inspect",
                numerical_columns,
                key="group_outlier_metric"
            )
            group_iqr_multiplier = st.slider(
                "Within-group IQR multiplier",
                min_value=1.0,
                max_value=3.0,
                value=1.5,
                step=0.1,
                key="group_outlier_iqr_multiplier"
            )
            minimum_group_size = st.number_input(
                "Minimum valid values per group",
                min_value=4,
                max_value=max(4, len(df)),
                value=min(10, max(4, len(df))),
                step=1,
                key="group_outlier_minimum_size"
            )

            group_work = df[[group_outlier_column, group_outlier_metric]].copy()
            group_work[group_outlier_metric] = pd.to_numeric(
                group_work[group_outlier_metric], errors="coerce"
            )
            group_work["_group_label"] = (
                group_work[group_outlier_column]
                .astype("object")
                .where(group_work[group_outlier_column].notna(), "(Missing)")
                .astype(str)
            )
            group_outlier_mask = pd.Series(False, index=df.index)
            group_outlier_rows = []

            for group_label, group_data in group_work.groupby(
                "_group_label", sort=False, dropna=False
            ):
                values = group_data[group_outlier_metric].dropna()
                if len(values) < int(minimum_group_size):
                    continue
                q1 = float(values.quantile(0.25))
                q3 = float(values.quantile(0.75))
                iqr = q3 - q1
                lower = q1 - group_iqr_multiplier * iqr
                upper = q3 + group_iqr_multiplier * iqr
                group_mask = (
                    (group_work.loc[group_data.index, group_outlier_metric] < lower)
                    | (group_work.loc[group_data.index, group_outlier_metric] > upper)
                ).fillna(False)
                flagged_indices = group_data.index[group_mask]
                group_outlier_mask.loc[flagged_indices] = True
                group_outlier_rows.append({
                    "Group": group_label,
                    "Valid Values": len(values),
                    "Lower Bound": lower,
                    "Upper Bound": upper,
                    "Outliers": int(group_mask.sum()),
                    "Outlier Percentage": float(group_mask.sum() / len(values) * 100)
                })

            if group_outlier_rows:
                group_outlier_summary = pd.DataFrame(group_outlier_rows)
                group_outlier_summary[
                    ["Lower Bound", "Upper Bound", "Outlier Percentage"]
                ] = group_outlier_summary[
                    ["Lower Bound", "Upper Bound", "Outlier Percentage"]
                ].round(3)
                flagged_group_rows = df.loc[group_outlier_mask].copy()
                metric1, metric2, metric3 = st.columns(3)
                metric1.metric("Groups analyzed", len(group_outlier_summary))
                metric2.metric("Outlier rows", len(flagged_group_rows))
                metric3.metric(
                    "Rows flagged (%)",
                    f"{len(flagged_group_rows) / len(df) * 100:.2f}%"
                )
                st.subheader("Group-level Results")
                st.dataframe(group_outlier_summary, width="stretch")
                st.subheader("Rows with Within-group Outliers")
                if flagged_group_rows.empty:
                    st.success("No within-group outliers were detected.")
                else:
                    st.dataframe(flagged_group_rows, width="stretch")
                    st.download_button(
                        "Download Within-group Outlier Rows",
                        flagged_group_rows.to_csv(index=False).encode("utf-8"),
                        "groupwise_outlier_rows.csv",
                        "text/csv",
                        key="download_groupwise_outlier_rows"
                    )
                st.download_button(
                    "Download Group-wise Outlier Summary",
                    group_outlier_summary.to_csv(index=False).encode("utf-8"),
                    "groupwise_outlier_summary.csv",
                    "text/csv",
                    key="download_groupwise_outlier_summary"
                )
            else:
                st.info(
                    "No groups met the minimum valid-value requirement. "
                    "Try lowering the minimum group size."
                )
        else:
            st.info(
                "Group-wise outlier detection requires one categorical "
                "and one numerical column."
            )

    # Permutation Test for Numerical Correlation
    with st.expander("Permutation Test for Numerical Correlation"):
        st.write(
            "Estimate whether the observed Pearson or Spearman correlation "
            "is stronger than would commonly occur after randomly pairing values."
        )
        if len(numerical_columns) >= 2:
            correlation_col1, correlation_col2 = st.columns(2)
            with correlation_col1:
                permutation_x = st.selectbox(
                    "First numerical column",
                    numerical_columns,
                    key="correlation_permutation_x"
                )
            with correlation_col2:
                permutation_y_options = [
                    col for col in numerical_columns if col != permutation_x
                ]
                permutation_y = st.selectbox(
                    "Second numerical column",
                    permutation_y_options,
                    key="correlation_permutation_y"
                )
            permutation_method = st.selectbox(
                "Correlation method",
                ["Pearson", "Spearman"],
                key="correlation_permutation_method"
            )
            permutation_iterations = st.number_input(
                "Permutation iterations",
                min_value=500,
                max_value=10000,
                value=2000,
                step=500,
                key="correlation_permutation_iterations"
            )

            paired_correlation = df[[permutation_x, permutation_y]].apply(
                pd.to_numeric, errors="coerce"
            ).replace([np.inf, -np.inf], np.nan).dropna()
            if permutation_method == "Spearman":
                x_rank = paired_correlation[permutation_x].rank(method="average").to_numpy(dtype=float)
                y_rank = paired_correlation[permutation_y].rank(method="average").to_numpy(dtype=float)
            else:
                x_rank = paired_correlation[permutation_x].to_numpy(dtype=float)
                y_rank = paired_correlation[permutation_y].to_numpy(dtype=float)

            if len(x_rank) >= 3 and np.std(x_rank) > 0 and np.std(y_rank) > 0:
                observed_r = float(np.corrcoef(x_rank, y_rank)[0, 1])
                rng = np.random.default_rng(42)
                extreme_correlations = 0
                for _ in range(int(permutation_iterations)):
                    shuffled_y = rng.permutation(y_rank)
                    permuted_r = float(np.corrcoef(x_rank, shuffled_y)[0, 1])
                    if abs(permuted_r) >= abs(observed_r):
                        extreme_correlations += 1
                permutation_p = (
                    extreme_correlations + 1
                ) / (int(permutation_iterations) + 1)

                metric1, metric2, metric3 = st.columns(3)
                metric1.metric("Observed correlation", f"{observed_r:.4f}")
                metric2.metric("Permutation p-value", f"{permutation_p:.4f}")
                metric3.metric("Paired observations", f"{len(x_rank):,}")
                if permutation_p < 0.05:
                    st.success(
                        "The observed correlation is statistically unusual "
                        "under the random-pairing null model at the 5% level."
                    )
                else:
                    st.info(
                        "The test did not find strong evidence against the "
                        "random-pairing null model at the 5% level."
                    )
                st.caption(
                    f"{permutation_method} correlation; two-sided permutation "
                    f"test with {int(permutation_iterations):,} iterations. "
                    "A small p-value does not establish causation."
                )
                st.download_button(
                    "Download Correlation Test Result",
                    pd.DataFrame([{
                        "First Column": permutation_x,
                        "Second Column": permutation_y,
                        "Method": permutation_method,
                        "Correlation": observed_r,
                        "Permutation P-value": permutation_p,
                        "Observations": len(x_rank),
                        "Permutations": int(permutation_iterations)
                    }]).to_csv(index=False).encode("utf-8"),
                    "correlation_permutation_test.csv",
                    "text/csv",
                    key="download_correlation_permutation_test"
                )
            elif len(x_rank) < 3:
                st.info("At least three complete paired observations are required.")
            else:
                st.warning(
                    "Correlation is undefined because at least one selected "
                    "column has no variation in the paired observations."
                )
        else:
            st.info("Select a dataset with at least two numerical columns.")

    # Numerical Distribution Shape Diagnostics
    with st.expander("Numerical Distribution Shape Diagnostics"):
        st.write(
            "Review distribution shape using skewness, excess kurtosis, "
            "quartiles and the Jarque-Bera normality diagnostic."
        )
        if numerical_columns:
            shape_column = st.selectbox(
                "Select a numerical column",
                numerical_columns,
                key="distribution_shape_column"
            )
            shape_values = pd.to_numeric(
                df[shape_column], errors="coerce"
            ).replace([np.inf, -np.inf], np.nan).dropna()
            if len(shape_values) >= 8 and shape_values.nunique() > 1:
                sample_size_shape = len(shape_values)
                mean_shape = float(shape_values.mean())
                std_shape = float(shape_values.std(ddof=1))
                skew_shape = float(shape_values.skew())
                excess_kurtosis = float(shape_values.kurt())
                q1_shape = float(shape_values.quantile(0.25))
                median_shape = float(shape_values.median())
                q3_shape = float(shape_values.quantile(0.75))
                iqr_shape = q3_shape - q1_shape
                mad_shape = float((shape_values - median_shape).abs().median())
                cv_shape = (
                    std_shape / abs(mean_shape) * 100
                    if mean_shape != 0 else np.nan
                )
                jb_statistic = (
                    sample_size_shape / 6
                ) * (
                    skew_shape ** 2 + (excess_kurtosis ** 2) / 4
                )
                jb_p_value = float(np.exp(-jb_statistic / 2))
                if abs(skew_shape) < 0.5:
                    skew_label = "Approximately symmetric"
                elif skew_shape >= 0.5:
                    skew_label = "Right-skewed"
                else:
                    skew_label = "Left-skewed"

                metrics_a, metrics_b, metrics_c = st.columns(3)
                metrics_a.metric("Skewness", f"{skew_shape:.4f}")
                metrics_b.metric("Excess kurtosis", f"{excess_kurtosis:.4f}")
                metrics_c.metric("Coefficient of variation", f"{cv_shape:.2f}%" if np.isfinite(cv_shape) else "Not defined")
                st.write(f"**Shape indication:** {skew_label}")
                st.write(
                    f"**Jarque-Bera statistic:** {jb_statistic:.4f}  |  "
                    f"**Approximate p-value:** {jb_p_value:.6g}"
                )
                if jb_p_value < 0.05:
                    st.warning(
                        "The Jarque-Bera diagnostic indicates a departure "
                        "from normality at the 5% level."
                    )
                else:
                    st.info(
                        "The Jarque-Bera diagnostic does not indicate a "
                        "departure from normality at the 5% level."
                    )

                shape_summary = pd.DataFrame({
                    "Metric": [
                        "Valid observations", "Mean", "Standard deviation",
                        "Minimum", "First quartile", "Median", "Third quartile",
                        "Maximum", "Interquartile range", "Median absolute deviation",
                        "Skewness", "Excess kurtosis", "Coefficient of variation (%)",
                        "Jarque-Bera statistic", "Jarque-Bera approximate p-value"
                    ],
                    "Value": [
                        sample_size_shape, mean_shape, std_shape,
                        float(shape_values.min()), q1_shape, median_shape,
                        q3_shape, float(shape_values.max()), iqr_shape,
                        mad_shape, skew_shape, excess_kurtosis,
                        cv_shape, jb_statistic, jb_p_value
                    ]
                })
                st.dataframe(shape_summary, width="stretch")

                fig, ax = plt.subplots(figsize=(chart_width, chart_height))
                ax.hist(shape_values, bins=min(40, max(10, int(np.sqrt(sample_size_shape)))))
                ax.axvline(mean_shape, linestyle="--", label="Mean")
                ax.axvline(median_shape, linestyle=":", label="Median")
                ax.set_title(f"Distribution Shape: {shape_column}")
                ax.set_xlabel(shape_column)
                ax.set_ylabel("Frequency")
                if show_grid:
                    ax.grid(axis="y", linestyle="--", alpha=0.4)
                ax.legend()
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

                st.download_button(
                    "Download Distribution Diagnostics",
                    shape_summary.to_csv(index=False).encode("utf-8"),
                    "numerical_distribution_diagnostics.csv",
                    "text/csv",
                    key="download_numerical_distribution_diagnostics"
                )
                st.caption(
                    "The Jarque-Bera p-value uses the large-sample chi-square "
                    "approximation with two degrees of freedom. With very large "
                    "datasets, small departures can become statistically significant; "
                    "interpret the result alongside the histogram and sample size."
                )
            elif len(shape_values) < 8:
                st.info("At least eight valid numerical observations are required.")
            else:
                st.info("The selected column must contain more than one distinct value.")
        else:
            st.info("Distribution diagnostics require a numerical column.")

    # Variance Inflation Factor Analysis
    with st.expander("Variance Inflation Factor (VIF) Analysis"):
        st.write(
            "Estimate how strongly each selected numerical column can be "
            "explained by the other selected columns. High VIF values can "
            "indicate multicollinearity."
        )
        if len(numerical_columns) >= 2:
            vif_columns = st.multiselect(
                "Select numerical columns for VIF analysis",
                numerical_columns,
                default=numerical_columns[:min(5, len(numerical_columns))],
                key="vif_analysis_columns"
            )
            if len(vif_columns) >= 2:
                vif_data = df[vif_columns].replace([np.inf, -np.inf], np.nan).dropna()
                if len(vif_data) > len(vif_columns) + 1:
                    vif_values = vif_data.astype(float).to_numpy()
                    vif_results = []
                    for column_index, column_name in enumerate(vif_columns):
                        target = vif_values[:, column_index]
                        predictors = np.delete(vif_values, column_index, axis=1)
                        predictors = np.column_stack(
                            [np.ones(len(predictors)), predictors]
                        )
                        coefficients = np.linalg.lstsq(
                            predictors, target, rcond=None
                        )[0]
                        predicted = predictors @ coefficients
                        total_sum_squares = float(
                            np.sum((target - target.mean()) ** 2)
                        )
                        residual_sum_squares = float(
                            np.sum((target - predicted) ** 2)
                        )
                        if total_sum_squares <= 1e-12:
                            vif_score = float("inf")
                        else:
                            r_squared = 1 - residual_sum_squares / total_sum_squares
                            vif_score = (
                                float("inf") if r_squared >= 1 - 1e-10
                                else 1 / max(1 - r_squared, 1e-10)
                            )
                        vif_results.append({
                            "Column": column_name,
                            "VIF": "Infinite" if not np.isfinite(vif_score)
                            else round(vif_score, 3),
                            "Interpretation": (
                                "Severe / perfect multicollinearity"
                                if not np.isfinite(vif_score) or vif_score >= 10
                                else "Potential multicollinearity"
                                if vif_score >= 5
                                else "Relatively low multicollinearity"
                            )
                        })
                    vif_report = pd.DataFrame(vif_results)
                    st.metric("Complete records used", len(vif_data))
                    st.dataframe(vif_report, hide_index=True, width="stretch")
                    st.download_button(
                        "Download VIF Report",
                        vif_report.to_csv(index=False).encode("utf-8"),
                        "variance_inflation_factor_report.csv",
                        "text/csv",
                        key="download_vif_report"
                    )
                    st.caption(
                        "Common screening guides treat VIF above 5 as worth "
                        "reviewing and above 10 as high. These are guidelines, "
                        "not universal decision thresholds."
                    )
                else:
                    st.info(
                        "More complete records than selected columns are needed "
                        "to estimate VIF reliably. Check missing values or select fewer columns."
                    )
            else:
                st.info("Select at least two numerical columns.")
        else:
            st.info("VIF analysis requires at least two numerical columns.")

    # Bland-Altman Agreement Analysis
    with st.expander("Bland-Altman Agreement Analysis"):
        st.write(
            "Compare two numerical measurement columns using their paired "
            "differences. This method evaluates agreement, not correlation."
        )
        if len(numerical_columns) >= 2:
            bland_col1, bland_col2 = st.columns(2)
            with bland_col1:
                bland_first = st.selectbox(
                    "First measurement column",
                    numerical_columns,
                    key="bland_altman_first"
                )
            bland_options = [
                column for column in numerical_columns if column != bland_first
            ]
            with bland_col2:
                bland_second = st.selectbox(
                    "Second measurement column",
                    bland_options,
                    key="bland_altman_second"
                )
            paired_measurements = (
                df[[bland_first, bland_second]]
                .replace([np.inf, -np.inf], np.nan)
                .dropna()
            )
            if len(paired_measurements) >= 2:
                first_measurement = paired_measurements[bland_first].astype(float)
                second_measurement = paired_measurements[bland_second].astype(float)
                pair_means = (first_measurement + second_measurement) / 2
                pair_differences = first_measurement - second_measurement
                mean_bias = float(pair_differences.mean())
                difference_sd = float(pair_differences.std(ddof=1))
                lower_agreement = mean_bias - 1.96 * difference_sd
                upper_agreement = mean_bias + 1.96 * difference_sd
                agreement_summary = pd.DataFrame({
                    "Metric": [
                        "Paired observations", "Mean difference (bias)",
                        "Standard deviation of differences",
                        "Lower 95% limits of agreement",
                        "Upper 95% limits of agreement"
                    ],
                    "Value": [
                        len(paired_measurements), mean_bias, difference_sd,
                        lower_agreement, upper_agreement
                    ]
                })
                st.dataframe(
                    agreement_summary.round(4),
                    hide_index=True,
                    width="stretch"
                )
                fig, ax = plt.subplots(figsize=(chart_width, chart_height))
                ax.scatter(pair_means, pair_differences, alpha=0.6)
                ax.axhline(mean_bias, linestyle="--", label="Mean difference")
                ax.axhline(
                    lower_agreement, linestyle=":", label="Lower 95% limit"
                )
                ax.axhline(
                    upper_agreement, linestyle=":", label="Upper 95% limit"
                )
                ax.set_xlabel("Mean of paired measurements")
                ax.set_ylabel(f"Difference ({bland_first} - {bland_second})")
                ax.set_title("Bland-Altman Agreement Plot")
                if show_grid:
                    ax.grid(linestyle="--", alpha=0.4)
                ax.legend()
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
                st.download_button(
                    "Download Agreement Summary",
                    agreement_summary.to_csv(index=False).encode("utf-8"),
                    "bland_altman_agreement_summary.csv",
                    "text/csv",
                    key="download_bland_altman_summary"
                )
                st.caption(
                    "Interpret the limits using domain-specific acceptable "
                    "differences. The usual mean ± 1.96 SD limits rely on "
                    "assumptions about the distribution of paired differences."
                )
            else:
                st.info("At least two complete paired observations are required.")
        else:
            st.info("Select a dataset with at least two numerical columns.")

    # Multi-Group Numerical Comparison
    with st.expander("Multi-Group Numerical Comparison (ANOVA)"):
        st.write(
            "Compare the mean of a numerical variable across three or more "
            "categories using a one-way ANOVA summary."
        )
        if categorical_columns and numerical_columns:
            anova_category = st.selectbox(
                "Grouping column",
                categorical_columns,
                key="multi_group_anova_category"
            )
            anova_value = st.selectbox(
                "Numerical column to compare",
                numerical_columns,
                key="multi_group_anova_value"
            )
            anova_data = df[[anova_category, anova_value]].dropna().copy()
            anova_data[anova_value] = pd.to_numeric(
                anova_data[anova_value], errors="coerce"
            )
            anova_data = anova_data.dropna()
            group_sizes = anova_data.groupby(
                anova_category, observed=True
            )[anova_value].size()
            eligible_groups = group_sizes[group_sizes >= 2].index
            anova_data = anova_data[
                anova_data[anova_category].isin(eligible_groups)
            ]
            group_count = anova_data[anova_category].nunique()
            if group_count >= 3:
                overall_mean = float(anova_data[anova_value].mean())
                between_ss = 0.0
                within_ss = 0.0
                group_rows = []
                for group_name, group_frame in anova_data.groupby(
                    anova_category, observed=True
                ):
                    group_values = group_frame[anova_value].astype(float)
                    group_mean = float(group_values.mean())
                    between_ss += len(group_values) * (group_mean - overall_mean) ** 2
                    within_ss += float(
                        ((group_values - group_mean) ** 2).sum()
                    )
                    group_rows.append({
                        "Group": str(group_name),
                        "Count": len(group_values),
                        "Mean": group_mean,
                        "Median": float(group_values.median()),
                        "Standard Deviation": float(group_values.std(ddof=1))
                    })
                total_ss = between_ss + within_ss
                df_between = group_count - 1
                df_within = len(anova_data) - group_count
                mean_square_between = between_ss / df_between
                mean_square_within = (
                    within_ss / df_within if df_within > 0 else float("nan")
                )
                f_statistic = (
                    mean_square_between / mean_square_within
                    if mean_square_within > 0 else float("inf")
                    if mean_square_between > 0 else 0.0
                )
                eta_squared = (
                    between_ss / total_ss if total_ss > 0 else 0.0
                )
                anova_metrics = pd.DataFrame({
                    "Metric": [
                        "Groups compared", "Observations used",
                        "Between-group degrees of freedom",
                        "Within-group degrees of freedom",
                        "ANOVA F statistic", "Eta-squared (effect size)"
                    ],
                    "Value": [
                        group_count, len(anova_data), df_between, df_within,
                        f_statistic, eta_squared
                    ]
                })
                st.subheader("ANOVA Summary")
                st.dataframe(
                    anova_metrics.round(4),
                    hide_index=True,
                    width="stretch"
                )
                st.subheader("Group Statistics")
                group_report = pd.DataFrame(group_rows).sort_values("Group")
                st.dataframe(
                    group_report.round(4),
                    hide_index=True,
                    width="stretch"
                )
                fig, ax = plt.subplots(figsize=(chart_width, chart_height))
                plot_groups = [
                    group_frame[anova_value].astype(float).to_numpy()
                    for _, group_frame in anova_data.groupby(
                        anova_category, observed=True
                    )
                ]
                plot_labels = [
                    str(group_name) for group_name, _ in anova_data.groupby(
                        anova_category, observed=True
                    )
                ]
                ax.boxplot(plot_groups, tick_labels=plot_labels)
                ax.set_xlabel(anova_category)
                ax.set_ylabel(anova_value)
                ax.set_title("Numerical Distribution Across Groups")
                ax.tick_params(axis="x", rotation=30)
                if show_grid:
                    ax.grid(axis="y", linestyle="--", alpha=0.4)
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
                st.download_button(
                    "Download Multi-Group Comparison",
                    group_report.to_csv(index=False).encode("utf-8"),
                    "multi_group_numerical_comparison.csv",
                    "text/csv",
                    key="download_multi_group_anova"
                )
                st.caption(
                    "This section reports the F statistic and eta-squared, "
                    "but does not calculate a p-value or establish causation. "
                    "ANOVA assumptions (including independent observations and "
                    "within-group residual behaviour) should be checked separately."
                )
            else:
                st.info(
                    "At least three groups with two or more valid observations "
                    "each are required for this comparison."
                )
        else:
            st.info(
                "This analysis requires at least one categorical and one numerical column."
            )

    # Numerical Covariance Matrix Analysis
    with st.expander("Numerical Covariance Matrix Analysis"):
        st.write(
            "Calculate covariance between selected numerical columns. "
            "Unlike correlation, covariance retains the variables' measurement scales."
        )
        if len(numerical_columns) >= 2:
            covariance_columns = st.multiselect(
                "Select numerical columns",
                numerical_columns,
                default=numerical_columns[:min(8, len(numerical_columns))],
                key="covariance_analysis_columns"
            )
            if len(covariance_columns) >= 2:
                covariance_data = (
                    df[covariance_columns]
                    .replace([np.inf, -np.inf], np.nan)
                )
                covariance_matrix = covariance_data.cov()
                st.subheader("Covariance Matrix")
                st.dataframe(covariance_matrix.round(4), width="stretch")
                fig, ax = plt.subplots(
                    figsize=(chart_width, chart_height)
                )
                image = ax.imshow(covariance_matrix, aspect="auto")
                ax.set_xticks(range(len(covariance_columns)))
                ax.set_yticks(range(len(covariance_columns)))
                ax.set_xticklabels(
                    covariance_columns, rotation=45, ha="right"
                )
                ax.set_yticklabels(covariance_columns)
                ax.set_title("Numerical Covariance Heatmap")
                fig.colorbar(image, ax=ax, label="Covariance")
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
                st.download_button(
                    "Download Covariance Matrix",
                    covariance_matrix.to_csv().encode("utf-8"),
                    "numerical_covariance_matrix.csv",
                    "text/csv",
                    key="download_covariance_matrix"
                )
                st.caption(
                    "Covariance magnitude depends on the units and scales of "
                    "the selected columns. Use correlation when a scale-free "
                    "measure of linear association is needed."
                )
            else:
                st.info("Select at least two numerical columns.")
        else:
            st.info("Covariance analysis requires at least two numerical columns.")


    # Principal Component Analysis (PCA)
    with st.expander("Principal Component Analysis (PCA)"):
        st.write(
            "Reduce a selected set of numerical columns into a smaller number "
            "of components. The selected data is standardized before PCA."
        )
        if len(numerical_columns) >= 2 and len(df) >= 3:
            pca_columns = st.multiselect(
                "Select numerical columns for PCA",
                numerical_columns,
                default=numerical_columns[:min(6, len(numerical_columns))],
                key="pca_analysis_columns"
            )
            if len(pca_columns) >= 2:
                pca_data = (
                    df[pca_columns].replace([np.inf, -np.inf], np.nan)
                )
                pca_data = pca_data.fillna(pca_data.mean())
                usable = pca_data.loc[:, pca_data.nunique(dropna=True) > 1]
                if usable.shape[1] < 2:
                    st.warning("Choose at least two columns with varying values.")
                elif len(usable) < 3:
                    st.warning("At least three usable rows are required.")
                else:
                    means = usable.mean()
                    stds = usable.std(ddof=0).replace(0, np.nan)
                    standardized = ((usable - means) / stds).fillna(0)
                    _, singular_values, components = np.linalg.svd(
                        standardized.to_numpy(), full_matrices=False
                    )
                    explained = (singular_values ** 2) / max(
                        len(standardized) - 1, 1
                    )
                    explained_ratio = explained / explained.sum()
                    component_count = min(
                        len(explained_ratio),
                        max(2, min(5, len(explained_ratio)))
                    )
                    component_names = [
                        f"PC{i + 1}" for i in range(component_count)
                    ]
                    scores = standardized.to_numpy() @ components[:component_count].T
                    score_df = pd.DataFrame(
                        scores, columns=component_names, index=usable.index
                    )
                    variance_df = pd.DataFrame({
                        "Component": [
                            f"PC{i + 1}" for i in range(len(explained_ratio))
                        ],
                        "Explained Variance (%)": (
                            explained_ratio * 100
                        ).round(2),
                        "Cumulative Variance (%)": (
                            np.cumsum(explained_ratio) * 100
                        ).round(2)
                    })
                    st.subheader("Explained Variance")
                    st.dataframe(variance_df, hide_index=True, width="stretch")
                    st.bar_chart(
                        variance_df.set_index("Component")[
                            "Explained Variance (%)"
                        ]
                    )
                    st.subheader("Principal Component Scores")
                    st.dataframe(score_df.head(50), width="stretch")
                    st.download_button(
                        "Download PCA Scores",
                        score_df.to_csv(index=False).encode("utf-8"),
                        "pca_component_scores.csv",
                        "text/csv",
                        key="download_pca_scores"
                    )
                    st.caption(
                        "Missing values are replaced with each selected column's "
                        "mean before standardization. PCA is sensitive to scaling "
                        "and does not by itself establish meaningful groups."
                    )
            else:
                st.info("Select at least two numerical columns.")
        else:
            st.info("PCA requires at least two numerical columns and three rows.")



    # Cramer's V Categorical Association Matrix
    with st.expander("Cramer's V Categorical Association Matrix"):
        st.write(
            "Measure the strength of association between pairs of categorical "
            "columns. Values range from 0 (no association) to 1 (strong association)."
        )
        if len(categorical_columns) >= 2:
            cramers_columns = st.multiselect(
                "Select categorical columns",
                categorical_columns,
                default=categorical_columns[:min(8, len(categorical_columns))],
                key="cramers_v_columns"
            )
            if len(cramers_columns) >= 2:
                cramers_matrix = pd.DataFrame(
                    np.nan, index=cramers_columns, columns=cramers_columns
                )
                for column in cramers_columns:
                    cramers_matrix.loc[column, column] = 1.0
                for i, first in enumerate(cramers_columns):
                    for second in cramers_columns[i + 1:]:
                        pair = df[[first, second]].dropna()
                        table = pd.crosstab(pair[first], pair[second])
                        n = int(table.to_numpy().sum())
                        if n > 1 and min(table.shape) > 1:
                            observed = table.to_numpy(dtype=float)
                            expected = (
                                observed.sum(axis=1, keepdims=True)
                                @ observed.sum(axis=0, keepdims=True)
                            ) / n
                            valid = expected > 0
                            chi_square = (
                                ((observed - expected) ** 2 / np.where(
                                    valid, expected, 1
                                ))[valid].sum()
                            )
                            phi2 = chi_square / n
                            rows, cols = table.shape
                            correction = (
                                (cols - 1) * (rows - 1)
                            ) / max(n - 1, 1)
                            phi2_corrected = max(
                                0.0, phi2 - correction
                            )
                            rows_corrected = rows - (
                                (rows - 1) ** 2 / max(n - 1, 1)
                            )
                            cols_corrected = cols - (
                                (cols - 1) ** 2 / max(n - 1, 1)
                            )
                            denominator = min(
                                cols_corrected - 1,
                                rows_corrected - 1
                            )
                            value = (
                                np.sqrt(phi2_corrected / denominator)
                                if denominator > 0 else np.nan
                            )
                        else:
                            value = np.nan
                        cramers_matrix.loc[first, second] = value
                        cramers_matrix.loc[second, first] = value
                st.subheader("Cramer's V Matrix")
                st.dataframe(cramers_matrix.round(3), width="stretch")
                fig, ax = plt.subplots(figsize=(chart_width, chart_height))
                image = ax.imshow(
                    cramers_matrix.to_numpy(dtype=float),
                    vmin=0, vmax=1, aspect="auto"
                )
                ax.set_xticks(range(len(cramers_columns)))
                ax.set_yticks(range(len(cramers_columns)))
                ax.set_xticklabels(cramers_columns, rotation=45, ha="right")
                ax.set_yticklabels(cramers_columns)
                ax.set_title("Cramer's V Association Heatmap")
                fig.colorbar(image, ax=ax, label="Cramer's V")
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
                st.download_button(
                    "Download Cramer's V Matrix",
                    cramers_matrix.to_csv().encode("utf-8"),
                    "cramers_v_matrix.csv",
                    "text/csv",
                    key="download_cramers_v_matrix"
                )
                st.caption(
                    "This is an association measure, not evidence of causation. "
                    "Pairs with too few valid categories are shown as unavailable."
                )
            else:
                st.info("Select at least two categorical columns.")
        else:
            st.info("At least two categorical columns are required.")



    # Time Series Autocorrelation Analysis
    with st.expander("Time Series Autocorrelation Analysis"):
        st.write(
            "Check whether a numerical series is related to its earlier values. "
            "The calculation follows the current row order."
        )
        if numerical_columns and len(df) >= 4:
            autocorr_column = st.selectbox(
                "Select a numerical time series column",
                numerical_columns,
                key="autocorrelation_column"
            )
            max_lag = min(30, len(df) - 2)
            autocorr_lag = st.slider(
                "Maximum lag",
                min_value=1,
                max_value=max_lag,
                value=min(10, max_lag),
                key="autocorrelation_max_lag"
            )
            series = (
                pd.to_numeric(df[autocorr_column], errors="coerce")
                .replace([np.inf, -np.inf], np.nan)
                .dropna()
                .reset_index(drop=True)
            )
            if len(series) >= autocorr_lag + 2 and series.nunique() > 1:
                autocorr_values = [
                    series.autocorr(lag=lag)
                    for lag in range(1, autocorr_lag + 1)
                ]
                autocorr_df = pd.DataFrame({
                    "Lag": list(range(1, autocorr_lag + 1)),
                    "Autocorrelation": autocorr_values
                })
                st.dataframe(
                    autocorr_df.round(4), hide_index=True, width="stretch"
                )
                st.bar_chart(
                    autocorr_df.set_index("Lag")["Autocorrelation"]
                )
                st.download_button(
                    "Download Autocorrelation Results",
                    autocorr_df.to_csv(index=False).encode("utf-8"),
                    "time_series_autocorrelation.csv",
                    "text/csv",
                    key="download_autocorrelation"
                )
                st.caption(
                    "Sort rows into chronological order before analysis when "
                    "needed. Missing observations are dropped, so lag steps "
                    "refer to the remaining sequence rather than elapsed time."
                )
            else:
                st.warning(
                    "Not enough valid, varying observations for the selected lag."
                )
        else:
            st.info(
                "Autocorrelation requires a numerical column and at least four rows."
            )



    # Partial Correlation Analysis
    with st.expander("Partial Correlation Analysis"):
        st.write(
            "Estimate the linear relationship between two numerical variables "
            "after accounting for selected control variables."
        )
        if len(numerical_columns) >= 3:
            partial_pair = st.multiselect(
                "Select the two variables to compare",
                numerical_columns,
                max_selections=2,
                key="partial_correlation_pair"
            )
            control_candidates = [
                column for column in numerical_columns
                if column not in partial_pair
            ]
            partial_controls = st.multiselect(
                "Select control variables",
                control_candidates,
                key="partial_correlation_controls"
            )
            if len(partial_pair) == 2 and partial_controls:
                selected = partial_pair + partial_controls
                partial_data = (
                    df[selected].replace([np.inf, -np.inf], np.nan).dropna()
                )
                if len(partial_data) > len(partial_controls) + 2:
                    x = partial_data[partial_pair[0]].to_numpy(dtype=float)
                    y = partial_data[partial_pair[1]].to_numpy(dtype=float)
                    controls = partial_data[partial_controls].to_numpy(dtype=float)
                    design = np.column_stack([
                        np.ones(len(controls)), controls
                    ])
                    residual_x = x - design @ np.linalg.lstsq(
                        design, x, rcond=None
                    )[0]
                    residual_y = y - design @ np.linalg.lstsq(
                        design, y, rcond=None
                    )[0]
                    if np.std(residual_x) > 0 and np.std(residual_y) > 0:
                        partial_value = float(np.corrcoef(
                            residual_x, residual_y
                        )[0, 1])
                        result = pd.DataFrame({
                            "Measure": [
                                "Partial correlation",
                                "Complete paired rows",
                                "Control variables"
                            ],
                            "Result": [
                                round(partial_value, 4),
                                len(partial_data),
                                ", ".join(partial_controls)
                            ]
                        })
                        st.subheader("Partial Correlation Result")
                        st.dataframe(result, hide_index=True, width="stretch")
                        st.download_button(
                            "Download Partial Correlation Result",
                            result.to_csv(index=False).encode("utf-8"),
                            "partial_correlation_result.csv",
                            "text/csv",
                            key="download_partial_correlation"
                        )
                        st.caption(
                            "This uses linear least-squares residualization and "
                            "complete rows only. It measures adjusted linear "
                            "association, not causation; results can be unstable "
                            "with highly collinear controls or small samples."
                        )
                    else:
                        st.warning(
                            "The selected variables have no remaining variation "
                            "after controlling for the selected columns."
                        )
                else:
                    st.warning(
                        "There are too few complete rows for the number of "
                        "selected control variables."
                    )
            else:
                st.info(
                    "Choose exactly two comparison variables and at least one control variable."
                )
        else:
            st.info(
                "Partial correlation requires at least three numerical columns."
            )


    # Benford's Law Analysis
    with st.expander("Benford's Law Analysis"):
        st.write(
            "Compare the leading-digit distribution of a numerical column with "
            "Benford's Law. This is an exploratory check, not proof of fraud or error."
        )
        if numerical_columns:
            benford_column = st.selectbox(
                "Select numerical column",
                numerical_columns,
                key="benford_law_column"
            )
            benford_values = pd.to_numeric(
                df[benford_column], errors="coerce"
            ).dropna().to_numpy(dtype=float)
            benford_values = np.abs(benford_values[np.isfinite(benford_values)])
            benford_values = benford_values[benford_values > 0]
            if len(benford_values) >= 20:
                leading_digits = np.floor(
                    benford_values / (10 ** np.floor(np.log10(benford_values)))
                ).astype(int)
                observed_counts = pd.Series(leading_digits).value_counts().reindex(
                    range(1, 10), fill_value=0
                )
                observed_pct = observed_counts / len(leading_digits) * 100
                expected_pct = np.log10(1 + 1 / np.arange(1, 10)) * 100
                benford_result = pd.DataFrame({
                    "Leading Digit": range(1, 10),
                    "Observed Count": observed_counts.to_numpy(),
                    "Observed (%)": observed_pct.to_numpy().round(2),
                    "Expected (%)": expected_pct.round(2),
                    "Difference (percentage points)": (
                        observed_pct.to_numpy() - expected_pct
                    ).round(2)
                })
                mad = float(np.mean(np.abs(
                    observed_pct.to_numpy() / 100 - expected_pct / 100
                )))
                metric1, metric2 = st.columns(2)
                metric1.metric("Positive non-zero values", len(leading_digits))
                metric2.metric("Mean Absolute Deviation", f"{mad:.4f}")
                st.dataframe(benford_result, hide_index=True, width="stretch")
                chart_data = benford_result.set_index("Leading Digit")[[
                    "Observed (%)", "Expected (%)"
                ]]
                st.bar_chart(chart_data)
                st.download_button(
                    "Download Benford's Law Analysis",
                    benford_result.to_csv(index=False).encode("utf-8"),
                    "benford_law_analysis.csv",
                    "text/csv",
                    key="download_benford_law_analysis"
                )
                st.caption(
                    "Benford's Law is most appropriate for naturally occurring "
                    "values spanning several orders of magnitude. It may not fit "
                    "assigned IDs, bounded measurements, prices, or small samples. "
                    "A deviation alone does not establish wrongdoing."
                )
            else:
                st.info(
                    "At least 20 positive, non-zero numerical values are needed "
                    "for this exploratory comparison."
                )
        else:
            st.info("No numerical columns are available for Benford's Law analysis.")


    # Simple Linear Regression Analysis
    with st.expander("Simple Linear Regression Analysis"):
        st.write(
            "Fit a straight-line model between two numerical columns and "
            "inspect its fit statistics and residuals."
        )
        if len(numerical_columns) >= 2:
            regression_col1, regression_col2 = st.columns(2)
            with regression_col1:
                regression_x = st.selectbox(
                    "Select predictor (X) column",
                    numerical_columns,
                    key="linear_regression_x"
                )
            regression_y_options = [
                column for column in numerical_columns
                if column != regression_x
            ]
            with regression_col2:
                regression_y = st.selectbox(
                    "Select outcome (Y) column",
                    regression_y_options,
                    key="linear_regression_y"
                )

            regression_data = df[[regression_x, regression_y]].apply(
                pd.to_numeric, errors="coerce"
            ).replace([np.inf, -np.inf], np.nan).dropna()

            if len(regression_data) >= 3:
                x_values = regression_data[regression_x].to_numpy(dtype=float)
                y_values = regression_data[regression_y].to_numpy(dtype=float)

                if np.unique(x_values).size >= 2:
                    slope, intercept = np.polyfit(x_values, y_values, 1)
                    predicted_values = slope * x_values + intercept
                    residuals = y_values - predicted_values

                    residual_sum_squares = float(np.sum(residuals ** 2))
                    total_sum_squares = float(
                        np.sum((y_values - np.mean(y_values)) ** 2)
                    )
                    r_squared = (
                        1 - residual_sum_squares / total_sum_squares
                        if total_sum_squares > 0 else np.nan
                    )
                    rmse = float(np.sqrt(np.mean(residuals ** 2)))
                    mae = float(np.mean(np.abs(residuals)))

                    metric1, metric2, metric3, metric4 = st.columns(4)
                    metric1.metric(
                        "R-squared",
                        f"{r_squared:.4f}" if np.isfinite(r_squared) else "N/A"
                    )
                    metric2.metric("RMSE", f"{rmse:.4f}")
                    metric3.metric("MAE", f"{mae:.4f}")
                    metric4.metric("Records Used", len(regression_data))

                    st.write(
                        f"**Regression equation:** "
                        f"`{regression_y} = {slope:.6g} × {regression_x} "
                        f"+ {intercept:.6g}`"
                    )

                    coefficient_table = pd.DataFrame({
                        "Model Component": ["Slope", "Intercept", "R-squared", "RMSE", "MAE"],
                        "Value": [slope, intercept, r_squared, rmse, mae]
                    })
                    st.dataframe(
                        coefficient_table, hide_index=True, width="stretch"
                    )

                    plot_order = np.argsort(x_values)
                    fig, ax = plt.subplots(
                        figsize=(chart_width, chart_height)
                    )
                    ax.scatter(
                        x_values, y_values, alpha=0.6, label="Observed values"
                    )
                    ax.plot(
                        x_values[plot_order],
                        predicted_values[plot_order],
                        linestyle="--",
                        label="Fitted regression line"
                    )
                    ax.set_xlabel(regression_x)
                    ax.set_ylabel(regression_y)
                    ax.set_title("Simple Linear Regression")
                    ax.legend()
                    if show_grid:
                        ax.grid(linestyle="--", alpha=0.4)
                    fig.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)

                    fig, ax = plt.subplots(
                        figsize=(chart_width, chart_height)
                    )
                    ax.scatter(predicted_values, residuals, alpha=0.6)
                    ax.axhline(0, linestyle="--")
                    ax.set_xlabel("Predicted values")
                    ax.set_ylabel("Residuals")
                    ax.set_title("Regression Residual Plot")
                    if show_grid:
                        ax.grid(linestyle="--", alpha=0.4)
                    fig.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)

                    regression_output = pd.DataFrame({
                        "Observed X": x_values,
                        "Observed Y": y_values,
                        "Predicted Y": predicted_values,
                        "Residual": residuals
                    }, index=regression_data.index)
                    regression_output.index.name = "Original Row Index"

                    st.subheader("Predictions and Residuals")
                    st.dataframe(
                        regression_output.head(50), width="stretch"
                    )
                    st.download_button(
                        "Download Regression Results",
                        regression_output.to_csv().encode("utf-8"),
                        "linear_regression_results.csv",
                        "text/csv",
                        key="download_linear_regression_results"
                    )
                    st.caption(
                        "This is a descriptive linear fit, not proof of causation. "
                        "Check the residual plot and domain context before using "
                        "the model for prediction or extrapolation."
                    )
                else:
                    st.warning(
                        "The selected predictor column must contain at least "
                        "two distinct numerical values."
                    )
            else:
                st.info(
                    "At least three complete, finite paired numerical records "
                    "are required."
                )
        else:
            st.info(
                "Simple linear regression requires at least two numerical columns."
            )


    # Multiple Linear Regression Analysis
    with st.expander("Multiple Linear Regression Analysis"):
        st.write(
            "Model one numerical target using multiple numerical predictor "
            "columns. The model is fitted with ordinary least squares."
        )
        if len(numerical_columns) >= 2:
            mlr_target = st.selectbox(
                "Select target (Y) column",
                numerical_columns,
                key="multiple_regression_target"
            )
            mlr_predictor_options = [
                column for column in numerical_columns if column != mlr_target
            ]
            mlr_predictors = st.multiselect(
                "Select predictor columns (X)",
                mlr_predictor_options,
                default=mlr_predictor_options[:min(2, len(mlr_predictor_options))],
                key="multiple_regression_predictors"
            )

            if mlr_predictors:
                mlr_data = df[mlr_predictors + [mlr_target]].replace(
                    [np.inf, -np.inf], np.nan
                ).dropna()
                mlr_x = mlr_data[mlr_predictors].to_numpy(dtype=float)
                mlr_y = mlr_data[mlr_target].to_numpy(dtype=float)
                mlr_design = np.column_stack([
                    np.ones(len(mlr_x)), mlr_x
                ])
                required_rows = len(mlr_predictors) + 2

                if len(mlr_data) >= required_rows:
                    if np.linalg.matrix_rank(mlr_design) == mlr_design.shape[1]:
                        mlr_coefficients, _, _, _ = np.linalg.lstsq(
                            mlr_design, mlr_y, rcond=None
                        )
                        mlr_predictions = mlr_design @ mlr_coefficients
                        mlr_residuals = mlr_y - mlr_predictions
                        mlr_sse = float(np.sum(mlr_residuals ** 2))
                        mlr_sst = float(np.sum((mlr_y - np.mean(mlr_y)) ** 2))
                        mlr_r2 = (
                            1 - mlr_sse / mlr_sst if mlr_sst > 0 else np.nan
                        )
                        mlr_rmse = float(np.sqrt(np.mean(mlr_residuals ** 2)))
                        mlr_mae = float(np.mean(np.abs(mlr_residuals)))
                        mlr_adjusted_r2 = (
                            1 - (1 - mlr_r2) * (len(mlr_y) - 1)
                            / (len(mlr_y) - len(mlr_predictors) - 1)
                            if np.isfinite(mlr_r2)
                            and len(mlr_y) > len(mlr_predictors) + 1
                            else np.nan
                        )

                        metric1, metric2, metric3, metric4 = st.columns(4)
                        metric1.metric(
                            "R-squared",
                            f"{mlr_r2:.4f}" if np.isfinite(mlr_r2) else "Not defined"
                        )
                        metric2.metric(
                            "Adjusted R-squared",
                            f"{mlr_adjusted_r2:.4f}"
                            if np.isfinite(mlr_adjusted_r2) else "Not defined"
                        )
                        metric3.metric("RMSE", f"{mlr_rmse:.4f}")
                        metric4.metric("MAE", f"{mlr_mae:.4f}")

                        mlr_coefficient_table = pd.DataFrame({
                            "Term": ["Intercept"] + mlr_predictors,
                            "Coefficient": mlr_coefficients
                        })
                        st.subheader("Model Coefficients")
                        st.dataframe(mlr_coefficient_table, width="stretch")
                        st.write(
                            f"Complete records used: {len(mlr_data)}; "
                            f"predictors: {len(mlr_predictors)}."
                        )

                        plot_col1, plot_col2 = st.columns(2)
                        with plot_col1:
                            fig, ax = plt.subplots()
                            ax.scatter(mlr_y, mlr_predictions, alpha=0.7)
                            lower = min(float(np.min(mlr_y)), float(np.min(mlr_predictions)))
                            upper = max(float(np.max(mlr_y)), float(np.max(mlr_predictions)))
                            ax.plot([lower, upper], [lower, upper], linestyle="--")
                            ax.set_xlabel("Observed values")
                            ax.set_ylabel("Predicted values")
                            ax.set_title("Observed vs Predicted")
                            st.pyplot(fig)
                            plt.close(fig)
                        with plot_col2:
                            fig, ax = plt.subplots()
                            ax.scatter(mlr_predictions, mlr_residuals, alpha=0.7)
                            ax.axhline(0, linestyle="--")
                            ax.set_xlabel("Predicted values")
                            ax.set_ylabel("Residuals")
                            ax.set_title("Residual Plot")
                            st.pyplot(fig)
                            plt.close(fig)

                        mlr_results = mlr_data.copy()
                        mlr_results["Predicted " + str(mlr_target)] = mlr_predictions
                        mlr_results["Residual"] = mlr_residuals
                        st.subheader("Prediction Results")
                        st.dataframe(mlr_results.head(50), width="stretch")
                        st.download_button(
                            "Download Multiple Regression Results",
                            mlr_results.to_csv().encode("utf-8"),
                            "multiple_linear_regression_results.csv",
                            "text/csv",
                            key="download_multiple_linear_regression_results"
                        )
                        st.caption(
                            "This model describes linear relationships in the selected "
                            "data; it does not establish causation. Correlated predictors, "
                            "outliers and non-linear patterns can affect the results."
                        )
                    else:
                        st.warning(
                            "The selected predictors are linearly dependent or "
                            "redundant. Remove one or more predictors and try again."
                        )
                else:
                    st.info(
                        f"At least {required_rows} complete records are required "
                        "for the selected number of predictors."
                    )
            else:
                st.info("Select at least one predictor column.")
        else:
            st.info(
                "Multiple linear regression requires at least two numerical columns."
            )


    # Polynomial Regression Analysis
    with st.expander("Polynomial Regression Analysis"):
        st.write(
            "Fit a polynomial curve between two numerical columns to explore "
            "a curved relationship that a straight-line model may not capture."
        )
        if len(numerical_columns) >= 2:
            poly_x_col = st.selectbox(
                "Select predictor (X) column",
                numerical_columns,
                key="polynomial_regression_x"
            )
            poly_y_options = [
                column for column in numerical_columns if column != poly_x_col
            ]
            poly_y_col = st.selectbox(
                "Select outcome (Y) column",
                poly_y_options,
                key="polynomial_regression_y"
            )
            poly_degree = st.slider(
                "Polynomial degree",
                min_value=2,
                max_value=5,
                value=2,
                key="polynomial_regression_degree"
            )
            poly_data = df[[poly_x_col, poly_y_col]].replace(
                [np.inf, -np.inf], np.nan
            ).dropna()
            poly_x = poly_data[poly_x_col].to_numpy(dtype=float)
            poly_y = poly_data[poly_y_col].to_numpy(dtype=float)

            if len(poly_data) >= poly_degree + 1:
                if np.unique(poly_x).size >= poly_degree + 1:
                    poly_design = np.vander(poly_x, N=poly_degree + 1, increasing=True)
                    if np.linalg.matrix_rank(poly_design) == poly_design.shape[1]:
                        poly_coefficients, _, _, _ = np.linalg.lstsq(
                            poly_design, poly_y, rcond=None
                        )
                        poly_predictions = poly_design @ poly_coefficients
                        poly_residuals = poly_y - poly_predictions
                        poly_sse = float(np.sum(poly_residuals ** 2))
                        poly_sst = float(np.sum((poly_y - np.mean(poly_y)) ** 2))
                        poly_r2 = (
                            1 - poly_sse / poly_sst if poly_sst > 0 else np.nan
                        )
                        poly_rmse = float(np.sqrt(np.mean(poly_residuals ** 2)))
                        poly_mae = float(np.mean(np.abs(poly_residuals)))

                        metric1, metric2, metric3 = st.columns(3)
                        metric1.metric(
                            "R-squared",
                            f"{poly_r2:.4f}" if np.isfinite(poly_r2) else "Not defined"
                        )
                        metric2.metric("RMSE", f"{poly_rmse:.4f}")
                        metric3.metric("MAE", f"{poly_mae:.4f}")

                        poly_terms = [
                            "Intercept" if power == 0 else f"X^{power}"
                            for power in range(poly_degree + 1)
                        ]
                        st.subheader("Polynomial Coefficients")
                        st.dataframe(pd.DataFrame({
                            "Term": poly_terms,
                            "Coefficient": poly_coefficients
                        }), width="stretch")

                        poly_order = np.argsort(poly_x)
                        fig, ax = plt.subplots()
                        ax.scatter(poly_x, poly_y, alpha=0.65, label="Observed")
                        ax.plot(
                            poly_x[poly_order], poly_predictions[poly_order],
                            label="Polynomial fit"
                        )
                        ax.set_xlabel(str(poly_x_col))
                        ax.set_ylabel(str(poly_y_col))
                        ax.set_title(f"Polynomial Regression (Degree {poly_degree})")
                        ax.legend()
                        st.pyplot(fig)
                        plt.close(fig)

                        fig, ax = plt.subplots()
                        ax.scatter(poly_predictions, poly_residuals, alpha=0.7)
                        ax.axhline(0, linestyle="--")
                        ax.set_xlabel("Predicted values")
                        ax.set_ylabel("Residuals")
                        ax.set_title("Polynomial Regression Residuals")
                        st.pyplot(fig)
                        plt.close(fig)

                        poly_results = poly_data.copy()
                        poly_results["Predicted " + str(poly_y_col)] = poly_predictions
                        poly_results["Residual"] = poly_residuals
                        st.subheader("Prediction Results")
                        st.dataframe(poly_results.head(50), width="stretch")
                        st.download_button(
                            "Download Polynomial Regression Results",
                            poly_results.to_csv().encode("utf-8"),
                            "polynomial_regression_results.csv",
                            "text/csv",
                            key="download_polynomial_regression_results"
                        )
                        st.caption(
                            "A higher polynomial degree can fit the sample more closely "
                            "but may overfit. Compare degrees and validate on separate "
                            "data before relying on predictions. This fit does not "
                            "establish causation."
                        )
                    else:
                        st.warning(
                            "The selected X values do not provide enough independent "
                            "information for this polynomial degree. Try a lower degree."
                        )
                else:
                    st.info(
                        f"At least {poly_degree + 1} distinct X values are required "
                        "for the selected polynomial degree."
                    )
            else:
                st.info(
                    f"At least {poly_degree + 1} complete paired records are required."
                )
        else:
            st.info("Polynomial regression requires at least two numerical columns.")


    st.divider()
    st.success("Dataset analysis finished.")

else:
    st.info("Upload a CSV file to get started.")


    # Spearman Rank Correlation Analysis
    with st.expander("Spearman Rank Correlation Analysis"):
        if len(numerical_columns) >= 2:
            st.write(
                "Measure monotonic relationships between numerical columns "
                "using Spearman rank correlation. Unlike Pearson correlation, "
                "this method works with ranked values and can identify "
                "monotonic relationships that are not necessarily linear."
            )

            spearman_data = (
                df[numerical_columns]
                .replace([np.inf, -np.inf], np.nan)
            )
            spearman_matrix = spearman_data.corr(method="spearman")

            st.subheader("Spearman Correlation Matrix")
            st.dataframe(spearman_matrix.round(3), width="stretch")

            valid_pairs = []
            for first_index, first_column in enumerate(numerical_columns):
                for second_column in numerical_columns[first_index + 1:]:
                    correlation_value = spearman_matrix.loc[
                        first_column, second_column
                    ]
                    if pd.notna(correlation_value):
                        valid_pairs.append({
                            "First Column": first_column,
                            "Second Column": second_column,
                            "Spearman Correlation": float(correlation_value)
                        })

            if valid_pairs:
                pair_summary = pd.DataFrame(valid_pairs)
                pair_summary["Absolute Correlation"] = (
                    pair_summary["Spearman Correlation"].abs()
                )
                pair_summary = pair_summary.sort_values(
                    "Absolute Correlation", ascending=False
                )

                st.subheader("Strongest Rank Relationships")
                st.dataframe(
                    pair_summary.drop(columns=["Absolute Correlation"]).head(20)
                    .round(3),
                    hide_index=True,
                    width="stretch"
                )

                st.download_button(
                    "Download Spearman Correlation Results",
                    pair_summary.drop(
                        columns=["Absolute Correlation"]
                    ).to_csv(index=False).encode("utf-8"),
                    "spearman_correlation_results.csv",
                    "text/csv",
                    key="download_spearman_correlation"
                )

                st.subheader("Compare Two Columns")
                pair_col1, pair_col2 = st.columns(2)

                with pair_col1:
                    spearman_x = st.selectbox(
                        "First numerical column",
                        numerical_columns,
                        key="spearman_first_column"
                    )

                spearman_y_options = [
                    column for column in numerical_columns
                    if column != spearman_x
                ]

                with pair_col2:
                    spearman_y = st.selectbox(
                        "Second numerical column",
                        spearman_y_options,
                        key="spearman_second_column"
                    )

                paired_spearman_data = (
                    spearman_data[[spearman_x, spearman_y]]
                    .dropna()
                )

                if len(paired_spearman_data) >= 2:
                    pearson_value = paired_spearman_data[spearman_x].corr(
                        paired_spearman_data[spearman_y],
                        method="pearson"
                    )
                    spearman_value = paired_spearman_data[spearman_x].corr(
                        paired_spearman_data[spearman_y],
                        method="spearman"
                    )

                    metric_col1, metric_col2, metric_col3 = st.columns(3)
                    metric_col1.metric(
                        "Spearman Correlation",
                        f"{spearman_value:.3f}"
                        if pd.notna(spearman_value) else "N/A"
                    )
                    metric_col2.metric(
                        "Pearson Correlation",
                        f"{pearson_value:.3f}"
                        if pd.notna(pearson_value) else "N/A"
                    )
                    metric_col3.metric(
                        "Paired Observations",
                        len(paired_spearman_data)
                    )

                    fig, ax = plt.subplots(
                        figsize=(chart_width, chart_height)
                    )
                    ax.scatter(
                        paired_spearman_data[spearman_x],
                        paired_spearman_data[spearman_y],
                        alpha=0.6
                    )
                    ax.set_xlabel(spearman_x)
                    ax.set_ylabel(spearman_y)
                    ax.set_title(
                        f"Rank Relationship: {spearman_x} vs {spearman_y}"
                    )
                    if show_grid:
                        ax.grid(linestyle="--", alpha=0.4)
                    fig.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)

                    st.caption(
                        "Correlation describes association, not causation. "
                        "Spearman measures monotonic association; Pearson "
                        "measures linear association. Ties and small samples "
                        "can affect interpretation."
                    )
                else:
                    st.info(
                        "At least two paired, non-missing observations are "
                        "needed to compare these columns."
                    )
            else:
                st.info(
                    "No valid pairwise numerical correlations could be calculated."
                )
        else:
            st.info(
                "At least two numerical columns are needed for Spearman "
                "rank correlation analysis."
            )


    # Jarque-Bera Normality Test
    with st.expander("Jarque-Bera Normality Test"):
        if numerical_columns:
            st.write(
                "Assess whether numerical columns are consistent with a "
                "normal distribution using skewness and excess kurtosis."
            )
            alpha = st.selectbox(
                "Significance level",
                [0.01, 0.05, 0.10],
                index=1,
                key="jarque_bera_alpha"
            )

            normality_results = []

            for column in numerical_columns:
                values = (
                    df[column]
                    .replace([np.inf, -np.inf], np.nan)
                    .dropna()
                )

                if len(values) >= 8 and values.nunique() > 1:
                    skewness = float(values.skew())
                    excess_kurtosis = float(values.kurtosis())

                    if np.isfinite(skewness) and np.isfinite(excess_kurtosis):
                        jb_statistic = (
                            len(values) / 6
                        ) * (
                            skewness ** 2
                            + (excess_kurtosis ** 2) / 4
                        )
                        p_value = math.exp(-jb_statistic / 2)

                        normality_results.append({
                            "Column": column,
                            "Valid Values": len(values),
                            "Skewness": skewness,
                            "Excess Kurtosis": excess_kurtosis,
                            "Jarque-Bera Statistic": jb_statistic,
                            "Approx. p-value": p_value,
                            "Result": (
                                "Evidence against normality"
                                if p_value < alpha
                                else "Insufficient evidence against normality"
                            )
                        })
                    else:
                        normality_results.append({
                            "Column": column,
                            "Valid Values": len(values),
                            "Skewness": np.nan,
                            "Excess Kurtosis": np.nan,
                            "Jarque-Bera Statistic": np.nan,
                            "Approx. p-value": np.nan,
                            "Result": "Could not calculate"
                        })
                else:
                    normality_results.append({
                        "Column": column,
                        "Valid Values": len(values),
                        "Skewness": np.nan,
                        "Excess Kurtosis": np.nan,
                        "Jarque-Bera Statistic": np.nan,
                        "Approx. p-value": np.nan,
                        "Result": (
                            "Needs at least 8 valid values and "
                            "more than one distinct value"
                        )
                    })

            normality_df = pd.DataFrame(normality_results)

            st.subheader("Normality Test Results")
            st.dataframe(
                normality_df.round(4),
                hide_index=True,
                width="stretch"
            )

            testable_results = normality_df[
                normality_df["Approx. p-value"].notna()
            ]

            if not testable_results.empty:
                st.subheader("Jarque-Bera Statistics")
                chart_data = testable_results.set_index("Column")[
                    "Jarque-Bera Statistic"
                ]
                st.bar_chart(chart_data)

            st.download_button(
                "Download Normality Test Report",
                normality_df.to_csv(index=False).encode("utf-8"),
                "jarque_bera_normality_report.csv",
                "text/csv",
                key="download_jarque_bera_report"
            )

            st.caption(
                "The p-value uses the large-sample chi-square approximation "
                "with 2 degrees of freedom. Small samples, outliers, and "
                "dependent observations can affect the result. A significant "
                "result indicates departure from normality; it does not "
                "identify the cause or prove that every analysis requiring "
                "normality is unsuitable."
            )
        else:
            st.info(
                "At least one numerical column is needed for the "
                "Jarque-Bera normality test."
            )

    # Chi-Square Test of Independence
    with st.expander("Chi-Square Test of Independence"):
        if len(categorical_columns) >= 2:
            st.write(
                "Test whether two categorical columns are statistically associated. "
                "The p-value is an approximation based on the chi-square distribution."
            )

            chi_col1, chi_col2 = st.columns(2)
            with chi_col1:
                chi_first = st.selectbox(
                    "First categorical column",
                    categorical_columns,
                    key="chi_square_first_column"
                )
            chi_second_options = [
                column for column in categorical_columns if column != chi_first
            ]
            with chi_col2:
                chi_second = st.selectbox(
                    "Second categorical column",
                    chi_second_options,
                    key="chi_square_second_column"
                )

            chi_data = df[[chi_first, chi_second]].copy()
            chi_data[chi_first] = chi_data[chi_first].fillna("Missing").astype(str)
            chi_data[chi_second] = chi_data[chi_second].fillna("Missing").astype(str)
            contingency_table = pd.crosstab(
                chi_data[chi_first], chi_data[chi_second]
            )

            st.subheader("Observed Frequency Table")
            st.dataframe(contingency_table, width="stretch")

            if contingency_table.shape[0] >= 2 and contingency_table.shape[1] >= 2:
                observed = contingency_table.to_numpy(dtype=float)
                row_totals = observed.sum(axis=1, keepdims=True)
                column_totals = observed.sum(axis=0, keepdims=True)
                total_observations = observed.sum()
                expected = row_totals @ column_totals / total_observations

                chi_statistic = float(
                    np.sum((observed - expected) ** 2 / expected)
                )
                degrees_freedom = int(
                    (contingency_table.shape[0] - 1)
                    * (contingency_table.shape[1] - 1)
                )

                # Wilson-Hilferty approximation to the chi-square survival probability.
                if chi_statistic <= 0:
                    approximate_p_value = 1.0
                else:
                    z_score = (
                        (chi_statistic / degrees_freedom) ** (1 / 3)
                        - (1 - 2 / (9 * degrees_freedom))
                    ) / math.sqrt(2 / (9 * degrees_freedom))
                    approximate_p_value = 0.5 * math.erfc(
                        z_score / math.sqrt(2)
                    )

                minimum_dimension = min(
                    contingency_table.shape[0] - 1,
                    contingency_table.shape[1] - 1
                )
                cramers_v = math.sqrt(
                    chi_statistic / (total_observations * minimum_dimension)
                )

                expected_table = pd.DataFrame(
                    expected,
                    index=contingency_table.index,
                    columns=contingency_table.columns
                )

                result_col1, result_col2, result_col3 = st.columns(3)
                result_col1.metric("Chi-Square Statistic", f"{chi_statistic:.4f}")
                result_col2.metric("Degrees of Freedom", degrees_freedom)
                result_col3.metric("Approx. p-value", f"{approximate_p_value:.4f}")

                st.metric("Cramer's V", f"{cramers_v:.4f}")

                significance_level = st.selectbox(
                    "Significance level",
                    [0.01, 0.05, 0.10],
                    index=1,
                    key="chi_square_significance_level"
                )
                if approximate_p_value < significance_level:
                    st.success(
                        "The result provides evidence of an association "
                        "between the selected categorical columns."
                    )
                else:
                    st.info(
                        "The result does not provide sufficient evidence of "
                        "an association at the selected significance level."
                    )

                st.subheader("Expected Frequency Table")
                st.dataframe(expected_table.round(2), width="stretch")

                low_expected_count = int((expected < 5).sum())
                if low_expected_count:
                    st.warning(
                        f"{low_expected_count} expected cell(s) are below 5. "
                        "The chi-square approximation may be unreliable when "
                        "expected frequencies are small."
                    )

                chi_report = pd.DataFrame([{
                    "First Column": chi_first,
                    "Second Column": chi_second,
                    "Observations": int(total_observations),
                    "Chi-Square Statistic": chi_statistic,
                    "Degrees of Freedom": degrees_freedom,
                    "Approx. p-value": approximate_p_value,
                    "Cramer's V": cramers_v,
                    "Significance Level": significance_level,
                    "Expected Cells Below 5": low_expected_count
                }])
                st.download_button(
                    "Download Chi-Square Test Report",
                    chi_report.to_csv(index=False).encode("utf-8"),
                    "chi_square_independence_report.csv",
                    "text/csv",
                    key="download_chi_square_report"
                )
            else:
                st.info(
                    "Both selected columns must contain at least two "
                    "distinct categories in the available records."
                )
        else:
            st.info(
                "At least two categorical columns are needed for the "
                "Chi-Square Test of Independence."
            )

    st.caption(
        "The p-value is estimated using the Wilson-Hilferty approximation "
        "to the chi-square distribution. Cramer's V describes association "
        "strength. Association does not imply causation."
    )

    # Kruskal-Wallis H Test
    with st.expander("Kruskal-Wallis H Test"):
        if numerical_columns and categorical_columns:
            st.write(
                "Compare a numerical variable across two or more independent "
                "groups using a rank-based test. This test does not require "
                "the numerical values in each group to follow a normal distribution."
            )

            kw_col1, kw_col2 = st.columns(2)
            with kw_col1:
                kw_value_column = st.selectbox(
                    "Numerical column to compare",
                    numerical_columns,
                    key="kruskal_value_column"
                )
            with kw_col2:
                kw_group_column = st.selectbox(
                    "Column defining groups",
                    categorical_columns,
                    key="kruskal_group_column"
                )

            kw_data = df[[kw_value_column, kw_group_column]].copy()
            kw_data[kw_value_column] = pd.to_numeric(
                kw_data[kw_value_column], errors="coerce"
            )
            kw_data[kw_value_column] = kw_data[kw_value_column].replace(
                [np.inf, -np.inf], np.nan
            )
            kw_data = kw_data.dropna(subset=[kw_value_column, kw_group_column])
            kw_data[kw_group_column] = kw_data[kw_group_column].astype(str)

            group_sizes = kw_data.groupby(kw_group_column)[
                kw_value_column
            ].size()
            eligible_groups = group_sizes[group_sizes >= 2].index.tolist()
            kw_data = kw_data[
                kw_data[kw_group_column].isin(eligible_groups)
            ].copy()

            if len(eligible_groups) >= 2:
                kw_data["Rank"] = kw_data[kw_value_column].rank(
                    method="average"
                )

                group_summary = (
                    kw_data.groupby(kw_group_column)[kw_value_column]
                    .agg(["count", "mean", "median", "std", "min", "max"])
                    .reset_index()
                    .rename(columns={
                        kw_group_column: "Group",
                        "count": "Count",
                        "mean": "Mean",
                        "median": "Median",
                        "std": "Standard Deviation",
                        "min": "Minimum",
                        "max": "Maximum"
                    })
                )

                total_n = len(kw_data)
                rank_sum_by_group = kw_data.groupby(kw_group_column)[
                    "Rank"
                ].sum()
                group_n = kw_data.groupby(kw_group_column)["Rank"].count()

                h_statistic = (
                    12 / (total_n * (total_n + 1))
                ) * sum(
                    (rank_sum_by_group[group] ** 2) / group_n[group]
                    for group in eligible_groups
                ) - 3 * (total_n + 1)

                tie_counts = kw_data[kw_value_column].value_counts()
                tie_sum = sum(
                    int(count) ** 3 - int(count)
                    for count in tie_counts
                )
                tie_denominator = total_n ** 3 - total_n
                tie_correction = (
                    1 - tie_sum / tie_denominator
                    if tie_denominator > 0 else 1.0
                )

                if tie_correction > 0:
                    h_statistic = max(0.0, float(h_statistic / tie_correction))
                    degrees_freedom = len(eligible_groups) - 1

                    # Wilson-Hilferty approximation to the chi-square survival probability.
                    if h_statistic <= 0:
                        approximate_p_value = 1.0
                    else:
                        z_score = (
                            (h_statistic / degrees_freedom) ** (1 / 3)
                            - (1 - 2 / (9 * degrees_freedom))
                        ) / math.sqrt(2 / (9 * degrees_freedom))
                        approximate_p_value = 0.5 * math.erfc(
                            z_score / math.sqrt(2)
                        )

                    st.subheader("Group Summary")
                    st.dataframe(
                        group_summary.round(4),
                        hide_index=True,
                        width="stretch"
                    )

                    result_col1, result_col2, result_col3 = st.columns(3)
                    result_col1.metric("H Statistic", f"{h_statistic:.4f}")
                    result_col2.metric("Degrees of Freedom", degrees_freedom)
                    result_col3.metric("Approx. p-value", f"{approximate_p_value:.4f}")

                    kw_alpha = st.selectbox(
                        "Significance level",
                        [0.01, 0.05, 0.10],
                        index=1,
                        key="kruskal_significance_level"
                    )
                    if approximate_p_value < kw_alpha:
                        st.success(
                            "At least one group differs in its value "
                            "distribution at the selected significance level."
                        )
                    else:
                        st.info(
                            "The test does not provide sufficient evidence "
                            "of a difference between the group distributions "
                            "at the selected significance level."
                        )

                    fig, ax = plt.subplots(
                        figsize=(chart_width, chart_height)
                    )
                    plot_groups = [
                        kw_data.loc[
                            kw_data[kw_group_column] == group,
                            kw_value_column
                        ].to_numpy()
                        for group in eligible_groups
                    ]
                    ax.boxplot(plot_groups, tick_labels=eligible_groups)
                    ax.set_title(f"{kw_value_column} by {kw_group_column}")
                    ax.set_xlabel(kw_group_column)
                    ax.set_ylabel(kw_value_column)
                    ax.tick_params(axis="x", rotation=30)
                    if show_grid:
                        ax.grid(axis="y", linestyle="--", alpha=0.4)
                    fig.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)

                    kw_report = pd.DataFrame([{
                        "Numerical Column": kw_value_column,
                        "Group Column": kw_group_column,
                        "Groups Compared": len(eligible_groups),
                        "Valid Observations": total_n,
                        "H Statistic": h_statistic,
                        "Degrees of Freedom": degrees_freedom,
                        "Approx. p-value": approximate_p_value,
                        "Significance Level": kw_alpha,
                        "Tie Correction Factor": tie_correction
                    }])
                    st.download_button(
                        "Download Kruskal-Wallis Test Report",
                        kw_report.to_csv(index=False).encode("utf-8"),
                        "kruskal_wallis_test_report.csv",
                        "text/csv",
                        key="download_kruskal_wallis_report"
                    )
                else:
                    st.info(
                        "All included numerical values are identical, so "
                        "the Kruskal-Wallis statistic cannot be calculated."
                    )
            else:
                st.info(
                    "At least two groups with two or more valid numerical "
                    "observations each are required."
                )
        else:
            st.info(
                "The Kruskal-Wallis test requires at least one numerical "
                "column and one categorical column."
            )

    st.caption(
        "The p-value uses a Wilson-Hilferty approximation to the chi-square "
        "distribution. A significant result indicates that at least one "
        "group distribution differs; it does not identify which groups differ. "
        "The test assumes independent observations."
    )


    # Mann-Whitney U Test
    with st.expander("Mann-Whitney U Test"):
        if numerical_columns and categorical_columns:
            st.write(
                "Compare a numerical variable between two independent groups "
                "using ranks. This is a non-parametric alternative to a two-sample t-test."
            )
            col1, col2 = st.columns(2)
            with col1:
                mw_value_column = st.selectbox(
                    "Numerical column", numerical_columns,
                    key="mann_whitney_value_column"
                )
            with col2:
                mw_group_column = st.selectbox(
                    "Group column", categorical_columns,
                    key="mann_whitney_group_column"
                )

            mw_groups = df[mw_group_column].dropna().unique().tolist()
            if len(mw_groups) >= 2:
                group_a = st.selectbox(
                    "First group", mw_groups, key="mann_whitney_group_a"
                )
                group_b_options = [value for value in mw_groups if value != group_a]
                group_b = st.selectbox(
                    "Second group", group_b_options,
                    key="mann_whitney_group_b"
                )
                mw_data = df[[mw_value_column, mw_group_column]].copy()
                mw_data[mw_value_column] = pd.to_numeric(
                    mw_data[mw_value_column], errors="coerce"
                )
                mw_data[mw_value_column] = mw_data[mw_value_column].replace(
                    [np.inf, -np.inf], np.nan
                )
                mw_data = mw_data.dropna()
                values_a = mw_data.loc[
                    mw_data[mw_group_column] == group_a, mw_value_column
                ].to_numpy(dtype=float)
                values_b = mw_data.loc[
                    mw_data[mw_group_column] == group_b, mw_value_column
                ].to_numpy(dtype=float)

                if len(values_a) >= 2 and len(values_b) >= 2:
                    combined = np.concatenate([values_a, values_b])
                    ranks = pd.Series(combined).rank(method="average").to_numpy()
                    n_a, n_b = len(values_a), len(values_b)
                    u_a = float(ranks[:n_a].sum() - n_a * (n_a + 1) / 2)
                    u_b = float(n_a * n_b - u_a)
                    u_statistic = min(u_a, u_b)
                    _, tie_counts = np.unique(combined, return_counts=True)
                    tie_term = float(np.sum(tie_counts ** 3 - tie_counts))
                    total_n = n_a + n_b
                    variance_u = (
                        n_a * n_b / 12
                    ) * (
                        total_n + 1 - tie_term / (total_n * (total_n - 1))
                    )
                    if variance_u > 0:
                        mean_u = n_a * n_b / 2
                        z_value = (abs(u_statistic - mean_u) - 0.5) / math.sqrt(variance_u)
                        z_value = max(0.0, z_value)
                        approx_p = math.erfc(z_value / math.sqrt(2))
                        result_col1, result_col2, result_col3 = st.columns(3)
                        result_col1.metric("U Statistic", f"{u_statistic:.3f}")
                        result_col2.metric("Approx. p-value", f"{approx_p:.5f}")
                        result_col3.metric("Observations", total_n)
                        summary = pd.DataFrame({
                            "Group": [str(group_a), str(group_b)],
                            "Count": [n_a, n_b],
                            "Median": [float(np.median(values_a)), float(np.median(values_b))],
                            "Mean Rank": [float(ranks[:n_a].mean()), float(ranks[n_a:].mean())]
                        })
                        st.dataframe(summary.round(4), hide_index=True, width="stretch")
                        mw_alpha = st.selectbox(
                            "Significance level", [0.01, 0.05, 0.10], index=1,
                            key="mann_whitney_alpha"
                        )
                        if approx_p < mw_alpha:
                            st.success("The groups show evidence of different distributions at the selected significance level.")
                        else:
                            st.info("There is insufficient evidence of a distribution difference at the selected significance level.")
                        report = pd.DataFrame([{
                            "Numerical Column": mw_value_column,
                            "Group Column": mw_group_column,
                            "First Group": str(group_a),
                            "Second Group": str(group_b),
                            "First Group Count": n_a,
                            "Second Group Count": n_b,
                            "U Statistic": u_statistic,
                            "Approx. p-value": approx_p,
                            "Significance Level": mw_alpha
                        }])
                        st.download_button(
                            "Download Mann-Whitney Test Report",
                            report.to_csv(index=False).encode("utf-8"),
                            "mann_whitney_test_report.csv", "text/csv",
                            key="download_mann_whitney_report"
                        )
                    else:
                        st.info("The test could not be calculated because all pooled values are tied.")
                else:
                    st.info("Each selected group needs at least two valid numerical observations.")
            else:
                st.info("The selected group column must contain at least two categories.")
        else:
            st.info("The Mann-Whitney test requires a numerical column and a categorical column.")
        st.caption(
            "The p-value is a large-sample normal approximation with tie correction and continuity correction. "
            "Observations should be independent; exact small-sample p-values are not calculated."
        )



    # Friedman Test for Related Samples
    with st.expander("Friedman Test for Related Samples"):
        if len(numerical_columns) >= 3:
            st.write(
                "Compare three or more related measurements, such as repeated "
                "measurements of the same subjects under different conditions."
            )
            friedman_columns = st.multiselect(
                "Select three or more related numerical columns",
                numerical_columns, default=numerical_columns[:min(4, len(numerical_columns))],
                key="friedman_columns"
            )
            if len(friedman_columns) >= 3:
                friedman_data = df[friedman_columns].apply(pd.to_numeric, errors="coerce")
                friedman_data = friedman_data.replace([np.inf, -np.inf], np.nan).dropna()
                n_subjects, n_conditions = friedman_data.shape
                if n_subjects >= 2:
                    row_ranks = friedman_data.rank(axis=1, method="average")
                    rank_sums = row_ranks.sum(axis=0)
                    q_statistic = (
                        12 / (n_subjects * n_conditions * (n_conditions + 1))
                    ) * float((rank_sums ** 2).sum()) - 3 * n_subjects * (n_conditions + 1)
                    tie_total = 0.0
                    for row in friedman_data.to_numpy():
                        _, counts = np.unique(row, return_counts=True)
                        tie_total += float(np.sum(counts ** 3 - counts))
                    tie_denominator = n_subjects * n_conditions * (n_conditions ** 2 - 1)
                    tie_correction = 1 - tie_total / tie_denominator if tie_denominator else 1.0
                    if tie_correction > 0:
                        q_statistic = max(0.0, q_statistic / tie_correction)
                        degrees_freedom = n_conditions - 1
                        if q_statistic <= 0:
                            approx_p = 1.0
                        else:
                            z_value = (
                                (q_statistic / degrees_freedom) ** (1 / 3)
                                - (1 - 2 / (9 * degrees_freedom))
                            ) / math.sqrt(2 / (9 * degrees_freedom))
                            approx_p = 0.5 * math.erfc(z_value / math.sqrt(2))
                        st.metric("Complete Subjects", n_subjects)
                        result_col1, result_col2 = st.columns(2)
                        result_col1.metric("Friedman Statistic", f"{q_statistic:.4f}")
                        result_col2.metric("Approx. p-value", f"{approx_p:.5f}")
                        condition_summary = friedman_data.agg(["mean", "median", "std"]).T
                        st.subheader("Condition Summary")
                        st.dataframe(condition_summary.round(4), width="stretch")
                        friedman_alpha = st.selectbox(
                            "Significance level", [0.01, 0.05, 0.10], index=1,
                            key="friedman_alpha"
                        )
                        if approx_p < friedman_alpha:
                            st.success("At least one related condition differs at the selected significance level.")
                        else:
                            st.info("There is insufficient evidence of a difference between the related conditions.")
                        report = pd.DataFrame([{
                            "Columns Compared": ", ".join(map(str, friedman_columns)),
                            "Complete Subjects": n_subjects,
                            "Conditions": n_conditions,
                            "Friedman Statistic": q_statistic,
                            "Degrees of Freedom": degrees_freedom,
                            "Approx. p-value": approx_p,
                            "Tie Correction Factor": tie_correction,
                            "Significance Level": friedman_alpha
                        }])
                        st.download_button(
                            "Download Friedman Test Report",
                            report.to_csv(index=False).encode("utf-8"),
                            "friedman_test_report.csv", "text/csv",
                            key="download_friedman_report"
                        )
                    else:
                        st.info("The selected rows do not provide enough rank variation for the test.")
                else:
                    st.info("At least two complete rows are required.")
            else:
                st.info("Select at least three numerical columns representing related measurements.")
        else:
            st.info("The Friedman test requires at least three numerical columns.")
        st.caption(
            "Rows are treated as matched subjects and incomplete rows are excluded. "
            "The p-value uses a chi-square approximation; a significant result does not identify which conditions differ."
        )



    # Fisher Exact Test
    with st.expander("Fisher Exact Test"):
        if len(categorical_columns) >= 2:
            st.write("Evaluate association in a selected 2 × 2 categorical contingency table using an exact probability calculation.")
            f_col1, f_col2 = st.columns(2)
            with f_col1:
                fisher_first = st.selectbox(
                    "First categorical column", categorical_columns,
                    key="fisher_first_column"
                )
            fisher_second_options = [c for c in categorical_columns if c != fisher_first]
            with f_col2:
                fisher_second = st.selectbox(
                    "Second categorical column", fisher_second_options,
                    key="fisher_second_column"
                )
            fisher_data = df[[fisher_first, fisher_second]].dropna().copy()
            first_categories = fisher_data[fisher_first].unique().tolist()
            second_categories = fisher_data[fisher_second].unique().tolist()
            if len(first_categories) >= 2 and len(second_categories) >= 2:
                f_a = st.selectbox("First category from first column", first_categories, key="fisher_a")
                f_b_options = [v for v in first_categories if v != f_a]
                f_b = st.selectbox("Second category from first column", f_b_options, key="fisher_b")
                f_c = st.selectbox("First category from second column", second_categories, key="fisher_c")
                f_d_options = [v for v in second_categories if v != f_c]
                f_d = st.selectbox("Second category from second column", f_d_options, key="fisher_d")
                f11 = int(((fisher_data[fisher_first] == f_a) & (fisher_data[fisher_second] == f_c)).sum())
                f12 = int(((fisher_data[fisher_first] == f_a) & (fisher_data[fisher_second] == f_d)).sum())
                f21 = int(((fisher_data[fisher_first] == f_b) & (fisher_data[fisher_second] == f_c)).sum())
                f22 = int(((fisher_data[fisher_first] == f_b) & (fisher_data[fisher_second] == f_d)).sum())
                table_2x2 = np.array([[f11, f12], [f21, f22]], dtype=int)
                st.subheader("Selected 2 × 2 Contingency Table")
                st.dataframe(pd.DataFrame(table_2x2, index=[str(f_a), str(f_b)], columns=[str(f_c), str(f_d)]), width="stretch")
                a, b, c, d = f11, f12, f21, f22
                row1, row2 = a + b, c + d
                col1, col2 = a + c, b + d
                total = row1 + row2
                if total > 0 and min(row1, row2, col1, col2) > 0:
                    low = max(0, row1 - col2)
                    high = min(row1, col1)
                    denominator = math.comb(total, row1)
                    observed_probability = (
                        math.comb(col1, a) * math.comb(col2, row1 - a) / denominator
                    )
                    exact_p = 0.0
                    for candidate in range(low, high + 1):
                        probability = (
                            math.comb(col1, candidate)
                            * math.comb(col2, row1 - candidate)
                            / denominator
                        )
                        if probability <= observed_probability + 1e-12:
                            exact_p += probability
                    exact_p = min(1.0, exact_p)
                    odds_ratio = (a * d / (b * c)) if b * c else float("inf") if a * d else float("nan")
                    metric1, metric2 = st.columns(2)
                    metric1.metric("Two-sided exact p-value", f"{exact_p:.6f}")
                    metric2.metric("Odds Ratio", f"{odds_ratio:.4f}" if np.isfinite(odds_ratio) else "Undefined / infinite")
                    fisher_alpha = st.selectbox("Significance level", [0.01, 0.05, 0.10], index=1, key="fisher_alpha")
                    if exact_p < fisher_alpha:
                        st.success("The selected categories show evidence of an association.")
                    else:
                        st.info("There is insufficient evidence of an association at the selected significance level.")
                    report = pd.DataFrame([{
                        "First Column": fisher_first, "Second Column": fisher_second,
                        "Category A": str(f_a), "Category B": str(f_b),
                        "Category C": str(f_c), "Category D": str(f_d),
                        "Cell 1": a, "Cell 2": b, "Cell 3": c, "Cell 4": d,
                        "Odds Ratio": odds_ratio, "Two-sided Exact p-value": exact_p,
                        "Significance Level": fisher_alpha
                    }])
                    st.download_button("Download Fisher Exact Test Report", report.to_csv(index=False).encode("utf-8"), "fisher_exact_test_report.csv", "text/csv", key="download_fisher_exact_report")
                else:
                    st.info("The selected categories must produce non-zero row and column totals.")
            else:
                st.info("Both categorical columns need at least two non-missing categories.")
        else:
            st.info("At least two categorical columns are required.")
        st.caption("The two-sided p-value sums table probabilities no greater than the observed table probability, conditional on the margins. The test applies only to the selected 2 × 2 table.")



    # Levene Test for Equal Variances
    with st.expander("Levene Test for Equal Variances"):
        if numerical_columns and categorical_columns:
            st.write("Assess whether the spread of a numerical variable is similar across independent groups. The median-centred version is used for robustness.")
            lev_col1, lev_col2 = st.columns(2)
            with lev_col1:
                lev_value_column = st.selectbox("Numerical column", numerical_columns, key="levene_value_column")
            with lev_col2:
                lev_group_column = st.selectbox("Group column", categorical_columns, key="levene_group_column")
            lev_data = df[[lev_value_column, lev_group_column]].copy()
            lev_data[lev_value_column] = pd.to_numeric(lev_data[lev_value_column], errors="coerce")
            lev_data[lev_value_column] = lev_data[lev_value_column].replace([np.inf, -np.inf], np.nan)
            lev_data = lev_data.dropna()
            lev_groups = []
            lev_labels = []
            for label, group in lev_data.groupby(lev_group_column):
                vals = group[lev_value_column].to_numpy(dtype=float)
                if len(vals) >= 2:
                    lev_groups.append(vals)
                    lev_labels.append(str(label))
            if len(lev_groups) >= 2:
                deviations = [np.abs(values - np.median(values)) for values in lev_groups]
                group_sizes = np.array([len(values) for values in deviations], dtype=float)
                group_means = np.array([values.mean() for values in deviations])
                total_n = int(group_sizes.sum())
                grand_mean = float(np.concatenate(deviations).mean())
                between = float(np.sum(group_sizes * (group_means - grand_mean) ** 2))
                within = float(sum(np.sum((values - mean) ** 2) for values, mean in zip(deviations, group_means)))
                df1 = len(lev_groups) - 1
                df2 = total_n - len(lev_groups)
                if df2 > 0 and within > 0:
                    f_stat = (between / df1) / (within / df2)
                    x = (df1 * f_stat) / (df1 * f_stat + df2) if f_stat >= 0 else 0.0
                    # Regularized incomplete beta I_x(df1/2, df2/2), via continued fraction.
                    def beta_continued_fraction(a, b, x):
                        max_iter, eps, tiny = 200, 3e-14, 1e-300
                        qab, qap, qam = a + b, a + 1, a - 1
                        c_val, d_val = 1.0, 1.0 - qab * x / qap
                        if abs(d_val) < tiny:
                            d_val = tiny
                        d_val = 1.0 / d_val
                        h_val = d_val
                        for m in range(1, max_iter + 1):
                            m2 = 2 * m
                            aa = m * (b - m) * x / ((qam + m2) * (a + m2))
                            d_val = 1.0 + aa * d_val
                            if abs(d_val) < tiny: d_val = tiny
                            c_val = 1.0 + aa / c_val
                            if abs(c_val) < tiny: c_val = tiny
                            d_val = 1.0 / d_val
                            h_val *= d_val * c_val
                            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
                            d_val = 1.0 + aa * d_val
                            if abs(d_val) < tiny: d_val = tiny
                            c_val = 1.0 + aa / c_val
                            if abs(c_val) < tiny: c_val = tiny
                            d_val = 1.0 / d_val
                            delta = d_val * c_val
                            h_val *= delta
                            if abs(delta - 1.0) < eps:
                                break
                        return h_val
                    def regularized_beta(x_value, a_value, b_value):
                        if x_value <= 0: return 0.0
                        if x_value >= 1: return 1.0
                        log_term = (math.lgamma(a_value + b_value) - math.lgamma(a_value) - math.lgamma(b_value) + a_value * math.log(x_value) + b_value * math.log1p(-x_value))
                        front = math.exp(log_term)
                        if x_value < (a_value + 1) / (a_value + b_value + 2):
                            return front * beta_continued_fraction(a_value, b_value, x_value) / a_value
                        return 1 - front * beta_continued_fraction(b_value, a_value, 1 - x_value) / b_value
                    approx_p = max(0.0, min(1.0, 1 - regularized_beta(x, df1 / 2, df2 / 2)))
                    metric1, metric2, metric3 = st.columns(3)
                    metric1.metric("Levene Statistic", f"{f_stat:.4f}")
                    metric2.metric("Approx. p-value", f"{approx_p:.6f}")
                    metric3.metric("Groups Compared", len(lev_groups))
                    lev_summary = pd.DataFrame({"Group": lev_labels, "Count": [len(v) for v in lev_groups], "Median": [float(np.median(v)) for v in lev_groups], "Standard Deviation": [float(np.std(v, ddof=1)) for v in lev_groups]})
                    st.dataframe(lev_summary.round(4), hide_index=True, width="stretch")
                    lev_alpha = st.selectbox("Significance level", [0.01, 0.05, 0.10], index=1, key="levene_alpha")
                    if approx_p < lev_alpha:
                        st.warning("Evidence suggests that group variances are not all equal.")
                    else:
                        st.success("There is insufficient evidence that group variances differ.")
                    report = pd.DataFrame([{"Numerical Column": lev_value_column, "Group Column": lev_group_column, "Groups Compared": len(lev_groups), "Levene Statistic": f_stat, "Numerator df": df1, "Denominator df": df2, "Approx. p-value": approx_p, "Significance Level": lev_alpha}])
                    st.download_button("Download Levene Test Report", report.to_csv(index=False).encode("utf-8"), "levene_test_report.csv", "text/csv", key="download_levene_report")
                else:
                    st.info("The selected data do not have enough variation to calculate the test.")
            else:
                st.info("At least two groups with two or more valid observations each are required.")
        else:
            st.info("The Levene test requires a numerical column and a categorical grouping column.")
        st.caption("This implementation uses median-centred absolute deviations (Brown-Forsythe form) and an F-distribution approximation. Independent observations are assumed.")



    # Wilcoxon Signed-Rank Test
    with st.expander("Wilcoxon Signed-Rank Test"):
        if len(numerical_columns) >= 2:
            st.write("Compare two paired numerical measurements, such as before-and-after values recorded for the same subjects, using signed ranks.")
            wx_col1, wx_col2 = st.columns(2)
            with wx_col1:
                wx_first = st.selectbox("First paired measurement", numerical_columns, key="wilcoxon_first_column")
            wx_second_options = [c for c in numerical_columns if c != wx_first]
            with wx_col2:
                wx_second = st.selectbox("Second paired measurement", wx_second_options, key="wilcoxon_second_column")
            wx_data = df[[wx_first, wx_second]].apply(pd.to_numeric, errors="coerce")
            wx_data = wx_data.replace([np.inf, -np.inf], np.nan).dropna()
            differences = (wx_data[wx_first] - wx_data[wx_second]).to_numpy(dtype=float)
            differences = differences[differences != 0]
            if len(differences) >= 2:
                abs_differences = np.abs(differences)
                ranks = pd.Series(abs_differences).rank(method="average").to_numpy()
                positive_rank_sum = float(ranks[differences > 0].sum())
                negative_rank_sum = float(ranks[differences < 0].sum())
                w_statistic = min(positive_rank_sum, negative_rank_sum)
                n_eff = len(differences)
                _, tie_counts = np.unique(abs_differences, return_counts=True)
                tie_term = float(np.sum(tie_counts ** 3 - tie_counts))
                variance_w = (n_eff * (n_eff + 1) * (2 * n_eff + 1) - tie_term / 2) / 24
                if variance_w > 0:
                    mean_w = n_eff * (n_eff + 1) / 4
                    z_value = max(0.0, (abs(w_statistic - mean_w) - 0.5) / math.sqrt(variance_w))
                    approx_p = math.erfc(z_value / math.sqrt(2))
                    metric1, metric2, metric3 = st.columns(3)
                    metric1.metric("W Statistic", f"{w_statistic:.3f}")
                    metric2.metric("Approx. p-value", f"{approx_p:.6f}")
                    metric3.metric("Non-zero Pairs", n_eff)
                    wx_alpha = st.selectbox("Significance level", [0.01, 0.05, 0.10], index=1, key="wilcoxon_alpha")
                    if approx_p < wx_alpha:
                        st.success("The paired measurements show evidence of a systematic difference.")
                    else:
                        st.info("There is insufficient evidence of a systematic paired difference.")
                    paired_summary = pd.DataFrame({
                        "Metric": ["Complete pairs before zero differences", "Non-zero differences", "Mean difference", "Median difference", "Positive differences", "Negative differences", "Zero differences"],
                        "Value": [len(wx_data), n_eff, float((wx_data[wx_first] - wx_data[wx_second]).mean()), float((wx_data[wx_first] - wx_data[wx_second]).median()), int((differences > 0).sum()), int((differences < 0).sum()), int(len(wx_data) - n_eff)]
                    })
                    st.dataframe(paired_summary.round(4), hide_index=True, width="stretch")
                    report = pd.DataFrame([{"First Measurement": wx_first, "Second Measurement": wx_second, "Complete Pairs": len(wx_data), "Non-zero Differences": n_eff, "W Statistic": w_statistic, "Approx. p-value": approx_p, "Significance Level": wx_alpha}])
                    st.download_button("Download Wilcoxon Test Report", report.to_csv(index=False).encode("utf-8"), "wilcoxon_signed_rank_report.csv", "text/csv", key="download_wilcoxon_report")
                else:
                    st.info("The signed-rank statistic could not be calculated for these differences.")
            else:
                st.info("At least two non-zero paired differences are required.")
        else:
            st.info("The Wilcoxon signed-rank test requires at least two numerical columns.")
        st.caption("The p-value is a large-sample normal approximation with tie and continuity corrections; it is not an exact small-sample result. The two columns must represent paired observations in matching rows.")


    # Dataset Memory Usage Analysis
    with st.expander("Dataset Memory Usage Analysis"):
        st.write(
            "Estimate how much memory the dataset uses in the current session, "
            "including the contents of object columns."
        )

        column_memory = df.memory_usage(index=False, deep=True)
        memory_report = pd.DataFrame({
            "Column": df.columns.astype(str),
            "Data Type": df.dtypes.astype(str),
            "Memory Usage (Bytes)": column_memory.values
        })

        total_memory = int(column_memory.sum())
        memory_report["Memory Usage (KB)"] = (
            memory_report["Memory Usage (Bytes)"] / 1024
        ).round(2)
        memory_report["Share of Dataset (%)"] = (
            memory_report["Memory Usage (Bytes)"] / total_memory * 100
            if total_memory > 0 else 0
        )
        memory_report = memory_report.sort_values(
            "Memory Usage (Bytes)", ascending=False
        )

        metric1, metric2, metric3 = st.columns(3)
        metric1.metric("Total Column Memory", f"{total_memory / 1024:.2f} KB")
        metric2.metric("Dataset Size", f"{total_memory / (1024 ** 2):.4f} MB")
        metric3.metric("Largest Column", memory_report.iloc[0]["Column"])

        st.subheader("Memory Usage by Column")
        st.dataframe(memory_report, hide_index=True, width="stretch")
        st.bar_chart(
            memory_report.set_index("Column")["Memory Usage (KB)"]
        )

        st.download_button(
            "Download Memory Usage Report",
            memory_report.to_csv(index=False).encode("utf-8"),
            "dataset_memory_usage_report.csv",
            "text/csv",
            key="download_dataset_memory_usage_report"
        )

        st.caption(
            "Memory values are estimates for the in-memory DataFrame and may "
            "differ from the size of the original CSV file."
        )


    # Kendall's Tau-b Rank Correlation
    with st.expander("Kendall's Tau-b Rank Correlation"):
        if len(numerical_columns) >= 2:
            st.write("Measure the strength and direction of a monotonic relationship using concordant and discordant pairs. Tau-b adjusts for tied ranks.")
            kendall_x = st.selectbox("First numerical column", numerical_columns, key="kendall_tau_x")
            kendall_y_options = [c for c in numerical_columns if c != kendall_x]
            kendall_y = st.selectbox("Second numerical column", kendall_y_options, key="kendall_tau_y")
            kendall_data = df[[kendall_x, kendall_y]].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()

            if len(kendall_data) >= 3:
                if len(kendall_data) > 3000:
                    st.info("For performance, a deterministic sample of the first 3,000 complete pairs is used.")
                    kendall_data = kendall_data.head(3000)
                x_values = kendall_data[kendall_x].to_numpy()
                y_values = kendall_data[kendall_y].to_numpy()
                concordant = 0
                discordant = 0
                ties_x = 0
                ties_y = 0
                for i in range(len(x_values) - 1):
                    dx = x_values[i + 1:] - x_values[i]
                    dy = y_values[i + 1:] - y_values[i]
                    ties_x += int(np.sum((dx == 0) & (dy != 0)))
                    ties_y += int(np.sum((dy == 0) & (dx != 0)))
                    product = dx * dy
                    concordant += int(np.sum(product > 0))
                    discordant += int(np.sum(product < 0))
                denominator = math.sqrt((concordant + discordant + ties_x) * (concordant + discordant + ties_y))
                if denominator > 0:
                    tau_b = (concordant - discordant) / denominator
                    pair_count = len(x_values) * (len(x_values) - 1) / 2
                    standard_error = math.sqrt(2 * (2 * len(x_values) + 5) / (9 * len(x_values) * (len(x_values) - 1)))
                    z_score = tau_b / standard_error if standard_error > 0 else 0.0
                    approx_p = math.erfc(abs(z_score) / math.sqrt(2))
                    metric1, metric2, metric3 = st.columns(3)
                    metric1.metric("Kendall's Tau-b", f"{tau_b:.4f}")
                    metric2.metric("Approx. p-value", f"{approx_p:.6f}")
                    metric3.metric("Complete Pairs", len(kendall_data))
                    st.write(f"Concordant pairs: {concordant:,} | Discordant pairs: {discordant:,}")
                    st.write(f"Ties in first column: {ties_x:,} | Ties in second column: {ties_y:,}")
                    st.caption("The p-value uses a large-sample normal approximation; ties are handled in tau-b but the standard-error approximation is simplified.")
                    kendall_report = pd.DataFrame([{"First Column": kendall_x, "Second Column": kendall_y, "Complete Pairs": len(kendall_data), "Concordant Pairs": concordant, "Discordant Pairs": discordant, "Ties in First Column": ties_x, "Ties in Second Column": ties_y, "Kendall Tau-b": tau_b, "Approx. p-value": approx_p}])
                    st.download_button("Download Kendall Correlation Report", kendall_report.to_csv(index=False).encode("utf-8"), "kendall_tau_report.csv", "text/csv", key="download_kendall_tau_report")
                else:
                    st.info("Tau-b cannot be calculated because one or both selected columns have no variation.")
            else:
                st.info("At least three complete paired observations are required.")
        else:
            st.info("Kendall's tau-b requires at least two numerical columns.")


    # Statistical helper functions for t-distribution probabilities
    def _da_beta_continued_fraction(a_value, b_value, x_value):
        max_iterations = 200
        epsilon = 3e-14
        tiny = 1e-300
        qab = a_value + b_value
        qap = a_value + 1.0
        qam = a_value - 1.0
        c_value = 1.0
        d_value = 1.0 - qab * x_value / qap
        if abs(d_value) < tiny:
            d_value = tiny
        d_value = 1.0 / d_value
        result = d_value
        for iteration in range(1, max_iterations + 1):
            m2 = 2 * iteration
            aa = iteration * (b_value - iteration) * x_value / ((qam + m2) * (a_value + m2))
            d_value = 1.0 + aa * d_value
            if abs(d_value) < tiny:
                d_value = tiny
            c_value = 1.0 + aa / c_value
            if abs(c_value) < tiny:
                c_value = tiny
            d_value = 1.0 / d_value
            result *= d_value * c_value
            aa = -(a_value + iteration) * (qab + iteration) * x_value / ((a_value + m2) * (qap + m2))
            d_value = 1.0 + aa * d_value
            if abs(d_value) < tiny:
                d_value = tiny
            c_value = 1.0 + aa / c_value
            if abs(c_value) < tiny:
                c_value = tiny
            d_value = 1.0 / d_value
            delta = d_value * c_value
            result *= delta
            if abs(delta - 1.0) < epsilon:
                break
        return result

    def _da_regularized_beta(x_value, a_value, b_value):
        if x_value <= 0:
            return 0.0
        if x_value >= 1:
            return 1.0
        log_term = (math.lgamma(a_value + b_value) - math.lgamma(a_value) - math.lgamma(b_value) + a_value * math.log(x_value) + b_value * math.log1p(-x_value))
        front = math.exp(log_term)
        if x_value < (a_value + 1.0) / (a_value + b_value + 2.0):
            return front * _da_beta_continued_fraction(a_value, b_value, x_value) / a_value
        return 1.0 - front * _da_beta_continued_fraction(b_value, a_value, 1.0 - x_value) / b_value

    def _da_t_two_sided_p(t_value, degrees_freedom):
        if degrees_freedom <= 0:
            return float("nan")
        x_value = degrees_freedom / (degrees_freedom + t_value * t_value)
        return max(0.0, min(1.0, _da_regularized_beta(x_value, degrees_freedom / 2.0, 0.5)))

    # One-Sample t-Test
    with st.expander("One-Sample t-Test"):
        if numerical_columns:
            test_column = st.selectbox("Numerical column", numerical_columns, key="one_sample_t_column")
            hypothesized_mean = st.number_input("Hypothesized population mean", value=0.0, key="one_sample_t_mean")
            alternative = st.selectbox("Alternative hypothesis", ["Two-sided", "Greater than", "Less than"], key="one_sample_t_alternative")
            sample = pd.to_numeric(df[test_column], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            if len(sample) >= 2 and sample.std(ddof=1) > 0:
                sample_mean = float(sample.mean())
                sample_std = float(sample.std(ddof=1))
                sample_size = len(sample)
                standard_error = sample_std / math.sqrt(sample_size)
                t_statistic = (sample_mean - hypothesized_mean) / standard_error
                degrees_freedom = sample_size - 1
                two_sided_p = _da_t_two_sided_p(t_statistic, degrees_freedom)
                if alternative == "Two-sided":
                    p_value = two_sided_p
                elif alternative == "Greater than":
                    p_value = two_sided_p / 2 if t_statistic >= 0 else 1 - two_sided_p / 2
                else:
                    p_value = two_sided_p / 2 if t_statistic <= 0 else 1 - two_sided_p / 2
                metric1, metric2, metric3 = st.columns(3)
                metric1.metric("t Statistic", f"{t_statistic:.4f}")
                metric2.metric("p-value", f"{p_value:.6f}")
                metric3.metric("Degrees of Freedom", degrees_freedom)
                alpha = st.selectbox("Significance level", [0.01, 0.05, 0.10], index=1, key="one_sample_t_alpha")
                if p_value < alpha:
                    st.success("The sample provides evidence against the hypothesized population mean.")
                else:
                    st.info("There is insufficient evidence against the hypothesized population mean.")
                summary = pd.DataFrame([{"Column": test_column, "Sample Size": sample_size, "Sample Mean": sample_mean, "Sample Standard Deviation": sample_std, "Hypothesized Mean": hypothesized_mean, "t Statistic": t_statistic, "Degrees of Freedom": degrees_freedom, "Alternative": alternative, "p-value": p_value, "Significance Level": alpha}])
                st.dataframe(summary.round(6), hide_index=True, width="stretch")
                st.download_button("Download One-Sample t-Test Report", summary.to_csv(index=False).encode("utf-8"), "one_sample_t_test_report.csv", "text/csv", key="download_one_sample_t_report")
            else:
                st.info("At least two valid observations with non-zero variance are required.")
        else:
            st.info("The one-sample t-test requires a numerical column.")
        st.caption("This test assumes independent observations and an approximately normal population, especially for small samples.")


    # Paired t-Test
    with st.expander("Paired t-Test"):
        if len(numerical_columns) >= 2:
            st.write("Test whether the mean difference between two paired numerical measurements is zero.")
            paired_t_col1, paired_t_col2 = st.columns(2)
            with paired_t_col1:
                paired_t_first = st.selectbox("First measurement", numerical_columns, key="paired_t_first")
            with paired_t_col2:
                paired_t_second = st.selectbox("Second measurement", [c for c in numerical_columns if c != paired_t_first], key="paired_t_second")
            paired_t_data = df[[paired_t_first, paired_t_second]].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            differences = (paired_t_data[paired_t_first] - paired_t_data[paired_t_second]).to_numpy(dtype=float)
            if len(differences) >= 2 and np.std(differences, ddof=1) > 0:
                difference_mean = float(np.mean(differences))
                difference_std = float(np.std(differences, ddof=1))
                standard_error = difference_std / math.sqrt(len(differences))
                t_statistic = difference_mean / standard_error
                degrees_freedom = len(differences) - 1
                p_value = _da_t_two_sided_p(t_statistic, degrees_freedom)
                metric1, metric2, metric3 = st.columns(3)
                metric1.metric("Mean Difference", f"{difference_mean:.4f}")
                metric2.metric("t Statistic", f"{t_statistic:.4f}")
                metric3.metric("p-value", f"{p_value:.6f}")
                alpha = st.selectbox("Significance level", [0.01, 0.05, 0.10], index=1, key="paired_t_alpha")
                if p_value < alpha:
                    st.success("The paired measurements show evidence of a mean difference.")
                else:
                    st.info("There is insufficient evidence of a mean difference.")
                difference_report = pd.DataFrame({"Difference": differences})
                st.subheader("Paired Difference Summary")
                st.dataframe(difference_report.describe().round(4), width="stretch")
                report = pd.DataFrame([{"First Measurement": paired_t_first, "Second Measurement": paired_t_second, "Complete Pairs": len(differences), "Mean Difference": difference_mean, "Standard Deviation of Differences": difference_std, "t Statistic": t_statistic, "Degrees of Freedom": degrees_freedom, "p-value": p_value, "Significance Level": alpha}])
                st.download_button("Download Paired t-Test Report", report.to_csv(index=False).encode("utf-8"), "paired_t_test_report.csv", "text/csv", key="download_paired_t_report")
            else:
                st.info("At least two complete pairs with non-zero variation in their differences are required.")
        else:
            st.info("The paired t-test requires at least two numerical columns.")
        st.caption("Rows must represent correctly matched pairs. The test assumes the paired differences are approximately normally distributed.")


    # Welch's Two-Sample t-Test
    with st.expander("Welch's Two-Sample t-Test"):
        if numerical_columns and categorical_columns:
            welch_value = st.selectbox("Numerical measurement", numerical_columns, key="welch_value_column")
            welch_group = st.selectbox("Grouping column", categorical_columns, key="welch_group_column")
            welch_groups = df[welch_group].dropna().unique().tolist()
            if len(welch_groups) >= 2:
                welch_first = st.selectbox("First group", welch_groups, key="welch_first_group")
                welch_second = st.selectbox("Second group", [g for g in welch_groups if g != welch_first], key="welch_second_group")
                welch_data = df[[welch_value, welch_group]].copy()
                welch_data[welch_value] = pd.to_numeric(welch_data[welch_value], errors="coerce")
                welch_data = welch_data.replace([np.inf, -np.inf], np.nan).dropna()
                first_values = welch_data.loc[welch_data[welch_group] == welch_first, welch_value].to_numpy(dtype=float)
                second_values = welch_data.loc[welch_data[welch_group] == welch_second, welch_value].to_numpy(dtype=float)
                if len(first_values) >= 2 and len(second_values) >= 2:
                    mean_first, mean_second = float(np.mean(first_values)), float(np.mean(second_values))
                    var_first, var_second = float(np.var(first_values, ddof=1)), float(np.var(second_values, ddof=1))
                    component_first, component_second = var_first / len(first_values), var_second / len(second_values)
                    standard_error_sq = component_first + component_second
                    if standard_error_sq > 0:
                        t_statistic = (mean_first - mean_second) / math.sqrt(standard_error_sq)
                        denominator = (component_first ** 2 / (len(first_values) - 1)) + (component_second ** 2 / (len(second_values) - 1))
                        degrees_freedom = standard_error_sq ** 2 / denominator if denominator > 0 else float("nan")
                        p_value = _da_t_two_sided_p(t_statistic, degrees_freedom)
                        metric1, metric2, metric3 = st.columns(3)
                        metric1.metric("Mean Difference", f"{mean_first - mean_second:.4f}")
                        metric2.metric("t Statistic", f"{t_statistic:.4f}")
                        metric3.metric("p-value", f"{p_value:.6f}")
                        alpha = st.selectbox("Significance level", [0.01, 0.05, 0.10], index=1, key="welch_alpha")
                        if p_value < alpha:
                            st.success("The groups show evidence of different population means.")
                        else:
                            st.info("There is insufficient evidence of a difference in population means.")
                        summary = pd.DataFrame({"Group": [str(welch_first), str(welch_second)], "Count": [len(first_values), len(second_values)], "Mean": [mean_first, mean_second], "Variance": [var_first, var_second]})
                        st.dataframe(summary.round(4), hide_index=True, width="stretch")
                        report = pd.DataFrame([{"Numerical Column": welch_value, "Grouping Column": welch_group, "First Group": str(welch_first), "Second Group": str(welch_second), "First Group Count": len(first_values), "Second Group Count": len(second_values), "t Statistic": t_statistic, "Welch Degrees of Freedom": degrees_freedom, "p-value": p_value, "Significance Level": alpha}])
                        st.download_button("Download Welch Test Report", report.to_csv(index=False).encode("utf-8"), "welch_t_test_report.csv", "text/csv", key="download_welch_t_report")
                    else:
                        st.info("The selected groups have no variation to compare.")
                else:
                    st.info("Each selected group needs at least two valid numerical observations.")
            else:
                st.info("The grouping column must contain at least two categories.")
        else:
            st.info("Welch's t-test requires a numerical column and a categorical grouping column.")
        st.caption("Welch's test does not assume equal group variances. It assumes independent observations and approximately normal group populations, particularly for small samples.")


    # Sign Test for Paired Measurements
    with st.expander("Sign Test for Paired Measurements"):
        if len(numerical_columns) >= 2:
            sign_col1, sign_col2 = st.columns(2)
            with sign_col1:
                sign_first = st.selectbox("First paired measurement", numerical_columns, key="sign_test_first")
            with sign_col2:
                sign_second = st.selectbox("Second paired measurement", [c for c in numerical_columns if c != sign_first], key="sign_test_second")
            sign_data = df[[sign_first, sign_second]].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            sign_differences = (sign_data[sign_first] - sign_data[sign_second]).to_numpy(dtype=float)
            positive_count = int(np.sum(sign_differences > 0))
            negative_count = int(np.sum(sign_differences < 0))
            zero_count = int(np.sum(sign_differences == 0))
            effective_n = positive_count + negative_count
            if effective_n > 0:
                alternative = st.selectbox("Alternative hypothesis", ["Two-sided", "First measurement tends to be greater", "First measurement tends to be smaller"], key="sign_test_alternative")
                smaller_tail = min(positive_count, negative_count)
                lower_tail = sum(math.comb(effective_n, k) for k in range(smaller_tail + 1)) / (2 ** effective_n)
                if alternative == "Two-sided":
                    p_value = min(1.0, 2 * lower_tail)
                elif alternative == "First measurement tends to be greater":
                    p_value = sum(math.comb(effective_n, k) for k in range(positive_count, effective_n + 1)) / (2 ** effective_n)
                else:
                    p_value = sum(math.comb(effective_n, k) for k in range(0, positive_count + 1)) / (2 ** effective_n)
                metric1, metric2, metric3 = st.columns(3)
                metric1.metric("Positive Differences", positive_count)
                metric2.metric("Negative Differences", negative_count)
                metric3.metric("Exact p-value", f"{p_value:.6f}")
                st.write(f"Zero differences excluded: {zero_count} | Effective pairs: {effective_n}")
                alpha = st.selectbox("Significance level", [0.01, 0.05, 0.10], index=1, key="sign_test_alpha")
                if p_value < alpha:
                    st.success("The signs provide evidence of a systematic paired difference in the selected direction.")
                else:
                    st.info("There is insufficient evidence of a systematic paired difference.")
                report = pd.DataFrame([{"First Measurement": sign_first, "Second Measurement": sign_second, "Positive Differences": positive_count, "Negative Differences": negative_count, "Zero Differences": zero_count, "Effective Pairs": effective_n, "Alternative": alternative, "Exact p-value": p_value, "Significance Level": alpha}])
                st.download_button("Download Sign Test Report", report.to_csv(index=False).encode("utf-8"), "paired_sign_test_report.csv", "text/csv", key="download_sign_test_report")
            else:
                st.info("All complete pairs are equal; no non-zero differences are available.")
        else:
            st.info("The sign test requires at least two numerical columns.")
        st.caption("The exact binomial sign test uses the direction of paired differences and does not require normally distributed differences. Pairs with zero differences are excluded.")


    # McNemar's Test for Paired Categorical Data
    with st.expander("McNemar's Test for Paired Categorical Data"):
        if len(categorical_columns) >= 2:
            st.write("Assess whether the proportions of two paired categorical measurements differ, using the discordant cells of a 2 × 2 table.")
            mcn_col1, mcn_col2 = st.columns(2)
            with mcn_col1:
                mcn_first = st.selectbox("First categorical measurement", categorical_columns, key="mcnemar_first")
            with mcn_col2:
                mcn_second = st.selectbox("Second categorical measurement", [c for c in categorical_columns if c != mcn_first], key="mcnemar_second")
            mcn_data = df[[mcn_first, mcn_second]].dropna()
            if len(mcn_data) >= 2:
                first_categories = mcn_data[mcn_first].unique().tolist()
                second_categories = mcn_data[mcn_second].unique().tolist()
                if len(first_categories) == 2 and len(second_categories) == 2:
                    first_positive = st.selectbox("Category treated as positive in first column", first_categories, key="mcnemar_first_positive")
                    second_positive = st.selectbox("Category treated as positive in second column", second_categories, key="mcnemar_second_positive")
                    first_binary = mcn_data[mcn_first] == first_positive
                    second_binary = mcn_data[mcn_second] == second_positive
                    both_positive = int((first_binary & second_binary).sum())
                    first_only = int((first_binary & ~second_binary).sum())
                    second_only = int((~first_binary & second_binary).sum())
                    both_negative = int((~first_binary & ~second_binary).sum())
                    discordant = first_only + second_only
                    if discordant > 0:
                        statistic = max(0, abs(first_only - second_only) - 1) ** 2 / discordant
                        p_value = math.erfc(math.sqrt(statistic / 2))
                        metric1, metric2, metric3 = st.columns(3)
                        metric1.metric("McNemar Statistic", f"{statistic:.4f}")
                        metric2.metric("Approx. p-value", f"{p_value:.6f}")
                        metric3.metric("Discordant Pairs", discordant)
                        contingency = pd.DataFrame([[both_positive, first_only], [second_only, both_negative]], index=["First: Positive", "First: Negative"], columns=["Second: Positive", "Second: Negative"])
                        st.subheader("Paired 2 × 2 Table")
                        st.dataframe(contingency, width="stretch")
                        alpha = st.selectbox("Significance level", [0.01, 0.05, 0.10], index=1, key="mcnemar_alpha")
                        if p_value < alpha:
                            st.success("There is evidence that the paired marginal proportions differ.")
                        else:
                            st.info("There is insufficient evidence that the paired marginal proportions differ.")
                        report = pd.DataFrame([{"First Column": mcn_first, "Second Column": mcn_second, "First Positive Category": str(first_positive), "Second Positive Category": str(second_positive), "Both Positive": both_positive, "First Only": first_only, "Second Only": second_only, "Both Negative": both_negative, "McNemar Statistic": statistic, "Approx. p-value": p_value, "Significance Level": alpha}])
                        st.download_button("Download McNemar Test Report", report.to_csv(index=False).encode("utf-8"), "mcnemar_test_report.csv", "text/csv", key="download_mcnemar_report")
                    else:
                        st.info("No discordant pairs were found, so the test statistic cannot be evaluated.")
                else:
                    st.info("Each selected column must contain exactly two observed categories after missing pairs are removed.")
            else:
                st.info("At least two complete paired observations are required.")
        else:
            st.info("McNemar's test requires at least two categorical columns.")
        st.caption("Rows must represent matched observations measured in both columns. The reported p-value uses a continuity-corrected chi-square approximation with one degree of freedom.")


    # Runs Test for Sequence Randomness
    with st.expander("Runs Test for Sequence Randomness"):
        if numerical_columns:
            runs_column = st.selectbox("Numerical column", numerical_columns, key="runs_test_column")
            runs_threshold_mode = st.selectbox("Split observations using", ["Median", "Custom threshold"], key="runs_threshold_mode")
            runs_values = pd.to_numeric(df[runs_column], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            if len(runs_values) >= 10:
                threshold = float(runs_values.median()) if runs_threshold_mode == "Median" else st.number_input("Custom threshold", value=float(runs_values.median()), key="runs_custom_threshold")
                binary_sequence = (runs_values.to_numpy() >= threshold).astype(int)
                n_above = int(binary_sequence.sum())
                n_below = len(binary_sequence) - n_above
                run_count = 1 + int(np.sum(binary_sequence[1:] != binary_sequence[:-1]))
                if n_above > 0 and n_below > 0:
                    total_n = n_above + n_below
                    expected_runs = 1 + (2 * n_above * n_below) / total_n
                    variance_runs = (2 * n_above * n_below * (2 * n_above * n_below - total_n)) / (total_n ** 2 * (total_n - 1))
                    if variance_runs > 0:
                        z_score = (abs(run_count - expected_runs) - 0.5) / math.sqrt(variance_runs)
                        z_score = max(0.0, z_score)
                        p_value = math.erfc(z_score / math.sqrt(2))
                        metric1, metric2, metric3 = st.columns(3)
                        metric1.metric("Observed Runs", run_count)
                        metric2.metric("Expected Runs", f"{expected_runs:.2f}")
                        metric3.metric("Approx. p-value", f"{p_value:.6f}")
                        st.write(f"Values at or above threshold: {n_above} | Values below threshold: {n_below}")
                        alpha = st.selectbox("Significance level", [0.01, 0.05, 0.10], index=1, key="runs_test_alpha")
                        if p_value < alpha:
                            st.warning("The sequence shows evidence of non-random ordering around the selected threshold.")
                        else:
                            st.success("There is insufficient evidence of non-random ordering around the selected threshold.")
                        report = pd.DataFrame([{"Column": runs_column, "Threshold Method": runs_threshold_mode, "Threshold": threshold, "Observations": total_n, "At or Above Threshold": n_above, "Below Threshold": n_below, "Observed Runs": run_count, "Expected Runs": expected_runs, "Z Statistic": z_score, "Approx. p-value": p_value, "Significance Level": alpha}])
                        st.download_button("Download Runs Test Report", report.to_csv(index=False).encode("utf-8"), "runs_test_report.csv", "text/csv", key="download_runs_test_report")
                    else:
                        st.info("The sequence is too small or unbalanced for this approximation.")
                else:
                    st.info("Both sides of the threshold need at least one observation.")
            else:
                st.info("At least ten valid observations are recommended for the runs-test approximation.")
        else:
            st.info("The runs test requires a numerical column.")
        st.caption("The runs test uses the current row order. Sort observations in the intended sequence first. Its p-value is a normal approximation and may be unreliable for small or highly unbalanced samples.")
