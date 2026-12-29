from __future__ import annotations

import io
from typing import Any

import pandas as pd
import requests
import streamlit as st

from app.ui.insight.insight_panel import (
    render_insight_panel,
)


# ============================================================
# CONFIGURATION
# ============================================================

API_URL = "http://127.0.0.1:8000"


st.set_page_config(
    page_title="NEXUS AI",
    page_icon="🧠",
    layout="wide",
)


# ============================================================
# HEADER
# ============================================================

st.title(
    "🧠 NEXUS AI"
)

st.subheader(
    "Autonomous Dataset Intelligence Platform"
)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title(
    "NEXUS AI"
)

page = st.sidebar.radio(
    "Select Operation",
    [
        "Health",
        "Preview Dataset",
        "Profile Dataset",
        "Full Analysis",
    ],
)


# ============================================================
# API HEALTH
# ============================================================

def check_api() -> dict[str, Any] | None:

    try:

        response = requests.get(
            f"{API_URL}/health",
            timeout=10,
        )

        if response.status_code == 200:

            data = response.json()

            if isinstance(
                data,
                dict,
            ):
                return data

        return None

    except requests.RequestException:

        return None


# ============================================================
# READ DATASET
# ============================================================

def read_uploaded_dataset(
    uploaded_file,
) -> tuple[pd.DataFrame, bytes]:

    file_name = (
        uploaded_file.name
    )

    file_bytes = (
        uploaded_file.getvalue()
    )

    if file_name.lower().endswith(
        ".csv"
    ):

        df = pd.read_csv(
            io.BytesIO(
                file_bytes
            )
        )

    elif file_name.lower().endswith(
        ".xlsx"
    ):

        df = pd.read_excel(
            io.BytesIO(
                file_bytes
            )
        )

    else:

        raise ValueError(
            "Unsupported file format. "
            "Please upload CSV or XLSX."
        )

    if df.empty:

        raise ValueError(
            "The uploaded dataset is empty."
        )

    return df, file_bytes


# ============================================================
# PREPARE API FILE
# ============================================================

def prepare_api_file(
    df: pd.DataFrame,
    file_name: str,
    file_bytes: bytes,
) -> tuple[str, bytes]:

    if file_name.lower().endswith(
        ".xlsx"
    ):

        csv_buffer = io.StringIO()

        df.to_csv(
            csv_buffer,
            index=False,
        )

        upload_bytes = (
            csv_buffer
            .getvalue()
            .encode("utf-8")
        )

        upload_name = (
            file_name.rsplit(
                ".",
                1,
            )[0]
            + ".csv"
        )

        return (
            upload_name,
            upload_bytes,
        )

    return (
        file_name,
        file_bytes,
    )


# ============================================================
# ENDPOINT
# ============================================================

def get_endpoint(
    page: str,
) -> str | None:

    if page == "Preview Dataset":
        return "/preview"

    if page == "Profile Dataset":
        return "/profile"

    if page == "Full Analysis":
        return "/analyze/full"

    return None


# ============================================================
# HEALTH PAGE
# ============================================================

if page == "Health":

    st.header(
        "API Health"
    )

    health = check_api()

    if health:

        st.success(
            "🟢 NEXUS AI API is online"
        )

        col1, col2, col3 = (
            st.columns(3)
        )

        col1.metric(
            "Status",
            health.get(
                "status",
                "Unknown",
            ),
        )

        col2.metric(
            "API Version",
            health.get(
                "api_version",
                health.get(
                    "version",
                    "Unknown",
                ),
            ),
        )

        col3.metric(
            "Engine Version",
            health.get(
                "engine_version",
                "NEXUS AI",
            ),
        )

        with st.expander(
            "View Health Response"
        ):

            st.json(
                health
            )

    else:

        st.error(
            "🔴 NEXUS AI API is not running."
        )

        st.code(
            "uvicorn app.main:app --reload"
        )


# ============================================================
# DATASET OPERATIONS
# ============================================================

else:

    st.header(
        page
    )

    st.markdown(
        """
        Upload a dataset and let NEXUS AI automatically
        inspect, profile, or analyze it.
        """
    )

    # ========================================================
    # FILE UPLOAD
    # ========================================================

    uploaded_file = st.file_uploader(
        "Upload your dataset",
        type=[
            "csv",
            "xlsx",
        ],
        help=(
            "Supported formats: CSV and Excel (.xlsx)"
        ),
    )

    if not uploaded_file:

        st.info(
            "Upload a CSV or Excel dataset to begin."
        )

        st.stop()

    # ========================================================
    # FILE LOADED
    # ========================================================

    file_name = (
        uploaded_file.name
    )

    st.success(
        f"Dataset loaded: **{file_name}**"
    )

    # ========================================================
    # READ DATASET
    # ========================================================

    try:

        df, file_bytes = (
            read_uploaded_dataset(
                uploaded_file
            )
        )

    except Exception as error:

        st.error(
            "Could not read the uploaded dataset."
        )

        st.code(
            str(error)
        )

        st.stop()

    # ========================================================
    # LOCAL OVERVIEW
    # ========================================================

    st.subheader(
        "Dataset Overview"
    )

    col1, col2, col3, col4 = (
        st.columns(4)
    )

    col1.metric(
        "Rows",
        f"{len(df):,}",
    )

    col2.metric(
        "Columns",
        len(df.columns),
    )

    col3.metric(
        "Missing Values",
        int(
            df.isna()
            .sum()
            .sum()
        ),
    )

    col4.metric(
        "Duplicate Rows",
        int(
            df.duplicated()
            .sum()
        ),
    )

    # ========================================================
    # PREVIEW
    # ========================================================

    with st.expander(
        "Preview Uploaded Dataset",
        expanded=True,
    ):

        st.dataframe(
            df,
            width="stretch",
        )

    # ========================================================
    # COLUMN INFORMATION
    # ========================================================

    with st.expander(
        "Column Information",
        expanded=False,
    ):

        column_info = pd.DataFrame(
            {
                "Column": df.columns,
                "Data Type": [
                    str(dtype)
                    for dtype in df.dtypes
                ],
                "Missing": [
                    int(
                        df[column]
                        .isna()
                        .sum()
                    )
                    for column in df.columns
                ],
                "Unique Values": [
                    int(
                        df[column]
                        .nunique()
                    )
                    for column in df.columns
                ],
            }
        )

        st.dataframe(
            column_info,
            width="stretch",
            hide_index=True,
        )

    # ========================================================
    # RUN ANALYSIS
    # ========================================================

    st.divider()

    run_analysis = st.button(
        "🚀 Run NEXUS AI Analysis",
        type="primary",
        width="stretch",
    )

    if not run_analysis:

        st.stop()

    # ========================================================
    # PREPARE FILE
    # ========================================================

    (
        upload_name,
        upload_bytes,
    ) = prepare_api_file(
        df,
        file_name,
        file_bytes,
    )

    endpoint = get_endpoint(
        page
    )

    if endpoint is None:

        st.error(
            "Invalid operation selected."
        )

        st.stop()

    # ========================================================
    # API FILE
    # ========================================================

    files = {
        "file": (
            upload_name,
            upload_bytes,
            "text/csv",
        )
    }

    # ========================================================
    # API REQUEST
    # ========================================================

    try:

        with st.spinner(
            "🧠 NEXUS AI is analyzing your dataset..."
        ):

            response = requests.post(
                f"{API_URL}{endpoint}",
                files=files,
                timeout=180,
            )

    except requests.RequestException as error:

        st.error(
            "Could not connect to NEXUS AI API."
        )

        st.code(
            str(error)
        )

        st.stop()

    # ========================================================
    # API ERROR
    # ========================================================

    if response.status_code != 200:

        st.error(
            f"API returned HTTP "
            f"{response.status_code}"
        )

        st.code(
            response.text
        )

        st.stop()

    # ========================================================
    # RESPONSE
    # ========================================================

    try:

        result = response.json()

    except ValueError:

        st.error(
            "API returned an invalid JSON response."
        )

        st.code(
            response.text
        )

        st.stop()

    st.success(
        "✅ Analysis completed successfully."
    )

    # ========================================================
    # BASIC INFORMATION
    # ========================================================

    st.subheader(
        "NEXUS AI Dataset Information"
    )

    col1, col2, col3, col4 = (
        st.columns(4)
    )

    col1.metric(
        "Rows",
        result.get(
            "rows",
            len(df),
        ),
    )

    col2.metric(
        "Columns",
        result.get(
            "columns",
            len(df.columns),
        ),
    )

    col3.metric(
        "API Version",
        result.get(
            "api_version",
            result.get(
                "version",
                "-",
            ),
        ),
    )

    col4.metric(
        "Engine Version",
        result.get(
            "engine_version",
            "-",
        ),
    )

    # ========================================================
    # PREVIEW
    # ========================================================

    if page == "Preview Dataset":

        st.subheader(
            "Dataset Preview"
        )

        data = result.get(
            "data",
            [],
        )

        if data:

            preview_df = pd.DataFrame(
                data
            )

            st.dataframe(
                preview_df,
                width="stretch",
            )

        else:

            st.info(
                "No preview data returned."
            )

    # ========================================================
    # PROFILE
    # ========================================================

    elif page == "Profile Dataset":

        st.subheader(
            "Dataset Profile"
        )

        col1, col2, col3 = (
            st.columns(3)
        )

        col1.metric(
            "Missing Values",
            result.get(
                "missing_values",
                "-",
            ),
        )

        col2.metric(
            "Duplicate Rows",
            result.get(
                "duplicate_rows",
                "-",
            ),
        )

        col3.metric(
            "Memory MB",
            result.get(
                "memory_usage_mb",
                "-",
            ),
        )

        st.subheader(
            "Numeric Columns"
        )

        numeric_columns = result.get(
            "numeric_columns",
            [],
        )

        if numeric_columns:

            st.write(
                numeric_columns
            )

        else:

            st.info(
                "No numeric columns detected."
            )

        st.subheader(
            "Categorical Columns"
        )

        categorical_columns = result.get(
            "categorical_columns",
            [],
        )

        if categorical_columns:

            st.write(
                categorical_columns
            )

        else:

            st.info(
                "No categorical columns detected."
            )

    # ========================================================
    # FULL ANALYSIS
    # ========================================================

    elif page == "Full Analysis":

        analysis = result.get(
            "results",
            result.get(
                "intelligence",
                {},
            ),
        )

        # ----------------------------------------------------
        # HANDLE WRAPPER
        # ----------------------------------------------------

        if isinstance(
            analysis,
            dict,
        ):

            # Some versions return:
            #
            # results:
            #   intelligence:
            #       ...
            #
            if isinstance(
                analysis.get(
                    "intelligence"
                ),
                dict,
            ):

                analysis = analysis[
                    "intelligence"
                ]

        if not isinstance(
            analysis,
            dict,
        ):

            st.error(
                "The API returned an invalid "
                "intelligence result."
            )

            with st.expander(
                "Raw API Response"
            ):

                st.json(
                    result
                )

            st.stop()

        # ----------------------------------------------------
        # EXECUTIVE INTELLIGENCE
        # ----------------------------------------------------

        render_insight_panel(
            results=analysis,
            dataframe=df,
        )

    # ========================================================
    # RAW API RESPONSE
    # ========================================================

    with st.expander(
        "View Raw API Response",
        expanded=False,
    ):

        st.json(
            result
        )