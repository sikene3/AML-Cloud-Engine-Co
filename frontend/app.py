import streamlit as st
import pandas as pd
import requests
import io
import plotly.express as px
import plotly.graph_objects as go

pd.set_option("styler.render.max_elements", 10000000)

BACKEND_URL_DEFAULT = "http://backend:8000/predict"
FRAUD_THRESHOLD_DEFAULT = 0.5

TRANSACTION_COLUMNS = [
    "step", "type", "amount",
    "oldbalanceOrg", "newbalanceOrig",
    "oldbalanceDest", "newbalanceDest",
]

VALID_TYPES = {"PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"}

st.set_page_config(page_title="AML Cloud Engine — Dashboard", layout="wide")

st.title("AML Cloud Engine")
st.caption("Anti-Money Laundering — Batch Transaction Screening")

with st.sidebar:
    st.header("Configuration")

    api_key = st.text_input(
        "X-API-Key",
        type="password",
        placeholder="Enter your API key",
        help="The secret key required to authenticate with the prediction backend.",
    )

    backend_url = st.text_input(
        "Backend API URL",
        value=BACKEND_URL_DEFAULT,
        help="The full URL of the prediction endpoint.",
    )

    fraud_threshold = st.slider(
        "Fraud Flag Threshold",
        min_value=0.0,
        max_value=1.0,
        value=FRAUD_THRESHOLD_DEFAULT,
        step=0.05,
        help="Transactions with fraud_probability ≥ this value will be flagged in red.",
    )

    st.divider()

    uploaded_file = st.file_uploader(
        "Upload Transactions",
        type=["csv", "xlsx"],
        help="CSV or Excel file. Must contain columns: step, type, amount, oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest.",
    )

    run_disabled = not api_key or not uploaded_file

    run_clicked = st.button(
        "Run Screening",
        type="primary",
        disabled=run_disabled,
        use_container_width=True,
    )


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {}
    for col in df.columns:
        col_stripped = col.strip()
        col_lower = col_stripped.lower().replace(" ", "").replace("_", "")
        for canonical in TRANSACTION_COLUMNS:
            canonical_lower = canonical.lower().replace("_", "")
            if col_lower == canonical_lower:
                if col_stripped != canonical:
                    rename_map[col] = canonical
                break
    if rename_map:
        df = df.rename(columns=rename_map)
    return df


def validate_row(row: dict, row_index: int) -> list[str]:
    errors = []
    for col in TRANSACTION_COLUMNS:
        if col not in row or pd.isna(row[col]):
            errors.append(f"Row {row_index}: missing '{col}'")
    if row.get("type") not in VALID_TYPES:
        errors.append(
            f"Row {row_index}: invalid type '{row.get('type')}'. "
            f"Must be one of {sorted(VALID_TYPES)}"
        )
    return errors


def highlight_fraud(row: pd.Series, threshold: float) -> list[str]:
    if row.get("fraud_probability", 0.0) >= threshold:
        return ["background-color: #ff4b4b; color: white"] * len(row)
    return [""] * len(row)


if run_clicked and uploaded_file and api_key:
    try:
        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file, engine="openpyxl")
    except Exception as e:
        st.error(f"Failed to read file: {e}")
        st.stop()

    df = normalize_columns(df)

    missing = [c for c in TRANSACTION_COLUMNS if c not in df.columns]
    if missing:
        st.error(
            f"Required columns not found: {', '.join(missing)}. "
            f"Expected: {', '.join(TRANSACTION_COLUMNS)}"
        )
        st.stop()

    df = df[TRANSACTION_COLUMNS]

    total = len(df)
    st.info(f"Loaded **{total}** transactions. Sending to backend...")

    headers = {
        "Content-Type": "application/json",
        "X-API-Key": api_key,
    }

    results = []
    errors = []
    progress_bar = st.progress(0, text="Screening in progress...")
    status_area = st.empty()

    for idx, (_, row) in enumerate(df.iterrows()):
        payload = {
            "step": int(row["step"]),
            "type": str(row["type"]),
            "amount": float(row["amount"]),
            "oldbalanceOrg": float(row["oldbalanceOrg"]),
            "newbalanceOrig": float(row["newbalanceOrig"]),
            "oldbalanceDest": float(row["oldbalanceDest"]),
            "newbalanceDest": float(row["newbalanceDest"]),
        }

        validation_errors = validate_row(payload, idx + 1)
        if validation_errors:
            errors.extend(validation_errors)
            results.append({
                **payload,
                "fraud_probability": None,
                "status": "VALIDATION_ERROR",
            })
            continue

        try:
            resp = requests.post(backend_url, json=payload, headers=headers, timeout=30)
            if resp.status_code == 200:
                data = resp.json()
                results.append({
                    **payload,
                    "fraud_probability": data.get("fraud_probability"),
                    "status": "OK",
                })
            elif resp.status_code == 401:
                st.error("**401 Unauthorized** — Invalid or missing API key. Check your X-API-Key.")
                st.stop()
            else:
                results.append({
                    **payload,
                    "fraud_probability": None,
                    "status": f"HTTP_{resp.status_code}",
                })
                errors.append(f"Row {idx + 1}: HTTP {resp.status_code} — {resp.text[:200]}")
        except requests.ConnectionError:
            results.append({
                **payload,
                "fraud_probability": None,
                "status": "CONNECTION_ERROR",
            })
            errors.append(f"Row {idx + 1}: Connection refused — is the backend running?")
        except requests.Timeout:
            results.append({
                **payload,
                "fraud_probability": None,
                "status": "TIMEOUT",
            })
            errors.append(f"Row {idx + 1}: Request timed out after 30s.")
        except requests.RequestException as e:
            results.append({
                **payload,
                "fraud_probability": None,
                "status": "REQUEST_ERROR",
            })
            errors.append(f"Row {idx + 1}: {e}")

        pct = (idx + 1) / total
        progress_bar.progress(pct, text=f"Screening in progress... {idx + 1}/{total}")
        status_area.caption(f"Last: Row {idx + 1} — {results[-1]['status']}")

    progress_bar.empty()
    status_area.empty()

    results_df = pd.DataFrame(results)

    ok_mask = results_df["status"] == "OK"
    ok_df = results_df[ok_mask].copy()
    ok_df["is_fraud"] = ok_df["fraud_probability"] >= fraud_threshold

    fraud_count = int(ok_df["is_fraud"].sum())
    clean_count = int((~ok_df["is_fraud"]).sum())
    error_count = int((~ok_mask).sum())
    flag_rate = (fraud_count / total * 100) if total > 0 else 0.0

    st.divider()
    st.subheader("Detection Summary")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Transactions", f"{total:,}")
    col2.metric("Flagged (Fraud)", fraud_count, delta=f"{flag_rate:.1f}%", delta_color="inverse")
    col3.metric("Clean", clean_count)
    col4.metric("Errors", error_count)

    if errors:
        with st.expander(f"View {len(errors)} Error(s)", icon="⚠️"):
            for err in errors:
                st.markdown(f"- {err}")

    st.divider()
    st.subheader("Analytics Dashboard")

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        pie_data = pd.DataFrame({
            "Category": ["Clean", "Flagged (Fraud)"],
            "Count": [clean_count, fraud_count],
        })
        fig_pie = px.pie(
            pie_data,
            names="Category",
            values="Count",
            hole=0.45,
            color="Category",
            color_discrete_map={"Clean": "#2ecc71", "Flagged (Fraud)": "#e74c3c"},
        )
        fig_pie.update_traces(
            textinfo="label+percent",
            textfont_size=14,
            marker=dict(line=dict(color="#ffffff", width=2)),
        )
        fig_pie.update_layout(
            title_text="Clean vs Flagged Transactions",
            title_x=0.3,
            title_font_size=16,
            legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5),
            margin=dict(t=50, b=50, l=20, r=20),
            height=400,
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with chart_col2:
        if not ok_df.empty:
            type_counts = (
                ok_df.groupby(["type", "is_fraud"])
                .size()
                .reset_index(name="count")
            )
            type_counts["label"] = type_counts["is_fraud"].map(
                {True: "Flagged", False: "Clean"}
            )
            fig_bar = px.bar(
                type_counts,
                x="type",
                y="count",
                color="label",
                barmode="group",
                color_discrete_map={"Clean": "#2ecc71", "Flagged": "#e74c3c"},
                category_orders={"type": sorted(VALID_TYPES)},
            )
            fig_bar.update_layout(
                title_text="Transactions by Type (Clean vs Flagged)",
                title_x=0.2,
                title_font_size=16,
                xaxis_title="Transaction Type",
                yaxis_title="Count",
                legend=dict(orientation="h", yanchor="bottom", y=-0.3, xanchor="center", x=0.5),
                margin=dict(t=50, b=80, l=20, r=20),
                height=400,
            )
            fig_bar.update_traces(textposition="outside", textfont_size=11)
            st.plotly_chart(fig_bar, use_container_width=True)
        else:
            st.info("No successful predictions to chart by type.")

    if not ok_df.empty:
        fig_hist = px.histogram(
            ok_df,
            x="fraud_probability",
            nbins=50,
            color_discrete_sequence=["#3498db"],
            opacity=0.75,
        )
        fig_hist.add_vline(
            x=fraud_threshold,
            line_width=2,
            line_dash="dash",
            line_color="#e74c3c",
            annotation_text=f"Threshold = {fraud_threshold}",
            annotation_position="top right",
        )
        fig_hist.update_layout(
            title_text="Fraud Probability Distribution",
            title_x=0.35,
            title_font_size=16,
            xaxis_title="Fraud Probability",
            yaxis_title="Transaction Count",
            bargap=0.05,
            margin=dict(t=50, b=50, l=20, r=20),
            height=400,
        )
        st.plotly_chart(fig_hist, use_container_width=True)
    else:
        st.info("No successful predictions to chart distribution.")

    st.divider()
    st.subheader("Screening Results")

    flagged_mask = results_df["fraud_probability"] >= fraud_threshold
    flagged_df = results_df[flagged_mask].copy()

    tab1, tab2 = st.tabs([
        f"🚨 Flagged Transactions ({len(flagged_df)})",
        f"📊 All Transactions ({len(results_df)})",
    ])

    column_config = {
        "fraud_probability": st.column_config.NumberColumn(
            "Fraud Probability",
            format="%.6f",
        ),
        "status": st.column_config.TextColumn(
            "Status",
            width="small",
        ),
    }

    with tab1:
        if flagged_df.empty:
            st.success("No transactions flagged as fraudulent.")
        else:
            styled_flagged = flagged_df.style.apply(
                lambda row: highlight_fraud(row, fraud_threshold), axis=1
            )
            st.dataframe(
                styled_flagged,
                use_container_width=True,
                height=min(35 * len(flagged_df) + 38, 800),
                column_config=column_config,
            )

            flagged_csv = io.StringIO()
            flagged_df.to_csv(flagged_csv, index=False)

            dl_col1, dl_col2 = st.columns(2)
            with dl_col1:
                st.download_button(
                    label="Download Flagged Transactions (CSV)",
                    data=flagged_csv.getvalue(),
                    file_name="aml_flagged_transactions.csv",
                    mime="text/csv",
                )
            with dl_col2:
                full_csv = io.StringIO()
                results_df.to_csv(full_csv, index=False)
                st.download_button(
                    label="Download All Results (CSV)",
                    data=full_csv.getvalue(),
                    file_name="aml_screening_results.csv",
                    mime="text/csv",
                )

    with tab2:
        styled_all = results_df.style.apply(
            lambda row: highlight_fraud(row, fraud_threshold), axis=1
        )
        st.dataframe(
            styled_all,
            use_container_width=True,
            height=min(35 * len(results_df) + 38, 800),
            column_config=column_config,
        )

elif run_clicked and not api_key:
    st.warning("Enter your X-API-Key in the sidebar to begin.")
elif run_clicked and not uploaded_file:
    st.warning("Upload a CSV or Excel file in the sidebar to begin.")
else:
    st.markdown(
        """
        ### How to Use

        1. **Configure** your API key and backend URL in the sidebar.
        2. **Upload** a CSV or Excel file with transaction data.
        3. **Click** *Run Screening* to send each transaction to the AML prediction engine.
        4. **Review** results — rows flagged as fraudulent are highlighted in red.
        5. **Download** the full results as a CSV file.

        #### Expected File Columns

        | Column | Type | Description |
        |--------|------|-------------|
        | `step` | int | Time step (1–744) |
        | `type` | string | PAYMENT, TRANSFER, CASH_OUT, DEBIT, or CASH_IN |
        | `amount` | float | Transaction amount |
        | `oldbalanceOrg` | float | Origin balance before |
        | `newbalanceOrig` | float | Origin balance after |
        | `oldbalanceDest` | float | Destination balance before |
        | `newbalanceDest` | float | Destination balance after |
        """
    )
