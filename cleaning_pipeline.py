import pandas as pd
import numpy as np


def clean_agent_data(txns, agents):
    """
    Clean agent transaction data and return a cleaned DataFrame
    together with a cleaning log.

    Parameters
    ----------
    txns : pandas.DataFrame
        Transaction data.
    agents : pandas.DataFrame
        Agent registry.

    Returns
    -------
    clean_df : pandas.DataFrame
        Cleaned and merged transaction dataset.
    log : list
        List of cleaning actions performed.
    """

    log = []

    # -----------------------------
    # Remove duplicate transactions
    # -----------------------------
    rows_before = len(txns)

    txns = txns.drop_duplicates(
        subset="txn_id"
    ).copy()

    duplicates_removed = rows_before - len(txns)

    log.append(
        f"Removed {duplicates_removed} duplicate txn_id records."
    )

    # -----------------------------
    # Standardize transaction types
    # -----------------------------
    txns["txn_type"] = (
        txns["txn_type"]
        .astype(str)
        .str.strip()
        .str.title()
    )

    log.append(
        "Standardized transaction types."
    )

    # -----------------------------
    # Convert amount to numeric
    # -----------------------------
    txns["amount"] = pd.to_numeric(
        txns["amount"],
        errors="coerce"
    )

    txns["amount_imputed"] = txns["amount"].isna()

    missing_count = txns["amount_imputed"].sum()

    median_amount = txns["amount"].median()

    txns["amount"] = txns["amount"].fillna(
        median_amount
    )

    log.append(
        f"Imputed {missing_count} missing/invalid amounts using median."
    )

    # -----------------------------
    # Convert transaction dates
    # -----------------------------
    txns["txn_date"] = pd.to_datetime(
        txns["txn_date"],
        errors="coerce"
    )

    invalid_dates = txns["txn_date"].isna().sum()

    log.append(
        f"Found {invalid_dates} invalid dates."
    )

    # -----------------------------
    # Outlier detection (IQR)
    # -----------------------------
    q1 = txns["amount"].quantile(0.25)
    q3 = txns["amount"].quantile(0.75)

    iqr = q3 - q1

    lower = q1 - (1.5 * iqr)
    upper = q3 + (1.5 * iqr)

    txns["is_outlier"] = (
        (txns["amount"] < lower)
        | (txns["amount"] > upper)
    )

    outliers = txns["is_outlier"].sum()

    log.append(
        f"Flagged {outliers} outlier transactions."
    )

    # -----------------------------
    # Merge with agent register
    # -----------------------------
    clean_df = txns.merge(
        agents,
        on="agent_id",
        how="left"
    )

    unknown_agents = clean_df[
        "county"
    ].isna().sum()

    log.append(
        f"Detected {unknown_agents} transactions with unknown agents."
    )

    return clean_df, log
