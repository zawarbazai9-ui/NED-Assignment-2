"""
Take-Home Exercise Starter: Karachi Housing Finder (Streamlit UI)
=================================================================
Run: streamlit run week2/day2/04_takehome_karachi_housing/app.py

REAL-WORLD PROBLEM STATEMENT:
- A Karachi property portal receives messy housing listings with inconsistent neighborhood
  names (" dha phase 6 ", "DHA-6", "gulshan"), duplicate listings, and typo prices (-2.5 Cr,
  999 Cr). Homebuyers want to pick their preferred bedrooms, sq ft, and budget and instantly
  see the closest matching homes, plus honest neighborhood and bedroom price charts.

Work order:
1. Clean and query the listings with `housing_service.py`.
2. Match homes to buyer preferences and explore the market with honest charts.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from housing_service import (
    find_similar_homes,
    query_all_listings,
    query_area_summary,
    query_empty_areas,
    run_housing_etl,
)

BASE_DIR = Path(__file__).parent
RAW_DIR = BASE_DIR / "data" / "raw"
DB_PATH = BASE_DIR / "data" / "cleaned" / "karachi_housing.db"

st.set_page_config(page_title="Karachi Housing Finder (Take-Home)", layout="wide")
st.title("Karachi Housing Finder — Week 2 Take-Home Exercise")
st.caption(
    "Scenario: Clean 23 messy Karachi property listings into SQLite (20 clean homes), "
    "match homes by Bedrooms + Sq Ft + Budget, and build 3 honest charts with 'How to read' captions."
)

areas_raw_df = pd.read_csv(RAW_DIR / "areas.csv")
listings_raw_df = pd.read_csv(RAW_DIR / "listings_raw.csv")

if "housing_report" not in st.session_state or not DB_PATH.exists():
    _, initial_report = run_housing_etl(areas_raw_df, listings_raw_df, DB_PATH)
    st.session_state["housing_report"] = initial_report
report = st.session_state["housing_report"]
listings_df = query_all_listings(DB_PATH)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Raw Listings", report["raw_listings"])
col2.metric("Duplicates Removed", report["duplicates_removed"])
col3.metric("Bad / Outlier Prices Dropped", report["negative_prices_dropped"] + report["outlier_prices_dropped"])
col4.metric("Clean Karachi Homes", report["clean_listings"])

st.divider()

active_view = st.radio(
    "Select View:",
    options=[
        "1. Find Similar Homes (Matcher)",
        "2. Neighborhood SQL Explorer",
        "3. Honest EDA Charts (Task 4)",
        "4. Raw vs Clean ETL Audit",
    ],
    horizontal=True,
    key="takehome_housing_view",
)

if active_view == "1. Find Similar Homes (Matcher)":
    st.subheader("Pick Your Ideal Home Specs")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        target_bedrooms = st.radio("Bedrooms", options=[2, 3, 4, 5], index=1, horizontal=True, key="bed_choice")
    with c2:
        target_sqft = st.slider("Area (Sq Ft)", min_value=900, max_value=4500, value=1800, step=100, key="sqft_choice")
    with c3:
        target_price = st.slider(
            "Target Budget (PKR Crore)", min_value=1.0, max_value=12.0, value=3.8, step=0.2, key="price_choice"
        )
    with c4:
        area_options = ["All Areas"] + sorted(listings_df["area_name"].unique().tolist())
        selected_area = st.selectbox("Area Filter (optional)", area_options, key="area_filter")

    candidate_df = listings_df if selected_area == "All Areas" else listings_df[listings_df["area_name"] == selected_area]
    matches_df = find_similar_homes(
        candidate_df,
        target_bedrooms=target_bedrooms,
        target_sqft=target_sqft,
        target_price_crore=target_price,
        top_n=5,
    )
    st.dataframe(matches_df, width="stretch", hide_index=True)

elif active_view == "2. Neighborhood SQL Explorer":
    st.subheader("SQLite Joins & `HAVING`")
    min_listings = st.radio("Minimum Listings (`HAVING COUNT(*) >= ?`)", options=[1, 3, 4], index=0, horizontal=True)
    st.markdown("**Active Neighborhoods (`INNER JOIN + HAVING`):**")
    st.dataframe(
        query_area_summary(DB_PATH, min_listings=min_listings),
        width="stretch",
        hide_index=True,
    )
    st.markdown("**Neighborhoods With ZERO Listings (`LEFT JOIN + IS NULL`):**")
    st.dataframe(query_empty_areas(DB_PATH), width="stretch", hide_index=True)

elif active_view == "3. Honest EDA Charts (Task 4)":
    st.subheader("Karachi Housing Market Charts")
    sns.set_theme(style="whitegrid")

    median_by_area = (
        listings_df.groupby("area_name", as_index=False)["price_crore"]
        .median()
        .sort_values("price_crore", ascending=False)
    )
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(median_by_area["area_name"], median_by_area["price_crore"])
    ax.set_ylim(0, median_by_area["price_crore"].max() * 1.2)
    ax.set_title("Median Price by Neighborhood")
    ax.set_xlabel("Neighborhood")
    ax.set_ylabel("Median Price (PKR Crore)")
    ax.tick_params(axis="x", labelrotation=25)
    for bar, price in zip(bars, median_by_area["price_crore"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{price:.1f}",
            ha="center",
            va="bottom",
        )
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption(
        "How to read: Each bar shows the middle listing price in that neighborhood; "
        "higher bars mean higher prices. The price axis starts at zero."
    )

    median_by_bed = (
        listings_df.groupby("bedrooms")["price_crore"].median().reindex([2, 3, 4, 5])
    )
    bed_labels = [f"{bedrooms} Bed" for bedrooms in median_by_bed.index]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(bed_labels, median_by_bed.to_numpy())
    ax.set_ylim(0, median_by_bed.max() * 1.2)
    ax.set_title("Median Price by Bedrooms")
    ax.set_xlabel("Bedrooms")
    ax.set_ylabel("Median Price (PKR Crore)")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption(
        "How to read: Each bar shows the middle listing price for homes with that "
        "number of bedrooms; the price axis starts at zero."
    )

    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.scatterplot(
        data=listings_df,
        x="sqft",
        y="price_crore",
        hue="area_name",
        s=110,
        ax=ax,
    )
    ax.set_title("Home Size vs Price")
    ax.set_xlabel("Area (Sq Ft)")
    ax.set_ylabel("Price (PKR Crore)")
    ax.legend(title="Neighborhood", loc="upper left")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption(
        "How to read: Each dot is one home. Farther right means larger; higher up "
        "means more expensive. Color identifies the neighborhood."
    )

else:
    st.subheader("Raw vs Clean ETL Audit")
    if st.button("Re-Run Repeatable ETL Pipeline", type="primary"):
        _, fresh_report = run_housing_etl(areas_raw_df, listings_raw_df, DB_PATH)
        st.session_state["housing_report"] = fresh_report
        st.success("ETL re-ran cleanly! Row counts remain identical.")
    left_col, right_col = st.columns([2, 1])
    with left_col:
        st.dataframe(listings_raw_df, width="stretch", hide_index=True)
    with right_col:
        st.json(report)
