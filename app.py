"""Streamlit front end for crop yield prediction."""
from pathlib import Path

import pandas as pd
import streamlit as st

from train import (FEATURES, TARGET, load_data, metrics, select_model,
                   split_by_year)

DATA_PATH = Path(__file__).parent / "data" / "crop_yield.csv"

st.set_page_config(page_title="Crop Yield Prediction", page_icon="🌾",
                   layout="wide")


@st.cache_resource(show_spinner="Training models, please wait...", max_entries=2)
def build(source):
    df = load_data(source)
    train, val, test = split_by_year(df)
    comparison, name, model, pred = select_model(train, val, test)
    return df, comparison, name, model, test[TARGET], pred


st.title("🌾 Crop Yield Prediction")
st.caption("Estimate crop yield from location, season, rainfall and inputs.")

if DATA_PATH.exists():
    source = str(DATA_PATH)
else:
    source = st.file_uploader("Upload the crop yield CSV", type="csv")
    if source is None:
        st.info("Upload a CSV, or add it to the repository as data/crop_yield.csv.")
        st.stop()

try:
    df, comparison, best_name, model, actual, predicted = build(source)
except SystemExit as err:  # raised by the data checks in train.py
    st.error(str(err))
    st.stop()

predict_tab, results_tab, explore_tab = st.tabs(
    ["Predict", "Model results", "Explore data"])

with predict_tab:
    left, right = st.columns(2)
    crop = left.selectbox("Crop", sorted(df["crop"].unique()))
    crop_rows = df[df["crop"] == crop]
    state = left.selectbox("State", sorted(crop_rows["state"].unique()))
    rows = crop_rows[crop_rows["state"] == state]
    season = left.selectbox("Season", sorted(rows["season"].unique()))
    year = left.number_input("Year", int(df["crop_year"].min()), 2035,
                             int(df["crop_year"].max()))

    # Defaults are typical values for the chosen crop and state.
    typical = rows[rows["season"] == season].median(numeric_only=True)
    key = f"{crop}-{state}-{season}"
    area = right.number_input("Area (hectares)", min_value=0.1,
                              value=max(float(typical["area"]), 0.1),
                              key=f"area-{key}")
    rain = right.number_input("Annual rainfall (mm)", min_value=0.0,
                              value=float(typical["annual_rainfall"]),
                              key=f"rain-{key}")
    fert = right.number_input("Fertilizer (kg per hectare)", min_value=0.0,
                              value=float(typical["fertilizer_per_area"]),
                              key=f"fert-{key}")
    pest = right.number_input("Pesticide (kg per hectare)", min_value=0.0,
                              value=float(typical["pesticide_per_area"]),
                              key=f"pest-{key}")

    right.caption("In this dataset the fertilizer and pesticide rates are the "
                  "same for all records in a year, so changing them is not a "
                  "reliable test of their effect.")

    if st.button("Predict yield", type="primary"):
        row = pd.DataFrame([[crop, state, season, year, area, rain, fert, pest]],
                           columns=FEATURES)
        st.metric("Predicted yield", f"{model.predict(row)[0]:,.2f}")
        st.caption("Units follow the dataset and can differ between crops.")
        if year > df["crop_year"].max():
            st.warning("This year is beyond the data, so treat the estimate "
                       "with extra caution.")

with results_tab:
    st.subheader(f"Selected model: {best_name}")
    scores = metrics(actual, predicted)
    for col, (label, value) in zip(st.columns(len(scores)), scores.items()):
        col.metric(f"Test {label}", f"{value:,.3f}")
    st.write("Validation comparison")
    st.dataframe(comparison.round(3))
    st.write("Actual vs predicted (test years)")
    st.scatter_chart(pd.DataFrame({"Actual": actual.values,
                                   "Predicted": predicted}),
                     x="Actual", y="Predicted")

with explore_tab:
    chosen = st.selectbox("Crop to explore", sorted(df["crop"].unique()),
                          key="explore")
    data = df[df["crop"] == chosen]
    st.write("Average yield by year")
    st.line_chart(data.groupby("crop_year")[TARGET].mean())
    st.write("Average yield by state")
    st.bar_chart(data.groupby("state")[TARGET].mean())
