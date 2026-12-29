"""Predict yield for one record using the saved model.

Example:
    python predict.py --crop Rice --state Punjab --season Kharif --year 2020 \
        --area 1000 --rainfall 700 --fertilizer 150000 --pesticide 300
Only load model files that you created yourself.
"""
import argparse

import joblib
import pandas as pd

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--model", default="outputs/model.joblib")
for name in ("crop", "state", "season"):
    p.add_argument(f"--{name}", required=True)
p.add_argument("--year", type=int, required=True)
for name in ("area", "rainfall", "fertilizer", "pesticide"):
    p.add_argument(f"--{name}", type=float, required=True)
a = p.parse_args()

if a.area <= 0:
    p.error("--area must be greater than 0")

row = pd.DataFrame([{
    "crop": a.crop, "state": a.state, "season": a.season,
    "crop_year": a.year, "area": a.area, "annual_rainfall": a.rainfall,
    "fertilizer_per_area": a.fertilizer / a.area,
    "pesticide_per_area": a.pesticide / a.area,
}])
model = joblib.load(a.model)
print(f"Predicted yield: {model.predict(row)[0]:.3f}")
