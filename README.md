# Crop Yield Prediction in India using Machine Learning

Predicts crop yield from crop, state, season, year, cultivated area, rainfall,
fertilizer and pesticide use.

## Dataset
Download "Agricultural Crop Yield in Indian States" from Kaggle and save the CSV
as `data/crop_yield.csv`. To deploy, commit this file too (check the dataset's licence on Kaggle first).

Required columns: Crop, Crop_Year, Season, State, Area, Annual_Rainfall,
Fertilizer, Pesticide, Yield.

## Run
```bash
pip install -r requirements.txt
python train.py
python train.py --crops Rice Wheat Maize   # optional: selected crops only
```

## Web app
```bash
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Push this project, including `data/crop_yield.csv`, to GitHub.
2. Sign in at https://share.streamlit.io with GitHub.
3. Create an app, select the repository and branch, set the main file to
   `app.py`, and deploy.

The app trains the model on first load and caches it.

## Method
- Cleaning: remove duplicates, missing values and invalid areas.
- Features: fertilizer and pesticide are converted to per-area rates.
- `Production` is excluded to prevent data leakage.
- Target is log-transformed because yield is highly skewed.
- Split by year: oldest for training, then validation, newest for testing.
- Models: Ridge, Decision Tree, Random Forest, Gradient Boosting.
- The model with the lowest validation RMSLE (a relative error) is retrained and tested once.

## Outputs (in `outputs/`)
| File | Contents |
|---|---|
| model_comparison.csv | Validation scores for each model |
| test_metrics.csv | Test scores of the chosen model and a baseline |
| error_by_crop.csv | Error for each crop |
| actual_vs_predicted.png | Prediction plot |
| feature_importance.png | Permutation importance |
| model.joblib | Saved model |

## Predict
```bash
python predict.py --crop Rice --state Punjab --season Kharif --year 2020 \
    --area 1000 --rainfall 700 --fertilizer 150000 --pesticide 300
```

## Limitations
- Fertilizer and pesticide per area are the same for all records in a year,
  so their effect cannot be learned from this dataset.
- Coconut yields are far larger than other crops and dominate MAE, RMSE and R2.
- State-level data hides differences between districts and farms.
- Annual rainfall ignores when the rain fell.
- No soil or temperature information.
- Crops may be measured in different units, so compare errors crop by crop.
