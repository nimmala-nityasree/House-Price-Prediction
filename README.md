# House Price Prediction System

A Week 4 advanced internship project: a Streamlit app that estimates house sale prices with Linear Regression.

## Problem statement
Given a home's size, rooms, age, quality and location, predict its sale price.

## Dataset
[Ames Housing](https://jse.amstat.org/v19n3/decock.pdf), compiled by Dean De Cock (Journal of Statistics Education, 2011): 2,930 residential sales in Ames, Iowa, 2006–2010. The CSV was downloaded from the [wblakecannon/ames](https://github.com/wblakecannon/ames) mirror and is included as `data/housing.csv`.

Cleaning selects 16 columns, removes duplicate rows over those columns and drops homes above 4,000 sq ft (as the author advises): 2,922 rows remain.

## Features
- Inputs: living, lot and basement area; bedrooms; full and half baths; garage capacity; fireplaces; year built; overall quality and condition; neighborhood; building type; kitchen quality; central air.
- Engineered: total area, total baths, house age.
- App: home page, validated input form, price estimate, performance charts, about page.

## Technologies
Python, pandas, NumPy, scikit-learn, Joblib, Streamlit, Altair, Matplotlib, Seaborn, Jupyter.

## Installation (Python 3.12)
```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Execution
```bash
streamlit run app.py
python train.py                # optional: retrain
pip install -r requirements-dev.txt && jupyter nbconvert --to notebook --execute --inplace notebooks/house_price_analysis.ipynb
```
To edit the notebook interactively, also run `pip install notebook`.

## Model
Median / most-frequent imputation, standard scaling, one-hot encoding and `LinearRegression` on log(price), saved as one pipeline. The data is split 80/20 (seed 42) before anything is fitted.

| Metric (585 test homes) | Value |
|---|---|
| MAE | $15,028 |
| MSE | 498,475,871 |
| RMSE | $22,327 |
| R² | 0.926 |
| 5-fold CV R² (training set) | 0.917 |
| Median-guess baseline MAE | $55,727 |

Actual vs predicted and residual plots are in the notebook and the app.

## Screenshots
![Home](screenshots/home.png)
![Prediction](screenshots/predict.png)
![Performance](screenshots/performance.png)
![About](screenshots/about.png)

## Deployment (Streamlit Community Cloud)
1. Push the contents of this folder to a GitHub repository.
2. At [share.streamlit.io](https://share.streamlit.io), create an app from that repository.
3. Set the main file to `app.py` and, under Advanced settings, choose Python 3.12.
4. Deploy. No secrets are needed.

If you change the scikit-learn version, run `python train.py` again. Only load Joblib files you trust.

## Limitations
Estimates describe Ames in 2006–2010, not current prices or other cities.

## Future enhancements
Compare Ridge and Lasso, add prediction intervals, use newer local data, and add automated tests in CI.
