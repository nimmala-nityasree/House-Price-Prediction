"""Streamlit interface. Loads the saved pipeline; never retrains."""
from pathlib import Path
import altair as alt
import joblib
import pandas as pd
import streamlit as st
from features import FEATURES

ROOT = Path(__file__).parent
BLUE = "#1554C0"
QUALITY = {"Poor": "Po", "Fair": "Fa", "Typical": "TA", "Good": "Gd", "Excellent": "Ex"}
BUILDINGS = {"Single-family": "1Fam", "Two-family conversion": "2fmCon", "Duplex": "Duplex",
             "Townhouse (end unit)": "TwnhsE", "Townhouse (inside unit)": "Twnhs"}

st.set_page_config(page_title="Ames Home Valuer", page_icon="🏠", layout="wide")
st.markdown("""<style>
.block-container{max-width:1100px;padding-top:4.5rem}
.hero{background:#0E3A85;color:#fff;border-radius:10px;padding:2.5rem;margin-bottom:1.5rem}
.hero h1{color:#fff;margin:0;padding:0 0 .6rem}.hero p{margin:0;max-width:60ch;font-size:1.1rem}
[data-testid="stMetric"]{border:1px solid #CFDDF3;border-radius:8px;padding:1rem}
.price{border-left:6px solid #1554C0;background:#EEF4FD;padding:1.2rem 1.5rem;border-radius:6px}
.price strong{display:block;font-size:2.6rem;color:#0E3A85}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def load_bundle():
    return joblib.load(ROOT / "models" / "house_price_model.joblib")


@st.cache_data
def load_data():
    return pd.read_csv(ROOT / "data" / "cleaned_housing.csv")


try:
    bundle, data = load_bundle(), load_data()
except Exception as exc:
    st.error(f"Could not load the model or data. Run `python train.py`, then restart. Details: {exc}")
    st.stop()
metrics = bundle["metrics"]


def headline_metrics():
    a, b, c, d = st.columns(4)
    a.metric("R² on unseen homes", f"{metrics['r2']:.3f}")
    b.metric("Mean absolute error", f"${metrics['mae']:,.0f}")
    c.metric("Root mean squared error", f"${metrics['rmse']:,.0f}")
    d.metric("Homes in dataset", f"{len(data):,}")


def home():
    st.markdown('<div class="hero"><h1>Estimate a home’s sale price</h1><p>Describe a house in '
                'Ames, Iowa and get an estimate from a linear regression model trained on real '
                'sales from 2006 to 2010.</p></div>', unsafe_allow_html=True)
    if st.button("Estimate a price", type="primary"):
        st.switch_page(predict_page)
    headline_metrics()
    st.subheader("What homes sold for")
    hist = alt.Chart(data).mark_bar(color=BLUE).encode(
        x=alt.X("price:Q", bin=alt.Bin(maxbins=40), title="Sale price (USD)"),
        y=alt.Y("count()", title="Homes"))
    st.altair_chart(hist, width="stretch")


def predict():
    st.title("Property details")
    with st.form("property"):
        a, b, c = st.columns(3)
        with a:
            st.subheader("Size")
            living = st.number_input("Living area above ground (sq ft)", 300, 4000, 1500, 50)
            lot = st.number_input("Lot area (sq ft)", 1000, 100000, 9500, 250)
            basement = st.number_input("Basement area (sq ft, 0 if none)", 0, 3500, 900, 50)
            garage = st.number_input("Garage capacity (cars)", 0, 5, 2)
            fire = st.number_input("Fireplaces", 0, 4, 1)
        with b:
            st.subheader("Rooms and age")
            beds = st.number_input("Bedrooms above ground", 0, 8, 3)
            full = st.number_input("Full bathrooms above ground", 0, 4, 2)
            half = st.number_input("Half bathrooms above ground", 0, 2, 0)
            year = st.number_input("Year built", 1872, 2010, 1975)
            air = st.radio("Central air conditioning", ["Yes", "No"], horizontal=True)
        with c:
            st.subheader("Location and finish")
            hoods = sorted(data["neighborhood"].unique())
            hood = st.selectbox("Neighborhood (dataset code)", hoods, hoods.index("NAmes"))
            building = st.selectbox("Building type", list(BUILDINGS))
            quality = st.slider("Overall material and finish (1–10)", 1, 10, 6)
            condition = st.slider("Overall condition (1–9)", 1, 9, 5)
            kitchen = st.select_slider("Kitchen quality", list(QUALITY), "Typical")
        submitted = st.form_submit_button("Predict price", type="primary", width="stretch")
    if not submitted:
        return
    if beds > 0 and living / beds < 150:
        st.error("That is under 150 sq ft of living area per bedroom. Reduce bedrooms or increase area.")
        return
    if full + half == 0:
        st.error("Enter at least one bathroom.")
        return
    row = dict(living_area=living, lot_area=lot, basement_area=basement, bedrooms=beds,
               full_baths=full, half_baths=half, garage_cars=garage, fireplaces=fire,
               year_built=year, quality=quality, condition=condition, neighborhood=hood,
               building_type=BUILDINGS[building], kitchen_quality=QUALITY[kitchen],
               central_air=air[0])
    try:
        price = float(bundle["model"].predict(pd.DataFrame([row])[FEATURES])[0])
    except Exception as exc:
        st.error(f"Prediction failed. Check the inputs and try again. Details: {exc}")
        return
    st.markdown(f'<div class="price">Estimated sale price<strong>${price:,.0f}</strong>'
                f'Typical test error is about ${metrics["mae"]:,.0f} either way. '
                'Prices reflect the 2006–2010 market.</div>', unsafe_allow_html=True)
    if lot > data["lot_area"].quantile(0.99) or price > data["price"].max():
        st.warning("This home is unusual for the dataset, so treat the estimate with extra caution.")


def performance():
    st.title("Model performance")
    headline_metrics()
    st.write(f"Trained on {metrics['train_rows']:,} homes and tested on {metrics['test_rows']:,}. "
             f"MSE: {metrics['mse']:,.0f}. Five-fold cross-validation R²: {metrics['cv_r2']:.3f}. "
             f"Guessing the median price every time gives an MAE of ${metrics['baseline_mae']:,.0f}.")
    test = bundle["test"].assign(residual=lambda t: t.actual - t.predicted)
    a, b = st.columns(2)
    base = alt.Chart(test).mark_circle(color=BLUE, opacity=.5)
    line = alt.Chart(pd.DataFrame({"v": [test.actual.min(), test.actual.max()]})).mark_line(
        color="#10233F").encode(x="v:Q", y="v:Q")
    a.subheader("Actual vs predicted")
    a.altair_chart(base.encode(x=alt.X("actual:Q", title="Actual (USD)"),
                               y=alt.Y("predicted:Q", title="Predicted (USD)")) + line, width="stretch")
    b.subheader("Residuals")
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule().encode(y="y:Q")
    b.altair_chart(base.encode(x=alt.X("predicted:Q", title="Predicted (USD)"),
                               y=alt.Y("residual:Q", title="Actual − predicted")) + zero, width="stretch")


def about():
    st.title("About the project")
    st.markdown("""
This Week 4 internship project predicts house prices with scikit-learn's `LinearRegression`.

**Data.** Ames Housing, compiled by Dean De Cock from the Ames Assessor's Office (2,930 sales, 2006–2010).

**Method.** 15 inputs, 3 engineered features, median and most-frequent imputation, scaling,
one-hot encoding and a log-transformed target, all saved as one pipeline.

**Limits.** Estimates apply only to Ames in that period. They are not a current valuation
and do not transfer to other cities.
""")


predict_page = st.Page(predict, title="Predict")
st.navigation([st.Page(home, title="Home", default=True), predict_page,
               st.Page(performance, title="Model performance"), st.Page(about, title="About")],
              position="top").run()
