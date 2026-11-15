import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------- Page configuration ----------------
st.set_page_config(
    page_title="EV Market Analytics & Prediction Hub", page_icon="⚡", layout="wide"
)
st.title("⚡ Electric Vehicle (EV) Analytics & Prediction Hub")

DATA_FILE = "cleaned_ev_data.csv"

# Features used by each model (chosen from the notebook analysis)
PRICE_NUM = ["horsepower", "battery_capacity_kwh", "range_miles", "top_speed_mph"]
PRICE_CAT = ["brand", "drive_type", "body_type"]
RATING_NUM = ["range_miles", "battery_capacity_kwh"]
RATING_CAT = ["brand"]


# ---------------- Load data ----------------
@st.cache_data
def load_data():
    return pd.read_csv(DATA_FILE)


df = load_data()

needed = set(PRICE_NUM + PRICE_CAT + RATING_NUM + RATING_CAT + ["price_usd", "customer_rating"])
missing = needed - set(df.columns)
if missing:
    st.error(f"The data file is missing these columns: {sorted(missing)}")
    st.stop()


# ---------------- Train models ----------------
def build_model(data, num_cols, cat_cols, target, estimator, scale):
    """Train on 80% of the data and score on the other 20%."""
    X = data[num_cols + cat_cols]
    y = data[target]
    pre = ColumnTransformer(
        [
            ("num", StandardScaler() if scale else "passthrough", num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    pipe = Pipeline([("pre", pre), ("model", estimator)]).fit(X_tr, y_tr)
    pred = pipe.predict(X_te)
    scores = {
        "r2": r2_score(y_te, pred),
        "mae": mean_absolute_error(y_te, pred),
        "baseline_mae": mean_absolute_error(y_te, [y_tr.mean()] * len(y_te)),
    }
    return pipe, scores


@st.cache_resource
def get_models(_data):
    price = build_model(
        _data, PRICE_NUM, PRICE_CAT, "price_usd",
        GradientBoostingRegressor(random_state=42), scale=False,
    )
    rating = build_model(
        _data, RATING_NUM, RATING_CAT, "customer_rating",
        LinearRegression(), scale=True,
    )
    return price, rating


(price_model, price_scores), (rating_model, rating_scores) = get_models(df)


def num_input(container, col, label, key, step=1.0):
    """Number box limited to the range seen in the data."""
    lo, hi = float(df[col].min()), float(df[col].max())
    return container.number_input(
        label, min_value=lo, max_value=hi, value=float(df[col].median()),
        step=step, key=key, help=f"Range in the data: {lo:,.0f} to {hi:,.0f}",
    )


def show_accuracy(scores, unit, fmt):
    with st.expander("How accurate is this model?"):
        a, b, c = st.columns(3)
        a.metric("Test R²", f"{scores['r2']:.2f}")
        b.metric("Average error", fmt(scores["mae"]))
        c.metric("Error if guessing the average", fmt(scores["baseline_mae"]))
        st.caption(f"Scored on cars the model had not seen (20% hold-out). Unit: {unit}.")


# ---------------- SECTION 1: TOP-LEVEL METRICS ----------------
col1, col2, col3, col4 = st.columns(4)
col1.metric(
    "EV Records", f"{len(df):,}",
    help=f"{df['model'].nunique() if 'model' in df.columns else '?'} distinct models, "
         f"{df['brand'].nunique()} brands",
)
col2.metric("Avg Price", f"${df['price_usd'].mean():,.0f}")
col3.metric("Avg Customer Rating", f"{df['customer_rating'].mean():.2f} ⭐")
col4.metric("Avg Range", f"{df['range_miles'].mean():.1f} mi")

st.divider()

# ---------------- SECTION 2: EXPLORATORY CHARTS ----------------
st.subheader("📊 Market Exploration")
left, right = st.columns(2)

fig = px.scatter(
    df, x="battery_capacity_kwh", y="range_miles", color="brand",
    hover_data=["price_usd", "customer_rating"],
    title="Battery Capacity vs. Driving Range",
)
left.plotly_chart(fig)

top_brands = df["brand"].value_counts().head(10).index
avg_price = (
    df[df["brand"].isin(top_brands)].groupby("brand")["price_usd"].mean()
    .sort_values().reset_index()
)
fig2 = px.bar(
    avg_price, x="price_usd", y="brand", orientation="h",
    title="Average Price by Brand (10 brands with most records)",
    labels={"price_usd": "Average price (USD)", "brand": ""},
)
right.plotly_chart(fig2)

st.divider()

# ---------------- SECTION 3: PREDICTION TABS ----------------
tab1, tab2 = st.tabs(["🚗 Predict EV Price", "⭐ Predict Customer Rating"])
brands = sorted(df["brand"].dropna().unique())

with tab1:
    st.subheader("Estimate Vehicle Price")
    with st.form("price_form"):
        r1 = st.columns(3)
        brand = r1[0].selectbox("Brand", brands, key="p_brand")
        drive = r1[1].selectbox("Drive type", sorted(df["drive_type"].dropna().unique()), key="p_drive")
        body = r1[2].selectbox("Body type", sorted(df["body_type"].dropna().unique()), key="p_body")
        r2 = st.columns(4)
        hp = num_input(r2[0], "horsepower", "Horsepower (hp)", "p_hp", 10.0)
        battery = num_input(r2[1], "battery_capacity_kwh", "Battery Capacity (kWh)", "p_batt", 1.0)
        range_val = num_input(r2[2], "range_miles", "Driving Range (miles)", "p_range", 5.0)
        top_speed = num_input(r2[3], "top_speed_mph", "Top Speed (mph)", "p_speed", 1.0)
        price_submitted = st.form_submit_button("Predict Price")

    if price_submitted:
        row = pd.DataFrame(
            [[hp, battery, range_val, top_speed, brand, drive, body]],
            columns=PRICE_NUM + PRICE_CAT,
        )
        pred_price = float(price_model.predict(row)[0])
        st.success(f"Estimated Vehicle Price: **${pred_price:,.0f} USD**")
        st.caption(f"Typical error: about ±${price_scores['mae']:,.0f}")
    show_accuracy(price_scores, "USD", lambda v: f"${v:,.0f}")

with tab2:
    st.subheader("Estimate Customer Rating")
    with st.form("rating_form"):
        q1 = st.columns(3)
        r_brand = q1[0].selectbox("Brand", brands, key="r_brand")
        r_battery = num_input(q1[1], "battery_capacity_kwh", "Battery Capacity (kWh)", "r_batt", 1.0)
        r_range = num_input(q1[2], "range_miles", "Driving Range (miles)", "r_range", 5.0)
        rating_submitted = st.form_submit_button("Predict Rating")

    if rating_submitted:
        row = pd.DataFrame(
            [[r_range, r_battery, r_brand]], columns=RATING_NUM + RATING_CAT
        )
        pred_rating = float(rating_model.predict(row)[0])
        pred_rating = float(np.clip(pred_rating, df["customer_rating"].min(), df["customer_rating"].max()))
        st.success(f"Estimated Customer Rating: **{pred_rating:.2f} ⭐**")
        st.caption(f"Typical error: about ±{rating_scores['mae']:.2f} stars")
    show_accuracy(rating_scores, "stars", lambda v: f"{v:.2f}")

st.caption(
    "Predictions describe patterns in this dataset, which appears to be synthetic. "
    "Treat them as estimates, not real market prices."
)