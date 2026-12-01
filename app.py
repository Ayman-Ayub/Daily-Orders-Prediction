from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.tree import DecisionTreeRegressor

st.set_page_config(page_title="Daraz Daily Orders Prediction", layout="wide")

st.title("Daily Orders Prediction: Comparative Regression App")
st.write(
    "Enter today's business inputs to forecast expected daily orders and compare the three "
    "models evaluated in Assignment 04 (**Linear Regression**, **Decision Tree** and **Random Forest**)."
)

SEED = 42
DATA_FILE = Path(__file__).parent / "daraz_daily_orders_synthetic.csv"
FEATURES = ["Website_Visitors", "Ad_Spend_PKR", "Discount_Percent", "Weekend"]
TARGET = "Daily_Orders"
MODEL_NAMES = ["Linear Regression", "Decision Tree", "Random Forest"]


@st.cache_resource
def train_and_evaluate():
    df = pd.read_csv(DATA_FILE)
    X, y = df[FEATURES], df[TARGET]

    # Same 80/20 split as the report and the notebook
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=SEED)

    # Best hyperparameters found by the 5-fold CV grid search on the TRAINING set only
    # (Section 3 of Assignment04_DailyOrders_Notebook.ipynb). They are fixed here so the app starts fast.
    best_dt = {"max_depth": 2, "min_samples_leaf": 10}
    best_rf = {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 2}

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=SEED, **best_dt),
        "Random Forest": RandomForestRegressor(random_state=SEED, **best_rf),
    }

    rows, margins_90 = [], {}
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    for name, mdl in models.items():
        mdl.fit(X_train, y_train)
        pred = mdl.predict(X_test)
        mse = mean_squared_error(y_test, pred)

        # 90% safety margin from out-of-fold residuals on all 120 days (report Table 5)
        oof = cross_val_predict(mdl.__class__(**mdl.get_params()), X, y, cv=kf)
        margins_90[name] = round(float(np.percentile(y.values - oof, 90)), 1)

        rows.append(
            {
                "Model": name,
                "Test MAE": round(mean_absolute_error(y_test, pred), 2),
                "Test MSE": round(mse, 1),
                "Test RMSE": round(mse ** 0.5, 2),
                "Test R²": round(r2_score(y_test, pred), 4),
                "Train R²": round(r2_score(y_train, mdl.predict(X_train)), 4),
                "90% Safety Margin (+orders)": margins_90[name],
            }
        )

    return models, pd.DataFrame(rows), margins_90, df


with st.spinner("Training the three models (a few seconds the first time)..."):
    models, metrics_df, margins_90, data = train_and_evaluate()

# ----------------------------- Sidebar inputs -----------------------------
st.sidebar.header("Enter Business Information")

selected_model = st.sidebar.selectbox("Primary Model", MODEL_NAMES, index=0)

website_visitors = st.sidebar.slider("Website Visitors", min_value=500, max_value=7000, value=3500, step=100)
ad_spend = st.sidebar.slider("Ad Spend (PKR)", min_value=0, max_value=32000, value=15000, step=1000)
discount = st.sidebar.slider("Discount Percent", min_value=0, max_value=30, value=15, step=1)
weekend_choice = st.sidebar.selectbox("Is it a weekend?", ["No", "Yes"])
weekend = 1 if weekend_choice == "Yes" else 0

add_margin = st.sidebar.checkbox("Add 90% safety margin (covers demand on about 90% of days)", value=False)

# ----------------------------- Main layout -----------------------------
col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Your Selected Information")
    st.write("**Primary Model:**", selected_model)
    st.write("**Website Visitors:**", website_visitors)
    st.write("**Ad Spend:**", ad_spend, "PKR")
    st.write("**Discount:**", discount, "%")
    st.write("**Weekend:**", weekend_choice)

with col2:
    st.subheader("Model Benchmark Summary (24-day test set)")
    st.dataframe(metrics_df, hide_index=True)
    st.caption(
        "Lower MAE, MSE and RMSE are better; R² closer to 1 is better. "
        "The data are synthetic (120 days), so results are indicative."
    )

# Warn when an input is outside the range the models were trained on
warnings = []
for label, col, value in [
    ("Website visitors", "Website_Visitors", website_visitors),
    ("Ad spend", "Ad_Spend_PKR", ad_spend),
    ("Discount", "Discount_Percent", discount),
]:
    lo, hi = data[col].min(), data[col].max()
    if value < lo or value > hi:
        warnings.append(f"{label} {value:,} is outside the training range ({lo:,.0f} to {hi:,.0f}).")
if warnings:
    st.warning("Extrapolation warning: " + " ".join(warnings) + " Predictions may be unreliable.")

# ----------------------------- Prediction -----------------------------
if st.button("Predict Daily Orders"):
    new_day = pd.DataFrame(
        {
            "Website_Visitors": [website_visitors],
            "Ad_Spend_PKR": [ad_spend],
            "Discount_Percent": [discount],
            "Weekend": [weekend],
        }
    )

    base = {name: float(mdl.predict(new_day)[0]) for name, mdl in models.items()}
    margin = margins_90[selected_model] if add_margin else 0.0
    final_orders = round(base[selected_model] + margin)

    if add_margin:
        st.success(
            f"**{selected_model}** expected daily orders: **{final_orders}** "
            f"(base forecast {round(base[selected_model])} + {margin} safety margin)"
        )
    else:
        st.success(f"**{selected_model}** expected daily orders: **{final_orders}**")

    st.subheader("Side-by-Side Predictions (all three models)")
    cols = st.columns(3)
    for col, name in zip(cols, MODEL_NAMES):
        m = margins_90[name] if add_margin else 0.0
        col.metric(
            label=name + (" (recommended)" if name == "Linear Regression" else ""),
            value=f"{round(base[name] + m)} orders",
            delta=f"+{m} safety buffer" if add_margin else None,
        )
    st.caption("Linear Regression is recommended in the report: it has the lowest test RMSE and cross-validated RMSE.")