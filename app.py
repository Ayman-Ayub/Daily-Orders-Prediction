import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, KFold, cross_val_predict
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="Daraz Daily Orders Prediction", layout="wide")

st.title("Daily Orders Prediction — Comparative Regression App")
st.write(
    "Enter today's business inputs to forecast expected daily orders and compare all three "
    "models evaluated in Assignment 04 (**Linear Regression**, **Decision Tree**, and **Random Forest**)."
)

SEED = 42
FEATURES = ["Website_Visitors", "Ad_Spend_PKR", "Discount_Percent", "Weekend"]
TARGET = "Daily_Orders"


@st.cache_resource
def train_and_evaluate():
    df = pd.read_csv("daraz_daily_orders_synthetic.csv")
    X = df[FEATURES]
    y = df[TARGET]

    # Same 80/20 split as the report and notebook
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED
    )

    # 5-fold CV hyperparameter tuning on training set only (matches Section 3 of notebook)
    dt_grid = GridSearchCV(
        DecisionTreeRegressor(random_state=SEED),
        {"max_depth": [2, 3, 4, 5, 6, 8, None], "min_samples_leaf": [1, 2, 5, 10]},
        cv=5,
        scoring="neg_root_mean_squared_error",
    ).fit(X_train, y_train)

    rf_grid = GridSearchCV(
        RandomForestRegressor(random_state=SEED),
        {
            "n_estimators":,
            "max_depth": [3, 5, None],
            "min_samples_leaf":,
        },
        cv=5,
        scoring="neg_root_mean_squared_error",
    ).fit(X_train, y_train)

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=SEED, **dt_grid.best_params_),
        "Random Forest": RandomForestRegressor(random_state=SEED, **rf_grid.best_params_),
    }

    metrics_rows = []
    safety_margins_90 = {}
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)

    for name, mdl in models.items():
        mdl.fit(X_train, y_train)
        preds = mdl.predict(X_test)
        mse = mean_squared_error(y_test, preds)
        rmse = mse ** 0.5
        mae = mean_absolute_error(y_test, preds)
        r2_test = r2_score(y_test, preds)
        r2_train = r2_score(y_train, mdl.predict(X_train))

        # 90% safety margin from 5-fold OOF residuals (matches Table 5 of notebook)
        oof = cross_val_predict(mdl.__class__(**mdl.get_params()), X, y, cv=kf)
        res = y.values - oof
        margin_90 = float(np.percentile(res, 90))
        safety_margins_90[name] = round(margin_90, 1)

        metrics_rows.append(
            {
                "Model": name,
                "Test MAE": round(mae, 2),
                "Test RMSE": round(rmse, 2),
                "Test R²": round(r2_test, 4),
                "Train R²": round(r2_train, 4),
                "90% Safety Margin (+orders)": round(margin_90, 1),
            }
        )

    return models, pd.DataFrame(metrics_rows), safety_margins_90


models, metrics_df, safety_margins_90 = train_and_evaluate()

# Sidebar Business Inputs
st.sidebar.header("Enter Business Information")

selected_model_name = st.sidebar.selectbox(
    "Primary Model",
    ["Linear Regression", "Decision Tree", "Random Forest"],
    index=0,
)

website_visitors = st.sidebar.slider(
    "Website Visitors",
    min_value=500,
    max_value=7000,
    value=3500,
    step=100,
)

ad_spend = st.sidebar.slider(
    "Ad Spend (PKR)",
    min_value=0,
    max_value=32000,
    value=15000,
    step=1000,
)

discount = st.sidebar.slider(
    "Discount Percent",
    min_value=0,
    max_value=35,
    value=15,
    step=1,
)

weekend_choice = st.sidebar.selectbox("Is it a weekend?", ["No", "Yes"])
weekend = 1 if weekend_choice == "Yes" else 0

add_safety_margin = st.sidebar.checkbox(
    "Include 90% service-level safety stock margin (Table 5)",
    value=False,
)

# Layout: Selected Inputs & Benchmark Table
col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Your Selected Information")
    st.write("**Primary Model:**", selected_model_name)
    st.write("**Website Visitors:**", website_visitors)
    st.write("**Ad Spend:**", ad_spend, "PKR")
    st.write("**Discount:**", discount, "%")
    st.write("**Weekend:**", weekend_choice)

with col2:
    st.subheader("Model Benchmark Summary (Test Set & Table 5)")
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)

# Prediction Action
if st.button("Predict Daily Orders"):
    new_day = pd.DataFrame(
        {
            "Website_Visitors": [website_visitors],
            "Ad_Spend_PKR": [ad_spend],
            "Discount_Percent": [discount],
            "Weekend": [weekend],
        }
    )

    primary_model = models[selected_model_name]
    raw_pred = float(primary_model.predict(new_day))
    margin = safety_margins_90[selected_model_name] if add_safety_margin else 0.0
    final_orders = round(raw_pred + margin)

    if add_safety_margin:
        st.success(
            f"**{selected_model_name}** Expected Daily Orders: **{final_orders}** "
            f"(Base forecast: {round(raw_pred)} + {margin} safety margin)"
        )
    else:
        st.success(f"**{selected_model_name}** Expected Daily Orders: **{final_orders}**")

    st.subheader("Side-by-Side Model Predictions")
    c1, c2, c3 = st.columns(3)
    for col, (name, mdl) in zip([c1, c2, c3], models.items()):
        p = float(mdl.predict(new_day))
        m = safety_margins_90[name] if add_safety_margin else 0.0
        col.metric(
            label=f"{name}{' (Recommended)' if name == 'Linear Regression' else ''}",
            value=f"{round(p + m)} orders",
            delta=f"+{m} safety buffer" if add_safety_margin else None,
        )
