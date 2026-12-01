import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="Daraz Daily Orders Prediction", layout="wide")

st.title("Daily Orders Prediction — Model Comparison App")
st.write(
    "Enter today's business information to predict expected daily orders across all three "
    "regression models evaluated in Assignment 04 (**Linear Regression**, **Decision Tree**, and **Random Forest**)."
)

# Load dataset and train all three models using the exact Assignment 04 setup
@st.cache_resource
def load_and_train_models():
    df = pd.read_csv("daraz_daily_orders_synthetic.csv")

    feature_columns = [
        "Website_Visitors",
        "Ad_Spend_PKR",
        "Discount_Percent",
        "Weekend",
    ]
    X = df[feature_columns]
    y = df["Daily_Orders"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    models = {
        "Linear Regression (Recommended)": LinearRegression(),
        "Decision Tree (Tuned)": DecisionTreeRegressor(
            max_depth=2, min_samples_leaf=10, random_state=42
        ),
        "Random Forest (Tuned)": RandomForestRegressor(
            n_estimators=300, max_depth=None, min_samples_leaf=2, random_state=42
        ),
    }

    metrics_rows = []
    for name, mdl in models.items():
        mdl.fit(X_train, y_train)
        preds = mdl.predict(X_test)
        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2 = r2_score(y_test, preds)
        metrics_rows.append(
            {
                "Model": name,
                "Test MAE": round(mae, 2),
                "Test RMSE": round(rmse, 2),
                "Test R²": round(r2, 4),
            }
        )

    return models, pd.DataFrame(metrics_rows)


models, metrics_df = load_and_train_models()

# Sidebar inputs
st.sidebar.header("Enter Business Information")

model_choice = st.sidebar.selectbox(
    "Select Primary Model",
    list(models.keys()),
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
    max_value=30000,
    value=15000,
    step=1000,
)

discount = st.sidebar.slider(
    "Discount Percent",
    min_value=0,
    max_value=40,
    value=15,
    step=1,
)

weekend_choice = st.sidebar.selectbox("Is it a weekend?", ["No", "Yes"])
weekend = 1 if weekend_choice == "Yes" else 0

# Display selected inputs and test-set benchmark table
col1, col2 = st.columns(2)

with col1:
    st.subheader("Your Selected Information")
    st.write("**Selected Model:**", model_choice)
    st.write("**Website Visitors:**", website_visitors)
    st.write("**Ad Spend:**", ad_spend, "PKR")
    st.write("**Discount:**", discount, "%")
    st.write("**Weekend:**", weekend_choice)

with col2:
    st.subheader("Held-Out Test Set Performance (24 Days)")
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)

# Prediction Button
if st.button("Predict Daily Orders"):
    new_day = pd.DataFrame(
        {
            "Website_Visitors": [website_visitors],
            "Ad_Spend_PKR": [ad_spend],
            "Discount_Percent": [discount],
            "Weekend": [weekend],
        }
    )

    selected_model = models[model_choice]
    primary_pred = round(selected_model.predict(new_day)[0])
    st.success(f"**{model_choice}** — Expected Daily Orders: **{primary_pred}**")

    # Side-by-side comparison across all three models
    st.subheader("Comparison Across All Three Models")
    c1, c2, c3 = st.columns(3)
    for col, (name, mdl) in zip([c1, c2, c3], models.items()):
        pred_val = round(mdl.predict(new_day)[0])
        col.metric(label=name, value=f"{pred_val} orders")
