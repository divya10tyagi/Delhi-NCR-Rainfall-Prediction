import streamlit as st
import joblib
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(
    page_title="Delhi NCR Rain & Rainfall Predictor",
    page_icon="🌧️",
    layout="wide"
)

# --------------------------------------------------
# LOAD MODELS
# --------------------------------------------------
@st.cache_resource
def load_models():
    clf = joblib.load("rain_classifier_model.pkl")
    reg = joblib.load("rain_regressor_model.pkl")
    clf_features = joblib.load("model_features.pkl")
    reg_features = joblib.load("regressor_features.pkl")
    return clf, reg, clf_features, reg_features

try:
    clf_model, reg_model, clf_feature_names, reg_feature_names = load_models()
    models_loaded = True
except Exception as e:
    models_loaded = False
    st.error(
        "Model files not found! Make sure these files are in the same folder:\n"
        "- rain_classifier_model.pkl\n"
        "- rain_regressor_model.pkl\n"
        "- model_features.pkl\n"
        "- regressor_features.pkl"
    )
    st.exception(e)

# --------------------------------------------------
# HELPERS
# --------------------------------------------------
MONTH_MAP = {
    "January": 1, "February": 2, "March": 3, "April": 4,
    "May": 5, "June": 6, "July": 7, "August": 8,
    "September": 9, "October": 10, "November": 11, "December": 12
}

def build_feature_df(input_data: dict, feature_list: list) -> pd.DataFrame:
    """
    Build a one-row DataFrame with columns ordered according to feature_list.
    Raises a clear error if any required feature is missing.
    """
    df = pd.DataFrame([input_data])
    missing = [f for f in feature_list if f not in df.columns]
    if missing:
        raise ValueError(f"Missing features for model: {missing}")
    return df[feature_list]

def rainfall_severity(mm: float) -> str:
    """
    Simple severity label based on rainfall amount (approx IMD style).
    """
    if mm < 0.1:
        return "No effective rain"
    elif mm < 2.5:
        return "Very Light Rain"
    elif mm < 7.6:
        return "Light Rain"
    elif mm < 35:
        return "Moderate Rain"
    elif mm < 64.5:
        return "Heavy Rain"
    elif mm < 124.4:
        return "Very Heavy Rain"
    else:
        return "Extremely Heavy Rain"

# --------------------------------------------------
# TITLE / SIDEBAR
# --------------------------------------------------
st.title("Delhi NCR Rain & Rainfall Prediction System")
st.markdown("**Predicting tomorrow's rain and rainfall amount using 10 years of Delhi NCR weather data.**")
st.markdown("---")

with st.sidebar:
    st.header("Classification Model (Rain / No Rain)")
    st.metric("Accuracy", "86.19%")
    st.metric("F1-Score", "81.64%")
    st.metric("ROC-AUC", "92.47%")

    st.markdown("---")
    st.header("Regression Model (Rainfall mm)")
    st.metric("RMSE", "4.82 mm")
    st.metric("R² Score", "0.54")

    st.markdown("---")
    st.subheader("About")
    st.info(
        """
        This hybrid system predicts:

        1. **If it will rain tomorrow** (Yes/No + Probability)
        2. **How much it will rain** (mm), when rain is expected

        **Data:** 2014–2024 (10 years)  
        **Region:** Delhi NCR (6 cities)  
        **Models:** Random Forest Classifier + Random Forest Regressor
        """
    )

# --------------------------------------------------
# TABS
# --------------------------------------------------
tab1, tab2, tab3 = st.tabs(["Prediction", "Model Insights", "How It Works"])

# --------------------------------------------------
# TAB 1 – PREDICTION
# --------------------------------------------------
with tab1:
    st.header("Enter Today's Weather Data")

    col1, col2, col3 = st.columns(3)

    with col1:
        temp_min = st.number_input(
            "Minimum Temperature (°C)",
            min_value=-10.0,
            max_value=50.0,
            value=24.1,
            step=0.1,
            help="Today's minimum temperature"
        )

        rain_today = st.number_input(
            "Rainfall Today (mm)",
            min_value=0.0,
            max_value=500.0,
            value=5.0,
            step=0.1,
            help="Total rainfall received today"
        )

    with col2:
        temp_max = st.number_input(
            "Maximum Temperature (°C)",
            min_value=-10.0,
            max_value=50.0,
            value=31.2,
            step=0.1,
            help="Today's maximum temperature"
        )

        humidity = st.slider(
            "Average Humidity (%)",
            min_value=0,
            max_value=100,
            value=78,
            help="Today's average relative humidity"
        )

    with col3:
        precip_hours = st.number_input(
            "Precipitation Hours",
            min_value=0.0,
            max_value=24.0,
            value=3.0,
            step=0.5,
            help="Hours of precipitation today"
        )

        wind_speed = st.number_input(
            "Max Wind Speed (km/h)",
            min_value=0.0,
            max_value=150.0,
            value=14.0,
            step=0.5,
            help="Today's maximum wind speed"
        )

    st.markdown("---")

    col_month, _ = st.columns([1, 3])
    with col_month:
        month_name = st.selectbox(
            "Current Month (for seasonality)",
            list(MONTH_MAP.keys()),
            index=6  # July default
        )
    month_value = MONTH_MAP[month_name]

    st.markdown("---")

    if st.button("Predict Tomorrow's Weather & Rainfall", type="primary", use_container_width=True):
        if not models_loaded:
            st.error("Models not loaded. Please check model files in the app directory.")
        else:
            # ------------------------
            # Build input dictionary
            # ------------------------
            input_data = {
                "temperature_2m_min": temp_min,
                "rain_sum": rain_today,
                "relative_humidity_2m_mean": humidity,
                "precipitation_hours": precip_hours,
                "temperature_2m_max": temp_max,
                "wind_speed_10m_max": wind_speed,
                "month": month_value
            }

            try:
                # Classifier input
                clf_df = build_feature_df(input_data, clf_feature_names)
                # Regressor input
                reg_df = build_feature_df(input_data, reg_feature_names)

                # ------------------------
                # CLASSIFICATION
                # ------------------------
                rain_pred = clf_model.predict(clf_df)[0]
                rain_prob = clf_model.predict_proba(clf_df)[0, 1]

                # Confidence
                if rain_prob > 0.8 or rain_prob < 0.2:
                    confidence_label = "High"
                    confidence_color = "green"
                elif rain_prob > 0.65 or rain_prob < 0.35:
                    confidence_label = "Medium"
                    confidence_color = "orange"
                else:
                    confidence_label = "Low"
                    confidence_color = "red"

                # ------------------------
                # REGRESSION (RAIN mm)
                # ------------------------
                rain_mm_pred = reg_model.predict(reg_df)[0]
                # avoid negative predictions
                rain_mm_pred = float(max(rain_mm_pred, 0.0))
                severity_label = rainfall_severity(rain_mm_pred)

                # ------------------------
                # DISPLAY RESULTS
                # ------------------------
                st.markdown("---")
                st.header("Prediction Results")

                main_col, gauge_col = st.columns([2, 1])

                with main_col:
                    if rain_pred == 1:
                        st.success("### 🌧️ RAIN EXPECTED TOMORROW")
                    else:
                        st.info("### ☀️ NO RAIN EXPECTED TOMORROW")

                    sub_c1, sub_c2, sub_c3 = st.columns(3)

                    with sub_c1:
                        st.metric("Rain Probability", f"{rain_prob:.1%}")

                    with sub_c2:
                        st.metric("Confidence", confidence_label)

                    with sub_c3:
                        if rain_pred == 1:
                            st.metric("Predicted Rainfall", f"{rain_mm_pred:.1f} mm")
                        else:
                            st.metric("Predicted Rainfall", "≈ 0.0 mm")

                    if rain_pred == 1:
                        st.markdown(
                            f"**Rainfall Severity:** `{severity_label}`  "
                            "(based on predicted mm of rain)"
                        )
                    else:
                        st.markdown(
                            "Rainfall severity is reported as `No effective rain` "
                            "because the classifier predicts no rain."
                        )

                with gauge_col:
                    # Probability gauge
                    fig = go.Figure(
                        go.Indicator(
                            mode="gauge+number+delta",
                            value=rain_prob * 100,
                            domain={'x': [0, 1], 'y': [0, 1]},
                            title={'text': "Rain Probability", 'font': {'size': 20}},
                            delta={'reference': 50, 'increasing': {'color': "blue"}},
                            gauge={
                                'axis': {'range': [0, 100], 'tickwidth': 1},
                                'bar': {'color': "darkblue"},
                                'bgcolor': "white",
                                'borderwidth': 2,
                                'bordercolor': "gray",
                                'steps': [
                                    {'range': [0, 30], 'color': 'lightgreen'},
                                    {'range': [30, 70], 'color': 'lightyellow'},
                                    {'range': [70, 100], 'color': 'lightcoral'}
                                ],
                                'threshold': {
                                    'line': {'color': "red", 'width': 4},
                                    'thickness': 0.75,
                                    'value': 50
                                }
                            }
                        )
                    )
                    fig.update_layout(height=260, margin=dict(t=40, b=0, l=0, r=0))
                    st.plotly_chart(fig, use_container_width=True)

                # Input summary
                with st.expander("View Input Summary"):
                    input_df = pd.DataFrame([input_data]).T
                    input_df.columns = ['Value']
                    st.dataframe(input_df, use_container_width=True)

            except Exception as e:
                st.error("There was an error while preparing features for the models.")
                st.exception(e)

# --------------------------------------------------
# TAB 2 – MODEL INSIGHTS
# --------------------------------------------------
with tab2:
    st.header("Model Performance Insights")

    col1, col2 = st.columns(2)

    # CLASSIFIER METRICS
    with col1:
        st.subheader("Classification Metrics (Rain / No Rain)")
        clf_metrics_df = pd.DataFrame({
            'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC'],
            'Score': [0.8619, 0.8203, 0.8125, 0.8164, 0.9247]
        })

        fig = px.bar(
            clf_metrics_df,
            x='Metric',
            y='Score',
            color='Score',
            color_continuous_scale='Blues',
            text='Score'
        )
        fig.update_traces(texttemplate='%{text:.2%}', textposition='outside')
        fig.update_layout(showlegend=False, height=380)
        st.plotly_chart(fig, use_container_width=True)

    # REGRESSOR METRICS
    with col2:
        st.subheader("Regression Metrics (Rainfall mm)")
        reg_metrics_df = pd.DataFrame({
            'Metric': ['MSE', 'RMSE', 'R² Score'],
            'Score': [23.23, 4.82, 0.542]
        })
        st.dataframe(reg_metrics_df, hide_index=True, use_container_width=True)

        st.markdown(
            """
            **Interpretation:**
            - **RMSE ≈ 4.8 mm** → average prediction error in rainfall amount  
            - **R² ≈ 0.54** → model explains ~54% of variation in rainfall  
            - Good performance for highly noisy rainfall data.
            """
        )

    st.subheader("Model Comparison (Classification Only)")
    comparison_df = pd.DataFrame({
        'Model': ['Random Forest', 'XGBoost', 'LightGBM', 'Logistic Reg'],
        'Accuracy': [0.8619, 0.8593, 0.8565, 0.8234],
        'F1-Score': [0.8164, 0.8134, 0.8105, 0.7698],
        'ROC-AUC': [0.9247, 0.9235, 0.9221, 0.9005]
    })
    st.dataframe(comparison_df, use_container_width=True, hide_index=True)

# --------------------------------------------------
# TAB 3 – HOW IT WORKS
# --------------------------------------------------
with tab3:
    st.header("How Does It Work?")

    col1, col2 = st.columns([3, 2])

    with col1:
        st.subheader("Methodology")
        st.markdown(
            """
            ### 1. Data Collection
            - 10 years of daily weather data (2014–2024)  
            - 6 cities in Delhi NCR (Delhi, Noida, Ghaziabad, Gurugram, Faridabad, Greater Noida)  
            - ~24,000 daily records

            ### 2. Feature Engineering
            - Created `RainTomorrow` (0/1) and `rain_mm_tomorrow` targets  
            - Encoded city & season, extracted **month**  
            - Selected **top 7 features** using Random Forest importance:
              - temperature_2m_min  
              - rain_sum  
              - relative_humidity_2m_mean  
              - precipitation_hours  
              - temperature_2m_max  
              - wind_speed_10m_max  
              - month (seasonality)

            ### 3. Models
            - **Random Forest Classifier** → predicts Rain / No Rain  
            - **Random Forest Regressor** → predicts rainfall amount (mm)  
            - Handled mild class imbalance (~65:35) using `class_weight='balanced'`  
            - 5-fold cross-validation used for stability

            ### 4. Validation
            - Compared RF with XGBoost, LightGBM, Logistic Regression  
            - RF achieved **highest F1-score** and **best ROC-AUC**  
            - Temporal split (2014–2022 train, 2023–2024 test) used to check
              real-world generalization over future years.
            """
        )

    with col2:
        st.subheader("Dataset Info")
        st.metric("Total Records", "≈24,100")
        st.metric("Time Period", "2014–2024")
        st.metric("Cities Covered", "6")
        st.metric("Features Used", "7 (with month)")

        st.markdown("---")
        st.subheader("Key Features")
        features = [
            "Min Temperature (°C)",
            "Max Temperature (°C)",
            "Rainfall Today (mm)",
            "Average Humidity (%)",
            "Precipitation Hours",
            "Max Wind Speed (km/h)",
            "Month (1–12)"
        ]
        for f in features:
            st.markdown(f"- {f}")

    st.markdown("---")
    st.subheader("Limitations")
    st.warning(
        """
        - Trained only on Delhi NCR region → may not generalize to other climates.
        - Rainfall mm prediction is **approximate** and more uncertain than
          rain/no-rain classification.
        - Performance may degrade on extreme or unseen weather patterns
          (e.g., climate anomalies, rare storms).
        - Assumes today's data is accurate and representative of real conditions.
        """
    )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center'>
        <p><b>Machine Learning Project | Delhi NCR Rain & Rainfall Prediction</b></p>
        <p>Random Forest Classifier + Random Forest Regressor • 86.19% Accuracy • 4.82 mm RMSE</p>
    </div>
    """,
    unsafe_allow_html=True
)
